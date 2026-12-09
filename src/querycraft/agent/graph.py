"""M2 agent: a self-correcting workflow built with LangGraph.

    START -> generate -> execute -> route --ok--------------------------------> END
                            ^          |-- error / empty / no SQL, attempts left --> revise
                            |          |-- suspicious (single 0 or NULLs), if enabled --> revise
                            +----------------------------------------------------------+

`generate` uses the baseline prompt unchanged, so any gain over the baseline comes only
from the loop. The agent returns the SQL it settles on; the eval runner then executes and
scores it exactly as it does the baseline's.
"""

from __future__ import annotations

import hashlib
import inspect
import operator
from dataclasses import asdict, dataclass, field
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph

from querycraft.agent import feedback as fb
from querycraft.baseline import build_messages, extract_sql
from querycraft.benchmark import Example
from querycraft.config import load_settings
from querycraft.db import execute
from querycraft.llm import LLMResponse, Message, complete

AGENT_VERSION = "v1"
FEEDBACK_ROWS = 1000  # we only need to know whether a result is empty, not all of it


def agent_fingerprint() -> str:
    """Hash of the feedback module's source: changes whenever any revise wording changes."""
    text = AGENT_VERSION + "\n" + inspect.getsource(fb)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:8]


@dataclass(frozen=True)
class AgentConfig:
    model: str
    max_attempts: int = 3
    retry_on_empty: bool = True
    retry_on_suspicious: bool = False  # rule-based critic: single 0 or NULLs in the result


class AgentState(TypedDict, total=False):
    db_path: str
    base_messages: list[Message]  # the baseline prompt (system + user), fixed
    last_reply: str  # the model's latest raw reply
    sql: str  # SQL extracted from last_reply ("" if none)
    status: str  # result of the latest execution: ok | suspicious | empty | error | no_sql
    error: str | None
    suspicion: dict | None  # why a "suspicious" result looks wrong (feedback.suspicion)
    # Reducers: each node returns one-item lists, LangGraph appends them.
    attempts: Annotated[list[dict], operator.add]
    feedbacks: Annotated[list[str], operator.add]
    llm_calls: Annotated[list[dict], operator.add]


def _normalize(sql: str) -> str:
    return " ".join(sql.lower().split())


def _earlier_identical(attempts: list[dict]) -> int | None:
    """1-based number of an earlier attempt with the same SQL as the latest one, if any."""
    if not attempts or not attempts[-1]["sql"]:
        return None
    latest = _normalize(attempts[-1]["sql"])
    for i, a in enumerate(attempts[:-1], 1):
        if _normalize(a["sql"]) == latest:
            return i
    return None


def _is_empty(rows: list[tuple]) -> bool:
    """No rows, or only NULLs (e.g. MAX() over zero matching rows)."""
    return not rows or all(v is None for row in rows for v in row)


def build_graph(cfg: AgentConfig):
    settings = load_settings()

    def generate(state: AgentState) -> dict:
        resp = complete(state["base_messages"], cfg.model)
        return {"last_reply": resp.text, "sql": extract_sql(resp.text),
                "llm_calls": [asdict(resp)]}

    def execute_sql(state: AgentState) -> dict:
        sql = state["sql"]
        if not sql:
            attempt = {"sql": "", "status": "no_sql", "error": None, "n_rows": 0}
            return {"status": "no_sql", "error": None, "attempts": [attempt]}
        res = execute(state["db_path"], sql, timeout_s=settings.sql_timeout_s,
                      max_rows=FEEDBACK_ROWS)
        status = "error" if not res.ok else ("empty" if _is_empty(res.rows) else "ok")
        info = fb.suspicion(res.columns, res.rows) if status == "ok" else None
        if info:
            status = "suspicious"
        attempt = {"sql": sql, "status": status, "error": res.error, "n_rows": len(res.rows),
                   "suspicion": info["kind"] if info else None}
        return {"status": status, "error": res.error, "suspicion": info, "attempts": [attempt]}

    def route(state: AgentState) -> str:
        status = state["status"]
        if status == "ok" or (status == "empty" and not cfg.retry_on_empty) \
                or (status == "suspicious" and not cfg.retry_on_suspicious):
            return "done"
        if len(state["attempts"]) >= cfg.max_attempts:
            return "done"
        return "revise"

    def revise(state: AgentState) -> dict:
        status, sql = state["status"], state["sql"]
        if status == "error":
            text = fb.error_feedback(state["db_path"], sql, state["error"] or "")
        elif status == "empty":
            text = fb.empty_feedback(state["db_path"], sql)
        elif status == "suspicious":
            text = fb.suspicious_feedback(state["db_path"], sql, state["suspicion"])
        else:
            text = fb.NO_SQL_FEEDBACK
        repeat_of = _earlier_identical(state["attempts"])
        if repeat_of:
            text = fb.repeat_warning(repeat_of) + "\n\n" + text
        # Only the original prompt + latest reply + feedback: keeps every prompt bounded.
        messages = state["base_messages"] + [
            {"role": "assistant", "content": state["last_reply"]},
            {"role": "user", "content": text},
        ]
        resp = complete(messages, cfg.model)
        return {"last_reply": resp.text, "sql": extract_sql(resp.text), "feedbacks": [text],
                "llm_calls": [asdict(resp)]}

    g = StateGraph(AgentState)
    g.add_node("generate", generate)
    g.add_node("execute", execute_sql)
    g.add_node("revise", revise)
    g.add_edge(START, "generate")
    g.add_edge("generate", "execute")
    g.add_conditional_edges("execute", route, {"revise": "revise", "done": END})
    g.add_edge("revise", "execute")
    return g.compile()


def choose_final(attempts: list[dict]) -> str:
    """Last query that ran OK; else the last suspicious one; else the last that ran but was
    empty; else the last SQL."""
    for wanted in ("ok", "suspicious", "empty"):
        for a in reversed(attempts):
            if a["status"] == wanted:
                return a["sql"]
    for a in reversed(attempts):
        if a["sql"]:
            return a["sql"]
    return ""


def total_usage(calls: list[dict], model: str, last_text: str) -> LLMResponse:
    """All of the agent's LLM calls summed into one record (its true cost per question)."""
    return LLMResponse(
        text=last_text,
        model=model,
        prompt_tokens=sum(c["prompt_tokens"] for c in calls),
        completion_tokens=sum(c["completion_tokens"] for c in calls),
        latency_s=sum(c["latency_s"] for c in calls),
        load_s=sum(c["load_s"] for c in calls),
        finish_reason=calls[-1]["finish_reason"] if calls else "stop",
        input_may_be_truncated=any(c["input_may_be_truncated"] for c in calls),
        cached=bool(calls) and all(c["cached"] for c in calls),
    )


@dataclass
class AgentPrediction:
    question_id: int
    sql: str
    raw_text: str
    extraction_ok: bool
    llm: LLMResponse  # summed over all calls
    attempts: list[dict] = field(default_factory=list)
    feedbacks: list[str] = field(default_factory=list)
    n_llm_calls: int = 0


def predict(ex: Example, model: str, *, use_evidence: bool = True, max_attempts: int = 3,
            retry_on_empty: bool = True, retry_on_suspicious: bool = False) -> AgentPrediction:
    cfg = AgentConfig(model=model, max_attempts=max_attempts, retry_on_empty=retry_on_empty,
                      retry_on_suspicious=retry_on_suspicious)
    state = build_graph(cfg).invoke({
        "db_path": str(ex.db_path),
        "base_messages": build_messages(ex, use_evidence=use_evidence),
        "attempts": [], "feedbacks": [], "llm_calls": [],
    })
    final_sql = choose_final(state["attempts"])
    return AgentPrediction(
        question_id=ex.question_id,
        sql=final_sql,
        raw_text=state.get("last_reply", ""),
        extraction_ok=bool(final_sql),
        llm=total_usage(state["llm_calls"], state["llm_calls"][0]["model"], state.get("last_reply", "")),
        attempts=state["attempts"],
        feedbacks=state["feedbacks"],
        n_llm_calls=len(state["llm_calls"]),
    )
