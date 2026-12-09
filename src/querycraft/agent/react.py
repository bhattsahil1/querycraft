"""M2 design B: a tool-calling (ReAct) agent built with LangGraph.

    START -> agent -> tools --continue--> agent
                        |
                        +--done (submitted, or out of steps)--> END

Unlike design A (a fixed generate -> execute -> revise workflow), here the model decides
what to do next: look up values, test a query, inspect a table, or submit. The `agent`
node calls the model with the whole conversation so far and parses its reply into an
action; the `tools` node runs that action and appends the result as an observation.

The first user message is the baseline prompt (schema + sample rows + hint + question);
only the system prompt differs, so a comparison with designs A and M1 isolates the
control flow, not the information the model starts with.
"""

from __future__ import annotations

import hashlib
import inspect
import operator
from dataclasses import asdict, dataclass, field
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph

from querycraft.agent import tools as tl
from querycraft.agent.graph import choose_final, total_usage
from querycraft.baseline import build_messages, extract_sql
from querycraft.benchmark import Example
from querycraft.config import load_settings
from querycraft.llm import LLMResponse, Message, complete

REACT_VERSION = "v1"

SYSTEM_PROMPT = """\
You are an expert SQLite analyst. You answer a question about a database by writing one \
SQLite query. You can use tools to look at the data before you answer.

Tools:
{tools}

How to work:
- In each reply, write one or two short sentences of reasoning, then exactly one tool \
call as a JSON object. Write nothing after the JSON.
- After each call you will receive the tool's result. Use it to decide the next step.
- Check how text values are spelled with find_values before filtering on them.
- Test your query with run_sql, look at the result, and fix it if it does not answer \
the question.
- When the result answers the question, call submit_answer with that query.
- You can make at most {max_steps} tool calls.

SQL rules:
- Use only tables and columns that appear in the schema.
- Quote table or column names that contain spaces or special characters with backticks, \
e.g. `County Name`.
- Return only the columns the question asks for, in the order it asks for them."""

NO_ACTION = (
    "Error: no tool call found in your reply. Reply with one or two sentences of "
    'reasoning followed by one JSON tool call, e.g. {"name": "run_sql", "arguments": '
    '{"sql": "SELECT ..."}}, or submit with {"name": "submit_answer", "arguments": '
    '{"sql": "SELECT ..."}}.'
)
LAST_STEP = "You have one reply left: call submit_answer with your best query now."


def react_fingerprint() -> str:
    """Hash of the prompt and the tool code: changes whenever the agent's behaviour can."""
    text = REACT_VERSION + "\n" + SYSTEM_PROMPT + "\n" + inspect.getsource(tl)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:8]


@dataclass(frozen=True)
class ReactConfig:
    model: str
    max_steps: int = 6  # model calls per question


class ReactState(TypedDict, total=False):
    db_path: str
    # Reducers: nodes return lists of new items, LangGraph appends them.
    messages: Annotated[list[Message], operator.add]  # the whole conversation
    steps: Annotated[list[dict], operator.add]  # one record per model reply (the trace)
    queries: Annotated[list[dict], operator.add]  # every SQL executed: sql/status/error/n_rows
    llm_calls: Annotated[list[dict], operator.add]
    last_reply: str
    submitted_sql: str  # set when the model submits a query that runs
    done: bool


def build_messages_react(ex: Example, *, use_evidence: bool = True,
                         max_steps: int = 6) -> list[Message]:
    user = build_messages(ex, use_evidence=use_evidence)[1]  # schema + hint + question
    system = SYSTEM_PROMPT.format(tools=tl.render_tools(), max_steps=max_steps)
    return [{"role": "system", "content": system}, user]


def _same_call(a: dict, b: dict) -> bool:
    norm = lambda d: (d["action"], {k: " ".join(str(v).lower().split())  # noqa: E731
                                   for k, v in d["args"].items()})
    return norm(a) == norm(b)


def build_react_graph(cfg: ReactConfig):
    settings = load_settings()

    def agent(state: ReactState) -> dict:
        resp = complete(state["messages"], cfg.model)
        return {"messages": [{"role": "assistant", "content": resp.text}],
                "last_reply": resp.text, "llm_calls": [asdict(resp)]}

    def tools(state: ReactState) -> dict:
        reply, db = state["last_reply"], state["db_path"]
        action = tl.parse_action(reply)
        if action is None and (sql := extract_sql(reply)):
            action = tl.Action(tl.SUBMIT, {"sql": sql})  # a bare ```sql block = an answer
        step = {"action": action.name if action else None,
                "args": action.args if action else {}, "reply": reply}
        queries: list[dict] = []

        if action is None:
            observation = NO_ACTION
        elif action.name in ("run_sql", tl.SUBMIT) and str(action.args.get("sql", "")).strip():
            sql = str(action.args["sql"]).strip().rstrip(";").strip()
            observation, record = tl.run_sql_checked(db, sql, settings.sql_timeout_s)
            record["tool"] = action.name
            queries.append(record)
            if action.name == tl.SUBMIT:
                if record["status"] != "error":
                    step["observation"] = "(submitted)"
                    return {"steps": [step], "queries": queries, "submitted_sql": sql,
                            "done": True}
                observation = ("Your submitted query failed, so it was not accepted. "
                               + observation + "\nFix the query and submit again.")
        else:
            observation = tl.run_tool(db, action, timeout_s=settings.sql_timeout_s)

        repeat = next((i for i, s in enumerate(state["steps"], 1)
                       if action and s["action"] and _same_call(s, step)), None)
        if repeat:
            observation = (f"You already made this exact call in step {repeat}; the result "
                           "is the same. Try something different or submit.\n" + observation)

        step["observation"] = observation
        calls_used = len(state["llm_calls"])
        if calls_used >= cfg.max_steps:
            return {"steps": [step], "queries": queries, "done": True}
        text = f"Tool result ({action.name if action else 'none'}):\n{observation}"
        if calls_used == cfg.max_steps - 1:
            text += "\n\n" + LAST_STEP
        return {"steps": [step], "queries": queries,
                "messages": [{"role": "user", "content": text}], "done": False}

    def route(state: ReactState) -> str:
        return "done" if state.get("done") else "continue"

    g = StateGraph(ReactState)
    g.add_node("agent", agent)
    g.add_node("tools", tools)
    g.add_edge(START, "agent")
    g.add_edge("agent", "tools")
    g.add_conditional_edges("tools", route, {"continue": "agent", "done": END})
    return g.compile()


@dataclass
class ReactPrediction:
    question_id: int
    sql: str
    raw_text: str
    extraction_ok: bool
    llm: LLMResponse  # summed over all calls
    finish: str  # submitted | step_limit
    steps: list[dict] = field(default_factory=list)
    queries: list[dict] = field(default_factory=list)
    n_llm_calls: int = 0


def predict(ex: Example, model: str, *, use_evidence: bool = True,
            max_steps: int = 6) -> ReactPrediction:
    cfg = ReactConfig(model=model, max_steps=max_steps)
    state = build_react_graph(cfg).invoke(
        {"db_path": str(ex.db_path),
         "messages": build_messages_react(ex, use_evidence=use_evidence, max_steps=max_steps),
         "steps": [], "queries": [], "llm_calls": []},
        {"recursion_limit": 4 * max_steps + 10},
    )
    submitted = state.get("submitted_sql", "")
    # Out of steps: fall back to the best query it ran (ok > empty > anything).
    final_sql = submitted or choose_final(state["queries"])
    calls = state["llm_calls"]
    return ReactPrediction(
        question_id=ex.question_id,
        sql=final_sql,
        raw_text=state.get("last_reply", ""),
        extraction_ok=bool(final_sql),
        llm=total_usage(calls, calls[0]["model"], state.get("last_reply", "")),
        finish="submitted" if submitted else "step_limit",
        steps=state["steps"],
        queries=state["queries"],
        n_llm_calls=len(calls),
    )
