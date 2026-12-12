"""Evaluation loop: run a method over examples, score each prediction, summarise.

The CLI lives in eval/run_eval.py; everything testable lives here.
"""

from __future__ import annotations

import functools
import hashlib
import json
import math
import pickle
import statistics
import subprocess
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable

from querycraft import baseline
from querycraft.benchmark import Example
from querycraft.config import PROJECT_ROOT, load_settings
from querycraft.db import QueryResult, execute
from querycraft.llm import LLMError
from querycraft.metrics import EVAL_MAX_ROWS, GOLD_TIMEOUT_S, compare_results

@dataclass
class RunConfig:
    method: str
    model: str
    split: str
    use_evidence: bool = True
    limit: int | None = None
    # agent only
    max_attempts: int = 3
    retry_on_empty: bool = True
    retry_on_suspicious: bool = False
    # react only
    max_steps: int = 6
    # dspy only: a saved (optimized) program; None = the unoptimized program
    program: str | None = None


def _baseline(ex: Example, cfg: RunConfig):
    return baseline.predict(ex, cfg.model, use_evidence=cfg.use_evidence)


def _agent(ex: Example, cfg: RunConfig):
    from querycraft import agent  # imported lazily: pulls in LangGraph
    return agent.predict(ex, cfg.model, use_evidence=cfg.use_evidence,
                         max_attempts=cfg.max_attempts, retry_on_empty=cfg.retry_on_empty,
                         retry_on_suspicious=cfg.retry_on_suspicious)


def _react(ex: Example, cfg: RunConfig):
    from querycraft.agent import react  # imported lazily: pulls in LangGraph
    return react.predict(ex, cfg.model, use_evidence=cfg.use_evidence, max_steps=cfg.max_steps)


def _dspy(ex: Example, cfg: RunConfig):
    from querycraft import dspy_program  # imported lazily: DSPy is slow to import
    return dspy_program.predict(ex, cfg.model, use_evidence=cfg.use_evidence,
                                program=_dspy_program(cfg.program))


@functools.lru_cache(maxsize=4)
def _dspy_program(path: str | None):
    from querycraft import dspy_program
    return dspy_program.load_program(path) if path else dspy_program.SQLProgram()


# Each method maps (example, RunConfig) -> a prediction with .sql, .raw_text,
# .extraction_ok and .llm (an LLMResponse); multi-step methods may add .n_llm_calls,
# .attempts (list of {"sql", "status", ...}) and .feedbacks; the ReAct agent has
# .queries (every SQL it ran, recorded as attempts), .steps (its trace) and .finish.
# The DSPy program adds .parse_error when DSPy could not read its fields from the reply.
METHODS: dict[str, Callable] = {"baseline": _baseline, "agent": _agent, "react": _react,
                                "dspy": _dspy}

# Run-level outcomes on top of metrics.Outcome: the prediction never reached the database.
NO_SQL = "no_sql"  # reply contained no SQL
LLM_ERROR = "llm_error"  # the model call itself failed


# ---------------------------------------------------------------------------------------
# Gold results (cached: they never change, and a few take minutes)
# ---------------------------------------------------------------------------------------

def _gold_cache_path(ex: Example) -> Path:
    digest = hashlib.sha256(ex.gold_sql.encode("utf-8")).hexdigest()[:12]
    return load_settings().data_dir / "cache" / "gold" / f"{ex.question_id}_{digest}.pkl"


def gold_result(ex: Example) -> QueryResult:
    path = _gold_cache_path(ex)
    if path.exists():
        with open(path, "rb") as f:  # our own file, written below: safe to unpickle
            return pickle.load(f)
    res = execute(ex.db_path, ex.gold_sql, timeout_s=GOLD_TIMEOUT_S, max_rows=EVAL_MAX_ROWS)
    if res.ok:  # never cache a failure: it may be a transient timeout
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(res, f)
    return res


# ---------------------------------------------------------------------------------------
# One example
# ---------------------------------------------------------------------------------------

def evaluate_example(ex: Example, cfg: RunConfig) -> dict:
    """Predict, execute, compare. Always returns a record; never raises for model failures."""
    record = {
        "question_id": ex.question_id,
        "db_id": ex.db_id,
        "difficulty": ex.difficulty,
        "question": ex.question,
        "evidence": ex.evidence,
        "gold_sql": ex.gold_sql,
    }
    try:
        pred = METHODS[cfg.method](ex, cfg)
    except LLMError as e:
        return {**record, "pred_sql": "", "raw_text": "", "outcome": LLM_ERROR, "correct": False,
                "first_outcome": LLM_ERROR, "first_correct": False, "error": str(e),
                "llm": None, "n_llm_calls": 0, "attempts": None, "feedbacks": None,
                "steps": None, "finish": None, "pred_exec_s": 0.0}

    attempts = getattr(pred, "attempts", None)
    if attempts is None:
        attempts = getattr(pred, "queries", None)
    record.update(pred_sql=pred.sql, raw_text=pred.raw_text, llm=asdict(pred.llm),
                  n_llm_calls=getattr(pred, "n_llm_calls", 1), attempts=attempts,
                  feedbacks=getattr(pred, "feedbacks", None),
                  steps=getattr(pred, "steps", None), finish=getattr(pred, "finish", None))
    if not pred.extraction_ok:
        error = getattr(pred, "parse_error", None) or "no SQL in reply"
        return {**record, "outcome": NO_SQL, "correct": False, "first_outcome": NO_SQL,
                "first_correct": False, "error": error, "pred_exec_s": 0.0}

    outcome, pred_res = _score(ex, pred.sql)
    # Also score the first attempt, to measure what the retries themselves changed.
    first_sql = attempts[0]["sql"] if attempts else pred.sql
    if first_sql == pred.sql:
        first_outcome = outcome
    elif not first_sql:
        first_outcome = NO_SQL
    else:
        first_outcome, _ = _score(ex, first_sql)
    return {
        **record,
        "outcome": outcome,
        "correct": outcome == "match",
        "first_outcome": first_outcome,
        "first_correct": first_outcome == "match",
        "error": pred_res.error,
        "pred_exec_s": round(pred_res.elapsed_s, 4),
    }


def _score(ex: Example, sql: str) -> tuple[str, QueryResult]:
    res = execute(ex.db_path, sql, timeout_s=load_settings().sql_timeout_s,
                  max_rows=EVAL_MAX_ROWS)
    return compare_results(res, gold_result(ex)).value, res


# ---------------------------------------------------------------------------------------
# Summary statistics
# ---------------------------------------------------------------------------------------

def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for k successes out of n (better than ±1.96·SE at small n)."""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def summarize(records: list[dict]) -> dict:
    n = len(records)
    k = sum(r["correct"] for r in records)
    lo, hi = wilson_ci(k, n)

    by_diff: dict[str, list[bool]] = defaultdict(list)
    for r in records:
        by_diff[r["difficulty"]].append(r["correct"])
    order = ["simple", "moderate", "challenging"]
    difficulty = {
        d: {"n": len(v), "correct": sum(v), "accuracy": sum(v) / len(v)}
        for d in sorted(by_diff, key=lambda d: order.index(d) if d in order else 99)
        for v in [by_diff[d]]
    }

    llm = [r["llm"] for r in records if r["llm"]]
    latencies = [x["latency_s"] for x in llm]
    calls = [r.get("n_llm_calls", 1) for r in records]
    first = [r.get("first_correct", r["correct"]) for r in records]
    extra = {}
    if any(r.get("steps") for r in records):  # ReAct: how did the agent spend its steps?
        extra["submitted"] = sum(r.get("finish") == "submitted" for r in records)
        extra["tool_calls"] = dict(Counter(
            s["action"] or "no_action" for r in records for s in (r.get("steps") or [])
        ).most_common())
    return {
        "n": n,
        "correct": k,
        "accuracy": k / n if n else 0.0,
        "accuracy_ci95": [lo, hi],
        "by_difficulty": difficulty,
        "outcomes": dict(Counter(r["outcome"] for r in records).most_common()),
        "prompt_tokens": sum(x["prompt_tokens"] for x in llm),
        "completion_tokens": sum(x["completion_tokens"] for x in llm),
        "latency_mean_s": statistics.mean(latencies) if latencies else 0.0,
        "latency_p50_s": statistics.median(latencies) if latencies else 0.0,
        "latency_p90_s": _percentile(latencies, 0.9),
        "model_load_s": sum(x["load_s"] for x in llm),
        "cached_llm_calls": sum(x["cached"] for x in llm),
        "truncated_prompts": sum(x["input_may_be_truncated"] for x in llm),
        "cut_off_answers": sum(x["finish_reason"] == "length" for x in llm),
        "cost_usd": 0.0,  # free/local models; hosted paid models would fill this in
        # Multi-step methods: what did the extra calls buy?
        "llm_calls_total": sum(calls),
        "llm_calls_mean": sum(calls) / n if n else 0.0,
        "first_attempt_accuracy": sum(first) / n if n else 0.0,
        "retry_helped": sum(1 for r, f in zip(records, first) if r["correct"] and not f),
        "retry_hurt": sum(1 for r, f in zip(records, first) if f and not r["correct"]),
        **extra,
    }


def _percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    return s[min(len(s) - 1, int(q * len(s)))]


# ---------------------------------------------------------------------------------------
# Whole run
# ---------------------------------------------------------------------------------------

def git_state() -> dict:
    def git(*args: str) -> str:
        try:
            return subprocess.run(["git", *args], cwd=PROJECT_ROOT, capture_output=True,
                                  text=True, check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return ""
    return {"commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain"))}


def run_config_record(cfg: RunConfig, n: int) -> dict:
    from querycraft.llm import DEFAULT_SEED, OLLAMA_NUM_CTX
    record = {
        **asdict(cfg),
        "n_examples": n,
        "prompt_version": baseline.PROMPT_VERSION,
        "prompt_fingerprint": baseline.prompt_fingerprint(),
        "seed": DEFAULT_SEED,
        "ollama_num_ctx": OLLAMA_NUM_CTX,
        "git": git_state(),
        "started_at": datetime.now().isoformat(timespec="seconds"),
    }
    # Method-specific settings mean nothing for other methods: don't record misleading values.
    if cfg.method == "agent":
        from querycraft.agent import AGENT_VERSION, agent_fingerprint
        record.update(agent_version=AGENT_VERSION, agent_fingerprint=agent_fingerprint())
    else:
        record.update(max_attempts=None, retry_on_empty=None, retry_on_suspicious=None)
    if cfg.method == "react":
        from querycraft.agent.react import REACT_VERSION, react_fingerprint
        record.update(react_version=REACT_VERSION, react_fingerprint=react_fingerprint())
    else:
        record.update(max_steps=None)
    if cfg.method == "dspy":
        import dspy

        from querycraft import dspy_program
        program = _dspy_program(cfg.program)
        record.update(dspy_version=dspy.__version__,
                      dspy_program_version=dspy_program.DSPY_PROGRAM_VERSION,
                      dspy_fingerprint=dspy_program.program_fingerprint(program),
                      dspy_n_demos=sum(len(p.demos) for p in program.predictors()))
    else:
        record.update(program=None)
    return record


def run(examples: list[Example], cfg: RunConfig,
        progress: Callable[[int, int, dict], None] | None = None) -> tuple[list[dict], float]:
    """Evaluate examples in question-ID order. Returns (records, wall-clock seconds)."""
    ordered = sorted(examples, key=lambda e: e.question_id)
    if cfg.limit:
        ordered = ordered[: cfg.limit]
    start = time.perf_counter()
    records = []
    for i, ex in enumerate(ordered, 1):
        rec = evaluate_example(ex, cfg)
        records.append(rec)
        if progress:
            progress(i, len(ordered), rec)
    return records, time.perf_counter() - start


def save_run(out_dir: Path, config: dict, summary: dict, records: list[dict]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(
        json.dumps({"config": config, "summary": summary}, indent=2), encoding="utf-8")
    with open(out_dir / "predictions.jsonl", "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def run_name(cfg: RunConfig) -> str:
    model = cfg.model.replace("/", "_").replace(":", "-")
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    suffix = "" if cfg.use_evidence else "_noevidence"
    if cfg.method == "agent":
        suffix += f"_a{cfg.max_attempts}" + ("" if cfg.retry_on_empty else "_noempty")
        suffix += "_susp" if cfg.retry_on_suspicious else ""
    if cfg.method == "react":
        suffix += f"_s{cfg.max_steps}"
    if cfg.method == "dspy" and cfg.program:
        suffix += "_" + Path(cfg.program).stem
    return f"{stamp}_{cfg.method}_{model}_{cfg.split}{suffix}"
