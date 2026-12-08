"""Execution accuracy: does the predicted SQL return the same result as the gold SQL?

Default comparison follows BIRD's official evaluator: `set(pred_rows) == set(gold_rows)`.
That ignores row order and duplicate rows, but column order and values must match exactly.
Matching the official rule keeps our numbers comparable to published BIRD results.
`strict=True` additionally requires identical row order and duplicate counts.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path

from querycraft.db import QueryResult, execute


class Outcome(str, Enum):
    MATCH = "match"
    MISMATCH = "mismatch"  # both ran, results differ
    PRED_ERROR = "pred_error"  # predicted SQL failed (syntax, missing column, ...)
    PRED_TIMEOUT = "pred_timeout"
    PRED_TRUNCATED = "pred_truncated"  # hit the row cap, so the result is incomplete
    GOLD_ERROR = "gold_error"  # gold SQL itself failed: a harness/data problem
    GOLD_TRUNCATED = "gold_truncated"  # gold hit the row cap: comparison would be invalid


# Row cap for *comparison*. Deliberately far above the agent-facing cap (QC_SQL_MAX_ROWS):
# some BIRD gold answers exceed 10k rows. This is only a memory guard against runaway
# predicted queries (e.g. accidental cross joins).
EVAL_MAX_ROWS = 1_000_000

# Gold SQL gets a longer budget than predictions: one BIRD gold query (q518) takes
# ~110s even with FK indexes, and a correct answer must not be lost to a harness limit.
GOLD_TIMEOUT_S = 180.0


@dataclass
class Comparison:
    outcome: Outcome
    pred: QueryResult
    gold: QueryResult

    @property
    def correct(self) -> bool:
        return self.outcome is Outcome.MATCH


def results_match(pred_rows: list[tuple], gold_rows: list[tuple], *, strict: bool = False) -> bool:
    if strict:
        return list(pred_rows) == list(gold_rows)
    return set(pred_rows) == set(gold_rows)


def compare_results(pred: QueryResult, gold: QueryResult, *, strict: bool = False) -> Outcome:
    if not gold.ok:
        return Outcome.GOLD_ERROR
    if gold.truncated:
        return Outcome.GOLD_TRUNCATED
    if not pred.ok:
        return Outcome.PRED_TIMEOUT if pred.error.startswith("Timeout") else Outcome.PRED_ERROR
    if pred.truncated:
        return Outcome.PRED_TRUNCATED
    if results_match(pred.rows, gold.rows, strict=strict):
        return Outcome.MATCH
    return Outcome.MISMATCH


def execution_match(
    db_path: str | Path,
    pred_sql: str,
    gold_sql: str,
    *,
    strict: bool = False,
    timeout_s: float = 30.0,
    gold_timeout_s: float = GOLD_TIMEOUT_S,
    max_rows: int = EVAL_MAX_ROWS,
) -> Comparison:
    """Run both queries against the same database and compare their results.

    `timeout_s` limits the predicted query; `gold_timeout_s` limits the gold query.
    """
    gold = execute(db_path, gold_sql, timeout_s=gold_timeout_s, max_rows=max_rows)
    pred = execute(db_path, pred_sql, timeout_s=timeout_s, max_rows=max_rows)
    return Comparison(compare_results(pred, gold, strict=strict), pred, gold)
