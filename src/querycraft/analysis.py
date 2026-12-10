"""M3 failure analysis, step 1: describe *how* a wrong result differs from the gold result.

`diagnose(pred, gold)` compares the two result tables mechanically and returns a symptom
such as "extra_columns" or "too_many_rows". A symptom is not a cause: "too many rows" may
come from a missing filter or a missing LIMIT. Causes are assigned later (by hand and by an
LLM) using the symptom as evidence.

Comparisons follow the official BIRD rule used for scoring (metrics.results_match): rows
are compared as sets, column order matters, values must be identical.
"""

from __future__ import annotations

import math
import random
from collections import defaultdict
from itertools import permutations

from querycraft.db import QueryResult

# A "near miss" has the right data (or something trivially derived from it); only the
# presentation is off. These are the cheapest failures to fix.
NEAR_MISS = {"column_order", "extra_columns", "missing_limit", "integer_division",
             "scale_x100", "numeric_close"}

SYMPTOMS = ["invalid_sql", "empty_result", "column_order", "extra_columns", "missing_limit",
            "integer_division", "scale_x100", "numeric_close", "missing_columns",
            "too_many_rows", "too_few_rows", "partial_overlap", "different_columns", "disjoint"]

MAX_PERMUTATIONS = 5000  # column mappings to try before giving up (wide results)
MAX_ROWS_FOR_PROJECTION = 200_000
NUMERIC_TOLERANCE = 0.01  # relative, for numeric_close


def _n_cols(res: QueryResult) -> int:
    return len(res.rows[0]) if res.rows else len(res.columns)


def _project(rows: list[tuple], idx: tuple[int, ...]) -> list[tuple]:
    return [tuple(r[i] for i in idx) for r in rows]


def _mappings(n_from: int, n_to: int, *, skip_identity: bool):
    """Ordered selections of n_to column indices out of n_from (capped)."""
    if n_to == 0 or n_to > n_from or math.perm(n_from, n_to) > MAX_PERMUTATIONS:
        return
    identity = tuple(range(n_to))
    for idx in permutations(range(n_from), n_to):
        if skip_identity and idx == identity:
            continue
        yield idx


def _number(v: object) -> float | None:
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def _close(a: float, b: float, rel: float) -> bool:
    return abs(a - b) <= rel * max(abs(a), abs(b), 1e-12)


def _numeric_symptom(pred: QueryResult, gold: QueryResult) -> str | None:
    """Single-value results only: integer division, x100 scale, or close values."""
    if len(pred.rows) != 1 or len(gold.rows) != 1 or _n_cols(pred) != 1 or _n_cols(gold) != 1:
        return None
    p, g = _number(pred.rows[0][0]), _number(gold.rows[0][0])
    if p is None or g is None:
        return None
    if isinstance(pred.rows[0][0], int) and not float(g).is_integer() and int(g) == p:
        return "integer_division"
    if (g != 0 and _close(p, g * 100, 1e-6)) or (p != 0 and _close(p * 100, g, 1e-6)):
        return "scale_x100"
    if _close(p, g, NUMERIC_TOLERANCE):
        return "numeric_close"
    return None


def diagnose(pred: QueryResult | None, gold: QueryResult) -> dict:
    """Symptom of a failed prediction. pred=None means no SQL was produced."""
    if pred is None or not pred.ok:
        return {"symptom": "invalid_sql", "near_miss": False,
                "detail": "no SQL" if pred is None else pred.error}
    if not pred.rows or all(v is None for row in pred.rows for v in row):
        return {"symptom": "empty_result", "near_miss": False, "detail": ""}

    kp, kg = _n_cols(pred), _n_cols(gold)
    gold_set, pred_set = set(gold.rows), set(pred.rows)
    gold_one = next(iter(gold_set)) if len(gold_set) == 1 else None
    small = len(pred.rows) <= MAX_ROWS_FOR_PROJECTION and len(gold.rows) <= MAX_ROWS_FOR_PROJECTION

    def result(symptom: str, detail: str = "") -> dict:
        return {"symptom": symptom, "near_miss": symptom in NEAR_MISS, "detail": detail}

    def names(idx: tuple[int, ...], columns: list[str]) -> str:
        return ", ".join(columns[i] for i in idx) if columns else str(idx)

    if small and kp == kg:  # same width: maybe just the column order
        for idx in _mappings(kp, kg, skip_identity=True):
            if set(_project(pred.rows, idx)) == gold_set:
                return result("column_order", f"reorder to: {names(idx, pred.columns)}")
    if small and kp > kg:  # wider: maybe extra columns (possibly plus a missing LIMIT)
        first_row_match = None
        for idx in _mappings(kp, kg, skip_identity=False):
            projected = _project(pred.rows, idx)
            extra = [c for i, c in enumerate(pred.columns) if i not in idx]
            if set(projected) == gold_set:  # a full match beats a first-row match
                return result("extra_columns", f"extra: {', '.join(extra)}")
            if first_row_match is None and gold_one is not None and projected[0] == gold_one:
                first_row_match = extra
        if first_row_match is not None:
            return result("missing_limit", f"extra columns ({', '.join(first_row_match)}) and "
                                           f"{len(pred.rows)} rows; first row matches")
    if kp == kg and gold_one is not None and len(pred.rows) > 1 and pred.rows[0] == gold_one:
        return result("missing_limit", f"{len(pred.rows)} rows; first row matches")

    numeric = _numeric_symptom(pred, gold)
    if numeric:
        return result(numeric, f"pred {pred.rows[0][0]!r} vs gold {gold.rows[0][0]!r}")

    if small and kp < kg:  # narrower: the model left out columns the gold has
        for idx in _mappings(kg, kp, skip_identity=False):
            if set(_project(gold.rows, idx)) == pred_set:
                missing = [c for i, c in enumerate(gold.columns) if i not in idx]
                return result("missing_columns", f"missing: {', '.join(missing)}")

    if kp != kg:
        return result("different_columns", f"{kp} columns vs gold {kg}")
    if pred_set > gold_set:
        return result("too_many_rows", f"{len(pred_set)} distinct rows vs gold {len(gold_set)}")
    if pred_set < gold_set:
        return result("too_few_rows", f"{len(pred_set)} distinct rows vs gold {len(gold_set)}")
    if pred_set & gold_set:
        return result("partial_overlap",
                      f"{len(pred_set & gold_set)} shared of {len(pred_set)} vs {len(gold_set)}")
    return result("disjoint", f"{len(pred_set)} vs {len(gold_set)} distinct rows, none shared")


# ---------------------------------------------------------------------------------------
# Causes (steps 2-3): one primary cause per failure, assigned by reading the case.
# The same definitions are used for hand labels, the LLM labeller and the report.
# ---------------------------------------------------------------------------------------

CAUSES: dict[str, str] = {
    "gold_error": "The gold query does not correctly answer the question, and the predicted "
                  "query is a reasonable reading of it.",
    "ambiguous": "The question or hint allows more than one reasonable reading (including "
                 "unstated conventions about ties, NULLs or DISTINCT), and the prediction "
                 "follows a different reasonable reading than the gold query.",
    "schema_linking": "The prediction uses the wrong table or column for a concept, or a "
                      "column that does not exist.",
    "join": "The prediction joins the wrong tables or on the wrong keys, or misses or adds "
            "a join, so it combines the wrong rows.",
    "filter_value": "The prediction has a wrong, missing or extra condition, or a wrong "
                    "literal value (including misapplying the hint's definitions).",
    "logic": "The prediction aggregates, groups, orders or calculates incorrectly (wrong "
             "aggregate, COUNT vs COUNT DISTINCT, wrong GROUP BY, an aggregate in WHERE "
             "instead of HAVING, sort direction, formula, integer division), even if this "
             "makes the query fail.",
    "output_format": "The prediction finds the right data but presents it differently from "
                     "what was asked: extra, missing or reordered columns, a missing LIMIT, "
                     "rounding or units.",
    "misread_question": "The prediction answers a clearly different question than the one "
                        "asked, so several parts of it are wrong.",
    "sql_error": "The final query fails because of SQLite dialect, syntax or a timeout, "
                 "not because of a wrong table, column or query logic.",
}

HINT_FLAG = (
    "hint_misapplied: the question has a hint, and the prediction ignores or contradicts "
    "something the hint specifies (a column, value, formula or definition) in a way that "
    "matters for the answer. Not applicable when there is no hint."
)

PRECEDENCE = (
    "If more than one cause applies, choose the first that fits, in this order: first ask "
    "whether the benchmark is at fault (gold_error, then ambiguous); otherwise choose the "
    "earliest mistake in the query's logic: schema_linking, join, filter_value, logic, "
    "output_format. Use misread_question only when the query answers a different question "
    "altogether, and sql_error only for failing queries not explained by schema_linking."
)


def stratified_sample(records: list[dict], n: int, seed: int = 42) -> list[dict]:
    """n records, allocated to symptoms in proportion to their size (at least 1 each)."""
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in sorted(records, key=lambda r: (r["run"], r["question_id"])):
        groups[r["symptom"]].append(r)
    total = len(records)
    alloc = {s: max(1, round(n * len(g) / total)) for s, g in groups.items()}
    # Trim or top up the largest groups until the total is exactly n.
    order = sorted(groups, key=lambda s: -len(groups[s]))
    while sum(alloc.values()) > n:
        s = next(s for s in order if alloc[s] > 1)
        alloc[s] -= 1
    while sum(alloc.values()) < n:
        s = next(s for s in order if alloc[s] < len(groups[s]))
        alloc[s] += 1
    rng = random.Random(seed)
    picked = []
    for s in sorted(groups, key=lambda s: SYMPTOMS.index(s)):
        picked += rng.sample(groups[s], min(alloc[s], len(groups[s])))
    return picked
