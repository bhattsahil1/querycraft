"""M3 step 3: an LLM that assigns a cause (analysis.CAUSES) to each failed prediction.

It uses exactly the definitions the hand labels were made with, writes a one-sentence
reason *before* its label, and is checked against the hand labels (agreement and Cohen's
kappa) before its labels are trusted. See eval/label_failures.py.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

from querycraft.agent.feedback import tables_in_sql
from querycraft.analysis import CAUSES, HINT_FLAG, PRECEDENCE
from querycraft.llm import LLMResponse, Message, complete
from querycraft.schema import describe_table

LABELER_VERSION = "v1"
MAX_TOKENS = 300
# Reasoning models (e.g. gpt-oss) spend output tokens on hidden reasoning before the
# answer, so they need a much larger budget or the three answer lines get cut off.
REASONING_MAX_TOKENS = 4000

SYSTEM_PROMPT = (
    "You analyse why a text-to-SQL model's answer was marked wrong. You get the question, "
    "an optional hint, the columns of the relevant tables, the predicted SQL, the correct "
    "(gold) SQL, the first rows of both results, and an automatic note on how the results "
    "differ. Decide the main cause of the failure.\n\n"
    "Causes:\n" + "\n".join(f"- {name}: {text}" for name, text in CAUSES.items()) +
    "\n\n" + PRECEDENCE + "\n\nAlso decide this flag:\n- " + HINT_FLAG +
    "\n\nReply with exactly these three lines and nothing else:\n"
    "REASON: <one sentence on what the prediction got wrong>\n"
    "CAUSE: <one cause name from the list>\n"
    "HINT_MISAPPLIED: <yes, no, or n/a if there is no hint>"
)


def labeler_fingerprint() -> str:
    return hashlib.sha256(f"{LABELER_VERSION}\n{SYSTEM_PROMPT}".encode()).hexdigest()[:8]


def _table(res: dict | None) -> str:
    if res is None:
        return "(no result: the query failed or there was no SQL)"
    rows = "\n".join(" | ".join(r) for r in res["rows"]) or "(no rows)"
    more = f"\n... {res['n_rows']} rows in total" if res["n_rows"] > len(res["rows"]) else ""
    return f"{' | '.join(res['columns'])}\n{rows}{more}"


def _columns(db_path: str, *sqls: str) -> str:
    tables: list[str] = []
    for sql in sqls:
        for t in tables_in_sql(db_path, sql or ""):
            if t not in tables:
                tables.append(t)
    return "\n\n".join(describe_table(db_path, t, n_samples=0) for t in tables) or "(unknown)"


def build_label_messages(failure: dict, db_path: str) -> list[Message]:
    user = (
        f"Question: {failure['question']}\n"
        f"Hint: {failure['evidence'] or '(none)'}\n\n"
        f"Columns of the tables involved:\n{_columns(db_path, failure['pred_sql'], failure['gold_sql'])}\n\n"
        f"Predicted SQL:\n{failure['pred_sql'] or '(none)'}\n\n"
        f"Gold SQL:\n{failure['gold_sql']}\n\n"
        f"Predicted result:\n{_table(failure['pred_result'])}\n\n"
        f"Gold result:\n{_table(failure['gold_result'])}\n\n"
        f"Automatic note: {failure['symptom']}"
        + (f" ({failure['detail']})" if failure.get("detail") else "")
    )
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


_CAUSE = re.compile(r"CAUSE\W*([a-z_]+)", re.I)
_HINT = re.compile(r"HINT_MISAPPLIED\W*(yes|no|n/?a)", re.I)
_REASON = re.compile(r"REASON\W*(.+)", re.I)


def parse_label(text: str) -> tuple[str | None, bool | None, str]:
    """(cause or None if missing/unknown, hint flag (None = n/a or missing), reason)."""
    causes = [c.lower() for c in _CAUSE.findall(text)]
    cause = next((c for c in reversed(causes) if c in CAUSES), None)
    hints = _HINT.findall(text)
    hint = {"yes": True, "no": False}.get(hints[-1].lower()) if hints else None
    reasons = _REASON.findall(text)
    return cause, hint, reasons[-1].strip() if reasons else ""


@dataclass
class Label:
    cause: str | None
    hint_misapplied: bool | None
    reason: str
    raw_text: str
    llm: LLMResponse


def default_max_tokens(model: str) -> int:
    return REASONING_MAX_TOKENS if "gpt-oss" in model else MAX_TOKENS


def label_failure(failure: dict, db_path: str, model: str, *,
                  max_tokens: int | None = None) -> Label:
    resp = complete(build_label_messages(failure, db_path), model,
                    max_tokens=max_tokens or default_max_tokens(model))
    cause, hint, reason = parse_label(resp.text)
    return Label(cause, hint, reason, resp.text, resp)


def cohen_kappa(a: list[str], b: list[str]) -> float:
    """Agreement between two labellers, corrected for agreement expected by chance."""
    if not a or len(a) != len(b):
        raise ValueError("need two equally long, non-empty label lists")
    n = len(a)
    observed = sum(x == y for x, y in zip(a, b)) / n
    cats = set(a) | set(b)
    expected = sum((a.count(c) / n) * (b.count(c) / n) for c in cats)
    return 1.0 if expected == 1 else (observed - expected) / (1 - expected)
