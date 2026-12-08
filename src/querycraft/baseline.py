"""M1 baseline: one prompt (schema + hint + question) -> one LLM call -> SQL.

No tools, no retries, no looking at data beyond the sample rows in the schema.
This is the number every later method has to beat.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

from querycraft.benchmark import Example
from querycraft.llm import LLMResponse, Message, complete
from querycraft.schema import render_schema

PROMPT_VERSION = "v1"

SYSTEM_PROMPT = """\
You are an expert SQLite analyst. Given a database schema and a question, write one \
SQLite query that answers the question.

Rules:
- Use only tables and columns that appear in the schema.
- Quote table or column names that contain spaces or special characters with backticks, \
e.g. `County Name`.
- Return only the columns the question asks for, in the order it asks for them.
- Reply with the query in a single ```sql code block and nothing else."""

USER_TEMPLATE = """\
Database schema:

{schema}

{hint}Question: {question}"""


def prompt_fingerprint() -> str:
    """Short hash of the prompt text: changes whenever the template changes."""
    text = f"{SYSTEM_PROMPT}\n---\n{USER_TEMPLATE}"
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:8]


def build_messages(ex: Example, *, use_evidence: bool = True, n_samples: int = 3) -> list[Message]:
    hint = f"Hint: {ex.evidence}\n\n" if use_evidence and ex.evidence.strip() else ""
    user = USER_TEMPLATE.format(
        schema=render_schema(ex.db_path, n_samples=n_samples), hint=hint, question=ex.question
    )
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


# ---------------------------------------------------------------------------------------
# Pulling SQL out of a free-text reply
# ---------------------------------------------------------------------------------------

_FENCE = re.compile(r"```[ \t]*([A-Za-z]*)[ \t]*\n?(.*?)```", re.S)
_SQL_START = re.compile(r"\b(SELECT|WITH)\b", re.I)


def extract_sql(text: str) -> str:
    """Best-effort SQL from a model reply; "" if none found.

    Order of preference:
      1. the last ```sql (or ```sqlite) block   (models sometimes show a draft first)
      2. the last ``` block of any language
      3. unfenced text, from the first SELECT/WITH onwards
    Trailing semicolons and whitespace are removed. Multiple statements are left as-is,
    so db.execute rejects them and the failure is visible rather than silently "fixed".
    """
    blocks = _FENCE.findall(text)
    sql_blocks = [body for lang, body in blocks if lang.lower() in ("sql", "sqlite")]
    if sql_blocks:
        candidate = sql_blocks[-1]
    elif blocks:
        candidate = blocks[-1][1]
    else:
        m = _SQL_START.search(text)
        candidate = text[m.start():] if m else ""
    return candidate.strip().rstrip(";").strip()


# ---------------------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------------------

@dataclass
class Prediction:
    question_id: int
    sql: str
    raw_text: str
    extraction_ok: bool
    llm: LLMResponse


def predict(ex: Example, model: str, *, use_evidence: bool = True) -> Prediction:
    """Run the baseline on one example. LLM errors propagate (the eval runner records them)."""
    resp = complete(build_messages(ex, use_evidence=use_evidence), model)
    sql = extract_sql(resp.text)
    return Prediction(
        question_id=ex.question_id,
        sql=sql,
        raw_text=resp.text,
        extraction_ok=bool(sql),
        llm=resp,
    )
