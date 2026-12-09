"""Critic (evaluator): an LLM call that judges whether a query's result answers the question.

The critic sees the question, the hint, the SQL and the first rows of its result, works
through a short checklist, and ends with a parseable verdict:

    VERDICT: CORRECT | WRONG
    PROBLEM: <what to change, or "none">

It is a classifier, so before wiring it into an agent we measure it as one (precision,
recall, false-alarm rate) on answers whose correctness we already know: see
eval/eval_critic.py.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

from querycraft.agent.tools import run_sql_checked
from querycraft.benchmark import Example
from querycraft.llm import LLMResponse, Message, complete
from querycraft.schema import render_schema

CRITIC_VERSION = "v1"
MAX_TOKENS = 400

SYSTEM_PROMPT = """\
You review SQLite queries written to answer questions about a database. You get the \
schema, the question, an optional hint, the query, and the first rows of its result. \
Decide whether the result answers the question exactly as asked.

Go through these checks, one short line each:
1. Columns: does the result contain exactly the information the question asks for, in the \
order asked, and nothing extra (such as counts or IDs that were not requested)?
2. Rows: does the number of rows fit the question? ("which school has the highest ..." \
needs one row; "list all ..." may need many.)
3. Conditions: does the query apply every condition in the question and the hint, using \
the hint's definitions?
4. Values: do the values in the result look plausible for the question?

Only say WRONG if you found a specific problem. If the query is a reasonable way to answer \
the question, say CORRECT.

End your reply with exactly these two lines:
VERDICT: CORRECT or WRONG
PROBLEM: <if WRONG, one sentence saying what to change; otherwise none>"""

USER_TEMPLATE = """\
Database schema:

{schema}

{hint}Question: {question}

Query:
```sql
{sql}
```

Result: {result}"""


def critic_fingerprint() -> str:
    text = f"{CRITIC_VERSION}\n{SYSTEM_PROMPT}\n---\n{USER_TEMPLATE}"
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:8]


def build_critic_messages(ex: Example, sql: str, result_text: str, *,
                          use_evidence: bool = True) -> list[Message]:
    hint = f"Hint: {ex.evidence}\n\n" if use_evidence and ex.evidence.strip() else ""
    user = USER_TEMPLATE.format(schema=render_schema(ex.db_path, n_samples=0), hint=hint,
                                question=ex.question, sql=sql, result=result_text)
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


_VERDICT = re.compile(r"VERDICT\W*(CORRECT|WRONG)", re.I)
_BARE_VERDICT = re.compile(r"^\W*(CORRECT|WRONG)\W*$", re.I | re.M)  # a line that is just "WRONG"
_PROBLEM = re.compile(r"PROBLEM\W*(.+)", re.I)


def parse_verdict(text: str) -> tuple[str | None, str]:
    """('correct' | 'wrong' | None if unparseable, problem sentence)."""
    verdicts = _VERDICT.findall(text) or _BARE_VERDICT.findall(text)
    if not verdicts:
        return None, ""
    verdict = verdicts[-1].lower()
    problems = _PROBLEM.findall(text)
    problem = problems[-1].strip().strip("*").strip() if problems else ""
    if verdict == "correct" or problem.lower().rstrip(".") == "none":
        problem = ""
    return verdict, problem


@dataclass
class Critique:
    verdict: str | None  # correct | wrong | None (unparseable: treated as correct)
    problem: str
    raw_text: str
    result_status: str  # ok | empty | error: what the query returned
    result_text: str  # what the critic was shown
    llm: LLMResponse | None  # None when the query did not return rows (not judged)

    @property
    def flags_wrong(self) -> bool:
        return self.verdict == "wrong"


def critique(ex: Example, sql: str, model: str, *, use_evidence: bool = True,
             timeout_s: float = 30) -> Critique:
    """Run the query, show its result to the critic model, and parse the verdict.

    Queries that fail or return no rows are not sent to the critic (the agent's other
    feedback covers those); their Critique has llm=None and verdict=None.
    """
    result_text, record = run_sql_checked(ex.db_path, sql, timeout_s)
    if record["status"] != "ok":
        return Critique(None, "", "", record["status"], result_text, None)
    messages = build_critic_messages(ex, sql, result_text, use_evidence=use_evidence)
    resp = complete(messages, model, max_tokens=MAX_TOKENS)
    verdict, problem = parse_verdict(resp.text)
    return Critique(verdict, problem, resp.text, "ok", result_text, resp)


def confusion(pairs: list[tuple[bool, bool]]) -> dict:
    """pairs of (answer actually correct, critic flagged it wrong) -> classifier metrics.

    "Positive" = the critic says WRONG, because catching wrong answers is its job.
    """
    tp = sum(1 for ok, flag in pairs if flag and not ok)  # caught a wrong answer
    fp = sum(1 for ok, flag in pairs if flag and ok)  # false alarm on a right answer
    fn = sum(1 for ok, flag in pairs if not flag and not ok)  # missed a wrong answer
    tn = sum(1 for ok, flag in pairs if not flag and ok)  # left a right answer alone
    div = lambda a, b: a / b if b else 0.0  # noqa: E731
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": div(tp, tp + fp), "recall": div(tp, tp + fn),
            "false_alarm_rate": div(fp, fp + tn), "accuracy": div(tp + tn, len(pairs))}
