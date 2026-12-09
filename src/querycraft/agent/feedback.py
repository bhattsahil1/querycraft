"""Turn a failed or suspicious query into targeted feedback for the next attempt.

Generic "try again" wastes a call. Each failure type gets the information most likely to
fix it: the real columns for a bad column name, the real stored values for a filter that
matched nothing, SQLite equivalents for functions SQLite doesn't have.
"""

from __future__ import annotations

import difflib
import re
from pathlib import Path

from querycraft.db import execute
from querycraft.schema import describe_table, list_tables, quote_ident, table_columns

REPLY_FORMAT = "Reply with the corrected query in a single ```sql code block."

def repeat_warning(attempt_number: int) -> str:
    return (f"Note: this is exactly the same query as attempt {attempt_number}, which also "
            f"failed. Repeating it will fail again; you must change the query.")


NO_SQL_FEEDBACK = (
    "I could not find a SQL query in your reply. Reply with one SQLite query in a single "
    "```sql code block and nothing else."
)

_TABLE_REF = re.compile(r"\b(?:FROM|JOIN)\s+(`[^`]+`|\"[^\"]+\"|\[[^\]]+\]|[A-Za-z_]\w*)", re.I)

# column-ish thing compared to a string literal:  T1.`County Name` = 'Alameda'  /  x LIKE 'a%'
_STRING_FILTER = re.compile(
    r"((?:\w+\.)?(?:`[^`]+`|\"[^\"]+\"|[A-Za-z_]\w*))\s*(?:=|==|!=|<>|\bLIKE\b|\bIN\s*\()\s*'((?:[^']|'')*)'",
    re.I,
)

MAX_FILTER_HINTS = 4
MAX_VALUES = 8


def _unquote(name: str) -> str:
    return name.strip("`\"[]")


def tables_in_sql(db_path: str | Path, sql: str) -> list[str]:
    """Tables named after FROM/JOIN that really exist (matched case-insensitively)."""
    known = {t.lower(): t for t in list_tables(db_path)}
    found = []
    for raw in _TABLE_REF.findall(sql):
        t = known.get(_unquote(raw).lower())
        if t and t not in found:
            found.append(t)
    return found


_NOT_ALIAS = {"on", "where", "join", "inner", "left", "right", "full", "cross", "natural",
              "group", "order", "limit", "having", "union", "using", "outer"}
_TABLE_WITH_ALIAS = re.compile(
    r"\b(?:FROM|JOIN)\s+(`[^`]+`|\"[^\"]+\"|\[[^\]]+\]|[A-Za-z_]\w*)(?:\s+(?:AS\s+)?([A-Za-z_]\w*))?",
    re.I,
)


def alias_map(db_path: str | Path, sql: str) -> dict[str, str]:
    """{alias or table name (lowercase): real table}, e.g. {'t1': 'satscores', 'satscores': ...}."""
    known = {t.lower(): t for t in list_tables(db_path)}
    out: dict[str, str] = {}
    for raw_table, alias in _TABLE_WITH_ALIAS.findall(sql):
        table = known.get(_unquote(raw_table).lower())
        if not table:
            continue
        out[table.lower()] = table
        if alias and alias.lower() not in _NOT_ALIAS:
            out[alias.lower()] = table
    return out


_NO_SUCH_COLUMN = re.compile(r"no such column:\s*(?:(\w+)\.)?(`[^`]+`|\"[^\"]+\"|\S+)", re.I)


def column_location_hint(db_path: str | Path, sql: str, error: str) -> str:
    """Say plainly where a missing column really lives, or which names are closest."""
    m = _NO_SUCH_COLUMN.search(error)
    if not m:
        return ""
    qualifier, column = m.group(1), _unquote(m.group(2))
    aliases = alias_map(db_path, sql)
    used = tables_in_sql(db_path, sql)
    # Aliases exactly as the model spelled them (T1, not t1), for display.
    alias_of: dict[str, list[str]] = {t: [] for t in used}
    for raw_table, alias in _TABLE_WITH_ALIAS.findall(sql):
        table = aliases.get(_unquote(raw_table).lower())
        if table and alias and alias.lower() not in _NOT_ALIAS and alias not in alias_of[table]:
            alias_of[table].append(alias)

    def label(t: str) -> str:
        return f"{t} (alias {', '.join(alias_of[t])})" if alias_of.get(t) else t

    where = [t for t in list_tables(db_path)
             if column.lower() in (c.lower() for c in table_columns(db_path, t))]
    lines = []
    if qualifier and qualifier.lower() in aliases:
        lines.append(f"`{column}` is not a column of {label(aliases[qualifier.lower()])}.")
    if where:
        lines.append(f"`{column}` is a column of: {', '.join(label(t) if t in used else t for t in where)}.")
    else:
        candidates = [c for t in (used or list_tables(db_path)) for c in table_columns(db_path, t)]
        close = difflib.get_close_matches(column, candidates, n=3, cutoff=0.5)
        lines.append(f"No table has a column named `{column}`."
                     + (f" Closest existing columns: {', '.join(close)}." if close else ""))
    return " ".join(lines)


def _sql_string(s: str) -> str:
    return "'" + s.replace("'", "''") + "'"


def _values_like(db_path: str | Path, table: str, column: str, needle: str) -> list[str]:
    sql = (f"SELECT DISTINCT {quote_ident(column)} FROM {quote_ident(table)} "
           f"WHERE LOWER({quote_ident(column)}) LIKE {_sql_string('%' + needle.lower() + '%')} "
           f"LIMIT {MAX_VALUES}")
    res = execute(db_path, sql, timeout_s=5, max_rows=MAX_VALUES)
    return [str(r[0]) for r in res.rows] if res.ok else []


def _example_values(db_path: str | Path, table: str, column: str) -> list[str]:
    sql = (f"SELECT DISTINCT {quote_ident(column)} FROM {quote_ident(table)} "
           f"WHERE {quote_ident(column)} IS NOT NULL LIMIT {MAX_VALUES}")
    res = execute(db_path, sql, timeout_s=5, max_rows=MAX_VALUES)
    return [str(r[0]) for r in res.rows] if res.ok else []


def value_hints(db_path: str | Path, sql: str) -> list[str]:
    """For each `column = 'text'` filter, show which similar values actually exist."""
    tables = tables_in_sql(db_path, sql)
    hints: list[str] = []
    for col_ref, literal in _STRING_FILTER.findall(sql)[:MAX_FILTER_HINTS]:
        column = _unquote(col_ref.split(".")[-1])
        literal = literal.replace("''", "'").strip("%")
        for table in tables:
            cols = {c.lower(): c for c in table_columns(db_path, table)}
            if column.lower() not in cols:
                continue
            real_col = cols[column.lower()]
            # Try the whole literal, then each word of it, for a substring match.
            needles = [literal] + [w for w in re.split(r"\W+", literal) if len(w) >= 3]
            similar: list[str] = []
            for needle in needles:
                similar = _values_like(db_path, table, real_col, needle)
                if similar:
                    break
            label = f"{table}.{quote_ident(real_col)}"
            if similar:
                hints.append(f"- {label}: you filtered on '{literal}'; values that exist "
                             f"include: {', '.join(repr(v) for v in similar)}")
            else:
                examples = _example_values(db_path, table, real_col)
                hints.append(f"- {label}: no value resembles '{literal}'; example values: "
                             f"{', '.join(repr(v) for v in examples)}")
            break
    return hints


def error_feedback(db_path: str | Path, sql: str, error: str) -> str:
    parts = [f"The query failed with this error:\n{error}"]
    low = error.lower()
    if "no such column" in low:
        hint = column_location_hint(db_path, sql, error)
        if hint:
            parts.append(hint)
    if "no such column" in low or "no such table" in low or "ambiguous column" in low:
        tables = tables_in_sql(db_path, sql)
        if tables:
            parts.append("These are the exact columns of the tables your query uses:\n\n" +
                         "\n\n".join(describe_table(db_path, t, n_samples=0) for t in tables))
        else:
            parts.append("Tables in this database: " + ", ".join(list_tables(db_path)))
    elif "no such function" in low:
        parts.append("SQLite does not have that function. Use SQLite equivalents, e.g. "
                     "strftime('%Y', date_col) instead of YEAR(date_col), "
                     "julianday(a) - julianday(b) for date differences, "
                     "SUBSTR instead of LEFT/RIGHT, and || to concatenate strings.")
    parts.append(REPLY_FORMAT)
    return "\n\n".join(parts)


def empty_feedback(db_path: str | Path, sql: str) -> str:
    parts = ["The query ran without errors but returned no rows (or only NULLs). The question "
             "very likely has a non-empty answer, so check your conditions: exact text values, "
             "join keys, and filters."]
    hints = value_hints(db_path, sql)
    if hints:
        parts.append("What the database actually contains:\n" + "\n".join(hints))
    parts.append(REPLY_FORMAT)
    return "\n\n".join(parts)


# ---------------------------------------------------------------------------------------
# Suspicious results: a rule-based critic. Validated on 5 dev runs before use: when it
# fires the answer is wrong 75-100% of the time (eval/eval_critic.py, M2 notes).
# ---------------------------------------------------------------------------------------

def suspicion(columns: list[str], rows: list[tuple]) -> dict | None:
    """Why a non-empty result looks wrong, or None. Rule: a single 0, or any NULL."""
    if len(rows) == 1 and len(rows[0]) == 1 and isinstance(rows[0][0], (int, float)) \
            and rows[0][0] == 0:
        return {"kind": "zero"}
    null_cols = [c for i, c in enumerate(columns) if any(r[i] is None for r in rows)]
    if null_cols:
        n_null_rows = sum(1 for r in rows if any(v is None for v in r))
        return {"kind": "null", "columns": null_cols, "rows_with_null": n_null_rows,
                "rows": len(rows)}
    return None


def suspicious_feedback(db_path: str | Path, sql: str, info: dict) -> str:
    if info["kind"] == "zero":
        parts = ["The query ran, but its result is a single 0. Questions like this almost "
                 "always have a non-zero answer, so a 0 usually means a condition matched "
                 "nothing: check exact text values, join keys, and filters."]
        hints = value_hints(db_path, sql)
        if hints:
            parts.append("What the database actually contains:\n" + "\n".join(hints))
    else:
        cols = ", ".join(info["columns"])
        parts = [f"The query ran, but the result contains NULL values in: {cols} "
                 f"({info['rows_with_null']} of {info['rows']} rows). NULLs usually mean the "
                 "query joins on the wrong key, keeps rows that have no match, or returns a "
                 "column that is empty for these rows. Check that every returned column is "
                 "the one the question asks for, and that the joins connect the right keys."]
    parts.append(REPLY_FORMAT)
    return "\n\n".join(parts)
