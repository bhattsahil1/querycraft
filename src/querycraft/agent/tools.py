"""Tools for the tool-calling (ReAct) agent, and the parser for the model's tool calls.

"Tool calling" is a text protocol: the model writes a JSON object such as

    {"name": "run_sql", "arguments": {"sql": "SELECT COUNT(*) FROM schools"}}

and our code finds it in the reply, runs the matching Python function, and sends the
result (the "observation") back as the next message. Hosted APIs parse this for you;
Ollama does not for Qwen2.5-Coder (the JSON arrives as plain text), so we parse it
ourselves, which also makes the agent behave the same on every provider.

Every tool returns a string, and never raises: a bad call becomes an error message the
model can read and react to.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from querycraft.agent.feedback import _example_values, _values_like
from querycraft.db import execute
from querycraft.schema import describe_table, format_value, list_tables, table_columns

PREVIEW_ROWS = 10  # rows of a result the model gets to see
COUNT_ROWS = 1000  # beyond this we only say "more than 1000 rows"
SUBMIT = "submit_answer"


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    params: dict[str, str]  # argument name -> description (all strings, all required)

    def render(self) -> str:
        args = ", ".join(f'"{p}": "..."' for p in self.params)
        lines = [f"- {self.name}: {self.description}",
                 f'  call: {{"name": "{self.name}", "arguments": {{{args}}}}}']
        lines += [f"  {p}: {d}" for p, d in self.params.items()]
        return "\n".join(lines)


TOOLS: dict[str, ToolSpec] = {t.name: t for t in [
    ToolSpec("run_sql",
             f"Run a read-only SQLite query. Returns the row count and the first {PREVIEW_ROWS} "
             "rows, or the error message.",
             {"sql": "the SQL query"}),
    ToolSpec("find_values",
             "Search the distinct values stored in a column (case-insensitive substring "
             "match). Use it to check how a name, code or category is spelled in the data. "
             "An empty search returns example values.",
             {"table": "table name", "column": "column name", "search": "text to look for"}),
    ToolSpec("describe_table",
             "Show a table's columns, keys and a few example rows.",
             {"table": "table name"}),
    ToolSpec(SUBMIT,
             "Submit your final SQL query. This ends the task.",
             {"sql": "the final SQL query"}),
]}


def render_tools(names: list[str] | None = None) -> str:
    """Tool documentation for the system prompt."""
    return "\n".join(TOOLS[n].render() for n in (names or list(TOOLS)))


# ---------------------------------------------------------------------------------------
# Parsing the model's reply
# ---------------------------------------------------------------------------------------

@dataclass
class Action:
    name: str
    args: dict[str, Any] = field(default_factory=dict)


_DECODER = json.JSONDecoder(strict=False)  # strict=False: allow raw newlines inside SQL strings


def _json_objects(text: str) -> list[dict]:
    """Every top-level JSON object embedded anywhere in the text, in order."""
    found, i = [], 0
    while (i := text.find("{", i)) != -1:
        try:
            obj, end = _DECODER.raw_decode(text, i)
        except json.JSONDecodeError:
            i += 1
            continue
        if isinstance(obj, dict):
            found.append(obj)
        i = end
    return found


def parse_action(text: str) -> Action | None:
    """The last tool call in a reply, or None if there is none.

    Accepts the common spellings models produce: "name"/"tool" for the tool, and
    "arguments"/"args"/"parameters" for its arguments (possibly as a JSON string).
    """
    for obj in reversed(_json_objects(text)):
        name = obj.get("name") or obj.get("tool")
        if not isinstance(name, str):
            continue
        args = obj.get("arguments", obj.get("args", obj.get("parameters", {})))
        if isinstance(args, str):
            try:
                args = _DECODER.decode(args)
            except json.JSONDecodeError:
                args = {}
        return Action(name=name.strip(), args=args if isinstance(args, dict) else {})
    return None


# ---------------------------------------------------------------------------------------
# Running tools
# ---------------------------------------------------------------------------------------

def _resolve(name: str, options: list[str]) -> str | None:
    """Case-insensitive, quote-tolerant match of a table/column name."""
    clean = name.strip().strip("`\"[]").lower()
    return next((o for o in options if o.lower() == clean), None)


def format_rows(columns: list[str], rows: list[tuple], limit: int = PREVIEW_ROWS) -> str:
    header = " | ".join(columns)
    body = "\n".join(" | ".join(format_value(v) for v in row) for row in rows[:limit])
    return f"{header}\n{body}" if body else header


def _is_empty(rows: list[tuple]) -> bool:
    """No rows, or only NULLs (e.g. MAX() over zero matching rows)."""
    return not rows or all(v is None for row in rows for v in row)


def run_sql_checked(db_path: str | Path, sql: str, timeout_s: float = 30) -> tuple[str, dict]:
    """Run a query; return (observation text, record with status ok | empty | error)."""
    res = execute(db_path, sql, timeout_s=timeout_s, max_rows=COUNT_ROWS)
    status = "error" if not res.ok else ("empty" if _is_empty(res.rows) else "ok")
    record = {"sql": sql, "status": status, "error": res.error, "n_rows": len(res.rows)}
    if not res.ok:
        return f"Error: {res.error}", record
    if not res.rows:
        return "The query returned 0 rows.", record
    count = f"more than {COUNT_ROWS}" if res.truncated else str(len(res.rows))
    shown = "" if len(res.rows) <= PREVIEW_ROWS else f" (showing the first {PREVIEW_ROWS})"
    return f"{count} rows{shown}:\n{format_rows(res.columns, res.rows)}", record


def run_sql(db_path: str | Path, sql: str, timeout_s: float = 30) -> str:
    return run_sql_checked(db_path, sql, timeout_s)[0]


def find_values(db_path: str | Path, table: str, column: str, search: str = "") -> str:
    tables = list_tables(db_path)
    real_table = _resolve(table, tables)
    if real_table is None:
        return f"Error: no table named {table!r}. Tables: {', '.join(tables)}."
    columns = table_columns(db_path, real_table)
    real_col = _resolve(column, columns)
    if real_col is None:
        return f"Error: {real_table} has no column {column!r}. Columns: {', '.join(columns)}."
    search = str(search).strip()
    if search:
        matches = _values_like(db_path, real_table, real_col, search)
        if matches:
            return f"Values of {real_table}.{real_col} containing {search!r}: " + ", ".join(
                repr(v) for v in matches)
        examples = _example_values(db_path, real_table, real_col)
        return (f"No value of {real_table}.{real_col} contains {search!r}. Example values: "
                + ", ".join(repr(v) for v in examples))
    examples = _example_values(db_path, real_table, real_col)
    return f"Example values of {real_table}.{real_col}: " + ", ".join(repr(v) for v in examples)


def describe(db_path: str | Path, table: str) -> str:
    tables = list_tables(db_path)
    real_table = _resolve(table, tables)
    if real_table is None:
        return f"Error: no table named {table!r}. Tables: {', '.join(tables)}."
    return describe_table(db_path, real_table, n_samples=3)


def run_tool(db_path: str | Path, action: Action, *, timeout_s: float = 30) -> str:
    """Execute one tool call and return the observation text (never raises)."""
    spec = TOOLS.get(action.name)
    if spec is None:
        return f"Error: unknown tool {action.name!r}. Available tools: {', '.join(TOOLS)}."
    missing = [p for p in spec.params if p != "search" and not str(action.args.get(p, "")).strip()]
    if missing:
        return f"Error: {spec.name} needs the argument(s): {', '.join(missing)}."
    if spec.name == SUBMIT:  # the agent loop handles submissions; nothing to run here
        return "Error: submit_answer is handled by the agent loop, not run as a tool."
    a = {k: str(v) for k, v in action.args.items()}
    try:
        if spec.name == "run_sql":
            return run_sql(db_path, a["sql"], timeout_s=timeout_s)
        if spec.name == "find_values":
            return find_values(db_path, a["table"], a["column"], a.get("search", ""))
        return describe(db_path, a["table"])
    except Exception as e:  # a tool bug must not kill the agent run; the model sees it
        return f"Error: {type(e).__name__}: {e}"
