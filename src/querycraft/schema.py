"""Render a SQLite database's schema as prompt text.

Output per table: a clean CREATE TABLE statement rebuilt from SQLite metadata (the stored
DDL in BIRD is messy: odd spacing, commented-out columns), followed by a few example rows
in a SQL comment. `list_tables` and `describe_table` are also the M2 agent's tools.
"""

from __future__ import annotations

import re
from pathlib import Path

from querycraft.db import connect_readonly

_SIMPLE_IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
MAX_VALUE_CHARS = 60  # long text values in sample rows are cut to save tokens

# SQL keywords that appear as (or could appear as) BIRD table/column names; such names
# must be quoted. BIRD's `financial` database has a table called `order`.
_KEYWORDS = frozenset(
    """
    abort action add after all alter analyze and as asc attach autoincrement before begin
    between by cascade case cast check collate column commit conflict constraint create
    cross current current_date current_time current_timestamp database default deferrable
    deferred delete desc detach distinct do drop each else end escape except exclusive
    exists explain fail filter first following for foreign from full glob group groups
    having if ignore immediate in index indexed initially inner insert instead intersect
    into is isnull join key last left like limit match natural no not nothing notnull null
    nulls of offset on or order others outer over partition plan pragma preceding primary
    query raise range recursive references regexp reindex release rename replace restrict
    returning right rollback row rows savepoint select set table temp temporary then ties
    to transaction trigger unbounded union unique update using vacuum values view virtual
    when where window with without
    """.split()
)


def quote_ident(name: str) -> str:
    """Backtick-quote a name when needed: spaces, symbols, leading digits, SQL keywords.

    Backticks, not double quotes: in SQLite a double-quoted name that matches no column
    silently becomes a string literal, a quiet source of wrong answers.
    """
    if _SIMPLE_IDENT.match(name) and name.lower() not in _KEYWORDS:
        return name
    return "`" + name.replace("`", "``") + "`"


def _q(name: str) -> str:
    """Always-quoted form, for queries we run ourselves (never wrong, just less readable)."""
    return "`" + name.replace("`", "``") + "`"


def list_tables(db_path: str | Path) -> list[str]:
    """User tables only; SQLite's internal tables (e.g. sqlite_stat1 from ANALYZE) are hidden."""
    conn = connect_readonly(db_path)
    try:
        rows = conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%' "
            "ORDER BY name"
        ).fetchall()
    finally:
        conn.close()
    return [r[0] for r in rows]


def table_columns(db_path: str | Path, table: str) -> list[str]:
    """Column names of one table, in schema order ([] if the table doesn't exist)."""
    conn = connect_readonly(db_path)
    try:
        return [c[1] for c in conn.execute(f"PRAGMA table_info({_q(table)})").fetchall()]
    finally:
        conn.close()


def _format_value(v: object) -> str:
    if v is None:
        return "NULL"
    s = str(v).replace("\n", " ").replace("\r", " ")
    return s if len(s) <= MAX_VALUE_CHARS else s[: MAX_VALUE_CHARS - 3] + "..."


def describe_table(db_path: str | Path, table: str, *, n_samples: int = 3) -> str:
    """CREATE TABLE statement for one table, plus up to n_samples example rows."""
    conn = connect_readonly(db_path)
    try:
        # PRAGMA table_info rows: (cid, name, type, notnull, default, pk_position)
        cols = conn.execute(f"PRAGMA table_info({_q(table)})").fetchall()
        # PRAGMA foreign_key_list rows: (id, seq, ref_table, from_col, to_col, ...)
        fks = conn.execute(f"PRAGMA foreign_key_list({_q(table)})").fetchall()
        samples = []
        if n_samples > 0:
            samples = conn.execute(f"SELECT * FROM {_q(table)} LIMIT {int(n_samples)}").fetchall()
    finally:
        conn.close()
    if not cols:
        raise ValueError(f"No such table: {table}")

    pk_cols = [c[1] for c in sorted(cols, key=lambda c: c[5]) if c[5] > 0]
    lines = []
    for _, name, ctype, notnull, _, pk in cols:
        parts = [quote_ident(name), (ctype or "").upper() or "TEXT"]
        if pk and len(pk_cols) == 1:
            parts.append("PRIMARY KEY")
        elif notnull:
            parts.append("NOT NULL")
        lines.append("  " + " ".join(parts))
    if len(pk_cols) > 1:
        lines.append(f"  PRIMARY KEY ({', '.join(quote_ident(c) for c in pk_cols)})")
    for fk in fks:
        ref_table, from_col, to_col = fk[2], fk[3], fk[4]
        target = f"{quote_ident(ref_table)}({quote_ident(to_col)})" if to_col else quote_ident(ref_table)
        lines.append(f"  FOREIGN KEY ({quote_ident(from_col)}) REFERENCES {target}")

    out = f"CREATE TABLE {quote_ident(table)} (\n" + ",\n".join(lines) + "\n);"
    if samples:
        header = " | ".join(c[1] for c in cols)
        body = "\n".join(" | ".join(_format_value(v) for v in row) for row in samples)
        out += f"\n/* {len(samples)} example rows:\n{header}\n{body}\n*/"
    return out


def render_schema(db_path: str | Path, *, n_samples: int = 3) -> str:
    """The whole database, one table after another."""
    return "\n\n".join(
        describe_table(db_path, t, n_samples=n_samples) for t in list_tables(db_path)
    )
