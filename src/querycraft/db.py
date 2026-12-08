"""Read-only SQLite access with a query timeout and a row cap.

Every piece of SQL in this project (gold or model-generated) runs through `execute()`.
"""

from __future__ import annotations

import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# How many SQLite VM instructions run between timeout checks. Small enough to react
# within milliseconds, large enough that the check itself costs nothing measurable.
_PROGRESS_INTERVAL = 10_000


@dataclass
class QueryResult:
    columns: list[str] = field(default_factory=list)
    rows: list[tuple[Any, ...]] = field(default_factory=list)
    truncated: bool = False  # True if more than max_rows rows existed
    elapsed_s: float = 0.0
    error: str | None = None  # set if the query failed or timed out

    @property
    def ok(self) -> bool:
        return self.error is None


def connect_readonly(db_path: str | Path) -> sqlite3.Connection:
    """Open a SQLite file read-only. Raises FileNotFoundError if it does not exist."""
    path = Path(db_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"SQLite database not found: {path}")
    # mode=ro makes SQLite itself reject writes (and never create a new file).
    conn = sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True, check_same_thread=False)
    # Second guard: refuse anything that would modify the database.
    conn.execute("PRAGMA query_only = ON")
    # Some BIRD databases contain text that is not valid UTF-8; don't crash on it.
    conn.text_factory = lambda b: b.decode("utf-8", errors="replace")
    return conn


def execute(
    db_path: str | Path,
    sql: str,
    *,
    timeout_s: float = 30.0,
    max_rows: int = 10_000,
) -> QueryResult:
    """Run one SQL statement read-only and return its result (or the error).

    Never raises for SQL problems: errors, timeouts and write attempts come back in
    `QueryResult.error`, so callers (eval runner, agent) can handle them uniformly.
    """
    start = time.perf_counter()
    deadline = start + timeout_s
    conn = connect_readonly(db_path)
    # Returning a truthy value from the progress handler aborts the running query.
    conn.set_progress_handler(lambda: time.perf_counter() > deadline, _PROGRESS_INTERVAL)
    try:
        cur = conn.execute(sql)
        columns = [d[0] for d in cur.description] if cur.description else []
        # Fetch one extra row to find out whether the cap cut anything off.
        rows = cur.fetchmany(max_rows + 1)
        truncated = len(rows) > max_rows
        return QueryResult(
            columns=columns,
            rows=rows[:max_rows],
            truncated=truncated,
            elapsed_s=time.perf_counter() - start,
        )
    except sqlite3.Error as e:
        elapsed = time.perf_counter() - start
        msg = f"{type(e).__name__}: {e}"
        if elapsed >= timeout_s and "interrupted" in str(e):
            msg = f"Timeout: query exceeded {timeout_s:g}s"
        return QueryResult(elapsed_s=elapsed, error=msg)
    finally:
        conn.close()
