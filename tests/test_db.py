import sqlite3

import pytest

from querycraft.db import connect_readonly, execute


@pytest.fixture
def db_path(tmp_path):
    path = tmp_path / "test.sqlite"
    conn = sqlite3.connect(path)
    conn.executescript(
        """
        CREATE TABLE users (id INTEGER PRIMARY KEY, name TEXT, age INTEGER);
        INSERT INTO users (name, age) VALUES ('ana', 30), ('bo', 25), ('cy', 41);
        """
    )
    conn.commit()
    conn.close()
    return path


def test_select_returns_columns_and_rows(db_path):
    res = execute(db_path, "SELECT name, age FROM users ORDER BY age")
    assert res.ok
    assert res.columns == ["name", "age"]
    assert res.rows == [("bo", 25), ("ana", 30), ("cy", 41)]
    assert not res.truncated


@pytest.mark.parametrize(
    "sql",
    [
        "INSERT INTO users (name, age) VALUES ('evil', 1)",
        "DELETE FROM users",
        "DROP TABLE users",
        "UPDATE users SET age = 0",
    ],
)
def test_writes_are_rejected_and_db_unchanged(db_path, sql):
    res = execute(db_path, sql)
    assert not res.ok
    assert execute(db_path, "SELECT COUNT(*) FROM users").rows == [(3,)]


def test_row_cap_truncates(db_path):
    res = execute(db_path, "SELECT * FROM users", max_rows=2)
    assert res.ok
    assert len(res.rows) == 2
    assert res.truncated


def test_row_cap_exact_fit_is_not_truncated(db_path):
    res = execute(db_path, "SELECT * FROM users", max_rows=3)
    assert len(res.rows) == 3
    assert not res.truncated


def test_syntax_error_is_returned_not_raised(db_path):
    res = execute(db_path, "SELEC nonsense")
    assert not res.ok
    assert "syntax error" in res.error


def test_runaway_query_times_out(db_path):
    # An infinite recursive CTE: only the timeout can stop it.
    sql = "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c) SELECT MAX(x) FROM c"
    res = execute(db_path, sql, timeout_s=0.5)
    assert not res.ok
    assert res.error.startswith("Timeout")
    assert res.elapsed_s < 5


def test_missing_db_raises_and_is_not_created(tmp_path):
    missing = tmp_path / "nope.sqlite"
    with pytest.raises(FileNotFoundError):
        connect_readonly(missing)
    assert not missing.exists()


def test_non_utf8_text_does_not_crash(tmp_path):
    path = tmp_path / "bad.sqlite"
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE t (s TEXT)")
    conn.execute("INSERT INTO t VALUES (CAST(X'66FF6F' AS TEXT))")  # invalid UTF-8 byte
    conn.commit()
    conn.close()
    res = execute(path, "SELECT s FROM t")
    assert res.ok
    assert res.rows[0][0].startswith("f")
