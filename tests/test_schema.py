import sqlite3

import pytest

from querycraft.db import execute
from querycraft.schema import describe_table, list_tables, quote_ident, render_schema


@pytest.fixture
def db_path(tmp_path):
    path = tmp_path / "s.sqlite"
    conn = sqlite3.connect(path)
    conn.executescript(
        """
        CREATE TABLE customer (id INTEGER PRIMARY KEY, `Full Name` TEXT NOT NULL, bio TEXT);
        CREATE TABLE "order" (
            order_id INTEGER PRIMARY KEY,
            customer_id INTEGER NOT NULL REFERENCES customer(id),
            amount REAL
        );
        CREATE TABLE enrolment (student INTEGER, course INTEGER, PRIMARY KEY (student, course));
        INSERT INTO customer VALUES (1, 'Ana Lima', NULL), (2, 'Bo Chen', 'x'), (3, 'Cy', 'y'),
                                    (4, 'Di', 'z');
        INSERT INTO "order" VALUES (10, 1, 9.5);
        ANALYZE;  -- creates the internal sqlite_stat1 table, which must stay hidden
        """
    )
    conn.execute("UPDATE customer SET bio = ? WHERE id = 3", ("word " * 50,))
    conn.commit()
    conn.close()
    return path


def test_quote_ident():
    assert quote_ident("amount") == "amount"
    assert quote_ident("Full Name") == "`Full Name`"
    assert quote_ident("order") == "`order`"  # SQL keyword
    assert quote_ident("ORDER") == "`ORDER`"
    assert quote_ident("2fast") == "`2fast`"  # leading digit


def test_internal_tables_hidden(db_path):
    assert list_tables(db_path) == ["customer", "enrolment", "order"]


def test_keyword_table_is_rendered_quoted(db_path):
    out = describe_table(db_path, "order")
    assert out.startswith("CREATE TABLE `order` (")
    assert "FOREIGN KEY (customer_id) REFERENCES customer(id)" in out


def test_columns_types_and_constraints(db_path):
    out = describe_table(db_path, "customer", n_samples=0)
    assert "id INTEGER PRIMARY KEY" in out
    assert "`Full Name` TEXT NOT NULL" in out
    assert "/*" not in out  # no sample rows requested


def test_composite_primary_key(db_path):
    out = describe_table(db_path, "enrolment", n_samples=0)
    assert "PRIMARY KEY (student, course)" in out
    assert "student INTEGER PRIMARY KEY" not in out


def test_sample_rows_limited_nulls_shown_and_long_values_cut(db_path):
    out = describe_table(db_path, "customer", n_samples=3)
    assert "/* 3 example rows:" in out
    assert "Ana Lima | NULL" in out
    assert "Di" not in out  # 4th row not shown
    assert "..." in out and ("word " * 50) not in out


def test_rendered_ddl_is_valid_sql(db_path, tmp_path):
    """The schema we show the model must itself be runnable SQL (comments included)."""
    fresh = sqlite3.connect(tmp_path / "rebuilt.sqlite")
    fresh.executescript(render_schema(db_path))
    tables = {r[0] for r in fresh.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert tables == {"customer", "order", "enrolment"}


def test_rendering_does_not_modify_db(db_path):
    render_schema(db_path)
    assert execute(db_path, "SELECT COUNT(*) FROM customer").rows == [(4,)]
