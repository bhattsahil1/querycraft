import sqlite3

import pytest

from querycraft.db import QueryResult
from querycraft.metrics import Outcome, compare_results, execution_match, results_match


@pytest.fixture
def db_path(tmp_path):
    path = tmp_path / "shop.sqlite"
    conn = sqlite3.connect(path)
    conn.executescript(
        """
        CREATE TABLE orders (id INTEGER PRIMARY KEY, customer TEXT, amount REAL);
        INSERT INTO orders (customer, amount) VALUES
            ('ana', 10.0), ('bo', 20.0), ('ana', 5.0), ('cy', 20.0);
        """
    )
    conn.commit()
    conn.close()
    return path


# --- pure comparison rule -------------------------------------------------------------

def test_row_order_ignored_by_default():
    assert results_match([(1,), (2,)], [(2,), (1,)])


def test_row_order_matters_when_strict():
    assert not results_match([(1,), (2,)], [(2,), (1,)], strict=True)


def test_duplicates_ignored_by_default_but_not_when_strict():
    assert results_match([(1,), (1,)], [(1,)])
    assert not results_match([(1,), (1,)], [(1,)], strict=True)


def test_column_order_matters():
    assert not results_match([("ana", 10.0)], [(10.0, "ana")])


def test_int_and_float_with_equal_value_match():
    # Python treats 20 == 20.0 (and equal hashes), so COUNT vs SUM-style typing agrees.
    assert results_match([(20,)], [(20.0,)])


def test_empty_results_match_each_other():
    assert results_match([], [])


# --- outcome classification ------------------------------------------------------------

def test_gold_error_takes_precedence():
    bad = QueryResult(error="OperationalError: no such table")
    assert compare_results(QueryResult(rows=[(1,)]), bad) is Outcome.GOLD_ERROR


def test_pred_timeout_and_error_are_distinguished():
    gold = QueryResult(rows=[(1,)])
    assert compare_results(QueryResult(error="Timeout: query exceeded 1s"), gold) is Outcome.PRED_TIMEOUT
    assert compare_results(QueryResult(error="OperationalError: no such column"), gold) is Outcome.PRED_ERROR


def test_truncated_gold_is_flagged_not_compared():
    gold = QueryResult(rows=[(1,)], truncated=True)
    assert compare_results(QueryResult(rows=[(1,)]), gold) is Outcome.GOLD_TRUNCATED


def test_default_eval_cap_is_far_above_agent_cap(db_path):
    # Regression: 19 BIRD gold answers exceed 10k rows; the comparison must not cut them.
    sql = "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c WHERE x < 20000) SELECT x FROM c"
    assert execution_match(db_path, sql, sql).correct


def test_truncated_pred_is_not_a_match():
    gold = QueryResult(rows=[(1,)])
    assert compare_results(QueryResult(rows=[(1,)], truncated=True), gold) is Outcome.PRED_TRUNCATED


# --- end to end against a real database ---------------------------------------------------

def test_equivalent_queries_written_differently_match(db_path):
    gold = "SELECT customer, SUM(amount) FROM orders GROUP BY customer"
    pred = "SELECT customer, SUM(amount) AS total FROM orders GROUP BY 1 ORDER BY total DESC"
    assert execution_match(db_path, pred, gold).correct


def test_wrong_aggregation_is_a_mismatch(db_path):
    gold = "SELECT customer, SUM(amount) FROM orders GROUP BY customer"
    pred = "SELECT customer, MAX(amount) FROM orders GROUP BY customer"
    assert execution_match(db_path, pred, gold).outcome is Outcome.MISMATCH


def test_bad_pred_sql_is_pred_error(db_path):
    res = execution_match(db_path, "SELECT total FROM orders", "SELECT amount FROM orders")
    assert res.outcome is Outcome.PRED_ERROR
    assert "no such column" in res.pred.error


def test_gold_against_itself_always_matches(db_path):
    sql = "SELECT customer, COUNT(*) FROM orders GROUP BY customer"
    assert execution_match(db_path, sql, sql).correct
