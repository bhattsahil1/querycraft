import sqlite3
from types import SimpleNamespace

import pytest

from querycraft import evaluate
from querycraft.benchmark import Example
from querycraft.config import Settings
from querycraft.evaluate import RunConfig, evaluate_example, run, summarize, wilson_ci
from querycraft.llm import LLMError, LLMResponse


@pytest.fixture(autouse=True)
def isolate(tmp_path, monkeypatch):
    settings = Settings(tmp_path / "data", 30, 10_000, "ollama", "a", "b", True)
    monkeypatch.setattr(evaluate, "load_settings", lambda: settings)


@pytest.fixture
def db(tmp_path):
    path = tmp_path / "t.sqlite"
    conn = sqlite3.connect(path)
    conn.executescript("CREATE TABLE t (x INTEGER); INSERT INTO t VALUES (1), (2), (3);")
    conn.commit()
    conn.close()
    return path


def make_example(db, qid=1, gold="SELECT x FROM t WHERE x > 1", difficulty="simple"):
    return Example(qid, "t", "q?", "", gold, difficulty, db)


def use_method(monkeypatch, reply_sql=None, raise_error=False):
    def method(ex, model, use_evidence):
        if raise_error:
            raise LLMError("HTTP 503")
        resp = LLMResponse(text=f"```sql\n{reply_sql}\n```", model=model, prompt_tokens=50,
                           completion_tokens=5, latency_s=1.0)
        return SimpleNamespace(sql=reply_sql or "", raw_text=resp.text,
                               extraction_ok=bool(reply_sql), llm=resp)
    monkeypatch.setitem(evaluate.METHODS, "fake", method)


CFG = RunConfig(method="fake", model="m", split="dev")


# --- one example: every outcome path ---------------------------------------------------------

def test_correct_prediction(monkeypatch, db):
    use_method(monkeypatch, "SELECT x FROM t WHERE x >= 2 ORDER BY x DESC")
    rec = evaluate_example(make_example(db), CFG)
    assert rec["outcome"] == "match" and rec["correct"]
    assert rec["llm"]["prompt_tokens"] == 50


def test_wrong_prediction(monkeypatch, db):
    use_method(monkeypatch, "SELECT x FROM t")
    assert evaluate_example(make_example(db), CFG)["outcome"] == "mismatch"


def test_failing_sql(monkeypatch, db):
    use_method(monkeypatch, "SELECT y FROM t")
    rec = evaluate_example(make_example(db), CFG)
    assert rec["outcome"] == "pred_error" and "no such column" in rec["error"]


def test_reply_without_sql(monkeypatch, db):
    use_method(monkeypatch, None)
    rec = evaluate_example(make_example(db), CFG)
    assert rec["outcome"] == "no_sql" and not rec["correct"]


def test_llm_failure_is_recorded_not_raised(monkeypatch, db):
    use_method(monkeypatch, raise_error=True)
    rec = evaluate_example(make_example(db), CFG)
    assert rec["outcome"] == "llm_error" and "503" in rec["error"] and rec["llm"] is None


# --- gold cache ---------------------------------------------------------------------------------

def test_gold_result_is_cached(db, monkeypatch):
    ex = make_example(db)
    first = evaluate.gold_result(ex)
    monkeypatch.setattr(evaluate, "execute", lambda *a, **k: pytest.fail("should use cache"))
    assert evaluate.gold_result(ex).rows == first.rows


def test_failed_gold_is_not_cached(db):
    ex = make_example(db, gold="SELECT nope FROM t")
    assert not evaluate.gold_result(ex).ok
    assert not evaluate._gold_cache_path(ex).exists()


# --- whole run ------------------------------------------------------------------------------------

def test_run_is_ordered_by_question_id_and_respects_limit(monkeypatch, db):
    use_method(monkeypatch, "SELECT x FROM t WHERE x > 1")
    exs = [make_example(db, qid) for qid in (30, 10, 20)]
    records, _ = run(exs, RunConfig(method="fake", model="m", split="dev", limit=2))
    assert [r["question_id"] for r in records] == [10, 20]


# --- statistics ----------------------------------------------------------------------------------

def test_wilson_ci_known_value():
    lo, hi = wilson_ci(40, 100)
    assert lo == pytest.approx(0.309, abs=0.002) and hi == pytest.approx(0.498, abs=0.002)


def test_wilson_ci_edges():
    assert wilson_ci(0, 0) == (0.0, 0.0)
    lo, hi = wilson_ci(0, 10)
    assert lo == 0.0 and 0.2 < hi < 0.35  # zero successes still leaves real uncertainty
    lo, hi = wilson_ci(10, 10)
    assert hi == 1.0 and 0.65 < lo < 0.8


def _rec(correct, difficulty, outcome, latency=1.0, cached=False):
    llm = {"prompt_tokens": 100, "completion_tokens": 10, "latency_s": latency, "load_s": 0.0,
           "cached": cached, "input_may_be_truncated": False, "finish_reason": "stop"}
    return {"correct": correct, "difficulty": difficulty, "outcome": outcome, "llm": llm}


def test_summarize():
    records = [
        _rec(True, "simple", "match", 1.0),
        _rec(False, "simple", "mismatch", 2.0),
        _rec(True, "moderate", "match", 3.0, cached=True),
        {"correct": False, "difficulty": "challenging", "outcome": "llm_error", "llm": None},
    ]
    s = summarize(records)
    assert (s["n"], s["correct"], s["accuracy"]) == (4, 2, 0.5)
    assert list(s["by_difficulty"]) == ["simple", "moderate", "challenging"]
    assert s["by_difficulty"]["simple"] == {"n": 2, "correct": 1, "accuracy": 0.5}
    assert s["outcomes"] == {"match": 2, "mismatch": 1, "llm_error": 1}
    assert s["prompt_tokens"] == 300 and s["cached_llm_calls"] == 1
    assert s["latency_p50_s"] == 2.0
