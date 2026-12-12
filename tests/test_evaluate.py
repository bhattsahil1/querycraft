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


def use_method(monkeypatch, reply_sql=None, raise_error=False, attempts=None):
    def method(ex, cfg):
        if raise_error:
            raise LLMError("HTTP 503")
        resp = LLMResponse(text=f"```sql\n{reply_sql}\n```", model=cfg.model, prompt_tokens=50,
                           completion_tokens=5, latency_s=1.0)
        extra = {"attempts": attempts, "n_llm_calls": len(attempts), "feedbacks": []} if attempts else {}
        return SimpleNamespace(sql=reply_sql or "", raw_text=resp.text,
                               extraction_ok=bool(reply_sql), llm=resp, **extra)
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


# --- multi-step methods (agent) -----------------------------------------------------------------

def test_first_attempt_is_scored_separately(monkeypatch, db):
    attempts = [{"sql": "SELECT nope FROM t", "status": "error"},
                {"sql": "SELECT x FROM t WHERE x > 1", "status": "ok"}]
    use_method(monkeypatch, "SELECT x FROM t WHERE x > 1", attempts=attempts)
    rec = evaluate_example(make_example(db), CFG)
    assert rec["correct"] and rec["first_outcome"] == "pred_error" and not rec["first_correct"]
    assert rec["n_llm_calls"] == 2 and rec["attempts"] == attempts


def test_single_step_method_first_equals_final(monkeypatch, db):
    use_method(monkeypatch, "SELECT x FROM t")
    rec = evaluate_example(make_example(db), CFG)
    assert rec["first_outcome"] == rec["outcome"] == "mismatch" and rec["n_llm_calls"] == 1


def test_summary_counts_what_retries_changed():
    def r(first, final, calls):
        rec = _rec(final, "simple", "match" if final else "mismatch")
        return {**rec, "first_correct": first, "n_llm_calls": calls}
    s = summarize([r(False, True, 2), r(True, False, 3), r(True, True, 1), r(False, False, 3)])
    assert (s["retry_helped"], s["retry_hurt"]) == (1, 1)
    assert s["first_attempt_accuracy"] == 0.5 and s["llm_calls_mean"] == 2.25


def test_agent_settings_recorded_only_for_agent():
    base = evaluate.run_config_record(RunConfig("baseline", "m", "dev"), 1)
    assert base["max_attempts"] is None and "agent_version" not in base
    agent = evaluate.run_config_record(RunConfig("agent", "m", "dev", max_attempts=2), 1)
    assert agent["max_attempts"] == 2 and agent["agent_version"] == "v1"
    assert evaluate.run_name(RunConfig("agent", "m", "dev", retry_on_empty=False)).endswith("_dev_a3_noempty")
    assert agent["max_steps"] is None and agent["retry_on_suspicious"] is False
    assert base["retry_on_suspicious"] is None
    assert evaluate.run_name(RunConfig("agent", "m", "dev", retry_on_suspicious=True)).endswith("_dev_a3_susp")


def test_react_settings_recorded_only_for_react():
    react = evaluate.run_config_record(RunConfig("react", "m", "dev", max_steps=4), 1)
    assert react["max_steps"] == 4 and react["react_version"] == "v1"
    assert react["max_attempts"] is None and "agent_version" not in react
    assert evaluate.run_name(RunConfig("react", "m", "dev", max_steps=4)).endswith("_dev_s4")


def test_dspy_settings_recorded_only_for_dspy():
    rec = evaluate.run_config_record(RunConfig("dspy", "m", "dev"), 1)
    assert rec["dspy_program_version"] == "v1" and len(rec["dspy_fingerprint"]) == 8
    assert rec["max_steps"] is None and rec["max_attempts"] is None
    assert "dspy_version" not in evaluate.run_config_record(RunConfig("baseline", "m", "dev"), 1)
    assert evaluate.run_name(RunConfig("dspy", "m", "dev")).endswith("_dspy_m_dev")


def test_summary_counts_react_steps():
    recs = [{"correct": True, "difficulty": "simple", "outcome": "match", "llm": None,
             "finish": "submitted", "steps": [{"action": "run_sql"}, {"action": "submit_answer"}]},
            {"correct": False, "difficulty": "simple", "outcome": "mismatch", "llm": None,
             "finish": "step_limit", "steps": [{"action": None}, {"action": "run_sql"}]}]
    s = evaluate.summarize(recs)
    assert s["submitted"] == 1
    assert s["tool_calls"] == {"run_sql": 2, "submit_answer": 1, "no_action": 1}
    assert "submitted" not in evaluate.summarize([{**recs[0], "steps": None}])  # other methods
