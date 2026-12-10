import sqlite3

import pytest

from querycraft import labeler
from querycraft.analysis import CAUSES
from querycraft.labeler import build_label_messages, cohen_kappa, label_failure, parse_label
from querycraft.llm import LLMResponse


@pytest.fixture
def db(tmp_path):
    path = tmp_path / "s.sqlite"
    conn = sqlite3.connect(path)
    conn.executescript("CREATE TABLE schools (id INTEGER PRIMARY KEY, County TEXT);"
                       "CREATE TABLE scores (school_id INTEGER, score INTEGER);")
    conn.commit()
    conn.close()
    return str(path)


FAILURE = {
    "question": "How many schools are in Alameda?", "evidence": "",
    "pred_sql": "SELECT COUNT(*) FROM schools WHERE County = 'alameda'",
    "gold_sql": "SELECT COUNT(*) FROM schools AS T1 JOIN scores AS T2 ON T1.id = T2.school_id",
    "pred_result": {"columns": ["COUNT(*)"], "rows": [["0"]], "n_rows": 1},
    "gold_result": {"columns": ["COUNT(*)"], "rows": [["3"]], "n_rows": 1},
    "symptom": "disjoint", "detail": "1 vs 1 distinct rows, none shared",
}


def test_parse_label():
    text = "REASON: wrong case in the literal.\nCAUSE: filter_value\nHINT_MISAPPLIED: n/a"
    assert parse_label(text) == ("filter_value", None, "wrong case in the literal.")
    assert parse_label("**CAUSE:** Logic\nHINT_MISAPPLIED: Yes")[:2] == ("logic", True)
    assert parse_label("CAUSE: logic\nHINT_MISAPPLIED: no")[1] is False
    assert parse_label("CAUSE: bad_category")[0] is None  # unknown names are rejected
    assert parse_label("I think it's a join problem.")[0] is None


def test_prompt_uses_the_shared_definitions_and_all_evidence(db):
    system, user = (m["content"] for m in build_label_messages(FAILURE, db))
    for name, text in CAUSES.items():
        assert f"- {name}: {text}" in system
    assert "Hint: (none)" in user
    assert "CREATE TABLE schools" in user and "CREATE TABLE scores" in user  # both queries' tables
    assert "Automatic note: disjoint (1 vs 1 distinct rows, none shared)" in user
    assert "COUNT(*)\n0" in user and "COUNT(*)\n3" in user


def test_label_failure(monkeypatch, db):
    monkeypatch.setattr(labeler, "complete", lambda messages, model, **kw: LLMResponse(
        text="REASON: case.\nCAUSE: filter_value\nHINT_MISAPPLIED: n/a", model=model,
        prompt_tokens=1, completion_tokens=1, latency_s=0.1))
    lab = label_failure(FAILURE, db, "m")
    assert lab.cause == "filter_value" and lab.hint_misapplied is None


def test_cohen_kappa():
    assert cohen_kappa(list("aabb"), list("aabb")) == 1.0
    # 50% raw agreement when chance alone gives 50%: no real agreement
    assert cohen_kappa(list("abab"), list("aabb")) == pytest.approx(0.0)
    # textbook example: 70% observed, 50% expected -> 0.4
    a = ["y"] * 25 + ["n"] * 25
    b = ["y"] * 20 + ["n"] * 5 + ["y"] * 10 + ["n"] * 15
    assert cohen_kappa(a, b) == pytest.approx(0.4)
    with pytest.raises(ValueError):
        cohen_kappa([], [])


def test_reasoning_models_get_a_larger_reply_budget(monkeypatch, db):
    seen = {}

    def fake(messages, model, **kw):
        seen["max_tokens"] = kw["max_tokens"]
        return LLMResponse(text="CAUSE: logic", model=model, prompt_tokens=1,
                           completion_tokens=1, latency_s=0.1)
    monkeypatch.setattr(labeler, "complete", fake)
    label_failure(FAILURE, db, "groq/openai/gpt-oss-120b")
    assert seen["max_tokens"] == labeler.REASONING_MAX_TOKENS
    label_failure(FAILURE, db, "ollama/qwen2.5-coder:7b")
    assert seen["max_tokens"] == labeler.MAX_TOKENS
