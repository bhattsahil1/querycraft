import sqlite3

import pytest

from querycraft import baseline
from querycraft.baseline import build_messages, extract_sql, predict, prompt_fingerprint
from querycraft.benchmark import Example
from querycraft.llm import LLMResponse

# --- extract_sql: the formats small models actually produce -------------------------------


@pytest.mark.parametrize(
    "reply, expected",
    [
        ("```sql\nSELECT 1;\n```", "SELECT 1"),
        ("```SQL\nSELECT 1\n```", "SELECT 1"),
        ("```sqlite\nSELECT 1\n```", "SELECT 1"),
        ("Here is the query:\n```sql\nSELECT a FROM t\n```\nThis selects a.", "SELECT a FROM t"),
        ("```\nSELECT 1\n```", "SELECT 1"),  # fence without a language
        ("```sql SELECT 1 ```", "SELECT 1"),  # all on one line
        ("SELECT a FROM t;", "SELECT a FROM t"),  # no fence at all
        ("The answer is: select a from t", "select a from t"),
        ("WITH x AS (SELECT 1) SELECT * FROM x", "WITH x AS (SELECT 1) SELECT * FROM x"),
        ("Draft:\n```sql\nSELECT 1\n```\nFinal:\n```sql\nSELECT 2\n```", "SELECT 2"),
        ("```python\nprint(1)\n```\n```sql\nSELECT 3\n```", "SELECT 3"),  # sql block preferred
        ("SELECT 1;;  \n", "SELECT 1"),
    ],
)
def test_extract_sql(reply, expected):
    assert extract_sql(reply) == expected


@pytest.mark.parametrize("reply", ["", "I cannot answer this question.", "```\n\n```"])
def test_extract_sql_returns_empty_when_there_is_no_sql(reply):
    assert extract_sql(reply) == ""


def test_multiple_statements_are_not_silently_trimmed():
    assert extract_sql("```sql\nSELECT 1; SELECT 2;\n```") == "SELECT 1; SELECT 2"


# --- prompt construction ----------------------------------------------------------------------


@pytest.fixture
def example(tmp_path):
    db = tmp_path / "t.sqlite"
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE schools (id INTEGER PRIMARY KEY, `County Name` TEXT)")
    conn.execute("INSERT INTO schools VALUES (1, 'Alameda')")
    conn.commit()
    conn.close()
    return Example(7, "t", "How many schools are in Alameda?", "Alameda refers to `County Name`",
                   "SELECT COUNT(*) FROM schools", "simple", db)


def test_messages_contain_schema_hint_and_question(example):
    system, user = build_messages(example)
    assert system["role"] == "system" and "SQLite" in system["content"]
    assert user["role"] == "user"
    assert "CREATE TABLE schools" in user["content"]
    assert "Alameda | " not in user["content"]  # sample rows show values, not this
    assert "1 | Alameda" in user["content"]
    assert "Hint: Alameda refers to `County Name`" in user["content"]
    assert user["content"].rstrip().endswith("Question: How many schools are in Alameda?")


def test_evidence_can_be_switched_off(example):
    _, user = build_messages(example, use_evidence=False)
    assert "Hint:" not in user["content"]


def test_empty_evidence_adds_no_hint_line(example):
    ex = Example(**{**example.__dict__, "evidence": "  "})
    assert "Hint:" not in build_messages(ex)[1]["content"]


def test_fingerprint_tracks_template_changes(monkeypatch):
    before = prompt_fingerprint()
    assert before == prompt_fingerprint()  # stable
    monkeypatch.setattr(baseline, "SYSTEM_PROMPT", baseline.SYSTEM_PROMPT + " Be brief.")
    assert prompt_fingerprint() != before


# --- predict ----------------------------------------------------------------------------------


def fake_complete(text):
    def _complete(messages, model, **kwargs):
        return LLMResponse(text=text, model=model, prompt_tokens=10, completion_tokens=3,
                           latency_s=0.1)
    return _complete


def test_predict_extracts_sql(monkeypatch, example):
    monkeypatch.setattr(baseline, "complete", fake_complete("```sql\nSELECT COUNT(*) FROM schools;\n```"))
    p = predict(example, "ollama/fake")
    assert p.question_id == 7
    assert p.sql == "SELECT COUNT(*) FROM schools"
    assert p.extraction_ok and p.llm.prompt_tokens == 10


def test_predict_marks_replies_without_sql(monkeypatch, example):
    monkeypatch.setattr(baseline, "complete", fake_complete("Sorry, I can't help."))
    p = predict(example, "ollama/fake")
    assert p.sql == "" and not p.extraction_ok
    assert p.raw_text == "Sorry, I can't help."
