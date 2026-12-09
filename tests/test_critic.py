import sqlite3

import pytest

from querycraft.agent import critic
from querycraft.agent.critic import confusion, critique, parse_verdict
from querycraft.benchmark import Example
from querycraft.llm import LLMResponse


@pytest.fixture
def example(tmp_path):
    path = tmp_path / "schools.sqlite"
    conn = sqlite3.connect(path)
    conn.executescript(
        """
        CREATE TABLE schools (id INTEGER PRIMARY KEY, County TEXT, Magnet INTEGER);
        INSERT INTO schools VALUES (1, 'Alameda', 1), (2, 'Alpine', 0), (3, 'Alameda', 0);
        """
    )
    conn.commit()
    conn.close()
    return Example(1, "schools", "How many magnet schools are in Alameda?",
                   "magnet refers to Magnet = 1", "SELECT 1", "simple", path)


class FakeLLM:
    def __init__(self, text):
        self.text, self.prompts = text, []

    def __call__(self, messages, model, **kwargs):
        self.prompts.append(messages)
        return LLMResponse(text=self.text, model=model, prompt_tokens=50,
                           completion_tokens=20, latency_s=0.5)


# --- parse_verdict ----------------------------------------------------------------------

def test_parse_wrong_with_problem():
    text = "1. Columns: extra Count column.\nVERDICT: WRONG\nPROBLEM: Drop the Count column."
    assert parse_verdict(text) == ("wrong", "Drop the Count column.")


def test_parse_correct_clears_problem():
    assert parse_verdict("All good.\nVERDICT: CORRECT\nPROBLEM: none") == ("correct", "")


def test_parse_tolerates_markdown_and_case():
    assert parse_verdict("**Verdict:** wrong\n**Problem:** use LIMIT 1")[0] == "wrong"
    assert parse_verdict("VERDICT - Correct")[0] == "correct"


def test_parse_takes_last_verdict_and_handles_missing():
    text = "Is it CORRECT or WRONG? Checking...\nVERDICT: CORRECT or WRONG\nVERDICT: WRONG"
    assert parse_verdict(text)[0] == "wrong"
    assert parse_verdict("Looks fine to me.") == (None, "")


def test_parse_bare_verdict_line_without_label():
    text = "WRONG\n\nPROBLEM: The query filters on the wrong column."
    assert parse_verdict(text) == ("wrong", "The query filters on the wrong column.")
    assert parse_verdict("**CORRECT**")[0] == "correct"
    # ...but not the word inside a sentence
    assert parse_verdict("The columns are correct but the rows are wrong.")[0] is None


def test_wrong_with_problem_none_keeps_verdict():
    assert parse_verdict("VERDICT: WRONG\nPROBLEM: none") == ("wrong", "")


# --- critique -----------------------------------------------------------------------------

def test_critique_shows_question_hint_sql_and_result(monkeypatch, example):
    fake = FakeLLM("1. Columns: ok\nVERDICT: CORRECT\nPROBLEM: none")
    monkeypatch.setattr(critic, "complete", fake)
    sql = "SELECT COUNT(*) FROM schools WHERE County = 'Alameda' AND Magnet = 1"
    c = critique(example, sql, "m")
    assert c.verdict == "correct" and not c.flags_wrong and c.result_status == "ok"
    user = fake.prompts[0][1]["content"]
    assert "Question: How many magnet schools" in user
    assert "Hint: magnet refers to Magnet = 1" in user
    assert sql in user
    assert "Result: 1 rows:\nCOUNT(*)\n1" in user
    assert "example rows" not in user  # schema without sample rows


def test_failing_or_empty_queries_are_not_judged(monkeypatch, example):
    fake = FakeLLM("VERDICT: WRONG")
    monkeypatch.setattr(critic, "complete", fake)
    assert critique(example, "SELECT nope FROM schools", "m").result_status == "error"
    c = critique(example, "SELECT * FROM schools WHERE id = 9", "m")
    assert c.result_status == "empty" and c.llm is None and c.verdict is None
    assert fake.prompts == []


def test_confusion_metrics():
    # (actually correct, flagged wrong)
    pairs = [(False, True)] * 3 + [(False, False)] * 1 + [(True, True)] * 1 + [(True, False)] * 5
    m = confusion(pairs)
    assert (m["tp"], m["fn"], m["fp"], m["tn"]) == (3, 1, 1, 5)
    assert m["precision"] == 0.75 and m["recall"] == 0.75
    assert m["false_alarm_rate"] == pytest.approx(1 / 6)
    assert m["accuracy"] == 0.8
