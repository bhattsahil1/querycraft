import sqlite3

import pytest

from querycraft.agent import feedback as fb
from querycraft.agent import graph
from querycraft.agent.graph import choose_final, predict
from querycraft.benchmark import Example
from querycraft.llm import LLMResponse


@pytest.fixture
def db(tmp_path):
    path = tmp_path / "schools.sqlite"
    conn = sqlite3.connect(path)
    conn.executescript(
        """
        CREATE TABLE schools (id INTEGER PRIMARY KEY, County TEXT, Magnet INTEGER);
        CREATE TABLE scores (school_id INTEGER REFERENCES schools(id), score INTEGER);
        INSERT INTO schools VALUES (1, 'Alameda', 1), (2, 'Alpine', 0), (3, 'Alameda', 0);
        INSERT INTO scores VALUES (1, 500), (2, 610), (3, 450);
        """
    )
    conn.commit()
    conn.close()
    return path


@pytest.fixture
def example(db):
    return Example(1, "schools", "How many magnet schools are in Alameda?", "", "SELECT 1",
                   "simple", db)


class ScriptedLLM:
    """Fake complete(): returns replies in order and records the prompts it was sent."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.prompts = []

    def __call__(self, messages, model, **kwargs):
        self.prompts.append(messages)
        text = self.replies.pop(0)
        return LLMResponse(text=text, model=f"ollama/{model}", prompt_tokens=100,
                           completion_tokens=10, latency_s=1.0)


def sql(s):
    return f"```sql\n{s}\n```"


def use(monkeypatch, *replies):
    llm = ScriptedLLM(*replies)
    monkeypatch.setattr(graph, "complete", llm)
    return llm


GOOD = "SELECT COUNT(*) FROM schools WHERE County = 'Alameda' AND Magnet = 1"


# --- the loop --------------------------------------------------------------------------------

def test_first_try_success_makes_one_call(monkeypatch, example):
    llm = use(monkeypatch, sql(GOOD))
    p = predict(example, "m")
    assert p.sql == GOOD and p.n_llm_calls == 1 and len(llm.prompts) == 1
    assert [a["status"] for a in p.attempts] == ["ok"]


def test_error_is_fed_back_with_real_columns(monkeypatch, example):
    llm = use(monkeypatch, sql("SELECT COUNT(*) FROM schools WHERE CountyName = 'Alameda'"), sql(GOOD))
    p = predict(example, "m")
    assert p.sql == GOOD and [a["status"] for a in p.attempts] == ["error", "ok"]
    revise_prompt = llm.prompts[1]
    assert revise_prompt[-2]["role"] == "assistant"  # it sees its own failed reply
    feedback = revise_prompt[-1]["content"]
    assert "no such column: CountyName" in feedback
    assert "CREATE TABLE schools" in feedback and "County TEXT" in feedback


def test_empty_result_gets_value_hints(monkeypatch, example):
    llm = use(monkeypatch, sql("SELECT COUNT(*) FROM schools WHERE County = 'Alameda County' AND Magnet = 1 GROUP BY County"),
              sql(GOOD))
    p = predict(example, "m")
    assert [a["status"] for a in p.attempts] == ["empty", "ok"]
    feedback = llm.prompts[1][-1]["content"]
    assert "returned no rows" in feedback and "'Alameda'" in feedback


def test_all_null_result_counts_as_empty(monkeypatch, example):
    use(monkeypatch, sql("SELECT MAX(score) FROM scores WHERE score > 9999"), sql("SELECT MAX(score) FROM scores"))
    p = predict(example, "m")
    assert [a["status"] for a in p.attempts] == ["empty", "ok"]


def test_empty_retry_can_be_switched_off(monkeypatch, example):
    use(monkeypatch, sql("SELECT id FROM schools WHERE County = 'Nowhere'"))
    p = predict(example, "m", retry_on_empty=False)
    assert p.n_llm_calls == 1 and p.attempts[0]["status"] == "empty"


# --- suspicious results (rule-based critic) ---------------------------------------------------

ZERO = "SELECT COUNT(*) FROM schools WHERE County = 'Alameda County'"


def test_suspicion_rule():
    assert fb.suspicion(["n"], [(0,)]) == {"kind": "zero"}
    assert fb.suspicion(["n"], [(0.0,)]) == {"kind": "zero"}
    assert fb.suspicion(["n"], [(3,)]) is None
    assert fb.suspicion(["n"], [(0,), (1,)]) is None  # a 0 among several rows is fine
    assert fb.suspicion(["a", "b"], [(0, 1)]) is None  # ...and so is a 0 next to other columns
    assert fb.suspicion(["name"], [("0",)]) is None  # text "0" is a value, not a count
    info = fb.suspicion(["a", "b"], [(1, None), (2, 3)])
    assert info == {"kind": "null", "columns": ["b"], "rows_with_null": 1, "rows": 2}


def test_suspicious_result_is_retried_when_enabled(monkeypatch, example):
    llm = use(monkeypatch, sql(ZERO), sql(GOOD))
    p = predict(example, "m", retry_on_suspicious=True)
    assert [a["status"] for a in p.attempts] == ["suspicious", "ok"]
    assert p.attempts[0]["suspicion"] == "zero"
    assert p.sql == GOOD
    feedback = llm.prompts[1][-1]["content"]
    assert "single 0" in feedback and "'Alameda'" in feedback  # with value hints


def test_suspicious_result_is_accepted_when_disabled(monkeypatch, example):
    use(monkeypatch, sql(ZERO))
    p = predict(example, "m")  # off by default: same behaviour as before the rule existed
    assert p.n_llm_calls == 1 and p.attempts[0]["status"] == "suspicious" and p.sql == ZERO


def test_null_feedback_names_the_columns(monkeypatch, example):
    left = ("SELECT T1.id, T2.score FROM schools AS T1 LEFT JOIN scores AS T2 "
            "ON T1.id = T2.school_id + 10")
    llm = use(monkeypatch, sql(left), sql(GOOD))
    predict(example, "m", retry_on_suspicious=True)
    feedback = llm.prompts[1][-1]["content"]
    assert "NULL values in: score (3 of 3 rows)" in feedback


def test_suspicious_answer_kept_if_the_retry_is_worse(monkeypatch, example):
    use(monkeypatch, sql(ZERO), sql("SELECT nope FROM schools"), sql("SELECT nope2 FROM schools"))
    p = predict(example, "m", retry_on_suspicious=True)
    assert [a["status"] for a in p.attempts] == ["suspicious", "error", "error"]
    assert p.sql == ZERO


def test_stops_at_max_attempts_and_keeps_last_sql(monkeypatch, example):
    use(monkeypatch, *[sql(f"SELECT bad{i} FROM schools") for i in range(3)])
    p = predict(example, "m", max_attempts=3)
    assert len(p.attempts) == 3 and p.n_llm_calls == 3
    assert p.sql == "SELECT bad2 FROM schools"


def test_reply_without_sql_gets_format_reminder(monkeypatch, example):
    llm = use(monkeypatch, "I think the answer is 1.", sql(GOOD))
    p = predict(example, "m")
    assert [a["status"] for a in p.attempts] == ["no_sql", "ok"]
    assert llm.prompts[1][-1]["content"] == fb.NO_SQL_FEEDBACK


def test_usage_is_summed_over_all_calls(monkeypatch, example):
    use(monkeypatch, sql("SELECT nope FROM schools"), sql(GOOD))
    p = predict(example, "m")
    assert (p.llm.prompt_tokens, p.llm.completion_tokens, p.llm.latency_s) == (200, 20, 2.0)


def test_revise_prompt_does_not_grow_with_history(monkeypatch, example):
    llm = use(monkeypatch, sql("SELECT a FROM schools"), sql("SELECT b FROM schools"), sql(GOOD))
    predict(example, "m")
    assert len(llm.prompts[1]) == len(llm.prompts[2]) == 4  # system, user, last reply, feedback


# --- choosing the final answer ------------------------------------------------------------------

def test_choose_final_prefers_last_ok_over_later_error():
    attempts = [{"sql": "A", "status": "ok"}, {"sql": "B", "status": "error"}]
    assert choose_final(attempts) == "A"


def test_choose_final_order_ok_then_suspicious_then_empty():
    attempts = [{"sql": "A", "status": "ok"}, {"sql": "B", "status": "suspicious"},
                {"sql": "C", "status": "empty"}]
    assert choose_final(attempts) == "A"
    assert choose_final(attempts[1:]) == "B"


def test_choose_final_prefers_empty_over_error():
    attempts = [{"sql": "A", "status": "empty"}, {"sql": "B", "status": "error"}]
    assert choose_final(attempts) == "A"


def test_choose_final_falls_back_to_last_sql():
    attempts = [{"sql": "A", "status": "error"}, {"sql": "", "status": "no_sql"}]
    assert choose_final(attempts) == "A"
    assert choose_final([{"sql": "", "status": "no_sql"}]) == ""


# --- feedback helpers ---------------------------------------------------------------------------

def test_tables_in_sql_handles_aliases_quotes_and_case(db):
    q = "SELECT T1.id FROM Schools AS T1 JOIN `scores` T2 ON T1.id = T2.school_id"
    assert fb.tables_in_sql(db, q) == ["schools", "scores"]
    assert fb.tables_in_sql(db, "SELECT 1 FROM missing") == []


def test_value_hints_find_similar_values(db):
    hints = fb.value_hints(db, "SELECT id FROM schools T1 WHERE T1.County = 'alameda county'")
    assert len(hints) == 1 and "'Alameda'" in hints[0]


def test_value_hints_show_examples_when_nothing_is_similar(db):
    hints = fb.value_hints(db, "SELECT id FROM schools WHERE County = 'Zzz'")
    assert "no value resembles" in hints[0] and "'Alameda'" in hints[0]


def test_alias_map(db):
    q = "SELECT T1.id FROM schools AS T1 INNER JOIN scores T2 ON T1.id = T2.school_id WHERE T1.Magnet = 1"
    assert fb.alias_map(db, q) == {"schools": "schools", "t1": "schools", "scores": "scores", "t2": "scores"}


def test_missing_column_points_to_the_right_table(db):
    # The q88 failure: the column exists, but in the other joined table.
    q = "SELECT T1.County FROM scores AS T1 JOIN schools AS T2 ON T1.school_id = T2.id"
    hint = fb.column_location_hint(db, q, "OperationalError: no such column: T1.County")
    assert "`County` is not a column of scores (alias T1)" in hint
    assert "`County` is a column of: schools (alias T2)" in hint


def test_missing_column_suggests_close_names(db):
    hint = fb.column_location_hint(db, "SELECT Countyy FROM schools", "no such column: Countyy")
    assert "No table has a column named `Countyy`" in hint and "County" in hint


def test_repeated_query_is_called_out(monkeypatch, example):
    same = sql("SELECT nope FROM schools")
    llm = use(monkeypatch, same, same, sql(GOOD))
    p = predict(example, "m")
    assert "same query as attempt 1" not in llm.prompts[1][-1]["content"]  # first revise: no repeat yet
    assert "same query as attempt 1" in llm.prompts[2][-1]["content"]
    assert p.sql == GOOD


def test_unknown_table_error_lists_tables(db):
    text = fb.error_feedback(db, "SELECT * FROM school", "OperationalError: no such table: school")
    assert "Tables in this database: schools, scores" in text


def test_missing_function_error_suggests_sqlite_equivalents(db):
    text = fb.error_feedback(db, "SELECT YEAR(x) FROM schools", "OperationalError: no such function: YEAR")
    assert "strftime('%Y'" in text
