import json
import sqlite3

import pytest

from querycraft.agent import react
from querycraft.agent.react import LAST_STEP, NO_ACTION, predict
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
    return Example(1, "schools", "How many magnet schools are in Alameda?", "", "SELECT 1",
                   "simple", path)


class ScriptedLLM:
    """Fake complete(): returns replies in order and records the conversations it saw."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.prompts = []

    def __call__(self, messages, model, **kwargs):
        self.prompts.append(list(messages))
        return LLMResponse(text=self.replies.pop(0), model=f"ollama/{model}",
                           prompt_tokens=100, completion_tokens=10, latency_s=1.0)


def use(monkeypatch, *replies):
    llm = ScriptedLLM(*replies)
    monkeypatch.setattr(react, "complete", llm)
    return llm


def call(name, **args):
    return "Thinking.\n" + json.dumps({"name": name, "arguments": args})


GOOD = "SELECT COUNT(*) FROM schools WHERE County = 'Alameda' AND Magnet = 1"


def test_look_test_submit(monkeypatch, example):
    llm = use(monkeypatch,
              call("find_values", table="schools", column="County", search="alam"),
              call("run_sql", sql=GOOD),
              call("submit_answer", sql=GOOD + ";"))
    p = predict(example, "m")
    assert p.sql == GOOD and p.finish == "submitted" and p.n_llm_calls == 3
    assert [s["action"] for s in p.steps] == ["find_values", "run_sql", "submit_answer"]
    assert [q["tool"] for q in p.queries] == ["run_sql", "submit_answer"]
    # The conversation grows: system, user, then (assistant, tool result) per step.
    assert [m["role"] for m in llm.prompts[2]] == ["system", "user", "assistant", "user",
                                                   "assistant", "user"]
    assert "'Alameda'" in llm.prompts[1][-1]["content"]
    assert llm.prompts[2][-1]["content"].startswith("Tool result (run_sql):\n1 rows")
    # The first user message is the baseline prompt; tools are explained in the system one.
    assert "Question: How many magnet schools" in llm.prompts[0][1]["content"]
    assert '"name": "find_values"' in llm.prompts[0][0]["content"]


def test_bare_sql_block_counts_as_submission(monkeypatch, example):
    use(monkeypatch, f"```sql\n{GOOD}\n```")
    p = predict(example, "m")
    assert p.sql == GOOD and p.finish == "submitted" and p.n_llm_calls == 1


def test_failing_submission_is_rejected(monkeypatch, example):
    llm = use(monkeypatch,
              call("submit_answer", sql="SELECT nope FROM schools"),
              call("submit_answer", sql=GOOD))
    p = predict(example, "m")
    assert p.sql == GOOD and p.n_llm_calls == 2
    assert "not accepted" in llm.prompts[1][-1]["content"]
    assert "no such column" in llm.prompts[1][-1]["content"]


def test_reply_without_action_gets_format_help(monkeypatch, example):
    llm = use(monkeypatch, "I think it is three.", call("submit_answer", sql=GOOD))
    p = predict(example, "m")
    assert p.sql == GOOD
    assert NO_ACTION in llm.prompts[1][-1]["content"]
    assert p.steps[0]["action"] is None


def test_repeated_call_is_pointed_out(monkeypatch, example):
    q = "SELECT County FROM schools"
    llm = use(monkeypatch, call("run_sql", sql=q), call("run_sql", sql=q.lower()),
              call("submit_answer", sql=GOOD))
    predict(example, "m")
    assert "already made this exact call in step 1" in llm.prompts[2][-1]["content"]


def test_step_limit_falls_back_to_best_query(monkeypatch, example):
    llm = use(monkeypatch,
              call("run_sql", sql="SELECT County FROM schools WHERE County = 'X'"),  # empty
              call("run_sql", sql=GOOD),  # ok
              call("run_sql", sql="SELECT nope FROM schools"))  # error
    p = predict(example, "m", max_steps=3)
    assert p.finish == "step_limit" and p.n_llm_calls == 3
    assert p.sql == GOOD  # last query that returned rows
    assert LAST_STEP in llm.prompts[2][-1]["content"]  # warned before the final call
    assert LAST_STEP not in llm.prompts[1][-1]["content"]


def test_usage_is_summed_over_calls(monkeypatch, example):
    use(monkeypatch, call("run_sql", sql=GOOD), call("submit_answer", sql=GOOD))
    p = predict(example, "m")
    assert p.llm.prompt_tokens == 200 and p.llm.latency_s == 2.0
