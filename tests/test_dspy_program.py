import sqlite3

import pytest

from querycraft import dspy_program
from querycraft.benchmark import Example
from querycraft.dspy_program import SQLProgram, predict, program_fingerprint, program_inputs
from querycraft.llm import LLMError, LLMResponse


@pytest.fixture
def example(tmp_path):
    path = tmp_path / "schools.sqlite"
    conn = sqlite3.connect(path)
    conn.executescript(
        """
        CREATE TABLE schools (id INTEGER PRIMARY KEY, County TEXT, Magnet INTEGER);
        INSERT INTO schools VALUES (1, 'Alameda', 1), (2, 'Alpine', 0);
        """
    )
    conn.commit()
    conn.close()
    return Example(1, "schools", "How many magnet schools are in Alameda?", "magnet means Magnet = 1",
                   "SELECT 1", "simple", path)


class ScriptedLLM:
    """Fake llm.complete: returns replies in order and records the messages it saw."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.prompts = []

    def __call__(self, messages, model, **kwargs):
        self.prompts.append(list(messages))
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return LLMResponse(text=reply, model=model, prompt_tokens=100, completion_tokens=10,
                           latency_s=1.0)


def use(monkeypatch, *replies):
    llm = ScriptedLLM(*replies)
    monkeypatch.setattr(dspy_program, "complete", llm)
    return llm


GOOD = "SELECT COUNT(*) FROM schools WHERE County = 'Alameda' AND Magnet = 1"


def test_reply_in_expected_format(monkeypatch, example):
    llm = use(monkeypatch, f"<sql>\n{GOOD}\n</sql>")
    p = predict(example, "ollama/m")
    assert p.sql == GOOD and p.extraction_ok and p.parse_error is None
    assert p.n_llm_calls == 1 and p.llm.prompt_tokens == 100 and p.llm.completion_tokens == 10
    # The prompt carries the M1 instruction, the schema, the hint and the question.
    text = "\n".join(m["content"] for m in llm.prompts[0])
    assert llm.prompts[0][0]["role"] == "system"
    assert "expert SQLite analyst" in text and "CREATE TABLE schools" in text
    assert "magnet means Magnet = 1" in text and example.question in text


def test_fenced_sql_inside_field_is_extracted(monkeypatch, example):
    use(monkeypatch, f"<sql>\n```sql\n{GOOD};\n```\n</sql>")
    assert predict(example, "ollama/m").sql == GOOD


def test_unparseable_reply_is_recorded_not_raised(monkeypatch, example):
    # DSPy retries with another adapter after a parse failure: every call is counted.
    use(monkeypatch, *["I cannot help with that."] * 5)
    p = predict(example, "ollama/m")
    assert not p.extraction_ok and p.sql == ""
    assert p.parse_error and p.n_llm_calls >= 1
    assert p.llm.prompt_tokens == 100 * p.n_llm_calls


def test_llm_error_propagates(monkeypatch, example):
    use(monkeypatch, LLMError("connection refused"))
    with pytest.raises(LLMError):
        predict(example, "ollama/m")


def test_missing_hint_and_no_evidence(example):
    assert program_inputs(example, use_evidence=False)["hint"] == "(none)"
    assert program_inputs(example)["hint"] == "magnet means Magnet = 1"


def test_fingerprint_tracks_instructions():
    a, b = SQLProgram(), SQLProgram()
    assert program_fingerprint(a) == program_fingerprint(b)
    b.generate.signature = b.generate.signature.with_instructions("Write SQL.")
    assert program_fingerprint(a) != program_fingerprint(b)


# ---------------------------------------------------------------------------------------
# Optimization support: metric, demo schemas, save/load, BootstrapFewShot end to end
# ---------------------------------------------------------------------------------------

@pytest.fixture
def isolated_gold_cache(tmp_path, monkeypatch):
    from querycraft import evaluate
    from querycraft.config import Settings
    settings = Settings(tmp_path / "data", 30, 10_000, "ollama", "a", "b", True)
    monkeypatch.setattr(evaluate, "load_settings", lambda: settings)


def make_examples(example):
    gold = "SELECT COUNT(*) FROM schools WHERE County = 'Alameda' AND Magnet = 1"
    return [Example(qid, "schools", f"question {qid}?", "hint", gold, "simple", example.db_path)
            for qid in (11, 12, 13)]


def test_metric_scores_by_execution(isolated_gold_cache, example):
    import dspy

    from querycraft.dspy_program import execution_metric, to_dspy_example
    exs = make_examples(example)
    metric = execution_metric(exs)
    ex = to_dspy_example(exs[0])
    assert set(ex.inputs().keys()) == {"db_schema", "hint", "question"}
    # Different SQL, same result: counts as right, as in the eval.
    assert metric(ex, dspy.Prediction(sql="SELECT 1"))
    assert not metric(ex, dspy.Prediction(sql="SELECT 2"))
    assert not metric(ex, dspy.Prediction(sql=""))
    assert not metric(ex, dspy.Prediction(sql="SELECT nope FROM nowhere"))


def test_bootstrap_keeps_only_correct_demos_without_schema(isolated_gold_cache, monkeypatch,
                                                           example, tmp_path):
    import dspy

    from querycraft.dspy_program import (
        demo_questions, execution_metric, load_program, make_lm, strip_demo_schemas,
        to_dspy_example,
    )
    exs = make_examples(example)
    # q11 wrong, q12 right, q13 right -> two demos, from q12 and q13.
    llm = use(monkeypatch, "<sql>\nSELECT 2\n</sql>", "<sql>\nSELECT 1\n</sql>",
              "<sql>\nSELECT 1\n</sql>", f"<sql>\n{GOOD}\n</sql>")
    lm, engine = make_lm("ollama/m")
    opt = dspy.BootstrapFewShot(metric=execution_metric(exs), max_bootstrapped_demos=2,
                                max_labeled_demos=0, max_rounds=1)
    with dspy.context(lm=lm):
        program = opt.compile(SQLProgram(), trainset=[to_dspy_example(e) for e in exs])
    assert len(engine.calls) == 3
    assert demo_questions(program) == ["question 12?", "question 13?"]
    assert strip_demo_schemas(program) == 2
    assert all("db_schema" not in dict(d) for d in program.generate.demos)

    # Saved and reloaded, the program prompts with the demos but not their schemas.
    path = tmp_path / "prog.json"
    program.save(str(path))
    loaded = load_program(str(path))
    assert program_fingerprint(loaded) == program_fingerprint(program) != program_fingerprint(SQLProgram())
    p = predict(example, "ollama/m", program=loaded)
    assert p.sql == GOOD
    prompt = "\n".join(m["content"] for m in llm.prompts[-1])
    assert "question 12?" in prompt and "some input or output fields are not supplied" in prompt
    assert prompt.count("CREATE TABLE schools") == 1  # only the real question's schema
