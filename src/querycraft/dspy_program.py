"""M4: the SQL-generation step as a DSPy program.

DSPy separates *what* a step does (a Signature: named inputs and outputs, plus an
instruction) from *how it is prompted* (the instruction text and few-shot demos, which
DSPy's optimizers can rewrite). This module holds:

- QueryCraftEngine: routes DSPy's model calls through querycraft.llm.complete, so DSPy
  runs share our disk cache, token/latency accounting, Ollama settings and Groq support.
- GenerateSQL: the M1 baseline task as a Signature (same instruction text as prompt v1).
- SQLProgram: a one-step program, Predict(GenerateSQL); later steps optimize or extend it.
- predict(): one example -> a prediction with the fields evaluate.py expects.

Step 1 (this version) only reproduces the M1 baseline inside DSPy, to check that the
wrapper alone does not change accuracy before anything is optimized.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass

import dspy
from dspy.clients.engines.base import validate_request
from dspy.lm15 import Message, Response, TextPart, Usage

from querycraft.agent.graph import total_usage
from querycraft.baseline import extract_sql
from querycraft.benchmark import Example
from querycraft.llm import LLMError, LLMResponse, complete
from querycraft.schema import render_schema

DSPY_PROGRAM_VERSION = "v1"
DEFAULT_MAX_TOKENS = 1024  # same as llm.complete's default, used by the M1 baseline
NO_HINT = "(none)"


# ---------------------------------------------------------------------------------------
# Model calls: DSPy request -> our llm.complete -> DSPy response
# ---------------------------------------------------------------------------------------

def _text(parts) -> str:
    return "".join(p.text for p in parts if isinstance(p, TextPart))


class QueryCraftEngine:
    """A DSPy engine (complete(Request) -> Response) backed by querycraft.llm.complete.

    Every call is appended to .calls (as LLMResponse dicts), so a prediction can report
    its true cost, including any extra call DSPy makes when it retries a parse.
    """

    def __init__(self, model: str):
        self.model = model
        self.calls: list[dict] = []

    def complete(self, request):
        validate_request(request)
        messages = []
        if request.system is not None:
            system = request.system if isinstance(request.system, str) else _text(request.system)
            messages.append({"role": "system", "content": system})
        for m in request.messages:
            role = "system" if m.role == "developer" else m.role
            messages.append({"role": role, "content": _text(m.parts)})
        cfg = request.config
        resp = complete(
            messages,
            self.model,
            temperature=cfg.temperature if cfg.temperature is not None else 0.0,
            max_tokens=cfg.max_tokens or DEFAULT_MAX_TOKENS,
        )
        self.calls.append(asdict(resp))
        return Response(
            id=None,
            model=self.model,
            message=Message.assistant([TextPart(resp.text)]),
            finish_reason="length" if resp.finish_reason == "length" else "stop",
            usage=Usage(input_tokens=resp.prompt_tokens, output_tokens=resp.completion_tokens,
                        total_tokens=resp.prompt_tokens + resp.completion_tokens),
        )


def make_lm(model: str) -> tuple[dspy.BaseLM, QueryCraftEngine]:
    """A DSPy LM for `model` ("ollama/qwen2.5-coder:3b", "groq/..."), plus its engine.

    DSPy's own response cache is off: our llm.complete already caches on disk, and a DSPy
    cache hit would skip the engine, so the call would go missing from .calls.
    """
    engine = QueryCraftEngine(model)
    lm = dspy.BaseLM(model=model, temperature=0.0, max_tokens=DEFAULT_MAX_TOKENS,
                     cache=False, num_retries=0, engine=engine)
    return lm, engine


# ---------------------------------------------------------------------------------------
# The program
# ---------------------------------------------------------------------------------------

class GenerateSQL(dspy.Signature):
    """You are an expert SQLite analyst. Given a database schema and a question, write one SQLite query that answers the question.

    Rules:
    - Use only tables and columns that appear in the schema.
    - Quote table or column names that contain spaces or special characters with backticks, e.g. `County Name`.
    - Return only the columns the question asks for, in the order it asks for them."""

    db_schema: str = dspy.InputField(desc="SQLite tables with columns and sample rows")
    hint: str = dspy.InputField(desc="evidence explaining terms in the question, or (none)")
    question: str = dspy.InputField()
    sql: str = dspy.OutputField(desc="one SQLite query, without explanation")


class SQLProgram(dspy.Module):
    """One step: Predict(GenerateSQL). The baseline task, expressed in DSPy."""

    def __init__(self):
        super().__init__()
        self.generate = dspy.Predict(GenerateSQL)

    def forward(self, db_schema: str, hint: str, question: str):
        out = self.generate(db_schema=db_schema, hint=hint, question=question)
        # The field may still hold a ```sql fence or a stray sentence: reuse M1's extractor.
        return dspy.Prediction(sql=extract_sql(out.sql or ""), raw_sql=out.sql)


def program_inputs(ex: Example, *, use_evidence: bool = True, n_samples: int = 3) -> dict:
    """The program's inputs for one example (same schema rendering as the M1 baseline)."""
    hint = ex.evidence.strip() if use_evidence and ex.evidence.strip() else NO_HINT
    return {"db_schema": render_schema(ex.db_path, n_samples=n_samples), "hint": hint,
            "question": ex.question}


# ---------------------------------------------------------------------------------------
# Training data, metric and saved programs (used by the optimizers in eval/optimize.py)
# ---------------------------------------------------------------------------------------

INPUT_FIELDS = ("db_schema", "hint", "question")


def to_dspy_example(ex: Example, *, use_evidence: bool = True) -> dspy.Example:
    """A benchmark example as a DSPy example: the program's inputs plus the gold SQL as label.

    question_id rides along (not an input) so the metric can find the database and gold result.
    """
    return dspy.Example(**program_inputs(ex, use_evidence=use_evidence), sql=ex.gold_sql,
                        question_id=ex.question_id).with_inputs(*INPUT_FIELDS)


def execution_metric(examples: list[Example]):
    """DSPy metric: True when the predicted SQL returns the gold result (the eval's own rule)."""
    by_id = {ex.question_id: ex for ex in examples}

    def metric(example: dspy.Example, pred: dspy.Prediction, trace=None) -> bool:
        from querycraft.evaluate import _score  # lazy: evaluate imports this module lazily too
        sql = getattr(pred, "sql", "") or ""
        if not sql:
            return False
        outcome, _ = _score(by_id[example.question_id], sql)
        return outcome == "match"

    return metric


def strip_demo_schemas(program: dspy.Module) -> int:
    """Drop the database schema from every few-shot demo; returns the number of demos.

    A schema is ~2.4k tokens, so four full demos would overflow the 8k context. DSPy formats
    a demo with a missing input as "some input fields are not supplied", so the demo still
    shows the question, hint and SQL.
    """
    n = 0
    for predictor in program.predictors():
        predictor.demos = [{k: v for k, v in dict(d).items() if k != "db_schema"}
                           for d in predictor.demos]
        n += len(predictor.demos)
    return n


def demo_questions(program: dspy.Module) -> list[str]:
    return [dict(d).get("question", "") for p in program.predictors() for d in p.demos]


def load_program(path: str) -> SQLProgram:
    program = SQLProgram()
    program.load(path)
    return program


def program_fingerprint(program: dspy.Module) -> str:
    """Hash of everything that shapes the prompt: instructions, fields, demos, DSPy version.

    Changes when an optimizer rewrites the instruction or picks different demos.
    """
    state = {"dspy": dspy.__version__, "version": DSPY_PROGRAM_VERSION,
             "adapter": type(dspy.settings.adapter or dspy.ChatAdapter()).__name__,
             "state": program.dump_state()}
    text = json.dumps(state, sort_keys=True, default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:8]


# ---------------------------------------------------------------------------------------
# Prediction (the interface evaluate.py expects)
# ---------------------------------------------------------------------------------------

@dataclass
class DspyPrediction:
    question_id: int
    sql: str
    raw_text: str
    extraction_ok: bool
    llm: LLMResponse
    n_llm_calls: int
    parse_error: str | None = None  # DSPy could not read the expected fields from the reply


def _find_llm_error(exc: BaseException | None) -> LLMError | None:
    seen = set()
    while exc is not None and id(exc) not in seen:
        if isinstance(exc, LLMError):
            return exc
        seen.add(id(exc))
        exc = exc.__cause__ or exc.__context__
    return None


def predict(ex: Example, model: str, *, use_evidence: bool = True,
            program: dspy.Module | None = None) -> DspyPrediction:
    """Run a DSPy program on one example. LLM errors propagate (the eval runner records them)."""
    program = program or SQLProgram()
    lm, engine = make_lm(model)
    sql, parse_error = "", None
    with dspy.context(lm=lm):
        try:
            sql = program(**program_inputs(ex, use_evidence=use_evidence)).sql
        except Exception as e:  # noqa: BLE001
            # DSPy raises its own error when no adapter can parse the reply. An LLM failure
            # is not a parse failure: DSPy wraps our LLMError in its own error type, so find
            # it in the chain and re-raise it, letting the runner record llm_error as usual.
            llm_error = _find_llm_error(e)
            if llm_error is not None:
                raise llm_error from None
            parse_error = f"{type(e).__name__}: {str(e)[:300]}"
    last_text = engine.calls[-1]["text"] if engine.calls else ""
    return DspyPrediction(
        question_id=ex.question_id,
        sql=sql,
        raw_text=last_text,
        extraction_ok=bool(sql),
        llm=total_usage(engine.calls, model, last_text),
        n_llm_calls=len(engine.calls),
        parse_error=parse_error,
    )
