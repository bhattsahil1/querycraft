# Project: QueryCraft — Data-Analysis Agent (Text-to-SQL + Python Sandbox)

## Goal
An agent that answers natural-language questions over a database by writing
and running SQL (and later Python), with **rigorous evaluation** and measurable
before/after improvements.

## Priorities (keep these in focus)
1. An eval harness with a real benchmark and an execution-accuracy number.
2. Clear before/after comparisons across design choices (baseline vs agent vs optimized).
3. A failure-mode analysis (categorised errors, not just a score).
4. Cost and latency per question tracked alongside accuracy.
5. A clean README with an architecture diagram and a results table.

## Stack
- Python 3.11+, `uv` (or pip + venv) for dependencies
- **LangGraph**: agent orchestration
- **SQLite**: databases (from the benchmark)
- **MLflow**: experiment tracking + LLM tracing
- **DSPy**: prompt/program optimization (milestone 4)
- LLMs: free models only. Local via **Ollama**, optional free hosted tier via Groq.
  Model strings carry the provider
  (`ollama/...`, `groq/...`); keys only in `.env`, never hardcoded.
- pytest for tests

## Benchmark
- Start with **BIRD dev set** (or Spider 1.0 dev if BIRD setup is painful).
- Metric: **execution accuracy**, meaning the predicted SQL's result set matches the gold SQL's result set
  (order-insensitive unless the question requires ordering).
- Use a fixed ~100-question subset for fast iteration; run the full dev set only for milestone results.
- Keep a held-out split untouched until final reporting (important once DSPy optimization starts).

## Milestones
**M0: Setup (days 1–2)**
- Repo skeleton, env config, download benchmark, load DBs, script to run gold SQL and verify the harness.

**M1: Baseline (days 3–4)**
- Single prompt: question + schema → SQL → execute → compare.
- Eval runner that logs every run to MLflow (accuracy, tokens, cost, latency, per-question results).

**M2: LangGraph agent (week 2)**
- Tools: `list_tables`, `describe_table` (columns + sample rows), `run_sql` (read-only, row-limited, timeout).
- Loop: plan → inspect schema → write SQL → execute → on error or empty/suspicious result, reflect and retry (max N steps).
- Compare against M1 on the same subset.

**M3: Failure analysis (week 3)**
- Categorise failures (wrong join, wrong column, misread question, aggregation error, gold ambiguity, etc.),
  ideally with an LLM-assisted classifier checked by hand on a sample.
- Write findings to `docs/failure_analysis.md`.

**M4: DSPy optimization (weeks 3–4)**
- Express the SQL-generation step as a DSPy module; optimize with MIPROv2 or GEPA on a train split.
- Report gain on the held-out split and the extra cost.

**M5: Python sandbox (week 5, optional)**
- Tool to run pandas/matplotlib code on query results in a sandboxed subprocess (timeout, no network, temp dir).
- Supports "chart X" / statistical questions.

**M6: Polish**
- README: architecture diagram, results table, failure analysis summary, how to reproduce.
- Optional blog post.

## Suggested layout
```
src/querycraft/
  config.py        # settings from env / .env
  db.py            # read-only SQLite access, timeouts, row limits
  metrics.py       # execution-accuracy comparison (BIRD-official set rule + strict mode)
  benchmark.py     # BIRD loader (Example) and fixed splits
  schema.py        # schema/sample-row rendering for prompts; list_tables/describe_table
  llm.py           # complete(messages, model): Ollama/Groq client, disk cache, retries
  baseline.py      # M1 single-prompt pipeline (versioned prompt, SQL extraction)
  evaluate.py      # eval loop, outcomes, gold cache, Wilson CI, summaries
  agent/           # M2 LangGraph graph, nodes, state, tools
  dspy_program.py  # M4
  sandbox.py       # M5
scripts/           # download_bird.py, make_splits.py
eval/
  run_eval.py      # CLI: --method --split --model [--limit --no-evidence --allow-test]
  verify_gold.py   # harness check: gold self-match must be 100%
  splits/          # committed question-ID lists (train/dev/test)
  analyze.py       # failure categorisation (M3)
data/              # benchmark files and caches (gitignored)
results/           # per-run summary.json + predictions.jsonl (gitignored)
docs/
tests/
```

## Engineering rules
- All SQL execution is **read-only** (open SQLite in read-only mode) with timeouts and row caps.
- Every experiment is reproducible from one CLI command; log config, model name, prompt version, and git commit to MLflow.
- Cache LLM responses during development to save cost; make caching easy to disable.
- Track API spend; default to a cheap model for iteration and a stronger one for final numbers.
- Keep benchmark data and API keys out of git (`.env`, `data/` in `.gitignore`).
- Write small tests for the metric and DB layer: these must be correct or every number is wrong.

## Current status
- [x] M0 Setup (2026-12-08): BIRD dev downloaded; FK indexes + ANALYZE added; fixed
  splits (train 934 / dev 100 / test 500); gold self-match 1534/1534. See README methodology.
- [x] M1 Baseline (2026-12-08): free local models via Ollama. Dev-100, prompt v1:
  Qwen2.5-Coder 3B 41.0% (29 SQL errors), 7B 58.0% (6 SQL errors); McNemar p = 0.005.
  Runs logged to MLflow; paired comparison in eval/compare_runs.py.
- [x] M2 LangGraph agent (2026-12-10): dev-100, compared against M1 with paired McNemar tests.
  Workflow agent (generate → execute → revise, targeted feedback, max 3 attempts): 3B 49.0%
  (vs 41.0%, p = 0.008), 7B 60.0% (vs 58.0%, p = 0.50). ReAct agent (tool calls parsed from text,
  max 6 steps): 3B 35.0%, below the workflow (p = 0.013) at 3.92 calls/question. Critic: LLM
  critics measured as classifiers (7B: 86% precision, 19% recall; 3B: 56% / 16%); rule critic
  "single 0 or NULL" in the loop gives 3B 50.0%, 7B 61.0% (best). Repair, not detection, is the
  bottleneck. Self-consistency voting deferred (candidate for M4 comparison).
- [x] M3 Failure analysis (2026-12-10): 89 failures of the best M2 runs labelled with a 9-cause
  codebook by hand (blind) and by gpt-oss-120b (Groq free tier), disagreements adjudicated with DB
  checks. Schema linking leads (27), then logic (14), join (13); 20 of 89 are wrong/ambiguous gold.
  ~1/3 of hinted failures ignore the hint. LLM annotator: cause kappa 0.40, hint kappa 0.77; local 7B
  labeller rejected (0.21). See docs/failure_analysis.md; labels in eval/labels/.
- [ ] M4 DSPy optimization
- [ ] M5 Python sandbox
- [ ] M6 Polish

(Update this checklist and add a short dated note when a milestone is done.)
