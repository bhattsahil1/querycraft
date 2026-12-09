# QueryCraft

A text-to-SQL data-analysis agent built with LangGraph, evaluated on the BIRD benchmark
by execution accuracy, with cost and latency tracked per question.

> Work in progress: M1 (baseline) done; M2 (LangGraph agent) in progress.

## Results so far (BIRD dev subset, 100 questions)

All models are free and run locally through [Ollama](https://ollama.com). Baseline = one prompt
(full schema + 3 sample rows per table + BIRD hint + question), one LLM call, no retries.
Agent = the same first prompt inside a LangGraph loop (generate → execute → revise): if the SQL
fails or returns no rows, the model gets targeted feedback (e.g. which table a missing column
actually lives in, similar existing values) and retries, up to 3 attempts in total.

| Method | Model | Execution accuracy | 95% CI | SQL errors | Latency p50 | Cost |
|---|---|---|---|---|---|---|
| Baseline (prompt v1) | Qwen2.5-Coder 3B | 41.0% | 31.9–50.8% | 29 | 1.5 s | $0 |
| Baseline (prompt v1) | Qwen2.5-Coder 7B | **58.0%** | 48.2–67.2% | 6 | 12.2 s | $0 |
| Agent v1 (3 attempts) | Qwen2.5-Coder 3B | 49.0% | 39.4–58.7% | 10 | 1.9 s | $0 |
| Agent v1, no empty-result retry | Qwen2.5-Coder 3B | 49.0% | 39.4–58.7% | 10 | 1.8 s | $0 |
| Agent v1 (3 attempts) | Qwen2.5-Coder 7B | **60.0%** | 50.2–69.1% | 2 | 13.0 s | $0 |

- **7B vs 3B: +17 points, significant** on a paired test (McNemar exact p = 0.005; 25 questions
  only the 7B solved, 8 only the 3B solved).
- Most of the gain is **valid SQL**: invalid queries fell from 29 to 6 (the 3B's errors were mostly
  `no such column`, 21 of 29). Wrong-but-valid answers rose slightly (30 to 36).
- The 7B is ~8x slower on a 4 GB laptop GPU, where it only partly fits.
- **3B agent vs 3B baseline: +8 points, significant** (McNemar exact p = 0.008; 8 questions only
  the agent solved, 0 only the baseline solved) at 1.61 LLM calls per question. First-attempt
  accuracy is 41.0%, identical to the baseline, so the whole gain comes from retries.
- All of the gain comes from **error feedback**: of 29 failing queries, 8 became correct, 11 became
  valid but wrong, 10 still failed. Retrying on empty results rescued 0 of 9; turning it off keeps
  49.0% with 11% fewer LLM calls (143 vs 161).
- **7B agent vs 7B baseline: +2 points, not significant** (McNemar exact p = 0.50; 2 questions
  only the agent solved, 0 only the baseline solved) at 1.22 LLM calls per question. The 7B makes
  few errors (6), so the loop has little to act on; both wins came from empty-result retries, and
  one of them matched the gold result by luck (the model guessed a person's name from the value hint).
- Takeaway: self-correction pays off when failures are *detectable* (errors, empty results). It
  cannot see valid-but-wrong answers, which are most of the 7B's remaining failures (38 of 40).

Reproduce: `uv run python eval/run_eval.py --model qwen2.5-coder:3b` (or `:7b`; add
`--method agent [--no-retry-empty]` for the agent), then
`uv run python eval/compare_runs.py results/<run A> results/<run B>`.

## Setup

```bash
uv sync                                    # create .venv and install dependencies
cp .env.example .env                       # then fill in API keys
uv run python scripts/download_bird.py     # BIRD dev (~350 MB download, 1.4 GB unpacked)
uv run python eval/verify_gold.py          # harness check: must report 100% self-match
uv run pytest                              # run tests
```

## Evaluation methodology

**Benchmark.** BIRD dev: 1,534 questions over 11 SQLite databases
(925 simple / 464 moderate / 145 challenging).

**Metric.** Execution accuracy, using BIRD's official rule: the predicted and gold result
sets must be equal as sets of rows (row order and duplicate rows ignored; column order and
values must match). A strict mode (order and duplicates matter) is available for analysis.
Every comparison is labelled (`match`, `mismatch`, `pred_error`, `pred_timeout`,
`pred_truncated`, `gold_error`, `gold_truncated`) to support failure analysis.

**Splits.** Fixed, stratified by database and difficulty (seed 42), stored as question-ID
lists in [`eval/splits/`](eval/splits/):

| Split | Questions | Used for |
|-------|-----------|----------|
| `dev`   | 100 | Fast iteration on every change |
| `train` | 934 | Prompt/program optimization (DSPy) and few-shot examples |
| `test`  | 500 | Held out; final reported numbers only |

**Harness check.** `eval/verify_gold.py` runs every gold query through the same metric path
used for predictions. It reports 1534/1534 = 100% self-match.

**Database preparation (departure from stock BIRD).** BIRD's databases ship without
indexes, which makes two gold queries pathologically slow (q518 ~100 s; q701 did not finish
in 10 minutes). The download script adds an index on every column BIRD's schema file declares
as part of a foreign key, then runs `ANALYZE`. The rule is generic, not tuned to any query.
Indexes change execution speed, not results; the one theoretical exception is queries whose
output depends on unspecified row order (e.g. `LIMIT` without a total `ORDER BY`), where a
different plan may return a different but equally valid row. Gold and predicted SQL always
run against the same prepared databases.

**Limits.** Predicted SQL: 30 s timeout. Gold SQL: 180 s (q518 still takes ~110 s).
Comparison results are capped at 1M rows (the largest gold answer is ~278k rows); the agent
itself sees at most 10k rows per query.
