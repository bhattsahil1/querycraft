# QueryCraft

A text-to-SQL data-analysis agent built with LangGraph, evaluated on the BIRD benchmark
by execution accuracy, with cost and latency tracked per question.

> Work in progress: M1 (baseline), M2 (LangGraph agents) and M3 (failure analysis) done; M4 (DSPy optimization) next.

## Results so far (BIRD dev subset, 100 questions)

All models are free and run locally through [Ollama](https://ollama.com). Baseline = one prompt
(full schema + 3 sample rows per table + BIRD hint + question), one LLM call, no retries.
Workflow agent = the same first prompt inside a fixed LangGraph loop (generate → execute →
revise): if the SQL fails or returns no rows, the model gets targeted feedback (e.g. which table
a missing column actually lives in, similar existing values) and retries, up to 3 attempts.
ReAct agent = the same schema prompt, but the model drives: each turn it calls one tool
(`run_sql`, `find_values`, `describe_table`) and sees the result, until it calls
`submit_answer` (at most 6 model calls).
Rule critic = the workflow agent, plus a retry when a result that ran looks suspicious (a single
0, or NULLs), with feedback saying why (`--retry-suspicious`).

| Method | Model | Execution accuracy | 95% CI | SQL errors | LLM calls / q | Latency p50 | Cost |
|---|---|---|---|---|---|---|---|
| Baseline (prompt v1) | Qwen2.5-Coder 3B | 41.0% | 31.9–50.8% | 29 | 1.00 | 1.5 s | $0 |
| Baseline (prompt v1) | Qwen2.5-Coder 7B | 58.0% | 48.2–67.2% | 6 | 1.00 | 12.2 s | $0 |
| Workflow agent v1 (3 attempts) | Qwen2.5-Coder 3B | 49.0% | 39.4–58.7% | 10 | 1.61 | 1.9 s | $0 |
| Workflow agent v1, no empty-result retry | Qwen2.5-Coder 3B | 49.0% | 39.4–58.7% | 10 | 1.43 | 1.8 s | $0 |
| Workflow agent v1 (3 attempts) | Qwen2.5-Coder 7B | 60.0% | 50.2–69.1% | 2 | 1.22 | 13.0 s | $0 |
| ReAct agent v1 (6 steps) | Qwen2.5-Coder 3B | 35.0% | 26.4–44.7% | 11 | 3.92 | 11.4 s | $0 |
| Workflow agent v1 + rule critic | Qwen2.5-Coder 3B | 50.0% | 40.4–59.6% | 10 | 1.69 | 2.3 s | $0 |
| Workflow agent v1 + rule critic | Qwen2.5-Coder 7B | **61.0%** | 51.2–70.0% | 2 | 1.29 | 13.1 s | $0 |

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
- **3B ReAct agent: worse than the workflow agent, at 2.4x the calls.** 35.0% vs 49.0% for the
  workflow agent (McNemar exact p = 0.013; 7 questions only ReAct solved, 21 only the workflow
  solved) and vs 41.0% for the baseline (p = 0.33, not significant; 10 vs 16). It used 3.3x the
  prompt tokens of the workflow agent (1.06M vs 0.32M).
- The traces show the usual small-model agent failures: 45 of 100 questions used all 6 calls and
  20 never submitted; identical tool calls were repeated in 34 questions despite a notice; 58
  submissions failed and were bounced back; `find_values` was called only 27 times. Where it lost
  questions the baseline solved, its SQL itself got worse: hard-coding a value seen while exploring,
  adding columns to "show its work", or rewriting the logic.
- Takeaway: with a 3B model, putting the know-how in a fixed workflow (when to retry, what hints
  to give) beats letting the model decide what to do next.

### Critic (evaluator) experiments

Most remaining failures are *silent*: the SQL runs and returns plausible rows, but the wrong
ones. A critic is a second check that judges whether a result answers the question. Because a
critic is a classifier, and its false alarms can break correct answers, it was first measured
as one: each critic judged the 81 final answers of the 3B workflow run that returned rows
(49 right, 32 wrong, labels from the benchmark).

| Critic | Caught (of 32 wrong) | False alarms (of 49 right) | Precision | Recall | Cost / answer |
|---|---|---|---|---|---|
| LLM: 3B judges itself | 5 | 4 | 56% | 16% | 1.6 s |
| LLM: 7B judges the 3B | 6 | 1 | 86% | 19% | 26 s |
| Rule: single 0 or any NULL in the result | 5 | 0 | 100% | 16% | free |

- Both LLM critics are lenient: they talk themselves into accepting answers ("a count of 0 looks
  plausible"). The 3B's false alarms came from inventing an expected answer; the stronger 7B mostly
  differs by raising fewer false alarms.
- The rule was found by reading the 3B critic's catches, so it was then checked on four runs it
  was not designed on: precision 75–100%, false alarms at most 2%. None of the 100 gold answers
  is a single 0. The rule and the 7B critic catch different questions (10 of 32 together).
- In the loop, the rule adds +1 point for each model (3B 49 → 50%, 7B 60 → 61%; 1 rescued, 0 broken
  each; not significant) for about 5% more LLM calls. Of 9 real problems it flagged, the model
  fixed 2: knowing *that* a result is wrong rarely tells a small model *what* to change.
  **Repair, not detection, is the bottleneck**, so an LLM critic in the loop (estimated at about
  +1.5 points for a 14x slowdown here) was not pursued.

Reproduce the critic evaluation: `uv run python eval/eval_critic.py results/<run> --critic-model qwen2.5-coder:7b`.

Reproduce: `uv run python eval/run_eval.py --model qwen2.5-coder:3b` (or `:7b`; add
`--method agent [--no-retry-empty] [--retry-suspicious]` for the workflow agent, `--method react`
for ReAct), then
`uv run python eval/compare_runs.py results/<run A> results/<run B>`.

### Failure analysis

All 89 failures of the best runs (3B 50%, 7B 61%) were labelled with one cause each, by hand
(blind) and by gpt-oss-120b as a second annotator, then adjudicated. Full write-up:
[docs/failure_analysis.md](docs/failure_analysis.md).

| Cause | 3B | 7B |
|---|---:|---:|
| Schema linking: wrong or invented table/column | 17 | 10 |
| Logic: aggregate, grouping, formula | 10 | 4 |
| Join: wrong path or key | 8 | 5 |
| Ambiguous question | 5 | 6 |
| Output format: extra columns, rounding, LIMIT | 3 | 7 |
| Gold query wrong | 4 | 5 |
| Filter value | 3 | 2 |

- Schema linking is the largest cause for both models; the larger model fixes logic and join
  errors but not schema linking.
- About one failure in five (20 of 89; 15 of the 100 questions) is a wrong or ambiguous gold query,
  so small differences on dev-100 are within benchmark noise.
- About a third of failures on questions with a hint ignore or contradict the hint.
- The M2 agent's fixes were all detectable failures (8 of the 3B's 9 were queries that did not run);
  no query that ran but answered the wrong question was repaired.
- The LLM annotator is reliable for the hint flag (kappa 0.77) but not for causes (kappa 0.40); a
  local 7B labeller was rejected (kappa 0.21).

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
