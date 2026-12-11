# Failure analysis (M3)

What goes wrong, why, and what that implies for the next milestone. The runs analysed are the
best configuration from M2 (workflow agent + rule critic, dev-100), for both models:

| Model | Accuracy | Failures |
|---|---|---|
| Qwen2.5-Coder 3B | 50.0% | 50 |
| Qwen2.5-Coder 7B | 61.0% | 39 |

29 questions fail for both models, so the 89 failures cover 60 distinct questions.

Examples below are paraphrased, with BIRD dev question IDs. The full questions and gold queries are in
the BIRD dev set; the benchmark text is not copied into this repository.

## Method

**Symptoms (automatic).** [eval/analyze.py](../eval/analyze.py) re-executes each failed query and
compares its result with the gold result, for example `invalid_sql`, `empty_result`, `extra_columns`
or `disjoint`. A symptom says *what* the result looks like, not *why* it is wrong. A *near miss*
means the right data was presented differently: extra columns, column order or rounding.

**Causes (human + LLM).** Each failure gets one cause from a fixed codebook of 9 categories
([analysis.py](../src/querycraft/analysis.py)). When several mistakes occur, precedence rules decide:
- **Benchmark problems first.** A wrong gold query is `gold_error`; a question the gold could not be
  derived from is `ambiguous`.
- **Otherwise the earliest mistake in the pipeline counts:** schema linking → join → filter value →
  logic → output format.

Each failure also gets a **hint flag**: did the prediction ignore or contradict the question's
"evidence" hint in a way that matters?

**Two annotators.**
- **A human label for every failure.** All 89 were labelled blind: 25 from a stratified sample first,
  then the remaining 64 without looking at the LLM's labels.
- **An LLM label for every failure,** from gpt-oss-120b on Groq's free tier
  ([labeler.py](../src/querycraft/labeler.py)). It saw the question, hint, both queries, both results,
  the relevant table columns and the codebook.
- **Adjudication.** Every disagreement was reviewed with both reasons side by side
  ([eval/compare_labels.py](../eval/compare_labels.py)), with database queries where a claim could be
  checked. The final labels are in [eval/labels/adjudicated.jsonl](../eval/labels/adjudicated.jsonl).

## Results

### Causes

| Cause | 3B | 7B | All | Share |
|---|---:|---:|---:|---:|
| schema_linking: wrong or invented table/column | 17 | 10 | 27 | 30% |
| logic: wrong aggregate, grouping, formula, ordering | 10 | 4 | 14 | 16% |
| join: wrong join path or key | 8 | 5 | 13 | 15% |
| ambiguous: the question admits the prediction's reading | 5 | 6 | 11 | 12% |
| output_format: right data, extra columns / no LIMIT / rounding | 3 | 7 | 10 | 11% |
| gold_error: the gold query is wrong | 4 | 5 | 9 | 10% |
| filter_value: wrong literal or missing condition | 3 | 2 | 5 | 6% |
| misread_question, sql_error | 0 | 0 | 0 | 0% |
| **Total** | **50** | **39** | **89** | |

**1. Schema linking is the largest cause, and model size does not remove it.**
- It accounts for 17 of the 3B's failures and 10 of the 7B's.
- It also leads the 29 questions both models fail: 12 of them for the 3B labels.
- All 10 remaining invalid-SQL failures of the 3B are schema linking (8) or logic (2), mostly
  references to columns that do not exist.
- Most empty results are schema linking (7) or join (5) errors.

Typical examples:
- *q539 (7B)*: reads `posts.OwnerDisplayName`, which is empty, instead of joining `users.DisplayName`,
  the column the hint names.
- *q250 (3B and 7B)*: groups and returns the molecule's `label` (`+`/`-`) instead of `molecule_id`,
  so the answer is "+" rather than a molecule.
- *q698 (3B and 7B)*: counts comments and answers through joins (one model queries an `answers`
  table that does not exist) instead of reading the `CommentCount` / `AnswerCount` columns on `posts`.

**2. The 7B fails differently, not just less.** It makes far fewer logic and join errors than the
3B (9 vs 18), but more output-format errors (7 vs 3).
- 6 of the 7B's 39 failures are near misses. Five are output format: it returned the right rows
  plus an extra column it was not asked for (q83, q826, q1207, q1533), or did not round (q255).
  The sixth (q1114) is a date filter that drops the last day.
- *q1114 (3B) / q1087 (7B)*: join `Player.id` to `Player_Attributes.player_api_id`. These are two
  different ID systems, so the join silently matches the wrong rows.
- *q13 (both models)*: integer division truncates a ratio to 0.

**3. About one failure in five is the benchmark's fault.**
- 20 of 89 failures (22%) are `gold_error` or `ambiguous`. That is 15 distinct questions out of 100.
  These are a lower bound, because questions that both models pass were not audited.
- For the 7B, 11 of its 39 failures are benchmark problems. A model that answers every question
  correctly could score as low as 85% on dev-100 under this grading.

Examples:
- *q1248*: the gold query has an AND/OR precedence bug: `FG <= 150 OR FG >= 450 AND Birthday > ...`.
  With parentheses it returns 3, the 7B's answer; as written it returns 75.
- *q1251*: the gold adds an unneeded join to `Examination` that drops 136 qualifying patients to 9.
- *q1135*: the hint says "lowest potential (MIN)", but the gold sorts by potential descending.
- *q984 (ambiguous)*: `constructorStandings.wins` is cumulative within a season, so "most total wins"
  has no clean answer. Summing rows overcounts, and the gold takes a single row.
- *q290 (ambiguous)*: the question asks for the "toxic" element but never defines it, and the gold
  ignores the word.

### Hints are often ignored

Of the failures where the question had a hint, the prediction ignored or contradicted it in 16 of
44 (3B) and 11 of 34 (7B), about a third. These 27 cases fall under:

| Cause | Hint ignored |
|---|---:|
| schema_linking | 10 |
| logic | 8 |
| join | 5 |
| filter_value | 4 |

Examples:
- *q890 (7B)*: the hint names the race "British Grand Prix"; the prediction filters
  circuit = 'Silverstone' and country = 'United Kingdom', but the stored values are
  'Silverstone Circuit' and 'UK'.
- *q1149 (both models)*: the hint gives the exact ratio to compute, and both models compute a
  different "deviation".

### What the M2 agent fixed

Compared with the M1 single-prompt baseline, on the same 100 questions:

| | Baseline fails | Agent fails | Fixed | Broken |
|---|---:|---:|---:|---:|
| 3B | 59 | 50 | 9 | 0 |
| 7B | 42 | 39 | 3 | 0 |

- **3B:** 8 of its 9 fixes were queries that did not run (29 invalid at baseline, 10 after).
- **7B:** its 3 fixes were two empty results and one partial overlap.

Every fix came from an observable signal (an error, an empty result, a lone 0/NULL). No *semantic*
error (a query that runs but answers the wrong question) was repaired. This matches the M2
critic finding: detection is cheap, repair is the bottleneck.

### Fixable ceiling

| | Now | + near misses fixed | Failures left that are benchmark problems |
|---|---:|---:|---:|
| 3B | 50% | 53% | 9 of 50 |
| 7B | 61% | 67% | 11 of 39 |

Fixing presentation alone is worth 3–6 points. Beyond that, gains must come from genuinely
different queries, and part of the remaining gap cannot be closed under this grading.

## Annotator agreement

Cohen's kappa measures agreement corrected for chance (above 0.6 is usually called substantial,
0.4–0.6 moderate).

| Labeller | n | Cause agreement | Cause kappa | Hint agreement | Hint kappa |
|---|---:|---:|---:|---:|---:|
| Qwen2.5-Coder 7B (local) vs human | 25 | 32% | 0.21 | 48% | n/a: always "no" |
| gpt-oss-120b vs human | 25 | 48% | 0.38 | 81% | 0.62 |
| gpt-oss-120b vs human | 89 | 51% | 0.40 | 90% | 0.77* |

\* Over the 77 cases where both rated a hint; 0.82 with "no hint" counted as a third category.

**The local 7B was rejected as a labeller.** It answered "no" to every hint question and often
copied the `gold_error` definition back instead of reading the case. That is a negative result
worth keeping: a model that writes SQL reasonably well can still be a poor judge of SQL.

**gpt-oss-120b is reliable for the hint flag, not for the cause.**

Adjudicating the 44 cause disagreements:

| Outcome | Cases |
|---|---:|
| Human label kept | 40 |
| LLM label adopted | 4 |

Separately, in 1 of the 45 cases where the annotators agreed, both were wrong (below).

The LLM's main systematic differences:
- **It calls a wrong join key "schema_linking"** (7 cases). The codebook says `join`.
- **It almost never answers "ambiguous"** (1 vs 11). Faced with an unclear question, it sides with
  the gold query.
- **It labels an aggregate in WHERE as "sql_error"** (2 cases). The codebook says `logic`.
- **It made false factual claims a database query disproves** (2 cases). For example, it said a
  count included NULLs when none exist.

Of the 4 adopted LLM labels:
- 2 corrected skipped precedence rules.
- 1 applied the codebook's rule for a missing LIMIT.
- 1 was a better category.

The "both wrong" case (*q1040, 7B*): both annotators agreed on "extra column". The
database showed that dropping the column still gives a different answer: the real bug is grouping
by player name, which merges different players who share a name. Agreement between annotators is
not proof of correctness.

**Caveat:** the adjudicator is also the human annotator. Agreement between the human and final
labels (84/89, kappa 0.93) is therefore not independent and is not reported as a quality measure.

## Implications for M4 (prompt optimisation with DSPy)

1. **Target schema linking and hint use, not syntax.** The agent already repairs queries that fail
   to run. What remains are queries that run but use the wrong column. Ideas:
   - A program step that maps each hint clause to a concrete table.column before writing SQL.
   - Few-shot demonstrations chosen by the optimizer.
   - Retrieval of stored values for literals (q890's 'UK').
2. **Cheap win for the 7B: return only what is asked.** 7 of the 7B's failures are output format
   (4 extra columns, 1 unrounded, 2 aggregated or unlimited). An output-shape instruction or check
   could recover up to 7 points. It must be validated on the
   held-out split, because tuning on dev-100 alone would overfit to these 6 questions.
3. **Expect small, noisy gains.** With roughly 15 dev questions having a wrong or ambiguous gold, a
   difference of 1–3 questions on dev-100 is within noise. Report M4 on the 500-question test
   split, with paired tests.
4. **Join-key confusion is systematic** (`id` vs `*_api_id`, `link_to_budget` vs event). Showing
   foreign keys explicitly in the schema prompt, which is currently implicit, is a cheap experiment.

## Reproduce

```bash
uv run python eval/analyze.py results/<3B run> results/<7B run>       # symptoms
uv run python eval/sample_failures.py results/analysis_<ts>/failures.jsonl   # stratified sample
uv run python eval/label_failures.py results/analysis_<ts>/failures.jsonl \
    --model groq/openai/gpt-oss-120b                                   # LLM annotator
uv run python eval/compare_labels.py results/labels_<ts>_<model>/llm_labels.jsonl \
    eval/labels/hand_labels.jsonl eval/labels/hand_labels_rest.jsonl  # agreement + disagreements
```
