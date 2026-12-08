"""Paired comparison of two eval runs on the same questions (McNemar's exact test).

Two runs on the same questions are not independent samples, so comparing their separate
confidence intervals throws information away. What matters is where they disagree:
    b = questions only run A got right,  c = questions only run B got right.
If A and B were equally good, each disagreement would be a coin flip, so b ~ Binomial(b+c, 0.5).
"""

from __future__ import annotations

import json
from math import comb
from pathlib import Path


def load_predictions(run_dir: Path) -> dict[int, dict]:
    with open(run_dir / "predictions.jsonl", encoding="utf-8") as f:
        return {r["question_id"]: r for r in map(json.loads, f)}


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value for b vs c discordant pairs."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * tail)


def paired_compare(a: dict[int, dict], b: dict[int, dict]) -> dict:
    common = sorted(set(a) & set(b))
    if not common:
        raise ValueError("The two runs share no questions.")
    both = only_a = only_b = neither = 0
    only_a_ids, only_b_ids = [], []
    for qid in common:
        ra, rb = a[qid]["correct"], b[qid]["correct"]
        if ra and rb:
            both += 1
        elif ra:
            only_a += 1
            only_a_ids.append(qid)
        elif rb:
            only_b += 1
            only_b_ids.append(qid)
        else:
            neither += 1
    n = len(common)
    return {
        "n": n,
        "acc_a": (both + only_a) / n,
        "acc_b": (both + only_b) / n,
        "both_right": both,
        "only_a": only_a,
        "only_b": only_b,
        "both_wrong": neither,
        "p_value": mcnemar_exact(only_a, only_b),
        "only_a_ids": only_a_ids,
        "only_b_ids": only_b_ids,
    }
