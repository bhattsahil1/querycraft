"""Harness sanity check: every gold SQL must 'match' itself through the real metric path.

Anything below 100% is a harness, data or limit problem, not a model problem.
Also reports gold-result statistics that affect how accuracy should be read
(e.g. questions whose gold answer is empty, which any empty prediction would "solve").

Usage:  uv run python eval/verify_gold.py [--split dev] [--workers 8] [--timeout 180]
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from querycraft.benchmark import bird_dev_dir, load_bird_dev, load_split
from querycraft.metrics import GOLD_TIMEOUT_S, execution_match


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["train", "dev", "test", "all"], default="all")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--timeout", type=float, default=GOLD_TIMEOUT_S)
    args = parser.parse_args()

    examples = load_bird_dev() if args.split == "all" else load_split(args.split)
    print(f"Checking {len(examples)} gold queries ({args.split}) with {args.workers} workers...")

    def check(ex):
        # The "prediction" here is the gold query itself, so both sides get the gold budget.
        cmp = execution_match(
            ex.db_path, ex.gold_sql, ex.gold_sql,
            timeout_s=args.timeout, gold_timeout_s=args.timeout,
        )
        return ex, cmp

    start = time.perf_counter()
    with ThreadPoolExecutor(args.workers) as pool:
        results = list(pool.map(check, examples))
    wall = time.perf_counter() - start

    outcomes = Counter(cmp.outcome.value for _, cmp in results)
    n_ok = outcomes.get("match", 0)
    times = [cmp.gold.elapsed_s for _, cmp in results if cmp.gold.ok]
    empty = [ex.question_id for ex, cmp in results if cmp.gold.ok and not cmp.gold.rows]
    slow = sorted(
        ((cmp.gold.elapsed_s, ex.question_id, ex.db_id) for ex, cmp in results if cmp.gold.ok),
        reverse=True,
    )[:5]
    failures = [
        {
            "question_id": ex.question_id,
            "db_id": ex.db_id,
            "outcome": cmp.outcome.value,
            "gold_error": cmp.gold.error,
            "pred_error": cmp.pred.error,
            "truncated": cmp.pred.truncated,
        }
        for ex, cmp in results
        if not cmp.correct
    ]

    print(f"\nSelf-match: {n_ok}/{len(results)} = {n_ok / len(results):.2%}   (wall {wall:.0f}s)")
    print(f"Outcomes:   {dict(outcomes)}")
    print(f"Gold query time: median {statistics.median(times):.3f}s, max {max(times):.1f}s")
    print("Slowest:    " + ", ".join(f"q{q} ({db}) {t:.1f}s" for t, q, db in slow))
    print(f"Empty gold results: {len(empty)} questions {empty[:20]}{' ...' if len(empty) > 20 else ''}")
    for f in failures[:20]:
        print(f"  FAIL q{f['question_id']} [{f['db_id']}] {f['outcome']}: "
              f"{f['gold_error'] or f['pred_error'] or 'result mismatch/truncation'}")

    report = bird_dev_dir().parent / f"gold_check_{args.split}.json"
    report.write_text(
        json.dumps(
            {"outcomes": dict(outcomes), "empty_gold": empty, "failures": failures}, indent=1
        ),
        encoding="utf-8",
    )
    print(f"\nReport written to {report}")


if __name__ == "__main__":
    main()
