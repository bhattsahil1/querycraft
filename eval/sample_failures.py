"""M3 step 2: draw a reproducible, symptom-stratified sample of failures for hand labelling.

Usage:
    uv run python eval/sample_failures.py results/analysis_<ts>/failures.jsonl --n 25

Writes eval/labels/sample.json (run + question IDs only: committed, no benchmark text)
and results/labels_review.md (the full cases, for reading; gitignored).
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from querycraft.analysis import stratified_sample
from querycraft.config import PROJECT_ROOT

SAMPLE_PATH = PROJECT_ROOT / "eval" / "labels" / "sample.json"


def _table(res: dict | None) -> str:
    if res is None:
        return "(no result)"
    rows = "\n".join(" | ".join(r) for r in res["rows"])
    more = f"\n... ({res['n_rows']} rows)" if res["n_rows"] > len(res["rows"]) else ""
    return f"{' | '.join(res['columns'])}\n{rows}{more}"


def review_sheet(sample: list[dict]) -> str:
    parts = ["# Failure sample for hand labelling\n"]
    for i, r in enumerate(sample, 1):
        parts.append(
            f"## {i}. q{r['question_id']} ({r['label']}): symptom `{r['symptom']}`\n\n"
            f"**Question:** {r['question']}\n\n**Hint:** {r['evidence'] or '(none)'}\n\n"
            f"**Predicted SQL:**\n```sql\n{r['pred_sql']}\n```\n"
            f"**Gold SQL:**\n```sql\n{r['gold_sql']}\n```\n"
            f"**Predicted result:**\n```\n{_table(r['pred_result'])}\n```\n"
            f"**Gold result:**\n```\n{_table(r['gold_result'])}\n```\n"
            f"Symptom detail: {r['detail']}\n")
    return "\n".join(parts)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("failures", type=Path)
    p.add_argument("--n", type=int, default=25)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--force", action="store_true", help="overwrite an existing sample")
    args = p.parse_args()
    if SAMPLE_PATH.exists() and not args.force:
        raise SystemExit(f"{SAMPLE_PATH} exists; pass --force to redraw (labels refer to it).")
    path = args.failures if args.failures.is_absolute() else PROJECT_ROOT / args.failures
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    sample = stratified_sample(records, args.n, args.seed)
    SAMPLE_PATH.parent.mkdir(parents=True, exist_ok=True)
    SAMPLE_PATH.write_text(json.dumps({
        "source": path.name if path.parent.name.startswith("analysis") else str(path),
        "seed": args.seed,
        "items": [{"run": r["run"], "question_id": r["question_id"], "symptom": r["symptom"]}
                  for r in sample]}, indent=2), encoding="utf-8")
    sheet = PROJECT_ROOT / "results" / "labels_review.md"
    sheet.write_text(review_sheet(sample), encoding="utf-8")
    counts: dict[str, int] = defaultdict(int)
    for r in sample:
        counts[r["symptom"]] += 1
    print(f"Sampled {len(sample)} of {len(records)} failures: " +
          ", ".join(f"{s} {c}" for s, c in sorted(counts.items(), key=lambda x: -x[1])))
    print(f"IDs: {SAMPLE_PATH.relative_to(PROJECT_ROOT)}   review sheet: "
          f"{sheet.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
