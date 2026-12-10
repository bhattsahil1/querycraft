"""M3 failure analysis, step 1: the symptom of every failed question in one or more runs.

Re-executes each failed prediction, compares its result with the gold result
(querycraft.analysis.diagnose), and prints symptom counts per run. With two runs it also
shows which failures they share.

Usage:
    uv run python eval/analyze.py results/<run A> [results/<run B> ...]

Writes results/analysis_<timestamp>/failures.jsonl: one record per failure with the
question, hint, both queries, both result previews and the symptom (the input for
labelling causes in the next steps).
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import datetime
from pathlib import Path

from querycraft.analysis import NEAR_MISS, SYMPTOMS, diagnose
from querycraft.benchmark import load_split
from querycraft.config import PROJECT_ROOT, load_settings
from querycraft.db import QueryResult, execute
from querycraft.evaluate import gold_result
from querycraft.metrics import EVAL_MAX_ROWS
from querycraft.schema import format_value

PREVIEW_ROWS = 5


def preview(res: QueryResult | None) -> dict | None:
    if res is None or not res.ok:
        return None
    return {"columns": res.columns, "n_rows": len(res.rows), "truncated": res.truncated,
            "rows": [[format_value(v) for v in r] for r in res.rows[:PREVIEW_ROWS]]}


def analyze_run(run_dir: Path) -> tuple[str, list[dict]]:
    config = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))["config"]
    examples = {e.question_id: e for e in load_split(config["split"])}
    timeout = load_settings().sql_timeout_s
    label = f"{config['method']} {config['model'].split('/')[-1]}"
    if config.get("retry_on_suspicious"):
        label += " +rule"
    out = []
    for line in (run_dir / "predictions.jsonl").read_text(encoding="utf-8").splitlines():
        rec = json.loads(line)
        if rec["correct"]:
            continue
        ex = examples[rec["question_id"]]
        pred = (execute(ex.db_path, rec["pred_sql"], timeout_s=timeout, max_rows=EVAL_MAX_ROWS)
                if rec.get("pred_sql") else None)
        gold = gold_result(ex)
        out.append({"run": run_dir.name, "label": label, "question_id": ex.question_id,
                    "db_id": ex.db_id, "difficulty": ex.difficulty, "question": ex.question,
                    "evidence": ex.evidence, "pred_sql": rec.get("pred_sql", ""),
                    "gold_sql": ex.gold_sql, "outcome": rec["outcome"], **diagnose(pred, gold),
                    "pred_result": preview(pred), "gold_result": preview(gold)})
    return label, sorted(out, key=lambda r: r["question_id"])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+", type=Path, help="results/<run> folders")
    args = p.parse_args()

    by_run: dict[str, list[dict]] = {}
    for run in args.runs:
        run_dir = run if run.is_absolute() else PROJECT_ROOT / run
        label, failures = analyze_run(run_dir)
        by_run[label] = failures

    labels = list(by_run)
    counts = {lab: Counter(f["symptom"] for f in fs) for lab, fs in by_run.items()}
    width = max(len(s) for s in SYMPTOMS) + 2
    col = max(len(lab) for lab in labels) + 3
    print("Failures by symptom (* = near miss: right data, wrong presentation)\n")
    print(" " * width + "".join(f"{lab:>{col}}" for lab in labels))
    for s in SYMPTOMS:
        if any(counts[lab][s] for lab in labels):
            mark = "*" if s in NEAR_MISS else " "
            print(f"{mark}{s:<{width - 1}}" + "".join(f"{counts[lab][s]:>{col}}" for lab in labels))
    print("-" * (width + col * len(labels)))
    print(f"{'failures':<{width}}" + "".join(f"{len(by_run[lab]):>{col}}" for lab in labels))
    print(f"{'near misses':<{width}}" + "".join(
        f"{sum(f['near_miss'] for f in by_run[lab]):>{col}}" for lab in labels))

    if len(labels) == 2:
        a, b = ({f["question_id"] for f in by_run[lab]} for lab in labels)
        print(f"\nFailing in both: {len(a & b)}   only {labels[0]}: {len(a - b)}   "
              f"only {labels[1]}: {len(b - a)}   distinct questions: {len(a | b)}")

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out = PROJECT_ROOT / "results" / f"analysis_{stamp}"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "failures.jsonl", "w", encoding="utf-8") as f:
        for lab in labels:
            for rec in by_run[lab]:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"\nSaved to {out.relative_to(PROJECT_ROOT) / 'failures.jsonl'}")


if __name__ == "__main__":
    main()
