"""Measure the critic as a classifier, on answers whose correctness we already know.

Takes a finished eval run (results/<run>/predictions.jsonl), shows each final query that
ran and returned rows to the critic, and compares the critic's verdict with the benchmark
label. Reports the confusion matrix, precision, recall and false-alarm rate.

Usage:
    uv run python eval/eval_critic.py results/<run> --critic-model qwen2.5-coder:3b
    uv run python eval/eval_critic.py results/<run> --critic-model qwen2.5-coder:7b --limit 20

Writes results/critic_<timestamp>_<critic model>__<run>/summary.json and critiques.jsonl.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from querycraft.agent.critic import (CRITIC_VERSION, confusion, critic_fingerprint, critique)
from querycraft.benchmark import load_split
from querycraft.config import PROJECT_ROOT, load_settings
from querycraft.evaluate import wilson_ci
from querycraft.llm import split_model


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_dir", type=Path, help="a results/<run> folder to judge")
    p.add_argument("--critic-model", default=load_settings().model_dev)
    p.add_argument("--limit", type=int, help="only the first N judged answers")
    args = p.parse_args()

    run_dir = args.run_dir if args.run_dir.is_absolute() else PROJECT_ROOT / args.run_dir
    run_config = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))["config"]
    records = [json.loads(line) for line in
               (run_dir / "predictions.jsonl").read_text(encoding="utf-8").splitlines()]
    examples = {e.question_id: e for e in load_split(run_config["split"])}
    provider, name = split_model(args.critic_model)
    model = f"{provider}/{name}"
    sql_timeout = load_settings().sql_timeout_s

    print(f"critic {CRITIC_VERSION} ({critic_fingerprint()}) | {model} | judging "
          f"{run_dir.name}\n")
    rows, skipped = [], {"no_rows_or_error": 0}
    for rec in sorted(records, key=lambda r: r["question_id"]):
        if args.limit and len(rows) >= args.limit:
            break
        if not rec.get("pred_sql"):
            skipped["no_rows_or_error"] += 1
            continue
        ex = examples[rec["question_id"]]
        c = critique(ex, rec["pred_sql"], model, use_evidence=run_config["use_evidence"],
                     timeout_s=sql_timeout)
        if c.llm is None:  # failed or empty: the agent's own feedback handles these
            skipped["no_rows_or_error"] += 1
            continue
        actually = "right" if rec["correct"] else "wrong"
        verdict = c.verdict or "unparsed"
        good = (verdict == "wrong") != rec["correct"]
        tag = "cache" if c.llm.cached else f"{c.llm.latency_s:5.1f}s"
        print(f"q{rec['question_id']:<5} answer {actually:5}  critic says {verdict:8} "
              f"{'ok  ' if good else 'MISS'} {tag:>6}  {c.problem[:90]}", flush=True)
        rows.append({"question_id": rec["question_id"], "difficulty": rec["difficulty"],
                     "question": rec["question"], "sql": rec["pred_sql"],
                     "actually_correct": rec["correct"], "verdict": c.verdict,
                     "problem": c.problem, "result_text": c.result_text,
                     "raw_text": c.raw_text, "llm": asdict(c.llm)})

    m = confusion([(r["actually_correct"], r["verdict"] == "wrong") for r in rows])
    n_right = m["tn"] + m["fp"]
    n_wrong = m["tp"] + m["fn"]
    latencies = [r["llm"]["latency_s"] for r in rows]
    summary = {
        **m,
        "n_judged": len(rows),
        "n_answers_right": n_right,
        "n_answers_wrong": n_wrong,
        "precision_ci95": wilson_ci(m["tp"], m["tp"] + m["fp"]),
        "recall_ci95": wilson_ci(m["tp"], n_wrong),
        "false_alarm_ci95": wilson_ci(m["fp"], n_right),
        "unparsed": sum(r["verdict"] is None for r in rows),
        "skipped": skipped,
        "latency_mean_s": sum(latencies) / len(latencies) if latencies else 0.0,
        "prompt_tokens": sum(r["llm"]["prompt_tokens"] for r in rows),
        "completion_tokens": sum(r["llm"]["completion_tokens"] for r in rows),
    }
    config = {"critic_version": CRITIC_VERSION, "critic_fingerprint": critic_fingerprint(),
              "critic_model": model, "judged_run": run_dir.name, "limit": args.limit}

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out = PROJECT_ROOT / "results" / f"critic_{stamp}_{name.replace(':', '-')}__{run_dir.name}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps({"config": config, "summary": summary},
                                                 indent=2), encoding="utf-8")
    with open(out / "critiques.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    pct = lambda ci: f"{ci[0]:.0%}-{ci[1]:.0%}"  # noqa: E731
    print(f"\nJudged {len(rows)} answers that returned rows ({n_right} right, {n_wrong} wrong); "
          f"skipped {skipped['no_rows_or_error']} (error, empty or no SQL)\n")
    print("                     critic: WRONG   critic: CORRECT")
    print(f"  answer wrong        {m['tp']:>6} (catch) {m['fn']:>6} (miss)")
    print(f"  answer right        {m['fp']:>6} (alarm) {m['tn']:>6} (ok)\n")
    print(f"Precision     {m['precision']:6.1%}  (CI {pct(summary['precision_ci95'])})  "
          "when it says WRONG, how often it is")
    print(f"Recall        {m['recall']:6.1%}  (CI {pct(summary['recall_ci95'])})  "
          "share of wrong answers it catches")
    print(f"False alarms  {m['false_alarm_rate']:6.1%}  (CI {pct(summary['false_alarm_ci95'])})  "
          "share of right answers it flags")
    print(f"Unparsed verdicts: {summary['unparsed']}   mean latency {summary['latency_mean_s']:.1f}s")
    print(f"\nSaved to {out.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
