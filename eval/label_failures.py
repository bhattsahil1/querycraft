"""M3 step 3: label failure causes with an LLM, and measure it against the hand labels.

Usage:
    uv run python eval/label_failures.py results/analysis_<ts>/failures.jsonl --sample-only
    uv run python eval/label_failures.py results/analysis_<ts>/failures.jsonl

--sample-only labels just the hand-labelled cases (to measure agreement cheaply first).
Writes results/labels_<timestamp>_<model>/llm_labels.jsonl and summary.json.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from querycraft.analysis import CAUSES
from querycraft.benchmark import load_split
from querycraft.config import PROJECT_ROOT, load_settings
from querycraft.labeler import (LABELER_VERSION, cohen_kappa, default_max_tokens, label_failure,
                                labeler_fingerprint)
from querycraft.llm import split_model

HAND_LABELS = PROJECT_ROOT / "eval" / "labels" / "hand_labels.jsonl"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("failures", type=Path)
    p.add_argument("--model", default=load_settings().model_final)
    p.add_argument("--sample-only", action="store_true", help="only the hand-labelled cases")
    p.add_argument("--max-tokens", type=int, help="reply budget (default depends on the model)")
    args = p.parse_args()

    path = args.failures if args.failures.is_absolute() else PROJECT_ROOT / args.failures
    failures = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    hand = {(h["run"], h["question_id"]): h for h in
            map(json.loads, HAND_LABELS.read_text(encoding="utf-8").splitlines())}
    if args.sample_only:
        failures = [f for f in failures if (f["run"], f["question_id"]) in hand]
    db_paths = {e.question_id: str(e.db_path) for e in load_split("dev")}
    provider, name = split_model(args.model)
    model = f"{provider}/{name}"
    max_tokens = args.max_tokens or default_max_tokens(model)

    print(f"labeler {LABELER_VERSION} ({labeler_fingerprint()}) | {model} | "
          f"{len(failures)} failures | max tokens {max_tokens}\n")
    rows = []
    for f in failures:
        lab = label_failure(f, db_paths[f["question_id"]], model, max_tokens=max_tokens)
        h = hand.get((f["run"], f["question_id"]))
        mark = "" if h is None else ("  =" if h["cause"] == lab.cause else f"  hand: {h['cause']}")
        tag = "cache" if lab.llm.cached else f"{lab.llm.latency_s:5.1f}s"
        print(f"q{f['question_id']:<5} {f['label'].split()[1]:18} {str(lab.cause):16} "
              f"hint {str(lab.hint_misapplied):5} {tag:>6}{mark}", flush=True)
        rows.append({"run": f["run"], "question_id": f["question_id"], "symptom": f["symptom"],
                     "cause": lab.cause, "hint_misapplied": lab.hint_misapplied,
                     "reason": lab.reason, "raw_text": lab.raw_text, "llm": asdict(lab.llm)})

    summary: dict = {"n": len(rows), "unparsed": sum(r["cause"] is None for r in rows),
                     "cut_off": sum(r["llm"]["finish_reason"] == "length" for r in rows),
                     "prompt_tokens": sum(r["llm"]["prompt_tokens"] for r in rows),
                     "completion_tokens": sum(r["llm"]["completion_tokens"] for r in rows),
                     "causes": dict(Counter(r["cause"] for r in rows).most_common())}
    paired = [(hand[(r["run"], r["question_id"])], r) for r in rows
              if (r["run"], r["question_id"]) in hand]
    if paired:
        a = [h["cause"] for h, _ in paired]
        b = [r["cause"] or "unparsed" for _, r in paired]
        hint_pairs = [(h["hint_misapplied"], r["hint_misapplied"]) for h, r in paired
                      if h["hint_misapplied"] is not None]
        summary["agreement"] = {
            "n": len(paired),
            "cause_agreement": sum(x == y for x, y in zip(a, b)) / len(paired),
            "cause_kappa": cohen_kappa(a, b),
            "confusions": dict(Counter(f"{x} -> {y}" for x, y in zip(a, b) if x != y)
                               .most_common()),
            "hint_n": len(hint_pairs),
            "hint_agreement": (sum(x == y for x, y in hint_pairs) / len(hint_pairs)
                               if hint_pairs else None),
        }

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out = PROJECT_ROOT / "results" / f"labels_{stamp}_{name.replace(':', '-').replace('/', '_')}"
    out.mkdir(parents=True, exist_ok=True)
    config = {"labeler_version": LABELER_VERSION, "fingerprint": labeler_fingerprint(),
              "model": model, "failures": str(path.relative_to(PROJECT_ROOT)),
              "sample_only": args.sample_only, "max_tokens": max_tokens}
    (out / "summary.json").write_text(json.dumps({"config": config, "summary": summary},
                                                 indent=2), encoding="utf-8")
    with open(out / "llm_labels.jsonl", "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"\nTokens: {summary['prompt_tokens']:,} prompt + {summary['completion_tokens']:,} "
          f"completion | unparsed {summary['unparsed']} | cut off {summary['cut_off']}")
    print(f"Causes: " + ", ".join(f"{k} {v}" for k, v in summary["causes"].items()))
    if "agreement" in summary:
        ag = summary["agreement"]
        print(f"\nAgainst {ag['n']} hand labels: cause agreement {ag['cause_agreement']:.0%}, "
              f"Cohen's kappa {ag['cause_kappa']:.2f}")
        for k, v in ag["confusions"].items():
            print(f"  hand -> llm  {k}: {v}")
        if ag["hint_agreement"] is not None:
            print(f"Hint flag agreement: {ag['hint_agreement']:.0%} of {ag['hint_n']}")
    print(f"\nSaved to {out.relative_to(PROJECT_ROOT)}")
    unknown = set(summary["causes"]) - set(CAUSES) - {None}
    if unknown:
        print(f"WARNING: unknown causes {unknown}")


if __name__ == "__main__":
    main()
