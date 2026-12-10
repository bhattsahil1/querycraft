"""Compare two annotators' failure labels (hand vs LLM) and list every disagreement.

Usage:
    uv run python eval/compare_labels.py results/labels_<ts>_<model>/llm_labels.jsonl \
        eval/labels/hand_labels.jsonl eval/labels/hand_labels_rest.jsonl

Prints overall and per-model agreement, Cohen's kappa for the cause and the hint flag,
the most common confusions, and writes results/<llm folder>/disagreements.md with both
reasons side by side, for adjudication.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from querycraft.labeler import cohen_kappa


def load(path: Path) -> dict[tuple[str, int], dict]:
    recs = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return {(r["run"], r["question_id"]): r for r in recs}


def model_of(run: str) -> str:
    return "7B" if "7b" in run else "3B" if "3b" in run else run


def hint_str(v) -> str:
    return "n/a" if v is None else "yes" if v else "no"


def report(name: str, keys: list, hand: dict, llm: dict) -> None:
    a = [hand[k]["cause"] for k in keys]
    b = [llm[k]["cause"] for k in keys]
    agree = sum(x == y for x, y in zip(a, b))
    ha = [hint_str(hand[k]["hint_misapplied"]) for k in keys]
    hb = [hint_str(llm[k]["hint_misapplied"]) for k in keys]
    hagree = sum(x == y for x, y in zip(ha, hb))
    print(f"{name:<8} n={len(keys):<3} cause agree {agree}/{len(keys)} ({agree / len(keys):.0%}), "
          f"kappa {cohen_kappa(a, b):.2f} | hint agree {hagree}/{len(keys)} "
          f"({hagree / len(keys):.0%}), kappa {cohen_kappa(ha, hb):.2f}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("llm_labels", type=Path)
    p.add_argument("hand_labels", type=Path, nargs="+")
    args = p.parse_args()

    llm = load(args.llm_labels)
    hand: dict = {}
    for f in args.hand_labels:
        hand.update(load(f))
    keys = sorted(set(hand) & set(llm), key=lambda k: (model_of(k[0]), k[1]))
    missing = set(hand) ^ set(llm)
    print(f"{len(keys)} cases labelled by both" + (f"; {len(missing)} labelled by only one" if missing else ""))
    unparsed = [k for k in keys if llm[k]["cause"] is None]
    if unparsed:
        print(f"{len(unparsed)} LLM labels unparsed; excluded")
        keys = [k for k in keys if k not in unparsed]

    report("all", keys, hand, llm)
    for m in ("3B", "7B"):
        report(m, [k for k in keys if model_of(k[0]) == m], hand, llm)

    pairs = Counter((hand[k]["cause"], llm[k]["cause"]) for k in keys if hand[k]["cause"] != llm[k]["cause"])
    print("\nconfusions (hand -> llm):")
    for (h, l), n in pairs.most_common():
        print(f"  {n:>2}  {h:<16} -> {l}")

    print("\nmarginals:      hand   llm")
    hc, lc = Counter(hand[k]["cause"] for k in keys), Counter(llm[k]["cause"] for k in keys)
    for c in sorted(set(hc) | set(lc), key=lambda c: -hc[c]):
        print(f"  {c:<16} {hc[c]:>3}  {lc[c]:>4}")

    lines = ["# Disagreements (hand vs LLM)", ""]
    for k in keys:
        h, l = hand[k], llm[k]
        cause_diff = h["cause"] != l["cause"]
        hint_diff = hint_str(h["hint_misapplied"]) != hint_str(l["hint_misapplied"])
        if not (cause_diff or hint_diff):
            continue
        tag = " / ".join(t for t, on in (("cause", cause_diff), ("hint", hint_diff)) if on)
        lines += [
            f"## q{k[1]} {model_of(k[0])} [{tag}]",
            f"- HAND: {h['cause']} ({h['confidence']}), hint {hint_str(h['hint_misapplied'])}: {h['reason']}",
            f"- LLM:  {l['cause']}, hint {hint_str(l['hint_misapplied'])}: {l['reason']}",
            "",
        ]
    out = args.llm_labels.parent / "disagreements.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
