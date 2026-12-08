"""Compare two eval runs question by question (paired McNemar test).

Usage:
    uv run python eval/compare_runs.py results/<run A> results/<run B>
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from querycraft.compare import load_predictions, paired_compare


def label(run_dir: Path) -> str:
    cfg = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))["config"]
    ev = "" if cfg["use_evidence"] else ", no evidence"
    return f"{cfg['method']} | {cfg['model']} | prompt {cfg['prompt_version']}{ev}"


def main() -> None:
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    dir_a, dir_b = Path(sys.argv[1]), Path(sys.argv[2])
    r = paired_compare(load_predictions(dir_a), load_predictions(dir_b))
    la, lb = label(dir_a), label(dir_b)

    print(f"A: {la}\nB: {lb}\n")
    print(f"Questions in both runs: {r['n']}")
    print(f"Accuracy  A {r['acc_a']:.1%}   B {r['acc_b']:.1%}   "
          f"difference {r['acc_b'] - r['acc_a']:+.1%} (B - A)\n")
    print(f"                 B right   B wrong")
    print(f"   A right      {r['both_right']:7}   {r['only_a']:7}")
    print(f"   A wrong      {r['only_b']:7}   {r['both_wrong']:7}\n")
    p = r["p_value"]
    verdict = ("difference is statistically significant (p < 0.05)" if p < 0.05
               else "difference is NOT statistically significant: could be noise")
    print(f"McNemar exact p = {p:.3f}  ->  {verdict}")
    print(f"\nOnly A right: {r['only_a_ids']}\nOnly B right: {r['only_b_ids']}")


if __name__ == "__main__":
    main()
