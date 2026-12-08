"""Create the fixed train/dev/test question-ID splits (run once; outputs are committed).

Usage:  uv run python scripts/make_splits.py [--force]
"""

from __future__ import annotations

import argparse
import json
from collections import Counter

from querycraft.benchmark import SPLITS_DIR, load_bird_dev, make_splits


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="overwrite existing split files")
    args = parser.parse_args()

    if (SPLITS_DIR / "test.json").exists() and not args.force:
        raise SystemExit(
            "Splits already exist. Regenerating them would leak test questions into earlier "
            "results; pass --force only if you really mean it."
        )

    examples = load_bird_dev()
    by_id = {ex.question_id: ex for ex in examples}
    splits = make_splits(examples)

    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    for name, ids in splits.items():
        with open(SPLITS_DIR / f"{name}.json", "w", encoding="utf-8") as f:
            json.dump(ids, f)
            f.write("\n")
        diff = Counter(by_id[i].difficulty for i in ids)
        print(f"{name:5} {len(ids):4}  {dict(diff)}  dbs={len({by_id[i].db_id for i in ids})}")


if __name__ == "__main__":
    main()
