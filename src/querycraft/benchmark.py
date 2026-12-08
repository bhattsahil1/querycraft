"""Load BIRD dev questions and the fixed train/dev/test splits."""

from __future__ import annotations

import json
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from querycraft.config import PROJECT_ROOT, load_settings

SPLITS_DIR = PROJECT_ROOT / "eval" / "splits"
SPLIT_NAMES = ("train", "dev", "test")


@dataclass(frozen=True)
class Example:
    question_id: int
    db_id: str
    question: str
    evidence: str  # BIRD's external-knowledge hint; may be empty
    gold_sql: str
    difficulty: str  # simple | moderate | challenging
    db_path: Path


def bird_dev_dir() -> Path:
    return load_settings().data_dir / "bird" / "dev"


def load_bird_dev(root: Path | None = None) -> list[Example]:
    root = root or bird_dev_dir()
    if not (root / "dev.json").exists():
        raise FileNotFoundError(
            f"{root / 'dev.json'} not found. Run: uv run python scripts/download_bird.py"
        )
    with open(root / "dev.json", encoding="utf-8") as f:
        raw = json.load(f)
    return [
        Example(
            question_id=r["question_id"],
            db_id=r["db_id"],
            question=r["question"],
            evidence=r.get("evidence", "") or "",
            gold_sql=r["SQL"],
            difficulty=r["difficulty"],
            db_path=root / "dev_databases" / r["db_id"] / f"{r['db_id']}.sqlite",
        )
        for r in raw
    ]


def make_splits(
    examples: list[Example], *, n_test: int = 500, n_dev: int = 100, seed: int = 42
) -> dict[str, list[int]]:
    """Stratified (by db_id and difficulty) split into disjoint train/dev/test ID lists.

    Each stratum is shuffled, then the stratified order is dealt round-robin so every
    prefix of the ordering has roughly the overall db/difficulty mix.
    """
    rng = random.Random(seed)
    strata: dict[tuple[str, str], list[int]] = defaultdict(list)
    for ex in examples:
        strata[(ex.db_id, ex.difficulty)].append(ex.question_id)
    for ids in strata.values():
        rng.shuffle(ids)

    # Interleave strata proportionally: sort by fractional position within its stratum.
    keyed = [
        ((i + rng.random()) / len(ids), qid)
        for ids in strata.values()
        for i, qid in enumerate(ids)
    ]
    ordered = [qid for _, qid in sorted(keyed)]

    test = ordered[:n_test]
    dev = ordered[n_test : n_test + n_dev]
    train = ordered[n_test + n_dev :]
    return {"train": sorted(train), "dev": sorted(dev), "test": sorted(test)}


def load_split(name: str, examples: list[Example] | None = None) -> list[Example]:
    if name not in SPLIT_NAMES:
        raise ValueError(f"Unknown split {name!r}; expected one of {SPLIT_NAMES}")
    with open(SPLITS_DIR / f"{name}.json", encoding="utf-8") as f:
        ids = set(json.load(f))
    examples = examples if examples is not None else load_bird_dev()
    return [ex for ex in examples if ex.question_id in ids]
