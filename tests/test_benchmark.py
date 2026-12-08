import json
from collections import Counter
from pathlib import Path

import pytest

from querycraft.benchmark import SPLITS_DIR, Example, make_splits


def _examples(n=300):
    dbs, diffs = ["a", "b", "c"], ["simple", "simple", "moderate", "challenging"]
    return [
        Example(i, dbs[i % 3], f"q{i}", "", "SELECT 1", diffs[i % 4], Path("x.sqlite"))
        for i in range(n)
    ]


def test_splits_are_disjoint_and_complete():
    exs = _examples()
    s = make_splits(exs, n_test=100, n_dev=30)
    train, dev, test = set(s["train"]), set(s["dev"]), set(s["test"])
    assert len(test) == 100 and len(dev) == 30
    assert not (train & dev) and not (train & test) and not (dev & test)
    assert train | dev | test == {ex.question_id for ex in exs}


def test_splits_are_deterministic_for_a_seed():
    exs = _examples()
    assert make_splits(exs, n_test=100, n_dev=30, seed=1) == make_splits(exs, n_test=100, n_dev=30, seed=1)
    assert make_splits(exs, n_test=100, n_dev=30, seed=1) != make_splits(exs, n_test=100, n_dev=30, seed=2)


def test_splits_preserve_difficulty_mix():
    exs = _examples()
    by_id = {ex.question_id: ex for ex in exs}
    test = make_splits(exs, n_test=100, n_dev=30)["test"]
    mix = Counter(by_id[i].difficulty for i in test)
    assert abs(mix["simple"] - 50) <= 5  # half of all examples are "simple"


@pytest.mark.skipif(not (SPLITS_DIR / "test.json").exists(), reason="splits not generated")
def test_committed_split_files_are_disjoint():
    s = {n: set(json.loads((SPLITS_DIR / f"{n}.json").read_text())) for n in ("train", "dev", "test")}
    assert not (s["train"] & s["dev"]) and not (s["train"] & s["test"]) and not (s["dev"] & s["test"])
    assert len(s["test"]) == 500 and len(s["dev"]) == 100
