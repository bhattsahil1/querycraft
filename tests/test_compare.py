import pytest

from querycraft.compare import mcnemar_exact, paired_compare


def runs(pairs):
    """pairs: list of (a_correct, b_correct) -> two {qid: record} dicts."""
    a = {i: {"correct": x} for i, (x, _) in enumerate(pairs)}
    b = {i: {"correct": y} for i, (_, y) in enumerate(pairs)}
    return a, b


def test_mcnemar_known_values():
    assert mcnemar_exact(0, 0) == 1.0
    assert mcnemar_exact(5, 5) == 1.0
    assert mcnemar_exact(0, 6) == pytest.approx(0.03125)  # 2 * (1/64)
    assert mcnemar_exact(2, 10) == pytest.approx(0.0386, abs=1e-4)
    assert mcnemar_exact(10, 2) == mcnemar_exact(2, 10)  # symmetric


def test_paired_counts():
    a, b = runs([(1, 1), (1, 0), (0, 1), (0, 1), (0, 0)])
    r = paired_compare(a, b)
    assert (r["both_right"], r["only_a"], r["only_b"], r["both_wrong"]) == (1, 1, 2, 1)
    assert r["acc_a"] == pytest.approx(0.4) and r["acc_b"] == pytest.approx(0.6)
    assert r["only_a_ids"] == [1] and r["only_b_ids"] == [2, 3]


def test_only_shared_questions_are_compared():
    a = {1: {"correct": True}, 2: {"correct": False}}
    b = {2: {"correct": True}, 3: {"correct": True}}
    assert paired_compare(a, b)["n"] == 1


def test_no_overlap_is_an_error():
    with pytest.raises(ValueError):
        paired_compare({1: {"correct": True}}, {2: {"correct": True}})


def test_same_accuracy_can_hide_many_disagreements():
    # Both 50%, but they get different halves right: identical scores, very different models.
    a, b = runs([(1, 0)] * 10 + [(0, 1)] * 10)
    r = paired_compare(a, b)
    assert r["acc_a"] == r["acc_b"] == 0.5
    assert r["only_a"] == r["only_b"] == 10 and r["p_value"] == 1.0
