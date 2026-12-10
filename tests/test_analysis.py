import pytest

from querycraft.analysis import diagnose
from querycraft.db import QueryResult


def res(columns, rows):
    return QueryResult(columns=list(columns), rows=[tuple(r) for r in rows])


GOLD_NAMES = res(["name"], [("A",), ("B",)])


def symptom(pred, gold):
    return diagnose(pred, gold)["symptom"]


def test_invalid_and_empty():
    assert diagnose(None, GOLD_NAMES) == {"symptom": "invalid_sql", "near_miss": False,
                                          "detail": "no SQL"}
    err = QueryResult(error="no such column: x")
    assert diagnose(err, GOLD_NAMES)["detail"] == "no such column: x"
    assert symptom(res(["name"], []), GOLD_NAMES) == "empty_result"
    assert symptom(res(["m"], [(None,)]), GOLD_NAMES) == "empty_result"


def test_column_order():
    gold = res(["name", "n"], [("A", 1), ("B", 2)])
    d = diagnose(res(["n", "name"], [(1, "A"), (2, "B")]), gold)
    assert d["symptom"] == "column_order" and d["near_miss"]


def test_extra_columns_names_the_extra_one():
    gold = res(["Diagnosis"], [("SLE",)])
    d = diagnose(res(["Diagnosis", "Count"], [("SLE", 42)]), gold)
    assert d == {"symptom": "extra_columns", "near_miss": True, "detail": "extra: Count"}


def test_extra_columns_prefers_full_match_over_first_row():
    # selecting column 0 matches only the first row; column 1 matches everything
    gold = res(["x"], [("A",)])
    pred = res(["a", "b"], [("A", "A"), ("C", "A")])
    assert symptom(pred, gold) == "extra_columns"


def test_missing_limit_same_and_wider_shape():
    gold = res(["name"], [("A",)])
    assert symptom(res(["name"], [("A",), ("B",), ("C",)]), gold) == "missing_limit"
    d = diagnose(res(["name", "score"], [("A", 9), ("B", 7)]), gold)
    assert d["symptom"] == "missing_limit" and "extra columns (score)" in d["detail"]
    # the gold row is in there, but not first: that's a superset, not a missing LIMIT
    assert symptom(res(["name"], [("B",), ("A",)]), gold) == "too_many_rows"


@pytest.mark.parametrize("pred,gold,expected", [
    (0, 0.4285, "integer_division"),        # SQLite: 3 / 7 = 0
    (42.85, 0.4285, "scale_x100"),          # percent vs fraction
    (0.4285, 42.85, "scale_x100"),
    (0.43, 0.4285, "numeric_close"),        # rounded
    (5, 9, None),                           # just different
])
def test_numeric_single_values(pred, gold, expected):
    s = symptom(res(["v"], [(pred,)]), res(["v"], [(gold,)]))
    assert s == (expected or "disjoint")


def test_integer_result_against_integer_gold_is_not_integer_division():
    assert symptom(res(["v"], [(3,)]), res(["v"], [(3.0 + 1,)])) == "disjoint"


def test_missing_columns():
    gold = res(["id", "name"], [(1, "A"), (2, "B")])
    d = diagnose(res(["name"], [("A",), ("B",)]), gold)
    assert d["symptom"] == "missing_columns" and d["detail"] == "missing: id"
    assert not d["near_miss"]


def test_row_set_relations():
    gold = res(["name"], [("A",), ("B",), ("C",)])
    assert symptom(res(["name"], [("A",), ("B",), ("C",), ("D",)]), gold) == "too_many_rows"
    assert symptom(res(["name"], [("A",), ("B",)]), gold) == "too_few_rows"
    assert symptom(res(["name"], [("A",), ("Z",)]), gold) == "partial_overlap"
    assert symptom(res(["name"], [("Y",), ("Z",)]), gold) == "disjoint"


def test_different_columns_when_no_selection_fixes_it():
    gold = res(["a", "b"], [(1, 2)])
    assert symptom(res(["x"], [(7,)]), gold) == "different_columns"


# --- stratified sample and causes -----------------------------------------------------

from querycraft.analysis import CAUSES, stratified_sample  # noqa: E402


def _records():
    syms = ["disjoint"] * 20 + ["invalid_sql"] * 6 + ["extra_columns"] * 3 + ["column_order"]
    return [{"run": "r", "question_id": i, "symptom": s} for i, s in enumerate(syms)]


def test_sample_is_proportional_covers_rare_symptoms_and_is_exact():
    picked = stratified_sample(_records(), 10)
    counts = {}
    for r in picked:
        counts[r["symptom"]] = counts.get(r["symptom"], 0) + 1
    assert len(picked) == 10
    assert counts["column_order"] == 1  # a 1-in-30 symptom still gets one slot
    assert counts["disjoint"] > counts["invalid_sql"] > 0
    assert len({r["question_id"] for r in picked}) == 10  # no duplicates


def test_sample_is_reproducible_and_seed_dependent():
    a = [r["question_id"] for r in stratified_sample(_records(), 10, seed=42)]
    assert a == [r["question_id"] for r in stratified_sample(_records(), 10, seed=42)]
    assert a != [r["question_id"] for r in stratified_sample(_records(), 10, seed=7)]


def test_hand_labels_use_known_causes_and_match_the_sample():
    import json
    from querycraft.config import PROJECT_ROOT
    labels_dir = PROJECT_ROOT / "eval" / "labels"
    labels = [json.loads(x) for x in
              (labels_dir / "hand_labels.jsonl").read_text(encoding="utf-8").splitlines()]
    sample = json.loads((labels_dir / "sample.json").read_text(encoding="utf-8"))["items"]
    assert {(x["run"], x["question_id"]) for x in labels} == \
        {(x["run"], x["question_id"]) for x in sample}
    assert all(x["cause"] in CAUSES and x["reason"] for x in labels)
