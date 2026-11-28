"""Tests for data loading and splitting."""

from pathlib import Path

import pytest

from boq_rate_predictor_v2.data import load_history, split_data, trade_of

REPO_ROOT = Path(__file__).resolve().parents[1]
HISTORY = REPO_ROOT / "data" / "history.csv"


def test_load_history_has_122_items():
    rows = load_history(str(HISTORY))
    assert len(rows) == 122
    for row in rows:
        assert row["description"]
        assert row["unit"] in {"m3", "kg", "m2", "m", "nr"}
        assert row["quantity"] > 0
        assert row["rate"] > 0


def test_trade_of():
    assert trade_of("C01") == "C"
    assert trade_of("FN03") == "FN"
    assert trade_of("S25") == "S"


def test_split_sizes_add_up():
    rows = load_history(str(HISTORY))
    train, val, test = split_data(rows, seed=42)
    assert len(train) == 73
    assert len(val) == 24
    assert len(test) == 25
    assert len(train) + len(val) + len(test) == 122


def test_split_has_no_overlap():
    rows = load_history(str(HISTORY))
    train, val, test = split_data(rows, seed=42)
    train_ids = {r["item_no"] for r in train}
    val_ids = {r["item_no"] for r in val}
    test_ids = {r["item_no"] for r in test}
    assert not train_ids & val_ids
    assert not train_ids & test_ids
    assert not val_ids & test_ids


def test_split_is_stratified_by_trade():
    rows = load_history(str(HISTORY))
    train, val, test = split_data(rows, seed=42)
    for split in (train, val, test):
        trades = {trade_of(r["item_no"]) for r in split}
        assert trades == {"C", "S", "F", "B", "FN", "M"}


def test_split_is_deterministic():
    rows = load_history(str(HISTORY))
    first = split_data(rows, seed=42)
    second = split_data(rows, seed=42)
    for a, b in zip(first, second):
        assert [r["item_no"] for r in a] == [r["item_no"] for r in b]
