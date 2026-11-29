import pandas as pd

from src.pharmacy_sales.data_checks import (
    check_leaking_column,
    check_unit_mixup,
    check_sentinel_value,
    check_duplicate_rows,
    check_stuck_sensor,
    check_target_typos,
    check_spelling_variants,
)


def test_detects_leaking_column():
    train = pd.DataFrame({
        "date": ["2026-01-01"],
        "units_sold": [100],
        "extra_feature": [5],
    })
    holdout = pd.DataFrame({"date": ["2026-01-02"]})

    result = check_leaking_column(train, holdout)

    assert result["present"] is True
    assert result["column"] == "extra_feature"


def test_detects_unit_mixup():
    train = pd.DataFrame({
        "locality": ["A", "A", "B", "B"],
        "feature": [10, 10, 100, 100],
    })

    result = check_unit_mixup(train, numeric_cols=["feature"])

    assert result["present"] is True
    assert result["column"] == "feature"
    assert result["factor"] == 10


def test_detects_sentinel_value():
    train = pd.DataFrame({"feature": [10, 12, 9999, 9999, 9999, 9999, 9999]})
    later = pd.DataFrame({"feature": [10, 11, 12, 13, 14]})

    result = check_sentinel_value(
        train, later, numeric_cols=["feature"]
    )

    assert result["present"] is True
    assert result["value"] == 9999
    assert result["count"] == 5


def test_detects_duplicate_rows():
    train = pd.DataFrame({
        "feature": [10, 20, 20],
        "category": ["A", "B", "B"],
    })

    result = check_duplicate_rows(train)

    assert result["present"] is True
    assert result["count"] == 1


def test_detects_stuck_sensor():
    train = pd.DataFrame({
        "date": pd.date_range("2026-01-01", periods=5),
        "sensor": [50, 50, 50, 50, 50],
    })

    result = check_stuck_sensor(
        train, numeric_cols=["sensor"], min_consecutive_days=5
    )

    assert result["present"] is True
    assert result["column"] == "sensor"


def test_detects_target_typos():
    train = pd.DataFrame({
        "units_sold": [10, 11, 12, 13, 14, 15, 16, 17, 18, 1000]
    })

    result = check_target_typos(train)

    assert result["present"] is True
    assert result["count"] == 1


def test_detects_spelling_variants():
    train = pd.DataFrame({"shop_type": ["independent", "Independant"]})
    later = pd.DataFrame({"shop_type": ["independent"]})

    result = check_spelling_variants(
        train, later, text_cols=["shop_type"]
    )

    assert result["present"] is True
    assert result["column"] == "shop_type"
    assert result["true_levels"] == 1
