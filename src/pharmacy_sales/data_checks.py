"""Programmatic checks for the seven data quality issues in train.csv."""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

FEATURE_COLS = [
    "flu_cases_reported",
    "temp_c",
    "nearby_clinics",
    "discount_pct",
    "stock_lines",
    "distance_to_hospital_km",
    "shop_type",
    "locality",
]
NUMERIC_FEATURE_COLS = [
    "flu_cases_reported",
    "temp_c",
    "nearby_clinics",
    "discount_pct",
    "stock_lines",
    "distance_to_hospital_km",
]
KNOWN_CONVERSION_FACTORS = (10, 12, 60, 100, 1000)


def load_params(params_path: str | Path = "params.yaml") -> dict[str, Any]:
    """Load project configuration from params.yaml."""
    with open(params_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def check_leaking_column(
    train_df: pd.DataFrame,
    holdout_df: pd.DataFrame,
    target_col: str = "units_sold",
) -> dict[str, Any]:
    """Detect any non-target column in train missing from holdout."""
    extra_cols = sorted(set(train_df.columns) - set(holdout_df.columns) - {target_col})
    if extra_cols:
        return {"present": True, "column": extra_cols[0]}
    return {"present": False, "column": None}


def check_unit_mixup(
    train_df: pd.DataFrame,
    group_col: str = "locality",
    numeric_cols: list[str] | None = None,
) -> dict[str, Any]:
    """Detect a locality group recording a numeric feature in a scaled unit."""
    cols = numeric_cols or NUMERIC_FEATURE_COLS
    for col in cols:
        medians = train_df.groupby(group_col)[col].median()
        if len(medians) < 2:
            continue
        overall_ref = medians.median()
        if overall_ref == 0:
            continue
        for group_val, group_med in medians.items():
            other_med = medians.drop(index=group_val).median()
            if other_med == 0:
                continue
            ratio = max(group_med / other_med, other_med / group_med)
            for factor in KNOWN_CONVERSION_FACTORS:
                if abs(ratio - factor) / factor < 0.25:
                    return {
                        "present": True,
                        "column": col,
                        "group_value": str(group_val),
                        "factor": int(factor),
                    }
    return {"present": False, "column": None, "group_value": None, "factor": None}


def check_sentinel_value(
    train_df: pd.DataFrame,
    later_df: pd.DataFrame,
    numeric_cols: list[str] | None = None,
) -> dict[str, Any]:
    """Detect an impossible placeholder number repeated far outside clean range."""
    cols = numeric_cols or NUMERIC_FEATURE_COLS
    candidates = (-9999, -999, -99, -1, 999, 9999, 99999)
    for col in cols:
        clean_min = later_df[col].min()
        clean_max = later_df[col].max()
        for val in candidates:
            if val < clean_min or val > clean_max:
                count = int((train_df[col] == val).sum())
                if count >= 5:
                    sentinel = int(val) if float(val).is_integer() else float(val)
                    return {
                        "present": True,
                        "column": col,
                        "value": sentinel,
                        "count": count,
                    }
    return {"present": False, "column": None, "value": None, "count": None}


def check_duplicate_rows(train_df: pd.DataFrame) -> dict[str, Any]:
    """Count extra duplicate rows that should be removed."""
    dup_count = int(train_df.duplicated().sum())
    if dup_count > 0:
        return {"present": True, "count": dup_count}
    return {"present": False, "count": None}


def check_stuck_sensor(
    train_df: pd.DataFrame,
    date_col: str = "date",
    numeric_cols: list[str] | None = None,
    min_consecutive_days: int = 5,
) -> dict[str, Any]:
    """Detect a numeric column stuck at one constant value across consecutive days."""
    cols = numeric_cols or NUMERIC_FEATURE_COLS
    sorted_df = train_df.sort_values(date_col).reset_index(drop=True)
    for col in cols:
        series = sorted_df[col]
        run_ids = (series != series.shift()).cumsum()
        runs = sorted_df.groupby(run_ids).agg(
            start_date=(date_col, "first"),
            end_date=(date_col, "last"),
            n_days=(date_col, "nunique"),
            n_rows=(col, "size"),
        )
        stuck = runs[runs["n_days"] >= min_consecutive_days].sort_values(
            "n_rows", ascending=False
        )
        if not stuck.empty:
            top = stuck.iloc[0]
            return {
                "present": True,
                "column": col,
                "start_date": str(top["start_date"]),
                "end_date": str(top["end_date"]),
            }
    return {"present": False, "column": None, "start_date": None, "end_date": None}


def check_target_typos(
    train_df: pd.DataFrame,
    target_col: str = "units_sold",
) -> dict[str, Any]:
    """Detect isolated ~10x target outliers above a clear gap."""
    values = np.sort(train_df[target_col].dropna().to_numpy())
    if len(values) < 10:
        return {"present": False, "count": None}
    median_val = float(np.median(values))
    diffs = np.diff(values)
    # A 10x typo cluster sits well above 3x median with a wide gap below it
    gap_idx = int(np.argmax(diffs))
    if diffs[gap_idx] > median_val and values[gap_idx + 1] > 4 * median_val:
        count = int(len(values) - (gap_idx + 1))
        return {"present": True, "count": count}
    return {"present": False, "count": None}


def check_spelling_variants(
    train_df: pd.DataFrame,
    later_df: pd.DataFrame,
    text_cols: list[str] | None = None,
) -> dict[str, Any]:
    """Detect a categorical column with messy variants compared to clean later data."""
    cols = text_cols or ["shop_type", "locality"]
    for col in cols:
        train_levels = set(train_df[col].dropna().unique())
        clean_levels = set(later_df[col].dropna().unique())
        if train_levels != clean_levels:
            return {
                "present": True,
                "column": col,
                "true_levels": int(len(clean_levels)),
            }
    return {"present": False, "column": None, "true_levels": None}


def run_all_checks(
    train_df: pd.DataFrame,
    later_df: pd.DataFrame,
    holdout_df: pd.DataFrame,
) -> dict[str, dict[str, Any]]:
    """Run all seven data quality checks and return findings structure."""
    return {
        "leaking_column": check_leaking_column(train_df, holdout_df),
        "unit_mixup": check_unit_mixup(train_df),
        "sentinel_value": check_sentinel_value(train_df, later_df),
        "duplicate_rows": check_duplicate_rows(train_df),
        "stuck_sensor": check_stuck_sensor(train_df),
        "target_typos": check_target_typos(train_df),
        "spelling_variants": check_spelling_variants(train_df, later_df),
    }


def main() -> None:
    params = load_params()
    train_df = pd.read_csv(params["data"]["train_path"])
    later_df = pd.read_csv(params["data"]["later_path"])
    holdout_df = pd.read_csv(params["data"]["holdout_path"])

    issues = run_all_checks(train_df, later_df, holdout_df)
    print("=== Data Quality Checks (train.csv) ===")
    for name, details in issues.items():
        print(f"{name}: {details}")


if __name__ == "__main__":
    main()
