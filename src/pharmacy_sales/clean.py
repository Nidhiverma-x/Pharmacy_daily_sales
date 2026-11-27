"""Data cleaning utilities for MP015 Pharmacy Daily Sales."""

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

try:
    from .data_checks import load_params
except ImportError:
    from data_checks import load_params

SHOP_TYPE_ALIASES = {
    "cha.": "chain",
    "hos.": "hospital_store",
    "ind.": "independent",
}
VALID_SHOP_TYPES = ("chain", "hospital_store", "independent")


def compute_file_sha256(file_path: str | Path) -> str:
    """Compute SHA-256 hex digest of a file without modifying it."""
    with open(file_path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def normalize_shop_type(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize messy shop_type strings into the 3 canonical categories."""
    out = df.copy()
    cleaned = (
        out["shop_type"]
        .astype(str)
        .str.strip()
        .str.lower()
        .str.replace(" ", "_", regex=False)
    )
    out["shop_type"] = cleaned.replace(SHOP_TYPE_ALIASES)
    return out


def replace_sentinel_with_median(
    df: pd.DataFrame,
    column: str = "discount_pct",
    sentinel: float = 9999,
    fill_value: float | None = None,
) -> pd.DataFrame:
    """Replace sentinel placeholder values with NaN and impute with median."""
    out = df.copy()
    series = out[column].replace(sentinel, np.nan)
    median_val = float(series.median()) if fill_value is None else float(fill_value)
    out[column] = series.fillna(median_val)
    return out


def fix_stuck_sensor(
    df: pd.DataFrame,
    column: str = "flu_cases_reported",
    start_date: str = "2026-03-04",
    end_date: str = "2026-03-17",
) -> pd.DataFrame:
    """Drop rows from the stuck-sensor window where readings are unreliable."""
    out = df.copy()
    if "date" not in out.columns or column not in out.columns:
        return out
    stuck_mask = (out["date"] >= start_date) & (out["date"] <= end_date)
    return out.loc[~stuck_mask].reset_index(drop=True)


def clean_dataset(
    df: pd.DataFrame,
    cleaning_cfg: dict[str, Any] | None = None,
    is_training: bool = True,
) -> pd.DataFrame:
    """Clean raw pharmacy sales data in memory without altering source files."""
    cfg = cleaning_cfg or {}
    sentinel_col = cfg.get("sentinel_column", "discount_pct")
    sentinel_val = cfg.get("sentinel_value", 9999)
    stuck_col = cfg.get("stuck_column", "flu_cases_reported")
    stuck_start = cfg.get("stuck_start_date", "2026-03-04")
    stuck_end = cfg.get("stuck_end_date", "2026-03-17")

    out = df.drop_duplicates().reset_index(drop=True)
    out = normalize_shop_type(out)
    out = replace_sentinel_with_median(out, column=sentinel_col, sentinel=sentinel_val)
    if is_training:
        out = fix_stuck_sensor(
            out,
            column=stuck_col,
            start_date=stuck_start,
            end_date=stuck_end,
        )
    return out


def load_and_clean_train(params_path: str | Path = "params.yaml") -> pd.DataFrame:
    """Load raw train.csv using params.yaml and return a cleaned DataFrame."""
    params = load_params(params_path)
    raw_df = pd.read_csv(params["data"]["train_path"])
    return clean_dataset(raw_df, cleaning_cfg=params.get("cleaning"), is_training=True)


def main() -> None:
    params = load_params()
    train_path = params["data"]["train_path"]
    raw_sha = compute_file_sha256(train_path)
    raw_df = pd.read_csv(train_path)
    clean_df = clean_dataset(raw_df, cleaning_cfg=params.get("cleaning"), is_training=True)

    print(f"train.csv SHA-256: {raw_sha}")
    print(f"Rows: {len(raw_df)} -> {len(clean_df)} (duplicates remaining: {clean_df.duplicated().sum()})")
    print(f"shop_type levels: {sorted(clean_df['shop_type'].unique().tolist())}")
    print(
        f"discount_pct min/max: {clean_df['discount_pct'].min():.2f} / "
        f"{clean_df['discount_pct'].max():.2f} "
        f"(sentinel count: {(clean_df['discount_pct'] == 9999).sum()})"
    )
    print(
        f"stuck window rows remaining: "
        f"{int(((clean_df['date'] >= '2026-03-04') & (clean_df['date'] <= '2026-03-17')).sum())}"
    )
    print(f"Total NaNs remaining: {int(clean_df.isna().sum().sum())}")


if __name__ == "__main__":
    main()
