import pandas as pd
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "G023_MP015" / "data"

# Load datasets
train = pd.read_csv(DATA_DIR / "train.csv")
later = pd.read_csv(DATA_DIR / "later.csv")
holdout = pd.read_csv(DATA_DIR / "holdout_features.csv")

print("\n========== DATASET INFORMATION ==========")

print("Training dataset shape:", train.shape)
print("Later dataset shape:", later.shape)
print("Holdout dataset shape:", holdout.shape)

print("\nTraining columns:")
print(train.columns.tolist())

print("\n========== DATA QUALITY CHECKS ==========")

# 1. Duplicate rows
print("\n1. Duplicate rows:")
print(train.duplicated().sum())

# 2. Sentinel values
print("\n2. Sentinel values in discount_pct:")
print(train["discount_pct"].value_counts().head(10))

# 3. Category spelling variations
print("\n3. Shop type values:")
print(train["shop_type"].value_counts())

print("\nClean shop type values in later dataset:")
print(later["shop_type"].value_counts())

# 4. Target distribution
print("\n4. Units sold statistics:")
print(train["units_sold"].describe())

print("\nLargest target values:")
print(train["units_sold"].nlargest(30).tolist())

# 5. Check columns missing from holdout
print("\n5. Columns missing from holdout:")
print(set(train.columns) - set(holdout.columns))

# 6. Group-wise numerical statistics
print("\n6. Statistics by locality (excluding sentinel 9999):")

clean_train = train[train["discount_pct"] != 9999]

numeric_columns = [
    "flu_cases_reported",
    "temp_c",
    "nearby_clinics",
    "discount_pct",
    "stock_lines",
    "distance_to_hospital_km",
    "units_sold"
]

print(clean_train.groupby("locality")[numeric_columns].agg(
    ["min", "mean", "max"]
).round(2))
# 7. Stuck sensor detection
print("\n7. Checking for stuck sensor:")

sensor_data = (
    train.sort_values("date")
    .drop_duplicates(subset=["date"])
    [["date", "flu_cases_reported"]]
    .reset_index(drop=True)
)

sensor_data["run_id"] = (
    sensor_data["flu_cases_reported"]
    != sensor_data["flu_cases_reported"].shift()
).cumsum()

runs = (
    sensor_data.groupby(["run_id", "flu_cases_reported"])
    .agg(
        start_date=("date", "first"),
        end_date=("date", "last"),
        number_of_days=("date", "count")
    )
    .reset_index()
)

print("\nLongest repeated readings:")
print(runs.sort_values("number_of_days", ascending=False).head(10).to_string(index=False))
# 8. Target typo detection
print("\n8. Checking target typos:")

sorted_targets = sorted(train["units_sold"].unique())

gaps = []

for i in range(1, len(sorted_targets)):
    gap = sorted_targets[i] - sorted_targets[i - 1]
    gaps.append((sorted_targets[i - 1], sorted_targets[i], gap))

gaps = sorted(gaps, key=lambda x: x[2], reverse=True)

print("\nLargest gaps between target values:")
for previous, current, gap in gaps[:15]:
    print(previous, "to", current, "| Gap:", gap)
    # 9. Unit mix-up investigation
print("\n9. Unit mix-up investigation:")

features = [
    "flu_cases_reported",
    "temp_c",
    "nearby_clinics",
    "discount_pct",
    "stock_lines",
    "distance_to_hospital_km"
]

unit_data = train[train["discount_pct"] != 9999]

for feature in features:
    print("\nFeature:", feature)
    print(
        unit_data.groupby("locality")[feature]
        .agg(["min", "mean", "median", "max"])
        .round(2)
    )
print("\n========== ANALYSIS COMPLETED ==========")