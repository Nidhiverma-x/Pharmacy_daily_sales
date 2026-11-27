import pandas as pd
import numpy as np
import mlflow

from pathlib import Path
from sklearn.metrics import mean_absolute_error

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

TRAIN_PATH = BASE_DIR / "data" / "cleaned" / "train.csv"
LATER_PATH = BASE_DIR / "data" / "cleaned" / "later.csv"

# Load datasets
train = pd.read_csv(TRAIN_PATH)
later = pd.read_csv(LATER_PATH)

# Extract date features
for df in [train, later]:
    df["date"] = pd.to_datetime(df["date"])
    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    df["day"] = df["date"].dt.day

# Numerical features for PSI
numeric_features = [
    "flu_cases_reported",
    "temp_c",
    "nearby_clinics",
    "discount_pct",
    "stock_lines",
    "distance_to_hospital_km"
]


# Calculate Population Stability Index
def calculate_psi(expected, actual, bins=10):
    expected = expected.dropna().to_numpy()
    actual = actual.dropna().to_numpy()

    if len(expected) == 0 or len(actual) == 0:
        return 0.0

    # Create quantile-based bins using training data
    breakpoints = np.unique(
        np.percentile(expected, np.linspace(0, 100, bins + 1))
    )

    # Include values below and above the training range
    edges = np.concatenate(([-np.inf], breakpoints[1:-1], [np.inf]))

    expected_counts = np.histogram(expected, bins=edges)[0]
    actual_counts = np.histogram(actual, bins=edges)[0]

    # Add a small value to avoid division by zero
    epsilon = 0.0001

    expected_pct = (expected_counts + epsilon) / (
        expected_counts.sum() + epsilon * len(expected_counts)
    )

    actual_pct = (actual_counts + epsilon) / (
        actual_counts.sum() + epsilon * len(actual_counts)
    )

    psi = np.sum(
        (actual_pct - expected_pct)
        * np.log(actual_pct / expected_pct)
    )

    return float(psi)


# Calculate PSI for every numerical feature
print("\n========== DATA DRIFT ANALYSIS ==========")

psi_results = {}

for feature in numeric_features:

    psi = calculate_psi(
        train[feature],
        later[feature]
    )

    psi_results[feature] = psi

    print(f"{feature}: {psi:.4f}")

most_drifted = max(psi_results, key=psi_results.get)

print("\nMost drifted feature:", most_drifted)
print("Highest PSI:", psi_results[most_drifted])


# Load registered Model v1
model = mlflow.sklearn.load_model(
    "models:/MP015_Pharmacy_Sales_Model/1"
)

# Prepare later dataset features
X_later = later.drop(
    columns=["units_sold", "record_id", "date"]
)

y_later = later["units_sold"]

# Predict sales
predictions = model.predict(X_later)

later["prediction"] = predictions

# Calculate MAE separately for each locality
print("\n========== MAE BY LOCALITY ==========")

mae_by_group = {}

for locality, group in later.groupby("locality"):

    mae = mean_absolute_error(
        group["units_sold"],
        group["prediction"]
    )

    mae_by_group[locality] = mae

    print(f"{locality}: {mae:.4f}")

worst_group = max(mae_by_group, key=mae_by_group.get)

print("\nWorst-served locality:", worst_group)

print("\nMonitoring completed!")

