import json
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


BASE_DIR = Path(__file__).resolve().parent.parent

TRAIN_PATH = BASE_DIR / "data" / "cleaned" / "train.csv"
LATER_PATH = BASE_DIR / "data" / "cleaned" / "later.csv"

# Load cleaned datasets
train = pd.read_csv(TRAIN_PATH)
later = pd.read_csv(LATER_PATH)

# Sort later data chronologically
later["date"] = pd.to_datetime(later["date"])
later = later.sort_values("date").reset_index(drop=True)

# Split later data: 70% training, 30% final checking
split_index = int(len(later) * 0.70)

later_train = later.iloc[:split_index].copy()
later_check = later.iloc[split_index:].copy()

# Combine original training data with first 70% of later data
combined_train = pd.concat(
    [train, later_train],
    ignore_index=True
)

# Add date features
for df in [combined_train, later_check]:
    df["date"] = pd.to_datetime(df["date"])
    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    df["day"] = df["date"].dt.day

# Separate features and target
X_train = combined_train.drop(
    columns=["units_sold", "record_id", "date"]
)
y_train = combined_train["units_sold"]

X_check = later_check.drop(
    columns=["units_sold", "record_id", "date"]
)
y_check = later_check["units_sold"]

# Feature definitions
numeric_features = [
    "flu_cases_reported",
    "temp_c",
    "nearby_clinics",
    "discount_pct",
    "stock_lines",
    "distance_to_hospital_km",
    "year",
    "month",
    "day"
]

categorical_features = ["shop_type", "locality"]

# Numerical preprocessing
numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median"))
])

# Categorical preprocessing
categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_features),
    ("categorical", categorical_pipeline, categorical_features)
])

# Model v2 uses the same Random Forest configuration as v1
model = RandomForestRegressor(
    n_estimators=200,
    max_depth=12,
    random_state=42
)

pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", model)
])

# Load registered Model v1
v1_model = mlflow.sklearn.load_model(
    "models:/MP015_Pharmacy_Sales_Model/1"
)

# Evaluate v1 on the final 30% of later data
v1_predictions = v1_model.predict(X_check)
mae_v1 = mean_absolute_error(y_check, v1_predictions)

# Train Model v2
mlflow.set_experiment("MP015_Pharmacy_Sales")

with mlflow.start_run(run_name="RandomForest_v2"):

    pipeline.fit(X_train, y_train)

    v2_predictions = pipeline.predict(X_check)
    mae_v2 = mean_absolute_error(y_check, v2_predictions)

    mlflow.log_param("model_type", "RandomForestRegressor")
    mlflow.log_param("n_estimators", 200)
    mlflow.log_param("max_depth", 12)
    mlflow.log_param("training_rows", len(X_train))
    mlflow.log_param("later_training_rows", len(later_train))
    mlflow.log_param("check_rows", len(X_check))

    mlflow.log_metric("mae_v1_on_check", mae_v1)
    mlflow.log_metric("mae_v2_on_check", mae_v2)

    mlflow.sklearn.log_model(
        pipeline,
        name="random_forest_model_v2",
        skops_trusted_types=[
            "numpy.dtype",
            "sklearn.tree._tree.Tree"
        ]
    )

    run_id = mlflow.active_run().info.run_id

# Promotion decision: v2 must improve MAE by at least 15%
promote_v2 = mae_v2 <= 0.85 * mae_v1

decision = "promote_v2" if promote_v2 else "keep_v1"

print("\n========== MODEL V2 COMPARISON ==========")
print("Original training rows:", len(train))
print("Later data used for training:", len(later_train))
print("Later data used for checking:", len(later_check))
print("Total v2 training rows:", len(X_train))

print("\nModel v1 MAE on final 30%:", round(mae_v1, 4))
print("Model v2 MAE on final 30%:", round(mae_v2, 4))
print("Required v2 MAE:", round(0.85 * mae_v1, 4))

print("\nDecision:", decision)
print("V2 MLflow run ID:", run_id)

# Save comparison results
report_dir = BASE_DIR / "reports"
report_dir.mkdir(exist_ok=True)

results = {
    "mae_v1_on_check": float(mae_v1),
    "mae_v2_on_check": float(mae_v2),
    "decision": decision,
    "v2_run_id": run_id,
    "v2_training_rows": len(X_train),
    "later_training_rows": len(later_train),
    "check_rows": len(later_check)
}

with open(report_dir / "v2_comparison.json", "w") as file:
    json.dump(results, file, indent=4)

print("\nComparison saved to reports/v2_comparison.json")
