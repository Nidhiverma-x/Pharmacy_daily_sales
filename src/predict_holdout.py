import pandas as pd
import mlflow.sklearn

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_PATH = BASE_DIR / "data" / "cleaned" / "holdout_features.csv"
OUTPUT_DIR = BASE_DIR / "predictions"
OUTPUT_PATH = OUTPUT_DIR / "holdout_predictions.csv"

# Load holdout data
holdout = pd.read_csv(INPUT_PATH)

# Extract date features
holdout["date"] = pd.to_datetime(holdout["date"])
holdout["year"] = holdout["date"].dt.year
holdout["month"] = holdout["date"].dt.month
holdout["day"] = holdout["date"].dt.day

# Keep record IDs separately
record_ids = holdout["record_id"]

# Prepare model features
X_holdout = holdout.drop(
    columns=["record_id", "date"]
)

# Load champion model (version 2)
model = mlflow.sklearn.load_model(
    "models:/MP015_Pharmacy_Sales_Model@champion"
)

# Generate predictions
predictions = model.predict(X_holdout)

# Create required output
output = pd.DataFrame({
    "record_id": record_ids,
    "prediction": predictions
})

# Save predictions
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
output.to_csv(OUTPUT_PATH, index=False)

print("Holdout predictions generated successfully!")
print("Total predictions:", len(output))
print("Output columns:", list(output.columns))
print("Saved to:", OUTPUT_PATH)
print("\nFirst five predictions:")
print(output.head())
