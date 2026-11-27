import hashlib
import pandas as pd
import yaml
import mlflow
import mlflow.sklearn

from pathlib import Path
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split

# Project paths and YAML configuration
BASE_DIR = Path(__file__).resolve().parent.parent
with open(BASE_DIR / "params.yaml", "r") as config_file:
    params = yaml.safe_load(config_file)

DATA_PATH = BASE_DIR / params["data"]["train_path"]

# Load cleaned training data
df = pd.read_csv(DATA_PATH)

# Extract date features
df["date"] = pd.to_datetime(df["date"])
df["year"] = df["date"].dt.year
df["month"] = df["date"].dt.month
df["day"] = df["date"].dt.day

# Remove columns not used for prediction
X = df.drop(columns=["units_sold", "record_id", "date"])
y = df["units_sold"]

# Identify numerical and categorical columns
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

# Handle missing numerical values using median
numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median"))
])

# Convert categories into numerical columns
categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

# Combine preprocessing steps
preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_features),
    ("categorical", categorical_pipeline, categorical_features)
])

# Random Forest model
model = RandomForestRegressor(
    n_estimators=params["model"]["n_estimators"],
    max_depth=params["model"]["max_depth"],
    random_state=params["model"]["random_state"]
)

# Complete ML pipeline
pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", model)
])

# Split data into training and validation sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=params["training"]["test_size"], random_state=params["training"]["random_state"]
)

# MLflow experiment
mlflow.set_experiment("MP015_Pharmacy_Sales")

with mlflow.start_run(run_name="RandomForest_v1"):

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)

    data_hash = hashlib.sha256(
        (BASE_DIR / "data/raw/train.csv").read_bytes()
    ).hexdigest()
    mlflow.log_param("data_sha256", data_hash)
    mlflow.log_param("model_type", "RandomForestRegressor")
    mlflow.log_param("n_estimators", params["model"]["n_estimators"])
    mlflow.log_param("max_depth", params["model"]["max_depth"])
    mlflow.log_metric("validation_mae", mae)

    mlflow.sklearn.log_model(
        pipeline,
        name="random_forest_model",
        skops_trusted_types=["numpy.dtype", "sklearn.tree._tree.Tree"]
    )

    print("Model v1 training completed!")
    print("Validation MAE:", mae)
    print("Training rows:", len(X_train))
    print("Validation rows:", len(X_test))

