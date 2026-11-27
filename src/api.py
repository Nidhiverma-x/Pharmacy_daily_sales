import json
import logging
from datetime import datetime
from pathlib import Path

import mlflow.sklearn
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field


# JSON logging configuration
class JsonFormatter(logging.Formatter):
    def format(self, record):
        log_data = {
            "timestamp": datetime.now().isoformat(),
            "level": record.levelname,
            "event": record.getMessage()
        }

        if hasattr(record, "prediction"):
            log_data["prediction"] = record.prediction

        return json.dumps(log_data)


handler = logging.StreamHandler()
handler.setFormatter(JsonFormatter())

logger = logging.getLogger("mp015_api")
logger.setLevel(logging.INFO)
logger.handlers.clear()
logger.addHandler(handler)
logger.propagate = False


app = FastAPI(title="MP015 Pharmacy Sales Prediction API")


# Load champion model (registered champion version 2)
MODEL_PATH = (
    Path(__file__).resolve().parent.parent
    / "mlruns" / "1" / "models"
    / "m-d0c51ae1b0e44d73b05c56843cbe7e6c"
    / "artifacts"
)

model = mlflow.sklearn.load_model(str(MODEL_PATH))


# Request schema: exactly 8 input fields
class PredictionInput(BaseModel):
    flu_cases_reported: float
    temp_c: float = Field(ge=2.5)
    nearby_clinics: float
    discount_pct: float
    stock_lines: float = Field(le=5000)
    distance_to_hospital_km: float
    shop_type: str
    locality: str


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(data: PredictionInput):
    input_data = pd.DataFrame([data.model_dump()])

    today = datetime.today()
    input_data["year"] = today.year
    input_data["month"] = today.month
    input_data["day"] = today.day

    prediction = float(model.predict(input_data)[0])

    # Log prediction without personal or input data
    logger.info(
        "prediction_generated",
        extra={"prediction": prediction}
    )

    return {"prediction": prediction}
