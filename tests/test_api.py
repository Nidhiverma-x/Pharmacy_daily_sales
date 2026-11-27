from unittest.mock import patch

from fastapi.testclient import TestClient


class DummyModel:
    def predict(self, data):
        return [123.45]


with patch("mlflow.sklearn.load_model", return_value=DummyModel()):
    from src.api import app


client = TestClient(app)


def valid_payload():
    return {
        "flu_cases_reported": 100,
        "temp_c": 25,
        "nearby_clinics": 5,
        "discount_pct": 10,
        "stock_lines": 1500,
        "distance_to_hospital_km": 4,
        "shop_type": "independent",
        "locality": "Old Town"
    }


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_valid_prediction():
    response = client.post("/predict", json=valid_payload())
    assert response.status_code == 200
    assert response.json()["prediction"] == 123.45


def test_invalid_temperature():
    payload = valid_payload()
    payload["temp_c"] = 2
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_invalid_stock_lines():
    payload = valid_payload()
    payload["stock_lines"] = 5001
    response = client.post("/predict", json=payload)
    assert response.status_code == 422
