import pytest
import os
from fastapi.testclient import TestClient

from backend.app.main import app


TEST_API_KEY = "cardio-test-key"

client = TestClient(
    app,
    headers={"X-API-Key": TEST_API_KEY}
)


@pytest.fixture(autouse=True)
def configure_api_key(monkeypatch):
    monkeypatch.setenv("CARDIO_API_KEY", TEST_API_KEY)

VALID_PATIENT = {
    "age": 48,
    "sex": 1,
    "cp": 4,
    "trestbps": 124,
    "chol": 274,
    "fbs": 0,
    "restecg": 2,
    "thalach": 166,
    "exang": 0,
    "oldpeak": 0.5,
    "slope": 2,
    "ca": 0,
    "thal": 7
}


def test_health():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_metrics():
    response = client.get("/ml/metrics")

    assert response.status_code == 200

    data = response.json()

    assert data["accuracy"] == 0.8525
    assert data["roc_auc"] == 0.9589
    assert data["test_size"] == 61


def test_valid_prediction():
    response = client.post(
        "/ml/predict",
        json=VALID_PATIENT
    )

    assert response.status_code == 200

    data = response.json()

    assert data["prediction"] == 1
    assert data["threshold"] == 0.45
    assert data["probability"] == pytest.approx(
        0.7660521192115443
    )


def test_invalid_age():
    patient = VALID_PATIENT.copy()
    patient["age"] = -10

    response = client.post(
        "/ml/predict",
        json=patient
    )

    assert response.status_code == 422


def test_invalid_category():
    patient = VALID_PATIENT.copy()
    patient["cp"] = 9

    response = client.post(
        "/ml/predict",
        json=patient
    )

    assert response.status_code == 422


def test_missing_feature():
    patient = VALID_PATIENT.copy()
    del patient["chol"]

    response = client.post(
        "/ml/predict",
        json=patient
    )

    assert response.status_code == 422


def test_unknown_feature():
    patient = VALID_PATIENT.copy()
    patient["unknown"] = 123

    response = client.post(
        "/ml/predict",
        json=patient
    )

    assert response.status_code == 422


def test_missing_api_key():
    public_client = TestClient(app)

    response = public_client.get("/ml/metrics")

    assert response.status_code == 401


def test_invalid_api_key():
    response = client.get(
        "/ml/metrics",
        headers={"X-API-Key": "wrong-key"}
    )

    assert response.status_code == 401


def test_valid_api_key():
    response = client.get("/ml/metrics")

    assert response.status_code == 200


def test_api_key_not_configured(monkeypatch):
    monkeypatch.delenv("CARDIO_API_KEY", raising=False)

    response = client.get("/ml/metrics")

    assert response.status_code == 503


def test_public_health():
    public_client = TestClient(app)

    response = public_client.get("/health")

    assert response.status_code == 200



def test_model_unavailable(monkeypatch):

    def unavailable(patient):
        raise FileNotFoundError("Model not found")

    monkeypatch.setattr(
        "backend.app.api.ml_routes.predict_patient",
        unavailable
    )

    response = client.post(
        "/ml/predict", json=VALID_PATIENT
    )

    assert response.status_code == 503


def test_internal_prediction_error(monkeypatch):

    def failure(patient):
        raise RuntimeError("Prediction failed")

    monkeypatch.setattr(
        "backend.app.api.ml_routes.predict_patient",
        failure
    )

    response = client.post(
        "/ml/predict", json=VALID_PATIENT
    )

    assert response.status_code == 500