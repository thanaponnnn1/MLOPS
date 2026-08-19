import os

# ใช้ไฟล์ joblib ในเทสต์ จะได้ไม่ผูกกับ mlflow.db
os.environ["MODEL_URI"] = "model.joblib"

from fastapi.testclient import TestClient

from src.app import app

VALID_CUSTOMER = {
    "tenure": 1,
    "MonthlyCharges": 29.85,
    "TotalCharges": 29.85,
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "No",
    "PhoneService": "No",
    "MultipleLines": "No phone service",
    "InternetService": "DSL",
    "OnlineSecurity": "No",
    "OnlineBackup": "Yes",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
}


def test_health():
    with TestClient(app) as client:
        r = client.get("/health")
        assert r.status_code == 200
        assert r.json()["status"] == "ok"


def test_predict_valid():
    with TestClient(app) as client:
        r = client.post("/predict", json=VALID_CUSTOMER)
        assert r.status_code == 200
        body = r.json()
        assert 0.0 <= body["churn_probability"] <= 1.0
        assert isinstance(body["will_churn"], bool)


def test_predict_missing_field_returns_422():
    payload = {k: v for k, v in VALID_CUSTOMER.items() if k != "tenure"}
    with TestClient(app) as client:
        r = client.post("/predict", json=payload)
        assert r.status_code == 422


def test_predict_wrong_type_returns_422():
    payload = {**VALID_CUSTOMER, "tenure": "not-a-number"}
    with TestClient(app) as client:
        r = client.post("/predict", json=payload)
        assert r.status_code == 422
