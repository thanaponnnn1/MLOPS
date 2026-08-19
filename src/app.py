"""Serve โมเดล churn เป็น REST API

วิธีรัน:
    uvicorn src.app:app --reload
แล้วเปิด http://localhost:8000/docs ลองยิงจาก Swagger UI ได้เลย

โมเดลโหลดจาก MLflow registry เป็นค่าเริ่มต้น (ต้องมี mlflow.db ใน working dir)
หรือ override ด้วย env var เป็นไฟล์ joblib ก็ได้ (ใช้ตอนรันใน Docker):
    MODEL_URI=model.joblib uvicorn src.app:app
"""

import os
from contextlib import asynccontextmanager

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

MODEL_URI = os.getenv("MODEL_URI", "models:/churn-classifier/1")


def load_model():
    if MODEL_URI.endswith(".joblib"):
        return joblib.load(MODEL_URI)
    import mlflow.sklearn

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    return mlflow.sklearn.load_model(MODEL_URI)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # โหลดโมเดลครั้งเดียวตอน start ไม่ใช่ทุก request
    app.state.model = load_model()
    yield


app = FastAPI(title="Churn Prediction API", lifespan=lifespan)


class Customer(BaseModel):
    """ข้อมูลลูกค้า 1 คน — field ตรงกับคอลัมน์ตอนเทรน"""

    tenure: int = Field(ge=0, description="จำนวนเดือนที่เป็นลูกค้า")
    MonthlyCharges: float = Field(ge=0)
    TotalCharges: float = Field(ge=0)
    gender: str
    SeniorCitizen: int = Field(ge=0, le=1)
    Partner: str
    Dependents: str
    PhoneService: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str


class Prediction(BaseModel):
    churn_probability: float
    will_churn: bool


@app.get("/health")
def health():
    return {"status": "ok", "model_uri": MODEL_URI}


@app.post("/predict", response_model=Prediction)
def predict(customer: Customer) -> Prediction:
    X = pd.DataFrame([customer.model_dump()])
    proba = float(app.state.model.predict_proba(X)[0, 1])
    return Prediction(churn_probability=proba, will_churn=proba >= 0.5)
