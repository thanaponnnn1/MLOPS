"""เทรนโมเดลทำนาย customer churn พร้อม log ทุกอย่างเข้า MLflow

วิธีใช้:
    python src/train.py                          # logistic regression (baseline)
    python src/train.py --model rf               # random forest
    python src/train.py --model gb               # gradient boosting
    python src/train.py --balanced               # ใส่ class_weight="balanced" (logreg/rf)
    python src/train.py --register               # ลงทะเบียนโมเดลเข้า registry ด้วย

ดูผลการทดลอง: mlflow ui --backend-store-uri sqlite:///mlflow.db
"""

import argparse
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_PATH = Path("data/Telco-Customer-Churn.csv")
MODEL_PATH = Path("model.joblib")

# ใช้ SQLite เพราะ Model Registry ต้องการ backend ที่เป็น database (file store ไม่รองรับ)
TRACKING_URI = "sqlite:///mlflow.db"
EXPERIMENT_NAME = "churn-prediction"
REGISTERED_MODEL_NAME = "churn-classifier"

NUMERIC_FEATURES = ["tenure", "MonthlyCharges", "TotalCharges"]
# SeniorCitizen เป็น 0/1 อยู่แล้ว เลยจัดเป็น categorical ไม่ต้อง scale
CATEGORICAL_FEATURES = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "PhoneService",
    "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
    "Contract", "PaperlessBilling", "PaymentMethod",
]


def make_model(name: str, balanced: bool):
    class_weight = "balanced" if balanced else None
    if name == "logreg":
        return LogisticRegression(max_iter=1000, class_weight=class_weight)
    if name == "rf":
        return RandomForestClassifier(
            n_estimators=200, random_state=42, class_weight=class_weight
        )
    if name == "gb":
        # GradientBoosting ไม่มี class_weight
        return GradientBoostingClassifier(random_state=42)
    raise ValueError(name)


def load_data(path: Path = DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    # TotalCharges มีค่าว่าง (ลูกค้าใหม่ tenure=0) อ่านมาเป็น string ต้องแปลงเอง
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"] = df["TotalCharges"].fillna(0)
    return df


def build_pipeline(model) -> Pipeline:
    preprocessor = ColumnTransformer(
        [
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )
    return Pipeline(
        [
            ("preprocess", preprocessor),
            ("model", model),
        ]
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["logreg", "rf", "gb"], default="logreg")
    parser.add_argument("--balanced", action="store_true")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--register", action="store_true")
    args = parser.parse_args()

    df = load_data()
    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = (df["Churn"] == "Yes").astype(int)

    # stratify เพราะข้อมูล imbalanced (churn ~27%) — ให้สัดส่วนใน train/test เท่ากัน
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, stratify=y, random_state=42
    )

    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    run_name = args.model + ("-balanced" if args.balanced else "")
    with mlflow.start_run(run_name=run_name):
        mlflow.log_params(
            {
                "model": args.model,
                "balanced": args.balanced,
                "test_size": args.test_size,
                "n_train_rows": len(X_train),
            }
        )

        pipeline = build_pipeline(make_model(args.model, args.balanced))
        pipeline.fit(X_train, y_train)

        y_pred = pipeline.predict(X_test)
        y_proba = pipeline.predict_proba(X_test)[:, 1]

        metrics = {
            "accuracy": accuracy_score(y_test, y_pred),
            "precision": precision_score(y_test, y_pred),
            "recall": recall_score(y_test, y_pred),
            "f1": f1_score(y_test, y_pred),
            "roc_auc": roc_auc_score(y_test, y_proba),
        }
        mlflow.log_metrics(metrics)

        mlflow.sklearn.log_model(
            pipeline,
            name="model",
            input_example=X_train.head(5),
            registered_model_name=REGISTERED_MODEL_NAME if args.register else None,
        )

        print(f"run: {run_name}")
        for name, value in metrics.items():
            print(f"  {name:10s} {value:.4f}")

    joblib.dump(pipeline, MODEL_PATH)
    print(f"saved -> {MODEL_PATH}")


if __name__ == "__main__":
    main()
