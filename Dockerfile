FROM python:3.12-slim

WORKDIR /app

# copy requirements ก่อนโค้ด — layer นี้จะถูก cache ถ้า requirements ไม่เปลี่ยน
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

COPY src/ src/
COPY model.joblib .

# ใน container ไม่มี mlflow.db — โหลดโมเดลจากไฟล์ joblib แทน registry
ENV MODEL_URI=model.joblib

EXPOSE 8000
CMD ["uvicorn", "src.app:app", "--host", "0.0.0.0", "--port", "8000"]
