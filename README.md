# Churn Prediction — End-to-End MLOps

<!-- หลัง push ขึ้น GitHub แล้ว แก้ OWNER/REPO ให้ตรง badge จะขึ้นเขียวเอง -->
[![CI](https://github.com/OWNER/REPO/actions/workflows/ci.yml/badge.svg)](https://github.com/OWNER/REPO/actions/workflows/ci.yml)

โปรเจกต์ฝึก MLOps ครบวงจร: เทรนโมเดลทำนาย customer churn → track ด้วย MLflow →
serve เป็น API ด้วย FastAPI → ห่อด้วย Docker → CI ด้วย GitHub Actions → monitor drift

แผนงานทั้งหมดอยู่ใน [PLAN.md](PLAN.md)

## Setup

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## โครงสร้าง

```
├── data/            # ข้อมูลดิบ (ไม่อยู่ใน git)
├── notebooks/       # explore ข้อมูล
├── src/             # โค้ดจริง (train.py, app.py)
├── tests/           # pytest
└── requirements.txt
```
