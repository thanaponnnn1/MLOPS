# โปรเจกต์แรก: Churn Prediction — End-to-End MLOps

เป้าหมาย: สร้างระบบทำนายลูกค้าที่จะยกเลิกบริการ (customer churn) ตั้งแต่เทรนโมเดล
จนถึง deploy และ monitor ให้ครบวงจร โดยแต่ละเฟสคือทักษะ MLOps หนึ่งเรื่อง

ทำไมเลือกโจทย์ churn: เป็นโจทย์ธุรกิจจริงที่บริษัทส่วนใหญ่มี, ข้อมูลเปิด (Telco
Customer Churn บน Kaggle) ขนาดกำลังดี (~7,000 แถว) เทรนได้บนเครื่องตัวเอง,
และเป็น classification ซึ่งเหมาะกับการฝึกเรื่อง monitoring/drift ต่อในเฟสท้าย

เครื่องมือ: Python + Git + scikit-learn + MLflow + FastAPI + Docker + GitHub Actions

---

## ✅ เฟส 0 — ตั้งโครงโปรเจกต์ (ครึ่งวัน)

ทักษะ: โครงสร้างโปรเจกต์แบบมืออาชีพ, virtual environment, Git

- [ ] `git init` และสร้าง `.gitignore` (ต้อง ignore: `venv/`, `mlruns/`, `data/`, `__pycache__/`)
- [ ] สร้าง virtual environment: `python -m venv venv`
- [ ] โครงโฟลเดอร์:

```
MLOPS/
├── data/            # ข้อมูลดิบ (ไม่ commit ขึ้น git)
├── notebooks/       # ที่สำหรับ explore ข้อมูล
├── src/
│   ├── train.py     # สคริปต์เทรน (เฟส 2)
│   └── app.py       # FastAPI (เฟส 3)
├── tests/
├── requirements.txt
├── Dockerfile       # (เฟส 4)
└── PLAN.md          # ไฟล์นี้
```

- [ ] commit แรก

จุดที่คนมักพลาด: เทรนใน notebook แล้วจบที่ notebook — notebook ใช้แค่ explore
ส่วนโค้ดจริงต้องอยู่ใน `src/` เป็นสคริปต์ที่รันซ้ำได้

## ✅ เฟส 1 — ข้อมูลและโมเดลแรก (2-3 วัน)

ทักษะ: pandas, scikit-learn pipeline, การแบ่งข้อมูลที่ถูกต้อง

- [ ] โหลด Telco Customer Churn dataset จาก Kaggle มาไว้ใน `data/`
- [ ] explore ใน notebook: ข้อมูลหน้าตาเป็นยังไง, churn rate เท่าไหร่, มี missing ไหม
- [ ] เขียน `src/train.py`: preprocessing ด้วย `sklearn.pipeline.Pipeline`
      (สำคัญมาก — preprocessing ต้องอยู่ใน pipeline เดียวกับโมเดล ไม่งั้นตอน serve
      จะ transform ข้อมูลไม่ตรงกับตอนเทรน ซึ่งเป็นบั๊กคลาสสิกของ ML production)
- [ ] เริ่มจาก LogisticRegression ก่อน แล้วค่อยลอง RandomForest/GradientBoosting
- [ ] วัดผลด้วย train/test split + metric ที่เหมาะ (churn เป็น imbalanced —
      ดู precision/recall/F1 ไม่ใช่แค่ accuracy)
- [ ] จบเฟส: `python src/train.py` แล้วได้ไฟล์โมเดล (`model.joblib`) กับตัวเลข metric

## ✅ เฟส 2 — Experiment Tracking ด้วย MLflow (1-2 วัน)

ทักษะ: MLflow tracking + model registry — หัวใจของ MLOps ฝั่งเทรน

- [ ] `pip install mlflow` แล้วเพิ่มใน `train.py`: log params, metrics, และตัวโมเดล
- [ ] รัน `mlflow ui` เปิด http://localhost:5000 ดูผลการทดลองเทียบกัน
- [ ] ทดลองอย่างน้อย 5 runs (เปลี่ยนโมเดล/พารามิเตอร์) แล้วเลือกตัวที่ดีสุด
- [ ] ลงทะเบียนโมเดลที่ชนะเข้า Model Registry ตั้งชื่อ เช่น `churn-classifier`
- [ ] จบเฟส: ตอบได้ว่า "โมเดลเวอร์ชันที่ดีที่สุดคือ run ไหน ใช้พารามิเตอร์อะไร"
      โดยดูจาก UI ไม่ใช่จากความจำ

## ✅ เฟส 3 — Serve โมเดลเป็น API (2-3 วัน)

ทักษะ: FastAPI, pydantic, การแยกโมเดลออกจากโค้ดเทรน

- [ ] เขียน `src/app.py` ด้วย FastAPI มี 2 endpoints:
      - `GET /health` — เช็คว่าระบบพร้อม
      - `POST /predict` — รับข้อมูลลูกค้า 1 คน คืนค่า churn probability
- [ ] ใช้ pydantic model กำหนด schema ของ input (จะได้ validation ฟรี)
- [ ] โหลดโมเดลจาก MLflow registry (หรือจากไฟล์ joblib ก่อนก็ได้)
- [ ] เขียนเทสต์ใน `tests/` ด้วย pytest: เทสต์ /health, เทสต์ /predict
      ด้วยข้อมูลปกติ และข้อมูลผิด format (ต้องได้ 422 ไม่ใช่ 500)
- [ ] จบเฟส: `uvicorn src.app:app` แล้วยิง request จาก `/docs` (Swagger UI) ได้ผลลัพธ์

## ✅ เฟส 4 — Containerize ด้วย Docker (1-2 วัน)

ทักษะ: Dockerfile, image ที่ reproducible

- [ ] เขียน `Dockerfile` (base: `python:3.12-slim`, copy requirements ก่อน copy โค้ด
      เพื่อใช้ layer cache)
- [ ] `docker build -t churn-api .` แล้ว `docker run -p 8000:8000 churn-api`
- [ ] ยิง request จากนอก container ได้เหมือนเฟส 3
- [ ] จบเฟส: คนอื่นรันโปรเจกต์เราได้ด้วยคำสั่ง docker คำสั่งเดียว โดยไม่ต้องลง Python

## ✅ เฟส 5 — CI ด้วย GitHub Actions (1 วัน)

ทักษะ: automation — ทุก push ต้องผ่านเทสต์อัตโนมัติ

- [ ] push โปรเจกต์ขึ้น GitHub
- [ ] สร้าง `.github/workflows/ci.yml`: ทุก push ให้ (1) ลง dependencies
      (2) รัน pytest (3) build docker image
- [ ] ลอง push โค้ดที่ทำเทสต์พังดูหนึ่งครั้ง เพื่อเห็นว่า CI จับได้จริง
- [ ] จบเฟส: มี badge เขียว ๆ บน README

## ✅ เฟส 6 — Monitoring เบื้องต้น (2-3 วัน, เฟสโบนัส)

ทักษะ: data drift — สิ่งที่ทำให้ ML monitoring ต่างจาก software monitoring ทั่วไป

- [ ] log ทุก prediction request ลงไฟล์/SQLite (input + ผลทำนาย + timestamp)
- [ ] ใช้ `evidently` สร้างรายงาน drift เทียบข้อมูลที่เข้ามาจริงกับข้อมูลตอนเทรน
- [ ] จำลอง drift: ส่ง request ที่ค่า tenure/charges เพี้ยนจากปกติ แล้วดูรายงานจับได้
- [ ] จบเฟส: ตอบได้ว่า "ถ้าข้อมูลจริงเริ่มต่างจากข้อมูลเทรน เราจะรู้ได้ยังไง"

---

## หมายเหตุเรื่องเครื่อง

- เครื่องนี้เป็น Python 3.14 ซึ่งใหม่มาก — ถ้า lib ตัวไหนลงไม่ได้ (โดยเฉพาะช่วง
  compile numpy/scipy) ให้ลง Python 3.12 คู่กันแล้วสร้าง venv จาก 3.12 แทน
  ใน Dockerfile ใช้ `python:3.12-slim` ตั้งแต่แรกจะชัวร์กว่า
- Docker Desktop ต้องเปิดอยู่ก่อนใช้คำสั่ง docker

## นิยามความสำเร็จของทั้งโปรเจกต์

ให้เพื่อน clone repo → รัน docker คำสั่งเดียว → ยิง API ทำนาย churn ได้
และเราตอบได้ว่าโมเดลนี้คือเวอร์ชันไหน เทรนด้วยอะไร ดีกว่าตัวก่อนหน้ายังไง
