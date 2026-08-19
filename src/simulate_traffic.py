"""ยิงทราฟฟิกจำลองเข้า API เพื่อสร้างข้อมูลให้ระบบ monitoring

วิธีใช้ (ต้องมี API รันอยู่ก่อน):
    python -m src.simulate_traffic              # ลูกค้าปกติ สุ่มจาก dataset
    python -m src.simulate_traffic --drift      # ลูกค้าที่ข้อมูลเพี้ยนจากตอนเทรน
"""

import argparse

import httpx

from src.train import CATEGORICAL_FEATURES, NUMERIC_FEATURES, load_data


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=200)
    parser.add_argument("--drift", action="store_true")
    parser.add_argument("--url", default="http://localhost:8000/predict")
    args = parser.parse_args()

    df = load_data()
    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES].sample(args.n, random_state=1)

    if args.drift:
        # จำลองโลกที่เปลี่ยนไปจากวันที่เทรน: ขึ้นราคาแรง + ฐานลูกค้ากลายเป็น
        # ลูกค้าใหม่สัญญารายเดือนเกือบทั้งหมด — โมเดลเดิมไม่เคยเห็นสภาพแบบนี้
        X["MonthlyCharges"] = X["MonthlyCharges"] * 2.5
        X["TotalCharges"] = X["TotalCharges"] * 2.5
        X["tenure"] = X["tenure"] % 6
        X["Contract"] = "Month-to-month"

    with httpx.Client(timeout=30) as client:
        for record in X.to_dict("records"):
            # แปลง numpy types เป็น python types ให้ json serialize ได้
            payload = {
                k: (v.item() if hasattr(v, "item") else v) for k, v in record.items()
            }
            client.post(args.url, json=payload).raise_for_status()

    kind = "drifted" if args.drift else "normal"
    print(f"sent {args.n} {kind} requests -> {args.url}")


if __name__ == "__main__":
    main()
