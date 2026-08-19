"""สร้างรายงาน data drift: เทียบข้อมูลที่เข้ามาจริง (predictions.csv) กับข้อมูลตอนเทรน

วิธีใช้:
    python -m src.drift_report                          # -> drift_report.html
    python -m src.drift_report --out drift_report_x.html
"""

import argparse

import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset

from src.train import CATEGORICAL_FEATURES, NUMERIC_FEATURES, load_data

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", default="predictions.csv")
    parser.add_argument("--out", default="drift_report.html")
    args = parser.parse_args()

    # reference = ข้อมูลที่โมเดลเห็นตอนเทรน, current = ข้อมูลที่ API เจอจริง
    reference = load_data()[FEATURES]
    current = pd.read_csv(args.log)[FEATURES]

    report = Report([DataDriftPreset()])
    result = report.run(reference_data=reference, current_data=current)
    result.save_html(args.out)

    # สรุปตัวเลขลง terminal ด้วย จะได้ไม่ต้องเปิด HTML ทุกครั้ง
    for metric in result.dict().get("metrics", []):
        name = str(metric.get("metric_name", ""))
        if name.startswith("DriftedColumnsCount"):
            value = metric.get("value", {})
            print(f"drifted columns: {value.get('count'):.0f} / {len(FEATURES)} ({value.get('share', 0):.0%})")

    print(f"report -> {args.out}")


if __name__ == "__main__":
    main()
