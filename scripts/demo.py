"""Run the confidence baseline on synthetic detections."""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kira_audit.cv import baseline_confidence, leave_one_day_out  # noqa: E402


def main() -> None:
    detections = pd.DataFrame(
        [
            ("20260101", "person", 0.28, 1),
            ("20260101", "cup", 0.68, 0),
            ("20260101", "tray", 0.41, 1),
            ("20260102", "person", 0.64, 1),
            ("20260102", "cup", 0.48, 0),
            ("20260102", "tray", 0.79, 0),
        ],
        columns=["day", "class_name", "confidence", "error"],
    )
    ranked = detections.assign(score=baseline_confidence(detections, detections)).sort_values(
        "score", ascending=False
    )
    print(ranked.to_string(index=False))
    print()
    print(leave_one_day_out(detections, baseline_confidence).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
