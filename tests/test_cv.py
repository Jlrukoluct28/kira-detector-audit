import numpy as np
import pandas as pd

from kira_audit.cv import ap_score, baseline_confidence, leave_one_day_out


def make_train():
    rng = np.random.default_rng(0)
    rows = []
    for day in ("20261025", "20261026"):
        for i in range(40):
            error = int(i % 4 == 0)
            rows.append(
                {
                    "id": f"{day}_{i}",
                    "frame_id": f"GENERAL_x_{day}_{i:06d}",
                    "day": day,
                    "class_name": "person",
                    "confidence": 0.4 + 0.1 * rng.random() if error else 0.8 + 0.1 * rng.random(),
                    "error": error,
                }
            )
        rows.append(
            {
                "id": f"{day}_t",
                "frame_id": f"GENERAL_x_{day}_t",
                "day": day,
                "class_name": "table",
                "confidence": 0.9,
                "error": 0,
            }
        )
    return pd.DataFrame(rows)


def test_perfect_confidence_gives_ap_one():
    result = leave_one_day_out(make_train(), baseline_confidence)
    assert result.loc[result.day == "mean", "ap"].iloc[0] == 1.0


def test_tables_are_excluded():
    result = leave_one_day_out(make_train(), baseline_confidence)
    assert result.loc[result.day != "mean", "boxes"].tolist() == [40, 40]


def test_constant_score_equals_error_rate():
    train = make_train()
    result = leave_one_day_out(train, lambda fit, valid: np.zeros(len(valid)))
    assert abs(result.loc[0, "ap"] - 0.25) < 1e-9


def test_ap_nan_when_single_class():
    assert np.isnan(ap_score([0, 0, 0], [0.1, 0.2, 0.3]))
