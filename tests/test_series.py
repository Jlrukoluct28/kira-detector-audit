import numpy as np
import pandas as pd

from kira_audit.series import COLUMNS, SeriesConfig, series_features


def _box(frame, cls, x1, y1, x2, y2, det_id="d"):
    return dict(id=det_id, detection_id=det_id, frame_id=frame, class_name=cls, x1=x1, y1=y1, x2=x2, y2=y2)


F0, F1, F2 = (f"GENERAL_mishka_1_5_20261025_1200{s}" for s in ("00", "30", "59"))
FAR = "GENERAL_mishka_1_5_20261025_130000"


def test_cut_box_sees_full_box_of_same_person():
    df = pd.DataFrame([_box(F1, "person", 500, 100, 650, 250, "cut")])
    source = pd.DataFrame(
        [
            _box(F0, "person", 505, 102, 648, 350),  # тот же человек, полный бокс
            _box(F2, "person", 498, 99, 652, 252),  # тот же человек, тоже обрезан
            _box(F2, "person", 900, 100, 1000, 300),  # другой человек
            _box(F0, "cup", 505, 102, 648, 350),  # другой класс
            _box(FAR, "person", 500, 100, 650, 400),  # вне окна ±35 с
        ]
    )
    row = series_features(df, source).iloc[0]
    assert row["series_n"] == 3
    assert row["series_max_h"] == 248
    assert np.isclose(row["h_ratio_max"], 150 / 248)
    assert np.isclose(row["y2_gap_max"], 100)
    assert np.isclose(row["series_med_h"], 153)


def test_box_with_different_top_is_not_matched_and_other_classes_are_nan():
    df = pd.DataFrame([_box(F1, "person", 500, 100, 650, 250, "p"), _box(F1, "cup", 10, 10, 40, 40, "c")])
    source = pd.DataFrame([_box(F0, "person", 500, 300, 650, 600)])  # человек напротив: верх ниже на 200 px
    out = series_features(df, source)
    assert out.loc[0, "series_n"] == 1 and out.loc[0, "h_ratio_max"] == 1 and out.loc[0, "y2_gap_max"] == 0
    assert out.loc[1, COLUMNS].isna().all()


def test_window_is_configurable():
    df = pd.DataFrame([_box(F1, "person", 500, 100, 650, 250, "p")])
    source = pd.DataFrame([_box(FAR, "person", 500, 100, 650, 400)])
    assert series_features(df, source).loc[0, "series_n"] == 1
    assert series_features(df, source, SeriesConfig(window_s=3600)).loc[0, "series_n"] == 2
