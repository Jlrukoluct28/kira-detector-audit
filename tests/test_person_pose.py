import json

import numpy as np
import pandas as pd
import pytest

from kira_audit.person_pose.extract import crop_box
from kira_audit.person_pose.features import blend, leg_extension, pose_iou_gap


def _rows():
    return pd.DataFrame(
        [
            dict(id="p_cut", frame_id="f1", class_name="person", x1=100, y1=100, x2=200, y2=200),
            dict(id="p_none", frame_id="f2", class_name="person", x1=100, y1=100, x2=200, y2=300),
            dict(id="cup", frame_id="f1", class_name="cup", x1=100, y1=100, x2=200, y2=200),
        ]
    )


def _kpts(ankle_y):
    k = np.zeros((17, 3))
    k[[15, 16], 1] = ankle_y
    return json.dumps(k.tolist())


def test_pose_iou_gap():
    pose = pd.DataFrame(
        [
            dict(frame_id="f1", x1=100, y1=100, x2=200, y2=300, conf=0.9),  # тот же человек, полный бокс
            dict(frame_id="f1", x1=900, y1=100, x2=1000, y2=300, conf=0.9),  # другой человек
        ]
    )
    gap = pose_iou_gap(_rows(), pose)
    assert gap[0] == pytest.approx(0.5)  # IoU 0.5 с полным боксом
    assert gap[1] == 1.0  # в кадре f2 pose-модель никого не нашла
    assert gap[2] == 0.0  # не person


def test_leg_extension_is_mean_of_clipped_depths():
    crops = [
        pd.DataFrame({"id": ["p_cut", "p_none"], "kpts": [_kpts(260), _kpts(250)]}),  # +0.6 h и внутри бокса
        pd.DataFrame({"id": ["p_cut"], "kpts": [_kpts(500)]}),  # +3 h, обрезается до 1
    ]
    ext = leg_extension(_rows(), crops)
    assert ext[0] == pytest.approx((0.6 + 1.0) / 2)
    assert ext[1] == 0.0 and ext[2] == 0.0


def test_blend_changes_only_person_rows_and_checks_input():
    rows = _rows()
    pose = pd.DataFrame([dict(frame_id="f1", x1=100, y1=100, x2=200, y2=300, conf=0.9)])
    crops = [pd.DataFrame({"id": ["p_cut"], "kpts": [_kpts(260)]})]
    out = blend([0.1, 0.2, 0.3], rows, pose, crops)
    assert out[2] == pytest.approx(1.0)  # ранг чашки без добавки
    assert out[0] == pytest.approx(1 / 3 + 0.2 * 0.5 + 0.2 * 0.6)
    assert out[1] == pytest.approx(2 / 3 + 0.2 * 1.0)
    with pytest.raises(ValueError):
        blend([0.1, np.nan, 0.3], rows, pose, crops)


def test_crop_box_extends_down_and_stays_in_frame():
    assert crop_box(100, 100, 200, 200, 1.0) == pytest.approx([90, 95, 120, 205])
    x, y, w, h = crop_box(1200, 600, 1280, 700, 1.4)
    assert x + w == 1280 and y + h == 720
