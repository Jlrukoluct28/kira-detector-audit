import numpy as np
import pandas as pd
import pytest

from kira_audit.final import final_score, imitator_gap, rerank_within
from kira_audit.imitator.build_dataset import CLASSES, day_of


def test_rerank_within_keeps_slots_and_other_rows():
    score = np.array([0.9, 0.1, 0.5, 0.3, 0.7])
    mask = np.array([True, False, True, False, True])
    inner = np.array([0.0, 9.0, 2.0, 9.0, 1.0])  # порядок внутри маски: строка 0 < 4 < 2
    out = rerank_within(score, mask, inner)
    assert sorted(out[mask]) == sorted(score[mask])  # места в очереди те же
    assert np.array_equal(out[~mask], score[~mask])  # остальные не тронуты
    assert list(out[mask]) == [0.5, 0.9, 0.7]


def test_imitator_gap_uses_same_class_iou_and_confidence():
    rows = pd.DataFrame(
        [
            dict(frame_id="f", class_name="nude_hands", x1=0, y1=0, x2=10, y2=10),
            dict(frame_id="f", class_name="cup", x1=0, y1=0, x2=10, y2=10),
            dict(frame_id="g", class_name="nude_hands", x1=0, y1=0, x2=10, y2=10),
        ]
    )
    imitator = pd.DataFrame(
        [
            dict(frame_id="f", class_name="nude_hands", conf=0.81, x1=0, y1=0, x2=10, y2=10),
            dict(frame_id="f", class_name="nude_hands", conf=0.01, x1=0, y1=0, x2=10, y2=10),  # ниже порога
        ]
    )
    gap = imitator_gap(rows, imitator)
    assert gap[0] == pytest.approx(1 - 0.9)  # IoU 1 · √0.81
    assert gap[1] == 1.0 and gap[2] == 1.0  # другой класс / кадр без боксов


def test_final_score_changes_only_hands_order_and_shift():
    rows = pd.DataFrame(
        [
            dict(id=str(i), frame_id="f", class_name=c, x1=10 * i, y1=0, x2=10 * i + 8, y2=8)
            for i, c in enumerate(["cup", "nude_hands", "nude_hands", "tray"])
        ]
    )
    pose = pd.DataFrame(columns=["frame_id", "x1", "y1", "x2", "y2", "conf"])
    imitator = pd.DataFrame([dict(frame_id="f", class_name="nude_hands", conf=1.0, x1=10, y1=0, x2=18, y2=8)])
    base = np.array([0.1, 0.4, 0.3, 0.2])
    no_imit = final_score(
        base, rows, pose, [pd.DataFrame(columns=["id", "kpts"])], imitator, imitator_weight=0
    )
    with_imit = final_score(
        base, rows, pose, [pd.DataFrame(columns=["id", "kpts"])], imitator, imitator_weight=5
    )
    hands = rows["class_name"].eq("nude_hands").to_numpy()
    assert np.allclose(no_imit[~hands], with_imit[~hands])
    assert sorted(no_imit[hands]) == pytest.approx(sorted(with_imit[hands]))
    assert with_imit[1] < with_imit[2]  # рука 1 подтверждена имитатором -> ниже в очереди


def test_dataset_constants():
    assert CLASSES[:4] == ["person", "nude_hands", "cup", "tray"]
    assert day_of("GENERAL_mishka_1_5_20261025_000000") == "20261025"
