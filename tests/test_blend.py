import numpy as np
import pandas as pd

from kira_audit.blend import BLEND_WEIGHTS, E03_WEIGHTS, E21, e03_penalties, e03_score


def _det(frame, cls, x1, y1, x2, y2, conf, det_id):
    return dict(
        id=det_id,
        detection_id=det_id,
        frame_id=frame,
        class_name=cls,
        confidence=conf,
        x1=x1,
        y1=y1,
        x2=x2,
        y2=y2,
    )


F0, F1, F2 = (f"GENERAL_mishka_1_5_20261025_1200{s}" for s in ("00", "30", "59"))
EMPTY_YOLO = pd.DataFrame(columns=["frame_id", "name", "conf", "x1", "y1", "x2", "y2"])
EMPTY_POSE = pd.DataFrame(
    columns=["frame_id", "conf", "x1", "y1", "x2", "y2"] + [f"k{a}{i}" for i in range(17) for a in "xyc"]
)


def test_weights_sum_to_one():
    assert np.isclose(sum(BLEND_WEIGHTS.values()), 1.0)
    assert set(E03_WEIGHTS) == {"dup", "person_low", "hand_edge", "cup_no_obj", "flicker", "pose_cut"}


def test_duplicate_and_hand_edge_and_person_low():
    df = pd.DataFrame(
        [
            _det(F1, "cup", 100, 100, 140, 140, 0.6, "weak"),
            _det(F1, "cup", 102, 101, 141, 142, 0.9, "strong"),
            _det(F1, "nude_hands", 1270, 300, 1280, 330, 0.8, "edge"),
            _det(F1, "person", 300, 500, 400, 700, 0.9, "low"),
        ]
    )
    stream = df.copy()
    context = pd.DataFrame([{"frame_id": F1, "previous": None, "next": None}])
    pen = e03_penalties(df, context, stream, EMPTY_YOLO, EMPTY_POSE)
    assert pen.loc[0, "dup"] == 1 and pen.loc[1, "dup"] == 0
    assert pen.loc[2, "hand_edge"] == 1 and pen.loc[0, "hand_edge"] == 0
    assert pen.loc[3, "person_low"] == 1
    # чашка без объекта: YOLO пустой, значит обе чашки получают штраф
    assert pen.loc[0, "cup_no_obj"] == 1 and pen.loc[3, "cup_no_obj"] == 0


def test_flicker_uses_only_positive_difference_with_neighbours():
    df = pd.DataFrame([_det(F1, "cup", 100, 100, 140, 140, 0.9, "a")])
    stream = pd.DataFrame(
        [
            _det(F1, "cup", 100, 100, 140, 140, 0.9, "a"),
            _det(F0, "cup", 101, 100, 141, 141, 0.5, "b"),
            _det(F2, "cup", 100, 99, 140, 140, 0.7, "c"),
        ]
    )
    context = pd.DataFrame([{"frame_id": F1, "previous": F0, "next": F2}])
    pen = e03_penalties(df, context, stream, EMPTY_YOLO, EMPTY_POSE)
    assert np.isclose(pen.loc[0, "flicker"], 0.9 - 0.6)
    score = e03_score(df, pen)
    assert np.isclose(score[0], (1 - 0.9) + E03_WEIGHTS["cup_no_obj"] + E03_WEIGHTS["flicker"] * 0.3)


def test_combine_is_rank_based():
    e03 = np.array([0.1, 0.5, 0.9])
    app = np.array([0.9, 0.5, 0.1])
    geo = np.array([0.2, 0.2, 0.2])
    s = E21.combine(e03, app, geo)
    # e03 весит вдвое больше app, поэтому порядок задаёт e03; geo одинаков и даёт всем средний ранг
    assert s[0] < s[1] < s[2]
    assert np.allclose(E21.combine(e03 * 100, app + 5, geo), s)  # важен только порядок компонент
