import numpy as np
import pandas as pd

from kira_audit.rules import E03N, FABLE, iou_matrix, penalties, score


def _det(det_id, frame, cls, conf, x1, y1, x2, y2):
    return dict(id=det_id, frame_id=frame, class_name=cls, confidence=conf, x1=x1, y1=y1, x2=x2, y2=y2)


def _setup(rows, neighbours=()):
    df = pd.DataFrame(rows)
    stream = pd.concat([df, pd.DataFrame(list(neighbours))], ignore_index=True).rename(
        columns={"id": "detection_id"}
    )
    context = pd.DataFrame({"frame_id": ["f1"], "previous": ["f0"], "next": ["f2"]})
    return df, context, stream


def test_iou_matrix():
    iou = iou_matrix([[0, 0, 10, 10]], [[0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30]])
    assert np.allclose(iou, [[1.0, 1 / 3, 0.0]], atol=1e-6)


def test_duplicate_penalises_weaker_box_only():
    df, ctx, stream = _setup(
        [_det("a", "f1", "cup", 0.9, 100, 100, 140, 140), _det("b", "f1", "cup", 0.6, 105, 100, 145, 140)]
    )
    pen = penalties(df, ctx, stream, E03N)
    assert pen["duplicate"].tolist() == [0.0, 0.2]


def test_track_conf_signed_and_clipped():
    rows = [
        _det("a", "f1", "person", 0.9, 100, 100, 200, 300),
        _det("b", "f1", "person", 0.5, 600, 100, 700, 300),
    ]
    nbs = [
        _det("p1", "f0", "person", 0.7, 100, 100, 200, 300),
        _det("n1", "f2", "person", 0.5, 100, 100, 200, 300),
        _det("p2", "f0", "person", 0.9, 600, 100, 700, 300),
        _det("n2", "f2", "nude_hands", 0.9, 600, 100, 700, 300),  # другой класс: не пара
    ]
    df, ctx, stream = _setup(rows, nbs)
    clipped = penalties(df, ctx, stream, E03N)["track_conf"].to_numpy()
    signed = penalties(df, ctx, stream, FABLE)["track_conf"].to_numpy()
    assert np.allclose(clipped, [0.3 * 0.3, 0.0])  # среднее (0.2, 0.4) × 0.3; отрицательная разница обнулена
    assert np.allclose(signed, [0.5 * 0.3, 0.5 * -0.4])


def test_no_neighbours_gives_zero_track_penalty():
    df, ctx, stream = _setup([_det("a", "f1", "tray", 0.8, 300, 300, 400, 360)])
    assert penalties(df, ctx, stream, FABLE)["track_conf"].tolist() == [0.0]


def test_class_rules_and_aliases():
    rows = [
        _det("h", "f1", "nude_hand", 0.8, 1230, 300, 1255, 325),  # алиас, 25 px до правого края
        _det("c", "f1", "cup", 0.8, 500, 300, 526, 330),  # ширина 26 px
        _det("p", "f1", "person", 0.8, 300, 400, 450, 600),  # низ ниже 75% кадра
        _det("t", "f1", "table", 0.9, 600, 300, 800, 420),
    ]
    df, ctx, stream = _setup(rows)
    old, new = penalties(df, ctx, stream, E03N), penalties(df, ctx, stream, FABLE)
    assert old["hand_edge"].tolist() == [0.0, 0.0, 0.0, 0.0]  # порог 14.4 px
    assert new["hand_edge"].tolist() == [0.3, 0.0, 0.0, 0.0]  # порог 36 px
    assert old["cup_narrow"].sum() == 0 and new["cup_narrow"].tolist() == [0.0, 0.2, 0.0, 0.0]
    assert new["person_low"].tolist() == [0.0, 0.0, 0.05, 0.0]


def test_score_range_and_order():
    rows = [
        _det("a", "f1", "cup", 0.9, 100, 100, 140, 140),
        _det("b", "f1", "cup", 0.6, 105, 100, 145, 140),
        _det("c", "f1", "tray", 0.7, 300, 300, 400, 360),
    ]
    df, ctx, stream = _setup(rows)
    result = score(df, ctx, stream)
    assert result.min() == 0.0 and result.max() == 1.0
    assert result.argmax() == 1 and result.argmin() == 0
