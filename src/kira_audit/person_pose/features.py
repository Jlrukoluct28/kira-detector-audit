"""Два признака геометрии person по позе и добавка к базовому score.

* ``pose_iou_gap`` = 1 − IoU нашего бокса с боксом того же человека у YOLO11x-pose.
  Ловит ложных person (pose-модель человека не видит) и слишком длинные боксы.
* ``leg_extension`` = насколько щиколотки, предсказанные ViTPose по нашему боксу, лежат ниже
  нижней границы бокса (в высотах бокса, от 0 до 1; среднее по нескольким кропам).
  Ловит обрезанных по столу: top-down модель дорисовывает ноги, даже когда они закрыты.

Добавка считается только для person: ``rank(base) + w_iou · pose_iou_gap + w_leg · leg_extension``.
Ничего не обучается, метки не используются.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..submission import rank_to_unit

W_IOU, W_LEG = 0.2, 0.2
ANKLES = [15, 16]


def _iou(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    iw = np.clip(np.minimum(box[2], boxes[:, 2]) - np.maximum(box[0], boxes[:, 0]), 0, None)
    ih = np.clip(np.minimum(box[3], boxes[:, 3]) - np.maximum(box[1], boxes[:, 1]), 0, None)
    inter = iw * ih
    area = (box[2] - box[0]) * (box[3] - box[1])
    return inter / (area + (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]) - inter + 1e-9)


def pose_iou_gap(rows: pd.DataFrame, pose: pd.DataFrame, min_match_iou: float = 0.1) -> np.ndarray:
    """1 − IoU с лучшим боксом pose-модели в том же кадре (1, если пары нет). Для не-person 0.

    ``pose``: колонки ``frame_id, x1, y1, x2, y2, conf``. Пара выбирается по ``IoU · (0.5 + conf)``.
    """
    by_frame = {
        f: (g[["x1", "y1", "x2", "y2"]].to_numpy(float), g["conf"].to_numpy(float))
        for f, g in pose.groupby("frame_id")
    }
    out = np.zeros(len(rows))
    for i, r in enumerate(rows.itertuples()):
        if r.class_name != "person":
            continue
        gap = 1.0
        if r.frame_id in by_frame:
            boxes, conf = by_frame[r.frame_id]
            iou = _iou(np.array([r.x1, r.y1, r.x2, r.y2], float), boxes)
            j = int(np.argmax(iou * (0.5 + conf)))
            if iou[j] > min_match_iou:
                gap = 1.0 - float(iou[j])
        out[i] = gap
    return out


def leg_extension(rows: pd.DataFrame, keypoints: list[pd.DataFrame]) -> np.ndarray:
    """Средняя по кропам глубина щиколоток ниже бокса, в высотах бокса, обрезанная в [0, 1]. Для не-person 0.

    ``keypoints``: таблицы ``id, kpts`` (JSON 17×3: x, y, score в пикселях кадра), по одной на кроп.
    """
    out = np.zeros(len(rows))
    tables = [k.drop_duplicates("id").set_index("id")["kpts"] for k in keypoints]
    for i, r in enumerate(rows.itertuples()):
        if r.class_name != "person":
            continue
        values = []
        for table in tables:
            if r.id in table.index:
                k = np.array(json.loads(table.at[r.id]))
                depth = (k[ANKLES, 1].mean() - r.y2) / (r.y2 - r.y1)
                values.append(float(np.clip(depth, 0, 1)))
        out[i] = float(np.mean(values)) if values else 0.0
    return out


def load_artifacts(directory: str | Path) -> tuple[pd.DataFrame, list[pd.DataFrame]]:
    """Читает ``yolo11x_pose.csv`` и все ``vitpose_*.csv`` из папки (см. ``extract.py``)."""
    directory = Path(directory)
    pose = pd.read_csv(directory / "yolo11x_pose.csv")
    files = sorted(directory.glob("vitpose_*.csv"))
    if not files:
        raise FileNotFoundError(f"В {directory} нет vitpose_*.csv: запустите person_pose.extract vitpose")
    return pose, [pd.read_csv(f, dtype={"id": str}) for f in files]


def blend(
    base: np.ndarray,
    rows: pd.DataFrame,
    pose: pd.DataFrame,
    keypoints: list[pd.DataFrame],
    w_iou: float = W_IOU,
    w_leg: float = W_LEG,
) -> np.ndarray:
    """``rank(base) + w_iou · pose_iou_gap + w_leg · leg_extension`` (без нормировки)."""
    base = np.asarray(base, dtype=float)
    if len(base) != len(rows) or not np.isfinite(base).all():
        raise ValueError("base: по одному конечному score на строку rows")
    return rank_to_unit(base) + w_iou * pose_iou_gap(rows, pose) + w_leg * leg_extension(rows, keypoints)
