"""Финальный сабмит (Public 0.928): база Ники + поза person + поправка для рук + имитатор для рук.

Шаги (все без обучения на метках, кроме самого имитатора и базы):

1. ``rank(base)`` — ранг сабмита базовой модели (v15 Ники).
2. ``+ 0.2 · pose_iou_gap + 0.2 · leg_extension`` для person (E28, ``kira_audit.person_pose``).
3. ``− 0.08`` для всех nude_hands (E29): на тестовых днях доля ошибок у рук ниже, чем в train;
   величина подобрана по трём пробам Public (−0.15 / 0 / +0.15), см. docs/FINAL_SOLUTION.md.
4. Перестановка рук между собой (E30): места рук в очереди не меняются, порядок внутри них задаётся
   ``rank(score рук) + 0.75 · rank(imitator_gap)``, где ``imitator_gap = 1 − max(IoU · √conf)`` с боксами
   имитатора разметчика того же класса (YOLO11m, дообученный на ручных боксах train).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .person_pose.features import blend
from .rules import iou_matrix
from .submission import rank_to_unit

HAND_SHIFT = -0.08
IMITATOR_WEIGHT = 0.75
IMITATOR_MIN_CONF = 0.05
BOX = ["x1", "y1", "x2", "y2"]


def imitator_gap(
    rows: pd.DataFrame, imitator: pd.DataFrame, min_conf: float = IMITATOR_MIN_CONF
) -> np.ndarray:
    """1 − max(IoU · √conf) с боксами имитатора того же класса в том же кадре; 1, если боксов нет."""
    imitator = imitator[imitator["conf"] >= min_conf]
    by_key = {key: g for key, g in imitator.groupby(["frame_id", "class_name"])}
    out = np.ones(len(rows))
    for i, r in enumerate(rows.itertuples()):
        g = by_key.get((r.frame_id, r.class_name))
        if g is None:
            continue
        iou = iou_matrix([[r.x1, r.y1, r.x2, r.y2]], g[BOX].to_numpy(float))[0]
        out[i] = 1.0 - float((iou * np.sqrt(g["conf"].to_numpy(float))).max())
    return out


def rerank_within(score: np.ndarray, mask: np.ndarray, inner: np.ndarray) -> np.ndarray:
    """Переставляет значения ``score`` внутри строк ``mask`` по возрастанию ``inner``.

    Набор значений у этих строк (то есть их места в общей очереди) не меняется, остальные строки не трогаются.
    """
    out = np.asarray(score, dtype=float).copy()
    idx = np.where(mask)[0]
    if len(idx) > 1:
        order = np.argsort(np.argsort(np.asarray(inner, float)[idx], kind="stable"), kind="stable")
        out[idx] = np.sort(out[idx])[order]
    return out


def final_score(
    base: np.ndarray,
    rows: pd.DataFrame,
    pose: pd.DataFrame,
    keypoints: list[pd.DataFrame],
    imitator: pd.DataFrame,
    hand_shift: float = HAND_SHIFT,
    imitator_weight: float = IMITATOR_WEIGHT,
) -> np.ndarray:
    """Итоговый score (без нормировки) для строк ``rows`` в их порядке."""
    hands = (rows["class_name"] == "nude_hands").to_numpy()
    raw = blend(base, rows, pose, keypoints) + hand_shift * hands
    if imitator_weight == 0 or hands.sum() < 2:
        return raw
    inner = np.zeros(len(rows))
    gap = imitator_gap(rows, imitator)
    inner[hands] = rank_to_unit(raw[hands]) + imitator_weight * rank_to_unit(gap[hands])
    return rerank_within(raw, hands, inner)
