"""Правила-штрафы поверх бейзлайна ``1 − confidence`` (без внешних моделей и без картинок).

``score = (1 − confidence) + сумма штрафов``, затем min-max в [0, 1]. Чем выше, тем вероятнее ошибка.

Два готовых набора:

* ``E03N`` — E03 без YOLO-правил (4 правила), локально 0.845 (0.883 / 0.807);
* ``FABLE`` — E11–E13: сглаживание confidence по соседним кадрам вместо «вспышки»,
  рука у края кадра (36 px вместо 14.4), узкая чашка. Локально 0.883 (0.913 / 0.853).

Правило «узкий person у края кадра» (E14) оставлено выключенным: 2 строки в train, 0 в test.

Подробности и цифры: ``docs/reports/fable-2026-11-12.md``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

FRAME_W, FRAME_H = 1280, 720
ALIASES = {"nude_hand": "nude_hands", "white_napkin": "napkin"}
BOX = ["x1", "y1", "x2", "y2"]
PENALTY_COLUMNS = ["duplicate", "person_low", "hand_edge", "track_conf", "cup_narrow", "person_edge_narrow"]


@dataclass(frozen=True)
class RuleConfig:
    # дубль: IoU > порога с боксом того же класса с большим confidence в том же кадре
    duplicate_iou: float = 0.3
    duplicate_weight: float = 0.20
    # person: нижняя граница ниже доли высоты кадра
    person_low_frac: float = 0.75
    person_low_weight: float = 0.05
    # nude_hands: расстояние до границы кадра меньше порога (px)
    hand_edge_px: float = 0.02 * FRAME_H
    hand_edge_weight: float = 0.30
    # соседние кадры: разница confidence с совпавшим (IoU > порога) боксом, среднее по соседям
    track_iou: float = 0.3
    track_weight: float = 0.30
    track_signed: bool = False  # False: только «вспышка» (разница > 0), True: знаковая разница
    # cup: ширина бокса меньше порога (px)
    cup_narrow_px: float = 0.0
    cup_narrow_weight: float = 0.0
    # person: узкий бокс, прижатый к краю кадра (в кадр попала часть человека)
    person_edge_narrow_px: float = 0.0
    person_edge_narrow_weight: float = 0.0


E03N = RuleConfig()
FABLE = RuleConfig(
    hand_edge_px=0.05 * FRAME_H,
    track_weight=0.50,
    track_signed=True,
    cup_narrow_px=28.0,
    cup_narrow_weight=0.20,
)


def normalize_classes(df: pd.DataFrame) -> pd.DataFrame:
    """Приводит алиасы классов (``nude_hand → nude_hands`` и т. д.)."""
    out = df.copy()
    out["class_name"] = out["class_name"].replace(ALIASES)
    return out


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU каждого бокса из ``a`` (n×4) с каждым из ``b`` (m×4), формат xyxy."""
    a = np.asarray(a, dtype=float).reshape(-1, 4)
    b = np.asarray(b, dtype=float).reshape(-1, 4)
    iw = np.clip(np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
    ih = np.clip(np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
    inter = iw * ih
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


def load_context(root: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Читает контекст и stream-детекции train и test вместе: ``(context, stream)``."""
    root = Path(root)
    context = pd.concat(
        [pd.read_csv(root / f"{part}_context.csv") for part in ("train", "test")], ignore_index=True
    )
    stream = pd.concat(
        [pd.read_csv(root / f"{part}_stream_predictions.csv") for part in ("train", "test")],
        ignore_index=True,
    )
    return context, normalize_classes(stream)


def _track_diff(boxes: pd.DataFrame, neighbours: list[pd.DataFrame], cfg: RuleConfig) -> np.ndarray:
    """Средняя по соседним кадрам разница confidence с совпавшим боксом того же класса (0, если пары нет)."""
    conf = boxes["confidence"].to_numpy(dtype=float)
    diffs = np.full((len(neighbours), len(boxes)), np.nan)
    for k, other in enumerate(neighbours):
        if not len(other):
            continue
        iou = iou_matrix(boxes[BOX].to_numpy(), other[BOX].to_numpy())
        best = iou.argmax(axis=1)
        diff = conf - other["confidence"].to_numpy(dtype=float)[best]
        diffs[k] = np.where(iou.max(axis=1) > cfg.track_iou, diff, np.nan)
    if not cfg.track_signed:
        diffs = np.clip(diffs, 0, None)  # NaN остаётся NaN
    matched = np.isfinite(diffs).sum(axis=0)
    return np.where(matched > 0, np.nansum(diffs, axis=0) / np.maximum(matched, 1), 0.0)


def penalties(
    df: pd.DataFrame, context: pd.DataFrame, stream: pd.DataFrame, cfg: RuleConfig = FABLE
) -> pd.DataFrame:
    """Таблица штрафов (колонки ``PENALTY_COLUMNS``) с индексом как у ``df``."""
    df = normalize_classes(df)
    stream = normalize_classes(stream)
    out = pd.DataFrame(0.0, index=df.index, columns=PENALTY_COLUMNS)
    by_frame = {frame: part for frame, part in stream.groupby("frame_id")}
    ctx = context.drop_duplicates("frame_id").set_index("frame_id")
    empty = stream.iloc[:0]

    for frame, group in df.groupby("frame_id"):
        same_frame = by_frame.get(frame, group)
        neighbour_frames = []
        if frame in ctx.index:
            for col in ("previous", "next"):
                name = ctx.at[frame, col]
                if isinstance(name, str) and name in by_frame:
                    neighbour_frames.append(by_frame[name])
        for cls, boxes in group.groupby("class_name"):
            others = same_frame[same_frame["class_name"] == cls]
            iou = iou_matrix(boxes[BOX].to_numpy(), others[BOX].to_numpy())
            stronger = others["confidence"].to_numpy()[None, :] > boxes["confidence"].to_numpy()[:, None]
            out.loc[boxes.index, "duplicate"] = ((iou > cfg.duplicate_iou) & stronger).any(axis=1) * 1.0
            neighbours = [nb[nb["class_name"] == cls] if len(nb) else empty for nb in neighbour_frames]
            out.loc[boxes.index, "track_conf"] = _track_diff(boxes, neighbours, cfg)

    width = df["x2"] - df["x1"]
    edge = np.minimum.reduce([df["x1"], df["y1"], FRAME_W - df["x2"], FRAME_H - df["y2"]])
    person = df["class_name"] == "person"
    hands = df["class_name"] == "nude_hands"
    cup = df["class_name"] == "cup"
    out["duplicate"] *= cfg.duplicate_weight
    out["track_conf"] *= cfg.track_weight
    out["person_low"] = (person & (df["y2"] > cfg.person_low_frac * FRAME_H)) * cfg.person_low_weight
    out["hand_edge"] = (hands & (edge < cfg.hand_edge_px)) * cfg.hand_edge_weight
    out["cup_narrow"] = (cup & (width < cfg.cup_narrow_px)) * cfg.cup_narrow_weight
    side_edge = np.minimum(df["x1"], FRAME_W - df["x2"])
    out["person_edge_narrow"] = (
        person & (width < cfg.person_edge_narrow_px) & (side_edge < 5)
    ) * cfg.person_edge_narrow_weight
    return out


def raw_score(
    df: pd.DataFrame, context: pd.DataFrame, stream: pd.DataFrame, cfg: RuleConfig = FABLE
) -> np.ndarray:
    """``(1 − confidence) + штрафы`` без нормировки (удобно для CV: порядок тот же)."""
    return (1 - df["confidence"].to_numpy(dtype=float)) + penalties(df, context, stream, cfg).sum(
        axis=1
    ).to_numpy()


def score(
    df: pd.DataFrame,
    context: pd.DataFrame,
    stream: pd.DataFrame,
    images_dir: str | Path | None = None,
    cfg: RuleConfig = FABLE,
) -> np.ndarray:
    """Итоговый score в [0, 1] для каждой строки ``df`` (выше = вероятнее ошибка).

    ``images_dir`` не используется: пиксельные признаки проверены и отброшены (см. отчёт),
    параметр оставлен, чтобы сигнатура не менялась, когда появятся признаки по картинкам.
    """
    raw = raw_score(df, context, stream, cfg)
    span = raw.max() - raw.min()
    if span == 0:
        return np.full(len(raw), 0.5)
    return (raw - raw.min()) / span
