"""Признаки «серии» для person: тот же человек на том же месте в кадрах рядом по времени.

Идея (Гоша): детектор рисует сидящего то полным, то обрезанным по столу. Самый высокий бокс того же
человека за серию кадров считаем «истинной» высотой; если текущий бокс заметно короче, он обрезан.

«Тот же человек» в другом кадре: бокс person, который по горизонтали перекрывается с нашим
(IoU отрезков [x1, x2] не меньше ``min_x_iou``) и начинается примерно на той же высоте
(|y1 − y1'| не больше ``max(min_top_px, top_frac · h)``). В каждом кадре берётся одна лучшая пара.
Обрезка по столу меняет низ бокса, а не верх и не ширину, поэтому сравниваем именно их.

Колонки результата (на каждую строку ``df``; для не-person всё NaN):

* ``series_n`` — число кадров серии с найденным боксом, включая текущий кадр;
* ``series_max_h``, ``series_med_h`` — максимальная и медианная высота по серии (px);
* ``h_ratio_max``, ``h_ratio_med`` — наша высота, делённая на них;
* ``y2_gap_max`` — насколько самый низкий низ серии ниже нашего (px, ≥ 0).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

COLUMNS = ["series_n", "series_max_h", "series_med_h", "h_ratio_max", "h_ratio_med", "y2_gap_max"]
FRAME_TIME = r"_(\d{8}_\d{6})$"


@dataclass(frozen=True)
class SeriesConfig:
    window_s: float = 35.0  # ±35 с: предыдущий и следующий кадр (шаг 30 с)
    min_x_iou: float = 0.5
    min_top_px: float = 25.0
    top_frac: float = 0.2
    cls: str = "person"


def frame_time(frame_id: pd.Series) -> pd.Series:
    """Время кадра из ``frame_id`` (…_YYYYMMDD_HHMMSS)."""
    return pd.to_datetime(frame_id.str.extract(FRAME_TIME)[0], format="%Y%m%d_%H%M%S")


def _x_iou(x1: float, x2: float, ox1: np.ndarray, ox2: np.ndarray) -> np.ndarray:
    inter = np.clip(np.minimum(x2, ox2) - np.maximum(x1, ox1), 0, None)
    return inter / ((x2 - x1) + (ox2 - ox1) - inter + 1e-9)


def series_features(
    df: pd.DataFrame, source: pd.DataFrame, cfg: SeriesConfig = SeriesConfig()
) -> pd.DataFrame:
    """Признаки серии для строк ``df`` по детекциям ``source`` (stream или пул, координаты 1280×720).

    Текущий кадр в серию входит всегда: сам бокс берётся из ``df``. Кадры ``source`` с тем же
    ``frame_id`` пропускаются, чтобы не учитывать бокс дважды.
    """
    out = pd.DataFrame(np.nan, index=df.index, columns=COLUMNS)
    target = df[df["class_name"] == cfg.cls]
    if target.empty:
        return out
    src = source[source["class_name"] == cfg.cls].copy()
    src["t"] = frame_time(src["frame_id"])
    src = src.sort_values("t")
    src_t = src["t"].to_numpy()
    window = np.timedelta64(int(cfg.window_s * 1000), "ms")
    times = frame_time(target["frame_id"])

    for idx, row in target.iterrows():
        t = times.loc[idx].to_datetime64()
        lo, hi = np.searchsorted(src_t, t - window, "left"), np.searchsorted(src_t, t + window, "right")
        near = src.iloc[lo:hi]
        near = near[near["frame_id"] != row["frame_id"]]
        h = row["y2"] - row["y1"]
        heights, bottoms = [h], [row["y2"]]
        if len(near):
            xi = _x_iou(row["x1"], row["x2"], near["x1"].to_numpy(), near["x2"].to_numpy())
            top_ok = np.abs(near["y1"].to_numpy() - row["y1"]) <= max(cfg.min_top_px, cfg.top_frac * h)
            cand = near.assign(xi=xi)[(xi >= cfg.min_x_iou) & top_ok]
            if len(cand):
                best = cand.sort_values("xi", ascending=False).drop_duplicates("frame_id")
                heights += (best["y2"] - best["y1"]).tolist()
                bottoms += best["y2"].tolist()
        max_h, med_h = float(np.max(heights)), float(np.median(heights))
        out.loc[idx] = [len(heights), max_h, med_h, h / max_h, h / med_h, max(bottoms) - row["y2"]]
    return out
