"""Локальная валидация: «учимся на одном дне, проверяем на другом».

Метрика совпадает с лидербордом: ``sklearn.metrics.average_precision_score``,
считается отдельно на каждом дне, затем усредняется. Столы исключены.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from .data import scored

# fit_predict(train_part, valid_part) -> score для каждой строки valid_part (выше = вероятнее ошибка)
FitPredict = Callable[[pd.DataFrame, pd.DataFrame], np.ndarray]


def ap_score(y_true: pd.Series | np.ndarray, score: pd.Series | np.ndarray) -> float:
    y_true = np.asarray(y_true)
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(average_precision_score(y_true, score))


def leave_one_day_out(train: pd.DataFrame, fit_predict: FitPredict) -> pd.DataFrame:
    """Для каждого дня: обучение на остальных днях, оценка на этом.

    Возвращает таблицу по дням + строку ``mean`` со средним AP.
    """
    data = scored(train)
    rows = []
    for day in sorted(data["day"].unique()):
        valid = data[data["day"] == day]
        fit = data[data["day"] != day]
        score = np.asarray(fit_predict(fit, valid), dtype=float)
        if score.shape != (len(valid),):
            raise ValueError("fit_predict должен вернуть по одному score на строку valid")
        rows.append(
            {
                "day": day,
                "boxes": len(valid),
                "errors": int(valid["error"].sum()),
                "constant_ap": float(valid["error"].mean()),  # «ничего не умею»
                "ap": ap_score(valid["error"], score),
            }
        )
    result = pd.DataFrame(rows)
    mean_row = {
        "day": "mean",
        "boxes": result.boxes.sum(),
        "errors": result.errors.sum(),
        "constant_ap": result.constant_ap.mean(),
        "ap": result.ap.mean(),
    }
    return pd.concat([result, pd.DataFrame([mean_row])], ignore_index=True)


def baseline_confidence(_fit: pd.DataFrame, valid: pd.DataFrame) -> np.ndarray:
    """Бейзлайн организаторов: чем ниже confidence, тем вероятнее ошибка."""
    return (1 - valid["confidence"]).to_numpy()
