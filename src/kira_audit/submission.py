"""Сборка и проверка submission.csv."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def rank_to_unit(score: pd.Series | np.ndarray) -> np.ndarray:
    """Переводит любые числа в (0, 1] по рангу. AP зависит только от порядка,
    поэтому так удобно усреднять разные модели и укладываться в диапазон [0, 1]."""
    return pd.Series(np.asarray(score, dtype=float)).rank(pct=True, method="average").to_numpy()


def validate(submission: pd.DataFrame, template: pd.DataFrame) -> list[str]:
    """Возвращает список проблем (пустой список = файл готов к отправке)."""
    problems: list[str] = []
    if list(submission.columns) != ["id", "score"]:
        problems.append(f"колонки должны быть ['id', 'score'], а не {list(submission.columns)}")
        return problems
    ids = submission["id"].astype(str)
    if ids.duplicated().any():
        problems.append(f"дубликаты id: {int(ids.duplicated().sum())}")
    missing = set(template["id"].astype(str)) - set(ids)
    extra = set(ids) - set(template["id"].astype(str))
    if missing:
        problems.append(f"нет {len(missing)} id из sample_submission (например {sorted(missing)[:3]})")
    if extra:
        problems.append(f"лишние id: {len(extra)} (например {sorted(extra)[:3]})")
    score = pd.to_numeric(submission["score"], errors="coerce")
    if score.isna().any() or not np.isfinite(score.fillna(0)).all():
        problems.append("в score есть NaN/inf/не числа")
    elif not score.between(0, 1).all():
        problems.append("score должен лежать в [0, 1] (используйте rank_to_unit)")
    elif score.nunique() < 2:
        problems.append("все score одинаковые: AP будет равна доле ошибок")
    return problems


def write_submission(
    ids: pd.Series | np.ndarray,
    score: pd.Series | np.ndarray,
    template: pd.DataFrame,
    path: str | Path = "submission.csv",
) -> pd.DataFrame:
    """Собирает файл в порядке шаблона, проверяет и сохраняет. При проблемах — ValueError."""
    sub = pd.DataFrame({"id": np.asarray(ids).astype(str), "score": np.asarray(score, dtype=float)})
    sub = template[["id"]].astype({"id": str}).merge(sub, on="id", how="left", validate="one_to_one")
    problems = validate(sub, template)
    if problems:
        raise ValueError("submission не прошёл проверку: " + "; ".join(problems))
    sub.to_csv(path, index=False)
    return sub
