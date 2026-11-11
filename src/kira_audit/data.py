"""Загрузка данных соревнования.

Корень данных ищется в таком порядке:
1. аргумент ``root``;
2. переменная окружения ``DATA_ROOT``;
3. папка ``data/`` в корне репозитория;
4. Kaggle: ``/kaggle/input/**`` (папка, где лежит sample_submission.csv).
"""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

REQUIRED_FILES = ("train.csv", "test.csv", "sample_submission.csv", "train_frames.csv")
EXCLUDED_CLASSES = frozenset({"table"})  # столы в test не оцениваются
DAY_PATTERN = r"_(\d{8})_"  # GENERAL_mishka_1_5_20261025_000000 -> 20261025


def _has_files(path: Path) -> bool:
    return all((path / name).is_file() for name in REQUIRED_FILES)


def find_data_root(root: str | Path | None = None) -> Path:
    candidates: list[Path] = []
    if root:
        candidates.append(Path(root))
    if os.environ.get("DATA_ROOT"):
        candidates.append(Path(os.environ["DATA_ROOT"]))
    candidates.append(Path(__file__).resolve().parents[2] / "data")
    kaggle_input = Path("/kaggle/input")
    if kaggle_input.exists():
        candidates += [p.parent for p in sorted(kaggle_input.rglob("sample_submission.csv"))]
    for candidate in candidates:
        if _has_files(candidate):
            return candidate
    raise FileNotFoundError(
        f"Не нашёл данные ({', '.join(REQUIRED_FILES)}). "
        "Положите файлы в data/ или задайте DATA_ROOT. См. data/README.md"
    )


def add_day(df: pd.DataFrame) -> pd.DataFrame:
    """Добавляет колонку ``day`` (строка YYYYMMDD) из frame_id."""
    out = df.copy()
    out["day"] = out["frame_id"].str.extract(DAY_PATTERN)[0]
    if out["day"].isna().any():
        raise ValueError("Не удалось извлечь день из frame_id")
    return out


def load_data(root: str | Path | None = None) -> dict[str, pd.DataFrame]:
    """Возвращает словарь train / test / template / frames (id читается как строка)."""
    data_root = find_data_root(root)
    train = add_day(pd.read_csv(data_root / "train.csv", dtype={"id": str}))
    test = add_day(pd.read_csv(data_root / "test.csv", dtype={"id": str}))
    template = pd.read_csv(data_root / "sample_submission.csv", dtype={"id": str})
    frames = pd.read_csv(data_root / "train_frames.csv")
    assert "error" in train.columns and "error" not in test.columns
    assert train["id"].is_unique and test["id"].is_unique
    assert set(train["id"]).isdisjoint(test["id"])
    return {"train": train, "test": test, "template": template, "frames": frames}


def scored(df: pd.DataFrame) -> pd.DataFrame:
    """Только оцениваемые классы (без table), как в тесте."""
    return df[~df["class_name"].isin(EXCLUDED_CLASSES)].reset_index(drop=True)
