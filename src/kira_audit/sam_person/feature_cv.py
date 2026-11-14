"""Оценка признаков SAM внутри класса person по дням train.

python -m kira_audit.sam_person.feature_cv --data data --feats sam_person_feats.csv

Печатает AP внутри person на каждом дне для 1 − confidence, для каждого признака отдельно
и для штрафа «маска от точки уходит ниже бокса» поверх 1 − confidence.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from kira_audit.cv import ap_score


def by_day(frame: pd.DataFrame, score: np.ndarray) -> list[float]:
    score = np.asarray(score, dtype=float)
    return [
        round(ap_score(frame.error[frame.day == d], score[(frame.day == d).to_numpy()]), 3)
        for d in sorted(frame.day.unique())
    ]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data")
    p.add_argument("--feats", default="sam_person_feats.csv")
    p.add_argument("--threshold", type=float, default=0.25, help="порог sp_y2shift для штрафа")
    p.add_argument("--weight", type=float, default=0.3)
    a = p.parse_args()
    train = pd.read_csv(Path(a.data) / "train.csv", dtype={"id": str})
    train = train[train.class_name == "person"].reset_index(drop=True)
    train["day"] = train.frame_id.str.extract(r"_(\d{8})_")[0]
    feats = pd.read_csv(a.feats, dtype={"id": str}).set_index("id").loc[train.id].reset_index(drop=True)
    base = (1 - train.confidence).to_numpy()
    print("person:", len(train), "боксов,", int(train.error.sum()), "ошибок; дни", sorted(train.day.unique()))
    print("1 - confidence", by_day(train, base))
    for col in feats.columns:
        v = feats[col].fillna(feats[col].median()).to_numpy()
        print(f"{col:12s} выше=ошибка {by_day(train, v)}  ниже=ошибка {by_day(train, -v)}")
    fired = (feats.sp_y2shift.fillna(0) > a.threshold).to_numpy()
    print(
        f"штраф sp_y2shift > {a.threshold}: сработал {int(fired.sum())},",
        f"ошибок {int(train.error[fired].sum())}; AP",
        by_day(train, base + a.weight * fired),
    )


if __name__ == "__main__":
    main()
