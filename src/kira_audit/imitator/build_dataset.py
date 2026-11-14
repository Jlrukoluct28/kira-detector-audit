"""Датасет YOLO для «имитатора разметчика»: ручные боксы train, 9 классов, разбиения по дням.

python -m kira_audit.imitator.build_dataset --data ПУТЬ_К_ДАННЫМ --out imitator_pkg

Результат (в git не кладём): images/ (170 кадров train + test), labels/ (только train),
val25_train.txt (кадры 26.10), val26_train.txt (кадры 25.10), full_train.txt (оба дня),
all_frames.txt (все кадры для предсказаний), classes.txt.
Пути в списках начинаются с ./images/: так Ultralytics находит labels/ рядом.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

CLASSES = [
    "person",
    "nude_hands",
    "cup",
    "tray",
    "table",
    "phone",
    "personal_items",
    "empty_plate",
    "full_plate",
]
ALIASES = {"nude_hand": "nude_hands", "white_napkin": "napkin"}


def day_of(frame_id: str) -> str:
    return frame_id.split("_")[4]


def build(data: Path, out: Path) -> dict[str, int]:
    human = pd.read_csv(data / "human_boxes_train.csv")
    human["class_name"] = human["class_name"].replace(ALIASES)
    human = human[human["class_name"].isin(CLASSES)]
    train_frames = sorted(pd.read_csv(data / "train_context.csv")["frame_id"])
    test_frames = sorted(pd.read_csv(data / "test.csv")["frame_id"].unique())

    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "labels").mkdir(parents=True, exist_ok=True)
    for frame in train_frames + test_frames:
        shutil.copy(data / f"{frame}.jpg", out / "images" / f"{frame}.jpg")
    for frame in train_frames:
        lines = []
        for r in human[human["frame_id"] == frame].itertuples():
            cx, cy, w, h = np.clip([r.cx, r.cy, r.w, r.h], 0, 1)
            lines.append(f"{CLASSES.index(r.class_name)} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
        (out / "labels" / f"{frame}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))

    splits = {
        "val25": [f for f in train_frames if day_of(f) == "20261026"],  # учим на 26.10, проверяем 25.10
        "val26": [f for f in train_frames if day_of(f) == "20261025"],
        "full": train_frames,
    }
    for name, frames in splits.items():
        (out / f"{name}_train.txt").write_text("\n".join(f"./images/{f}.jpg" for f in frames) + "\n")
    (out / "all_frames.txt").write_text("\n".join(train_frames + test_frames) + "\n")
    (out / "classes.txt").write_text("\n".join(CLASSES) + "\n")
    return {name: len(frames) for name, frames in splits.items()}


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("imitator_pkg"))
    args = parser.parse_args()
    print(build(args.data, args.out))


if __name__ == "__main__":
    main()
