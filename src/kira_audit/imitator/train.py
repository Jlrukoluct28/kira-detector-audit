"""Обучение имитатора разметчика (YOLO11m, GPU) и предсказания по всем целевым кадрам.

Запуск из папки, собранной build_dataset (Colab T4: около 50 минут на три модели):

    pip install ultralytics
    python -m kira_audit.imitator.train --root imitator_pkg --epochs 80

Для финального сабмита нужна только модель full (--folds full). val25 / val26 нужны для проверки по дням.
Результат: imit_<fold>.csv (frame_id, class_name, conf, x1, y1, x2, y2) и runs/<fold>/weights/last.pt.
Веса базовой модели (публичные): https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo11m.pt
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd

TRAIN_ARGS = dict(
    seed=0,
    patience=1000,
    val=False,
    plots=False,
    workers=4,
    cache=True,
    amp=True,
    mosaic=1.0,
    close_mosaic=15,
    mixup=0.0,
    copy_paste=0.0,
    degrees=0.0,
    translate=0.1,
    scale=0.3,
    fliplr=0.5,
    hsv_h=0.015,
    hsv_s=0.5,
    hsv_v=0.4,
    erasing=0.0,
    cos_lr=True,
    warmup_epochs=3,
)


def main() -> None:
    from ultralytics import YOLO

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", type=Path, default=Path("imitator_pkg"))
    p.add_argument("--model", default="yolo11m.pt")
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--imgsz", type=int, default=1280)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--device", default="0")
    p.add_argument("--folds", default="val25,val26,full")
    a = p.parse_args()
    root = a.root.resolve()
    classes = (root / "classes.txt").read_text().split()
    frames = (root / "all_frames.txt").read_text().split()
    for fold in a.folds.split(","):
        t0 = time.time()
        names = "".join(f"  {i}: {c}\n" for i, c in enumerate(classes))
        yaml = root / f"{fold}.yaml"
        yaml.write_text(
            f"path: {root.as_posix()}\ntrain: {fold}_train.txt\nval: {fold}_train.txt\nnames:\n{names}"
        )
        YOLO(a.model).train(
            data=str(yaml),
            epochs=a.epochs,
            imgsz=a.imgsz,
            batch=a.batch,
            device=a.device,
            project=str(root / "runs"),
            name=fold,
            exist_ok=True,
            **TRAIN_ARGS,
        )
        model = YOLO(str(root / "runs" / fold / "weights" / "last.pt"))
        rows = []
        for i in range(0, len(frames), 8):
            batch = frames[i : i + 8]
            results = model.predict(
                [str(root / "images" / f"{f}.jpg") for f in batch],
                imgsz=a.imgsz,
                conf=0.02,
                iou=0.6,
                max_det=300,
                verbose=False,
                device=a.device,
            )
            for frame, r in zip(batch, results):
                boxes = r.boxes.xyxy.cpu().numpy()
                for b, s, c in zip(boxes, r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy()):
                    rows.append(
                        dict(
                            frame_id=frame,
                            class_name=classes[int(c)],
                            conf=float(s),
                            x1=b[0],
                            y1=b[1],
                            x2=b[2],
                            y2=b[3],
                        )
                    )
        pd.DataFrame(rows).to_csv(root / f"imit_{fold}.csv", index=False)
        print(f"=== {fold}: {time.time() - t0:.0f} с, боксов {len(rows)} -> imit_{fold}.csv", flush=True)


if __name__ == "__main__":
    main()
