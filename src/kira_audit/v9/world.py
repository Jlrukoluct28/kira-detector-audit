"""Independent open-vocabulary YOLO-World detector with fixed prompts."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import ultralytics.utils.torch_utils as tu
from PIL import Image
from ultralytics import YOLOWorld

from .features import features

NAMES = [
    "person",
    "human hand",
    "cup",
    "serving tray",
    "plate",
    "mobile phone",
    "bag",
    "jacket",
    "bottle",
    "glass",
]


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data")
    p.add_argument("--out", default="artifacts/v9-visual")
    p.add_argument("--device", default="0" if torch.cuda.is_available() else "cpu")
    p.add_argument("--threads", type=int, default=2)
    a = p.parse_args(argv)
    torch.set_num_threads(a.threads)
    tu.NUM_THREADS = a.threads
    root = Path(a.data)
    out = Path(a.out)
    cache = out / "world_cache"
    cache.mkdir(parents=True, exist_ok=True)
    model_path = out / "world_custom.pt"
    if not model_path.exists():
        model = YOLOWorld("yolov8l-worldv2.pt")
        model.set_classes(NAMES)
        if hasattr(model.model, "clip_model"):
            model.model.clip_model = None
        model.save(model_path)
    model = YOLOWorld(model_path)
    (out / "world_config.json").write_text(
        json.dumps(
            dict(model="yolov8l-worldv2.pt", names=NAMES, full_size=1280, crop_size=640, conf=0.01, iou=0.7),
            indent=2,
        )
    )

    def infer(im, key, offset, size):
        file = cache / (key + ".npz")
        if file.exists():
            d = np.load(file)
            return d["boxes"], d["probs"]
        pred = model.predict(im, imgsz=size, conf=0.01, iou=0.7, max_det=300, device=a.device, verbose=False)[
            0
        ]
        boxes = pred.boxes.xyxy.cpu().numpy() + np.tile(offset, 2)
        probs = np.zeros((len(boxes), 10), np.float32)
        if len(boxes):
            probs[np.arange(len(boxes)), pred.boxes.cls.cpu().numpy().astype(int)] = (
                pred.boxes.conf.cpu().numpy()
            )
        else:
            boxes = np.zeros((1, 4))
            probs = np.zeros((1, 10))
        np.savez_compressed(file, boxes=boxes, probs=probs)
        return boxes, probs

    for split in ["train", "test"]:
        rows = pd.read_csv(root / f"{split}.csv").query('class_name != "table"').reset_index(drop=True)
        rows.class_name = rows.class_name.replace({"nude_hand": "nude_hands"})
        records = []
        images = {}
        start = time.time()
        for i, r in enumerate(rows.itertuples()):
            if r.frame_id not in images:
                images[r.frame_id] = Image.open(root / (r.frame_id + ".jpg")).convert("RGB")
            im = images[r.frame_id]
            b = np.array([r.x1, r.y1, r.x2, r.y2])
            c = (b[:2] + b[2:]) / 2
            wh = np.maximum(2 * (b[2:] - b[:2]), 80)
            cb = np.r_[np.floor(np.maximum(c - wh / 2, 0)), np.ceil(np.minimum(c + wh / 2, im.size))].astype(
                int
            )
            rec = {"id": r.id}
            for mode, pic, key, offset, size in [
                ("full", im, "full_" + r.frame_id, [0, 0], 1280),
                ("crop", im.crop(tuple(cb)), "crop_" + str(r.id), cb[:2], 640),
            ]:
                boxes, probs = infer(pic, key, offset, size)
                rec.update({mode + "_" + k: v for k, v in features(b, boxes, probs, r.class_name).items()})
            records.append(rec)
            dest = out / f"world_{split}.csv"
            tmp = dest.with_suffix(".partial.csv")
            pd.DataFrame(records).to_csv(tmp, index=False)
            tmp.replace(dest)
            if i % 20 == 0 or i == len(rows) - 1:
                print(split, i + 1, "/", len(rows), "elapsed", round(time.time() - start), flush=True)


if __name__ == "__main__":
    main()
