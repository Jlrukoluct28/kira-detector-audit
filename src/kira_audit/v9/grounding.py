"""Fixed-prompt Grounding DINO features. Does not read target labels.

Each detector runs independently of competition labels, both full image and
an expanded crop centred on the supplied box. Coordinates stay in pixels.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

from .features import features

MODEL = "IDEA-Research/grounding-dino-tiny"
REVISION = "a2bb814dd30d776dcf7e30523b00659f4f141c71"
NAMES = ["person", "hand", "cup", "tray", "plate", "phone", "bag", "jacket", "bottle", "glass"]
PROMPT = ". ".join(NAMES) + "."
TARGET = {"person": 0, "nude_hands": 1, "cup": 2, "tray": 3}


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data")
    p.add_argument("--out", default="artifacts/v9-visual")
    p.add_argument("--split", choices=["train", "test"], default="train")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--threads", type=int, default=6)
    p.add_argument("--limit", type=int, default=0)
    a = p.parse_args(argv)
    torch.set_num_threads(a.threads)
    root = Path(a.data)
    out = Path(a.out)
    cache = out / "grounding_cache"
    cache.mkdir(exist_ok=True, parents=True)
    rows = pd.read_csv(root / f"{a.split}.csv").query('class_name != "table"').reset_index(drop=True)
    rows.class_name = rows.class_name.replace({"nude_hand": "nude_hands"})
    if a.limit:
        rows = rows.head(a.limit)
    proc = AutoProcessor.from_pretrained(MODEL, revision=REVISION)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(MODEL, revision=REVISION).eval().to(a.device)
    encoded = proc.tokenizer(PROMPT, return_offsets_mapping=True)
    spans = []
    pos = 0
    for n in NAMES:
        start = PROMPT.index(n, pos)
        end = start + len(n)
        pos = end
        spans.append([i for i, (u, v) in enumerate(encoded["offset_mapping"]) if u < end and v > start])
    assert all(spans)

    def infer(im, key, offset, edge):
        f = cache / (key + ".npz")
        if f.exists():
            z = np.load(f)
            return z["boxes"], z["probs"]
        inp = proc(
            images=im,
            text=PROMPT,
            return_tensors="pt",
            size={"shortest_edge": edge, "longest_edge": int(edge * 1.667)},
        ).to(a.device)
        with torch.inference_mode():
            pred = model(**inp)
        b = pred.pred_boxes[0].float().cpu().numpy()
        boxes = np.concatenate([b[:, :2] - b[:, 2:] / 2, b[:, :2] + b[:, 2:] / 2], axis=1)
        boxes = boxes * np.array([im.width, im.height] * 2) + np.tile(offset, 2)
        probs = pred.logits[0].sigmoid().float().cpu().numpy()
        probs = np.stack([probs[:, ix].mean(1) for ix in spans], 1)
        np.savez_compressed(f, boxes=boxes.astype("float32"), probs=probs.astype("float32"))
        return boxes, probs

    (out / "grounding_config.json").write_text(
        json.dumps(
            dict(
                model=MODEL,
                prompt=PROMPT,
                names=NAMES,
                full_short_edge=800,
                crop_short_edge=480,
                crop_scale=2.0,
                min_crop_size=80,
                model_commit=getattr(model.config, "_commit_hash", None),
            ),
            indent=2,
        )
    )
    records = []
    images = {}
    start = time.time()
    for i, r in enumerate(rows.itertuples()):
        if r.frame_id not in images:
            images[r.frame_id] = Image.open(root / (r.frame_id + ".jpg")).convert("RGB")
        im = images[r.frame_id]
        box = np.array([r.x1, r.y1, r.x2, r.y2], float)
        center = (box[:2] + box[2:]) / 2
        wh = np.maximum(2 * (box[2:] - box[:2]), 80)
        cropbox = np.r_[
            np.floor(np.maximum(center - wh / 2, 0)), np.ceil(np.minimum(center + wh / 2, im.size))
        ].astype(int)
        rec = {"id": r.id}
        for mode, pic, key, offset, edge in [
            ("full", im, "full_" + r.frame_id, [0, 0], 800),
            ("crop", im.crop(tuple(cropbox)), "crop_" + str(r.id), cropbox[:2], 480),
        ]:
            boxes, probs = infer(pic, key, offset, edge)
            rec.update({mode + "_" + k: v for k, v in features(box, boxes, probs, r.class_name).items()})
        records.append(rec)
        dest = out / f"grounding_{a.split}.csv"
        tmp = dest.with_suffix(".partial.csv")
        pd.DataFrame(records).to_csv(tmp, index=False)
        tmp.replace(dest)
        if i % 10 == 0 or i == len(rows) - 1:
            elapsed = time.time() - start
            eta = elapsed / (i + 1) * (len(rows) - i - 1) / 60
            print(
                f"{a.split} {i + 1}/{len(rows)} {elapsed:.1f}s ETA {eta:.1f}min",
                flush=True,
            )


if __name__ == "__main__":
    main()
