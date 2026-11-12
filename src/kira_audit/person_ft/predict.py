"""Run a fine-tuned person detector on all target frames (train + test) and save boxes.

python -m kira_audit.person_ft.predict --weights runs/fold_val25/weights/best.pt --tag val25
    --data /kaggle/input/<competition>
Writes ft_person_<tag>.csv: frame_id, conf, x1, y1, x2, y2 (pixels, 1280x720).
For honest CV you need THREE csv: val25 (model trained on 26), val26 (trained on 25),
full (trained on both, used for test).
"""

import argparse
from pathlib import Path

import pandas as pd
from ultralytics import YOLO

p = argparse.ArgumentParser()
p.add_argument("--weights", required=True)
p.add_argument("--tag", required=True)
p.add_argument("--data", default="/kaggle/input/rascar-hack-case-1")
p.add_argument("--conf", type=float, default=0.05)
a = p.parse_args()
D = Path(a.data)
frames = sorted(
    set(pd.read_csv(D / "train_context.csv").frame_id) | set(pd.read_csv(D / "test_context.csv").frame_id)
)
model = YOLO(a.weights)
rows = []
for i in range(0, len(frames), 16):
    batch = frames[i : i + 16]
    res = model.predict(
        [str(D / f"{f}.jpg") for f in batch], imgsz=1280, conf=a.conf, iou=0.6, verbose=False, device=0
    )
    for f, r in zip(batch, res):
        for b, s in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()):
            rows.append(dict(frame_id=f, conf=float(s), x1=b[0], y1=b[1], x2=b[2], y2=b[3]))
out = f"ft_person_{a.tag}.csv"
pd.DataFrame(rows).to_csv(out, index=False)
print("saved", out, len(rows), "boxes on", len(frames), "frames")
