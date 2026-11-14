"""Прогон pose-моделей по целевым кадрам train и test (CPU, около 8 минут на всё).

python -m kira_audit.person_pose.extract yolo    --data ПУТЬ --out artifacts/person_pose
python -m kira_audit.person_pose.extract vitpose --data ПУТЬ --out artifacts/person_pose

Нужны ``pip install -r requirements-person-pose.txt`` и интернет для весов (публичные):

* YOLO11x-pose: https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo11x-pose.pt
* ViTPose+ base: https://huggingface.co/usyd-community/vitpose-plus-base

``yolo`` пишет ``yolo11x_pose.csv`` (все найденные люди: бокс, conf, 17 точек).
``vitpose`` пишет ``vitpose_base_d06/d10/d14.csv``: поза по нашему боксу person, расширенному вниз
на 0.6, 1.0 и 1.4 высоты (top-down модель дорисовывает ноги, закрытые столом).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

YOLO_WEIGHTS = "yolo11x-pose.pt"
VITPOSE_MODEL = "usyd-community/vitpose-plus-base"
DOWN = {"d06": 0.6, "d10": 1.0, "d14": 1.4}
FRAME_W, FRAME_H = 1280, 720


def _detections(data: Path) -> pd.DataFrame:
    parts = [pd.read_csv(data / f"{name}.csv", dtype={"id": str}) for name in ("train", "test")]
    return pd.concat(parts, ignore_index=True)


def run_yolo(data: Path, out: Path, imgsz: int = 1280) -> None:
    from ultralytics import YOLO

    model = YOLO(YOLO_WEIGHTS)
    rows = []
    for frame in sorted(_detections(data)["frame_id"].unique()):
        res = model.predict(
            str(data / f"{frame}.jpg"), imgsz=imgsz, conf=0.05, iou=0.7, verbose=False, device="cpu"
        )[0]
        boxes, conf = res.boxes.xyxy.numpy(), res.boxes.conf.numpy()
        kpts = res.keypoints.data.numpy() if res.keypoints is not None else np.zeros((len(boxes), 17, 3))
        for j in range(len(boxes)):
            x1, y1, x2, y2 = boxes[j]
            rows.append(
                dict(
                    frame_id=frame,
                    x1=x1,
                    y1=y1,
                    x2=x2,
                    y2=y2,
                    conf=conf[j],
                    kpts=json.dumps(np.round(kpts[j], 2).tolist()),
                )
            )
    pd.DataFrame(rows).to_csv(out / "yolo11x_pose.csv", index=False)


def crop_box(x1: float, y1: float, x2: float, y2: float, down: float) -> list[float]:
    """Кроп для ViTPose в формате COCO (x, y, w, h): по 10% в стороны, 5% вверх, ``down`` высот вниз."""
    w, h = x2 - x1, y2 - y1
    cx1, cy1 = max(0.0, x1 - 0.1 * w), max(0.0, y1 - 0.05 * h)
    cx2, cy2 = min(float(FRAME_W), x2 + 0.1 * w), min(float(FRAME_H), y2 + down * h)
    return [cx1, cy1, cx2 - cx1, cy2 - cy1]


def run_vitpose(data: Path, out: Path) -> None:
    import torch
    from PIL import Image
    from transformers import AutoProcessor, VitPoseForPoseEstimation

    processor = AutoProcessor.from_pretrained(VITPOSE_MODEL)
    model = VitPoseForPoseEstimation.from_pretrained(VITPOSE_MODEL).eval()
    person = _detections(data)
    person = person[person["class_name"] == "person"]
    for tag, down in DOWN.items():
        rows = []
        for frame, group in person.groupby("frame_id"):
            image = Image.open(data / f"{frame}.jpg").convert("RGB")
            boxes = np.array([crop_box(r.x1, r.y1, r.x2, r.y2, down) for r in group.itertuples()])
            inputs = processor(image, boxes=[boxes], return_tensors="pt")
            with torch.no_grad():
                # dataset_index=0: голова MoE, обученная на COCO
                outputs = model(**inputs, dataset_index=torch.zeros(len(boxes), dtype=torch.long))
            poses = processor.post_process_pose_estimation(outputs, boxes=[boxes])[0]
            for r, pose in zip(group.itertuples(), poses):
                k = np.c_[pose["keypoints"].numpy(), pose["scores"].numpy()]
                rows.append(dict(id=r.id, frame_id=frame, kpts=json.dumps(np.round(k, 2).tolist())))
        pd.DataFrame(rows).to_csv(out / f"vitpose_base_{tag}.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("model", choices=["yolo", "vitpose"])
    parser.add_argument("--data", type=Path, required=True, help="папка с train.csv, test.csv и jpg")
    parser.add_argument("--out", type=Path, default=Path("artifacts/person_pose"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    (run_yolo if args.model == "yolo" else run_vitpose)(args.data, args.out)


if __name__ == "__main__":
    main()
