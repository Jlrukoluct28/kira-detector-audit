"""SAM 2.1 на боксах person: насколько маска человека выходит за наш бокс.

python -m kira_audit.sam_person.extract --data data --out sam_person_feats.csv

Два промпта на каждый бокс: сам бокс (префикс ``sb_``) и точка в его центре (``sp_``).
Признаки: доля маски ниже / выше / вне бокса, сдвиг нижней и верхней границы маски в высотах бокса,
IoU бокса маски с нашим боксом, заполнение бокса маской.
Плюс площадь маски и её границы в пикселях (``area``, ``y2``, ``x1``, ``x2``).
Веса: sam2.1_b.pt, https://github.com/ultralytics/assets/releases/download/v8.3.0/sam2.1_b.pt
На CPU около 18 с на кадр (117 кадров с person в train + test).
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

NAMES = ["below", "above", "out", "side", "bb_iou", "y2shift", "y1shift", "fill", "area", "y2", "x1", "x2"]


def mask_features(mask: np.ndarray, box: tuple[float, float, float, float], prefix: str) -> dict:
    """Признаки одной бинарной маски (H, W) относительно бокса x1, y1, x2, y2 в пикселях."""
    area = mask.sum()
    if area == 0:
        return {prefix + k: np.nan for k in NAMES}
    bx1, by1, bx2, by2 = box
    height, _ = mask.shape
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    h = max(by2 - by1, 1)
    w = max(bx2 - bx1, 1)
    inside = mask[max(y1, 0) : y2, max(x1, 0) : x2].sum()
    ys, xs = np.where(mask)
    mx1, mx2, my1, my2 = xs.min(), xs.max(), ys.min(), ys.max()
    ix = max(0, min(mx2, bx2) - max(mx1, bx1))
    iy = max(0, min(my2, by2) - max(my1, by1))
    inter = ix * iy
    below = mask[min(y2, height) :].sum() / area
    above = mask[: max(y1, 0)].sum() / area
    out = 1 - inside / area
    values = {
        "below": below,
        "above": above,
        "out": out,
        "side": out - below - above,
        "bb_iou": inter / ((mx2 - mx1) * (my2 - my1) + w * h - inter + 1e-9),
        "y2shift": (my2 - by2) / h,
        "y1shift": (my1 - by1) / h,
        "fill": inside / (w * h),
        "area": area,
        "y2": my2,
        "x1": mx1,
        "x2": mx2,
    }
    return {prefix + k: float(v) for k, v in values.items()}


def main() -> None:
    from ultralytics import SAM

    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data")
    p.add_argument("--weights", default="sam2.1_b.pt")
    p.add_argument("--out", default="sam_person_feats.csv")
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    data = Path(a.data)
    df = pd.concat(
        [
            pd.read_csv(data / "train.csv", dtype={"id": str}),
            pd.read_csv(data / "test.csv", dtype={"id": str}),
        ]
    )
    df = df[df.class_name == "person"].reset_index(drop=True)
    model = SAM(a.weights)
    kw = dict(device=a.device, verbose=False)
    rows = []
    for frame_id, g in df.groupby("frame_id"):
        img = str(data / f"{frame_id}.jpg")
        boxes = g[["x1", "y1", "x2", "y2"]].to_numpy(dtype=float)
        centers = [[(b[0] + b[2]) / 2, (b[1] + b[3]) / 2] for b in boxes]
        # по одному промпту на вызов: при пакетном вызове ultralytics может вернуть меньше масок, чем промптов
        for row_id, box, center in zip(g.id, boxes, centers):
            feats = {"id": row_id}
            for prefix, prompt in (
                ("sb_", dict(bboxes=[box.tolist()])),
                ("sp_", dict(points=[[center]], labels=[[1]])),
            ):
                masks = model.predict(img, **prompt, **kw)[0].masks
                mask = (
                    masks.data.cpu().numpy().astype(bool)[0]
                    if masks is not None and len(masks.data)
                    else None
                )
                empty = np.zeros((1, 1), dtype=bool)
                feats.update(mask_features(mask if mask is not None else empty, tuple(box), prefix))
            rows.append(feats)
    pd.DataFrame(rows).to_csv(a.out, index=False)
    print("saved", a.out, len(rows), "boxes")


if __name__ == "__main__":
    main()
