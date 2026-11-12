"""Fine-tune YOLO11 on class `person` only, with day-based folds.

Run on Kaggle (GPU):  python train_person.py --fold fold_val25 --model yolo11s.pt --epochs 40
Produces runs/<fold>/weights/best.pt. Then run predict_person.py.

Why frozen backbone and few epochs: only 82 human person boxes exist. We adapt the
detector to the box CONVENTION (whole person incl. legs under the table), not to new objects.
"""

import argparse

from ultralytics import YOLO

p = argparse.ArgumentParser()
p.add_argument("--fold", default="fold_val25", choices=["fold_val25", "fold_val26", "full"])
p.add_argument("--model", default="yolo11s.pt")
p.add_argument("--epochs", type=int, default=40)
p.add_argument("--imgsz", type=int, default=1280)
p.add_argument("--freeze", type=int, default=10, help="freeze first N layers (10 = whole backbone of yolo11)")
p.add_argument("--data_root", default="/kaggle/working/dataset")
a = p.parse_args()

model = YOLO(a.model)
model.train(
    data=f"{a.data_root}/{a.fold}.yaml",
    epochs=a.epochs,
    imgsz=a.imgsz,
    batch=4,
    device=0,
    freeze=a.freeze,
    lr0=0.002,
    lrf=0.1,
    warmup_epochs=2,
    patience=15,
    # augmentation: geometry only, no mosaic (tables/seats are position-specific), mild color
    mosaic=0.0,
    mixup=0.0,
    copy_paste=0.0,
    degrees=0.0,
    translate=0.05,
    scale=0.2,
    fliplr=0.5,
    hsv_h=0.01,
    hsv_s=0.4,
    hsv_v=0.3,
    erasing=0.0,
    single_cls=True,
    close_mosaic=0,
    project="runs",
    name=a.fold,
    exist_ok=True,
    seed=0,
    verbose=False,
)
print("done:", f"runs/{a.fold}/weights/best.pt")
