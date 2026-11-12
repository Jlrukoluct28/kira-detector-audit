"""Build the YOLO-format `person` dataset from human_boxes_train.csv with day-based folds.

python -m kira_audit.person_ft.build_dataset --data data --out person_ft/dataset
    [--yaml_root /kaggle/working/dataset]

Output (not committed to git, ~27 MB): images/, labels/,
fold_val25|fold_val26|full _train.txt/_val.txt and .yaml.
fold_val25 = train on 26.10, validate on 25.10; fold_val26 = the reverse; full = both days (model for test).
"""

import argparse
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

SPLITS = {
    "fold_val25": {"train": ["20261026"], "val": ["20261025"]},
    "fold_val26": {"train": ["20261025"], "val": ["20261026"]},
    "full": {"train": ["20261025", "20261026"], "val": ["20261025", "20261026"]},
}


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data")
    p.add_argument("--out", default="person_ft/dataset")
    p.add_argument("--yaml_root", default="/kaggle/working/dataset", help="path written into the yaml files")
    a = p.parse_args(argv)
    D, out = Path(a.data), Path(a.out)
    hb = pd.read_csv(D / "human_boxes_train.csv")
    hb = hb[hb.class_name == "person"]
    frames = pd.DataFrame({"frame_id": sorted(pd.read_csv(D / "train_context.csv").frame_id)})
    frames["day"] = frames.frame_id.str.slice(19, 27)
    if out.exists():
        shutil.rmtree(out)
    (out / "images").mkdir(parents=True)
    (out / "labels").mkdir()
    for f in frames.frame_id:
        shutil.copy(D / f"{f}.jpg", out / "images" / f"{f}.jpg")
        with open(out / "labels" / f"{f}.txt", "w") as fh:
            for r in hb[hb.frame_id == f].itertuples():
                cx, cy, w, h = np.clip([r.cx, r.cy, r.w, r.h], 0, 1)
                fh.write(f"0 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n")
    for name, sp in SPLITS.items():
        for part in ("train", "val"):
            fl = frames[frames.day.isin(sp[part])].frame_id
            (out / f"{name}_{part}.txt").write_text("\n".join(f"images/{f}.jpg" for f in fl) + "\n")
        (out / f"{name}.yaml").write_text(
            f"path: {a.yaml_root}\ntrain: {name}_train.txt\nval: {name}_val.txt\nnames:\n  0: person\n"
        )
    print(
        f"{len(frames)} frames, {len(hb)} person boxes, {hb.frame_id.nunique()} frames with persons -> {out}"
    )


if __name__ == "__main__":
    main()
