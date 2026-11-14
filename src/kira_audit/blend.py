"""E21: смесь рангов ``0.5·E03 + 0.25·внешний вид v9 + 0.25·геометрия v9``. Public 0.813.

Воспроизведение из корня репозитория (данные в ``data/``, бандл признаков вне Git):

    python -m kira_audit.blend cv      --bundle artifacts/e21            # AP по дням
    python -m kira_audit.blend predict --bundle artifacts/e21 --out submissions/submission_e21.csv
    python -m kira_audit.blend oof     --bundle artifacts/e21 --out artifacts/e21/oof_e21.csv

Бандл ``artifacts/e21/`` (csv, в git не кладём; собирается из архивов Ники и Гоши):

    nika/solution_v9/{grounding,world}_{train,test}.csv       Grounding DINO tiny и YOLO-World признаки
    nika/solution_v9/pose_geometry_{train,test}.csv          YOLO11m-pose признаки person
    nika/solution_v9/full_visual_train.csv, full_visual_aug.csv, augmentation_rows.csv
    nika/person_v7/output/features_{train,test}.csv          правила Ники (колонки rule_* для внешнего вида)
    yolo11m_targets.csv                                      YOLO11m (COCO) боксы на 212 целевых кадрах
    yolo11m_pose_targets.csv                                 YOLO11m-pose боксы и 17 ключевых точек

Компоненты:
  E03        1 − confidence + 6 правил (дубль, person внизу кадра, рука у края, чашка без объекта YOLO,
             вспышка confidence относительно соседних кадров, точки ног pose-модели вне бокса).
  внешний вид  CatBoostClassifier(depth 2, 400 итераций) на признаках двух zero-shot детекторов,
             target = error.
  геометрия    CatBoostRegressor(depth 3, 500 итераций), target = IoU с ручным боксом; обучение на train +
             1180 вариантах ручных боксов (вес 0.2) только из обучающих кадров. score = −предсказанный IoU.
Итог: взвешенная сумма рангов (средний ранг при равенстве, деление на N).
Внешние модели (публичные веса): Grounding DINO tiny (HF IDEA-Research/grounding-dino-tiny),
YOLOv8l-Worldv2 и YOLO11m / YOLO11m-pose (github.com/ultralytics/assets).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .data import find_data_root, load_data, scored
from .rules import iou_matrix, normalize_classes
from .submission import rank_to_unit, write_submission

FRAME_W, FRAME_H = 1280.0, 720.0
BOX = ["x1", "y1", "x2", "y2"]
CLASSES = ["person", "nude_hands", "cup", "tray"]
E03_WEIGHTS = dict(dup=0.20, person_low=0.05, hand_edge=0.30, cup_no_obj=0.20, flicker=0.30, pose_cut=0.20)
BLEND_WEIGHTS = dict(e03=0.5, appearance=0.25, geometry=0.25)


# --------------------------------------------------------------------------- E03


def _inter_frac(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    iw = np.clip(np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
    ih = np.clip(np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
    area = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    return iw * ih / (area[:, None] + 1e-9)


def e03_penalties(
    df: pd.DataFrame, context: pd.DataFrame, stream: pd.DataFrame, yolo: pd.DataFrame, pose: pd.DataFrame
) -> pd.DataFrame:
    """Шесть штрафов E03 (колонки = ключи ``E03_WEIGHTS``), индекс как у ``df``."""
    df = normalize_classes(df)
    stream = normalize_classes(stream)
    out = pd.DataFrame(0.0, index=df.index, columns=list(E03_WEIGHTS))
    by_frame = {f: p for f, p in stream.groupby("frame_id")}
    yolo_by = {f: p for f, p in yolo.groupby("frame_id")}
    pose_by = {f: p for f, p in pose.groupby("frame_id")}
    ctx = context.drop_duplicates("frame_id").set_index("frame_id")
    kx = [f"kx{i}" for i in range(17)]
    ky = [f"ky{i}" for i in range(17)]
    kc = [f"kc{i}" for i in range(17)]
    legs = [11, 12, 13, 14, 15, 16]

    for fid, part in df.groupby("frame_id"):
        boxes = part[BOX].to_numpy(float)
        cls = part["class_name"].to_numpy()
        conf = part["confidence"].to_numpy(float)
        # дубль: пересечение с более уверенным боксом того же класса в этом кадре
        same_frame = by_frame.get(fid)
        if same_frame is not None:
            s_box = same_frame[BOX].to_numpy(float)
            s_cls = same_frame["class_name"].to_numpy()
            s_conf = same_frame["confidence"].to_numpy(float)
            s_id = same_frame["detection_id"].to_numpy()
            iou = iou_matrix(boxes, s_box)
            for i, idx in enumerate(part.index):
                mask = (iou[i] > 0.3) & (s_cls == cls[i]) & (s_conf > conf[i]) & (s_id != part.at[idx, "id"])
                out.at[idx, "dup"] = float(mask.any())
        # person внизу кадра; рука у края кадра
        y2n = boxes[:, 3] / FRAME_H
        dist_border = np.minimum.reduce(
            [boxes[:, 0], boxes[:, 1], FRAME_W - boxes[:, 2], FRAME_H - boxes[:, 3]]
        )
        out.loc[part.index, "person_low"] = ((cls == "person") & (y2n > 0.75)).astype(float)
        out.loc[part.index, "hand_edge"] = ((cls == "nude_hands") & (dist_border < 0.02 * FRAME_H)).astype(
            float
        )
        # чашка, на месте которой YOLO11m не видит ни одного объекта (кроме person)
        yq = yolo_by.get(fid)
        obj_iou = np.zeros(len(part))
        if yq is not None:
            obj = yq[yq["name"] != "person"]
            if len(obj):
                obj_iou = iou_matrix(boxes, obj[BOX].to_numpy(float)).max(axis=1)
        out.loc[part.index, "cup_no_obj"] = ((cls == "cup") & (obj_iou < 0.3)).astype(float)
        # вспышка: confidence выше среднего по совпавшим (IoU > 0.3) боксам того же класса в соседних кадрах
        neighbours = []
        if fid in ctx.index:
            for side in ("previous", "next"):
                nb = ctx.at[fid, side]
                if isinstance(nb, str) and nb in by_frame:
                    neighbours.append(by_frame[nb])
        for i, idx in enumerate(part.index):
            matched = []
            for other in neighbours:
                same = other["class_name"].to_numpy() == cls[i]
                if not same.any():
                    continue
                iou = iou_matrix(boxes[[i]], other[BOX].to_numpy(float))[0]
                j = int(np.argmax(np.where(same, iou, -1)))
                if iou[j] > 0.3:
                    matched.append(float(other["confidence"].iloc[j]))
            if matched:
                out.at[idx, "flicker"] = float(np.clip(conf[i] - np.mean(matched), 0, 1))
        # точки ног pose-модели вне бокса person
        pq = pose_by.get(fid)
        if pq is not None and len(pq):
            p_box = pq[BOX].to_numpy(float)
            for i, idx in enumerate(part.index):
                if cls[i] != "person":
                    continue
                j = int(np.argmax(iou_matrix(boxes[[i]], p_box)[0]))
                x = pq[kx].iloc[j].to_numpy(float)
                y = pq[ky].iloc[j].to_numpy(float)
                vis = pq[kc].iloc[j].to_numpy(float) > 0.3
                x1, y1, x2, y2 = boxes[i]
                inside = (x >= x1) & (x <= x2) & (y >= y1) & (y <= y2)
                out.at[idx, "pose_cut"] = float(((~inside) & vis)[legs].sum() >= 2)
    return out


def e03_score(df: pd.DataFrame, penalties: pd.DataFrame) -> np.ndarray:
    pen = sum(w * penalties[k].to_numpy(float) for k, w in E03_WEIGHTS.items())
    return (1.0 - df["confidence"].to_numpy(float)) + pen


# ------------------------------------------------------------ компоненты v9 (Ника)

_SUFFIXES = [
    "target_support",
    "target_conf",
    "target_conf60",
    "other_support",
    "semantic_margin",
    "best_iou",
    "height_ratio",
    "extension_bottom",
]
_RULE_COLUMNS = ["duplicate", "person_bottom", "hand_edge", "cup_unsupported", "spike", "pose_continuous"]


def _detector_frame(rows: pd.DataFrame, detector: pd.DataFrame, rule_feats: pd.DataFrame) -> pd.DataFrame:
    g = detector.set_index("id").loc[rows["id"]]
    base = pd.DataFrame({"confidence": rows["confidence"].to_numpy(float)})
    for c in CLASSES:
        base[c] = (rows["class_name"] == c).astype(int).to_numpy()
    for c, div in (("x1", FRAME_W), ("x2", FRAME_W), ("y1", FRAME_H), ("y2", FRAME_H)):
        base[c] = rows[c].to_numpy(float) / div
    base["width"] = base.x2 - base.x1
    base["height"] = base.y2 - base.y1
    semantic = [m + "_" + s for m in ("full", "crop") for s in _SUFFIXES]
    z = g[semantic].reset_index(drop=True).clip(-3, 3)
    rf = rule_feats.set_index("id").loc[rows["id"]]
    for c in _RULE_COLUMNS:
        if c in rf:
            z["rule_" + c] = rf[c].to_numpy(float)
    trees = pd.concat([base, z, g.filter(regex="_support$").reset_index(drop=True)], axis=1)
    return trees.loc[:, ~trees.columns.duplicated()]


def appearance_features(rows: pd.DataFrame, split: str, nika: Path) -> pd.DataFrame:
    rule_feats = pd.read_csv(nika / f"person_v7/output/features_{split}.csv")
    ground = _detector_frame(rows, pd.read_csv(nika / f"solution_v9/grounding_{split}.csv"), rule_feats)
    world = _detector_frame(rows, pd.read_csv(nika / f"solution_v9/world_{split}.csv"), rule_feats)
    cols = [c for c in world if c.startswith(("crop_", "full_"))]
    return pd.concat([ground, world[cols].add_prefix("world_")], axis=1)


def geometry_features(rows: pd.DataFrame, split: str, nika: Path, columns: list[str]) -> pd.DataFrame:
    """Те же колонки, что в ``full_visual_train.csv``, собранные из per-detector csv (для test)."""
    g = pd.read_csv(nika / f"solution_v9/grounding_{split}.csv").set_index("id").loc[rows["id"]]
    w = pd.read_csv(nika / f"solution_v9/world_{split}.csv").set_index("id").loc[rows["id"]]
    pg = pd.read_csv(nika / f"solution_v9/pose_geometry_{split}.csv").set_index("id").loc[rows["id"]]
    out = pd.DataFrame(index=range(len(rows)))
    out["x1"], out["y1"] = rows.x1.to_numpy() / FRAME_W, rows.y1.to_numpy() / FRAME_H
    out["x2"], out["y2"] = rows.x2.to_numpy() / FRAME_W, rows.y2.to_numpy() / FRAME_H
    out["width"], out["height"] = out.x2 - out.x1, out.y2 - out.y1
    for c in CLASSES:
        out["cls_" + c] = (rows["class_name"] == c).astype(int).to_numpy()
    for src, det in (("grounding", g), ("world", w)):
        for c in det.columns:
            if c.startswith("full_"):
                out[src + "_" + c[5:]] = det[c].to_numpy()
    pcols = [c for c in pg.columns if c not in ("confidence", "x", "y", "width", "height", "aspect")]
    pose = pg[pcols].reset_index(drop=True).copy()
    pose.loc[(rows["class_name"] != "person").to_numpy(), :] = 0.0
    out = pd.concat([out.clip(-3, 3), pose.add_prefix("pose_").clip(-3, 3)], axis=1)
    return out[columns]


def quality_targets(train: pd.DataFrame, human: pd.DataFrame) -> np.ndarray:
    """Максимальный IoU каждой train-детекции с ручным боксом того же класса (target геометрии)."""
    h = normalize_classes(human)
    hb = pd.DataFrame(
        {
            "frame_id": h.frame_id,
            "class_name": h.class_name,
            "x1": (h.cx - h.w / 2) * FRAME_W,
            "y1": (h.cy - h.h / 2) * FRAME_H,
            "x2": (h.cx + h.w / 2) * FRAME_W,
            "y2": (h.cy + h.h / 2) * FRAME_H,
        }
    )
    q = np.zeros(len(train))
    for i, r in enumerate(train.itertuples()):
        z = hb[(hb.frame_id == r.frame_id) & (hb.class_name == r.class_name)]
        if len(z):
            q[i] = iou_matrix(np.array([[r.x1, r.y1, r.x2, r.y2]]), z[BOX].to_numpy())[0].max()
    return q


# ----------------------------------------------------------------------- модель


class E21:
    def __init__(self, data_root: Path, bundle: Path):
        self.root, self.bundle = Path(data_root), Path(bundle)
        nika = self.bundle / "nika"
        d = load_data(self.root)
        self.train, self.test, self.template = (
            scored(d["train"]),
            d["test"].reset_index(drop=True),
            d["template"],
        )
        ctx_tr = pd.read_csv(self.root / "train_context.csv")
        ctx_te = pd.read_csv(self.root / "test_context.csv")
        st_tr = pd.read_csv(self.root / "train_stream_predictions.csv")
        st_te = pd.read_csv(self.root / "test_stream_predictions.csv")
        yolo = pd.read_csv(self.bundle / "yolo11m_targets.csv")
        pose = pd.read_csv(self.bundle / "yolo11m_pose_targets.csv")
        self.e03_tr = e03_score(self.train, e03_penalties(self.train, ctx_tr, st_tr, yolo, pose))
        self.e03_te = e03_score(self.test, e03_penalties(self.test, ctx_te, st_te, yolo, pose))
        self.app_tr = appearance_features(self.train, "train", nika)
        self.app_te = appearance_features(self.test, "test", nika)
        self.geo_tr = pd.read_csv(nika / "solution_v9/full_visual_train.csv")
        self.geo_te = geometry_features(self.test, "test", nika, list(self.geo_tr.columns))
        self.aug = pd.read_csv(nika / "solution_v9/augmentation_rows.csv")
        self.aug_feats = pd.read_csv(nika / "solution_v9/full_visual_aug.csv")
        self.quality = quality_targets(self.train, pd.read_csv(self.root / "human_boxes_train.csv"))
        if len(self.geo_tr) != len(self.train):
            raise ValueError("full_visual_train.csv должен соответствовать строкам train без table")

    def _fit(self, fit_idx: np.ndarray):
        from catboost import CatBoostClassifier, CatBoostRegressor

        common = dict(
            learning_rate=0.025,
            l2_leaf_reg=10,
            random_seed=42,
            thread_count=4,
            verbose=False,
            allow_writing_files=False,
        )
        clf = CatBoostClassifier(iterations=400, depth=2, **common)
        clf.fit(self.app_tr.iloc[fit_idx], self.train["error"].iloc[fit_idx].to_numpy())
        fit_frames = set(self.train["frame_id"].iloc[fit_idx])
        aug_idx = np.flatnonzero(self.aug["frame_id"].isin(fit_frames))
        reg = CatBoostRegressor(iterations=500, depth=3, **common)
        reg.fit(
            pd.concat([self.geo_tr.iloc[fit_idx], self.aug_feats.iloc[aug_idx]], ignore_index=True),
            np.r_[self.quality[fit_idx], self.aug["quality"].iloc[aug_idx].to_numpy()],
            sample_weight=np.r_[np.ones(len(fit_idx)), np.full(len(aug_idx), 0.2)],
        )
        return clf, reg

    @staticmethod
    def combine(e03: np.ndarray, appearance: np.ndarray, geometry: np.ndarray) -> np.ndarray:
        w = BLEND_WEIGHTS
        return (
            w["e03"] * rank_to_unit(e03)
            + w["appearance"] * rank_to_unit(appearance)
            + w["geometry"] * rank_to_unit(geometry)
        )

    def oof(self) -> pd.DataFrame:
        """score каждой train-строки от модели, обученной на другом дне."""
        out = np.zeros(len(self.train))
        day = self.train["day"].to_numpy()
        for d in sorted(np.unique(day)):
            va, fi = np.flatnonzero(day == d), np.flatnonzero(day != d)
            clf, reg = self._fit(fi)
            out[va] = self.combine(
                self.e03_tr[va],
                clf.predict_proba(self.app_tr.iloc[va])[:, 1],
                -reg.predict(self.geo_tr.iloc[va]),
            )
        return pd.DataFrame(
            {
                "id": self.train["id"],
                "day": day,
                "oof": out,
                "error": self.train["error"],
                "class_name": self.train["class_name"],
            }
        )

    def predict_test(self) -> np.ndarray:
        clf, reg = self._fit(np.arange(len(self.train)))
        s = self.combine(self.e03_te, clf.predict_proba(self.app_te)[:, 1], -reg.predict(self.geo_te))
        return (s - s.min()) / (s.max() - s.min())


def main(argv=None) -> None:
    from sklearn.metrics import average_precision_score

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["cv", "oof", "predict"])
    p.add_argument("--data-root", default=None)
    p.add_argument("--bundle", default="artifacts/e21")
    p.add_argument("--out", default=None)
    a = p.parse_args(argv)
    model = E21(find_data_root(a.data_root), a.bundle)
    if a.command in ("cv", "oof"):
        oof = model.oof()
        aps = {d: average_precision_score(g.error, g.oof) for d, g in oof.groupby("day")}
        for d, v in aps.items():
            print(f"{d}: AP {v:.4f}")
        print(f"mean: {np.mean(list(aps.values())):.4f}")
        if a.command == "oof":
            out = Path(a.out or "oof_e21.csv")
            out.parent.mkdir(parents=True, exist_ok=True)
            oof.to_csv(out, index=False)
            print("saved", out)
    else:
        out = a.out or "submission_e21.csv"
        write_submission(model.test["id"], model.predict_test(), model.template, out)
        print("saved", out)


if __name__ == "__main__":
    main()
