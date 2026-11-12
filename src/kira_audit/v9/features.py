"""Frozen v9 feature definitions; no fitting or target labels in visual features."""

import json

import numpy as np
import pandas as pd

NAMES = ["person", "hand", "cup", "tray", "plate", "phone", "bag", "jacket", "bottle", "glass"]
TARGET = {"person": 0, "nude_hands": 1, "cup": 2, "tray": 3}


def iou(box, boxes):
    inter = np.maximum(0, np.minimum(box[2:], boxes[:, 2:]) - np.maximum(box[:2], boxes[:, :2])).prod(1)
    area = np.maximum(0, boxes[:, 2:] - boxes[:, :2]).prod(1)
    a = np.maximum(0, box[2:] - box[:2]).prod()
    return inter / np.maximum(a + area - inter, 1e-8)


def features(box, boxes, probabilities, cls):
    overlaps = iou(box, boxes)
    target = probabilities[:, TARGET[cls]]
    out = {}
    for j, name in enumerate(NAMES):
        p = probabilities[:, j]
        out[f"{name}_support"] = float(np.max(p * overlaps))
        for th in [0.3, 0.5, 0.6]:
            out[f"{name}_conf_iou{th}"] = float(np.max(np.where(overlaps >= th, p, 0)))
    best = int(np.argmax(target * overlaps))
    b = boxes[best]
    w, h = np.maximum(box[2:] - box[:2], 1)
    out.update(
        best_iou=float(overlaps[best]),
        best_prob=float(target[best]),
        height_ratio=float((b[3] - b[1]) / h),
        width_ratio=float((b[2] - b[0]) / w),
        extension_bottom=float((b[3] - box[3]) / h),
        extension_top=float((box[1] - b[1]) / h),
    )
    out["target_support"] = out[f"{NAMES[TARGET[cls]]}_support"]
    out["target_conf"] = out[f"{NAMES[TARGET[cls]]}_conf_iou0.3"]
    out["target_conf60"] = out[f"{NAMES[TARGET[cls]]}_conf_iou0.6"]
    other = [out[f"{n}_support"] for j, n in enumerate(NAMES) if j != TARGET[cls]]
    out["other_support"] = max(other)
    out["semantic_margin"] = out["target_support"] - out["other_support"]
    return out


def pose_extract(rows, poses):
    rec = []
    for r in rows.itertuples():
        b = np.array([r.x1, r.y1, r.x2, r.y2])
        w, h = b[2:] - b[:2]
        f = dict(
            id=r.id,
            confidence=r.confidence,
            x=(r.x1 + r.x2) / 2560,
            y=(r.y1 + r.y2) / 1440,
            width=w / 1280,
            height=h / 720,
            aspect=w / h,
        )
        z = poses[r.frame_id]
        boxes = np.array(z["boxes"]).reshape(-1, 4)
        if len(boxes):
            inter = np.maximum(0, np.minimum(b[2:], boxes[:, 2:]) - np.maximum(b[:2], boxes[:, :2])).prod(1)
            iou = inter / (w * h + np.maximum(0, boxes[:, 2:] - boxes[:, :2]).prod(1) - inter + 1e-6)
            j = iou.argmax()
            xy = np.array(z["xy"][j])
            v = np.array(z["visibility"][j])
            norm = (xy - b[:2]) / [w, h]
            f.update(
                pose_iou=iou[j],
                pose_conf=z["scores"][j],
                pose_h=(boxes[j, 3] - boxes[j, 1]) / h,
                pose_bottom=(boxes[j, 3] - b[3]) / h,
            )
            for name, ind in [
                ("head", [0, 1, 2, 3, 4]),
                ("shoulder", [5, 6]),
                ("elbow", [7, 8]),
                ("wrist", [9, 10]),
                ("hip", [11, 12]),
                ("knee", [13, 14]),
                ("ankle", [15, 16]),
            ]:
                f[name + "_x"] = np.mean(norm[ind, 0])
                f[name + "_y"] = np.mean(norm[ind, 1])
                f[name + "_vis"] = v[ind].mean()
            f["torso_size"] = np.linalg.norm(xy[[11, 12]].mean(0) - xy[[5, 6]].mean(0)) / h
            for th in [0.05, 0.15, 0.3, 0.5]:
                vis = v > th
                legs = vis & (np.arange(17) >= 11)
                f[f"legs_out_{th}"] = np.sum(legs & (norm[:, 1] > 1))
                f[f"legs_visible_{th}"] = np.sum(legs)
                f[f"lower_ext_{th}"] = max(0, float(np.max(norm[legs, 1], initial=1) - 1))
        rec.append(f)
    return pd.DataFrame(rec).fillna(0)


def get_features(tr, grounding, pose):
    g = grounding.set_index("id").loc[tr.id]
    assert np.isfinite(g.to_numpy()).all()
    base = pd.DataFrame({"confidence": tr.confidence.to_numpy()})
    for c in ["person", "nude_hands", "cup", "tray"]:
        base[c] = (tr.class_name == c).astype(int).to_numpy()
    for c, div in [("x1", 1280), ("x2", 1280), ("y1", 720), ("y2", 720)]:
        base[c] = tr[c].to_numpy() / div
    base["width"] = base.x2 - base.x1
    base["height"] = base.y2 - base.y1
    # Compact semantic features; raw coordinates omitted from the linear model.
    semantic = []
    suffixes = [
        "target_support",
        "target_conf",
        "target_conf60",
        "other_support",
        "semantic_margin",
        "best_iou",
        "height_ratio",
        "extension_bottom",
    ]
    for mode in ["full", "crop"]:
        semantic.extend(mode + "_" + x for x in suffixes)
    z = g[semantic].reset_index(drop=True).clip(-3, 3)
    for c in ["duplicate", "person_bottom", "hand_edge", "cup_unsupported", "spike", "pose_continuous"]:
        if c in pose:
            z["rule_" + c] = pose.set_index("id").loc[tr.id, c].to_numpy()
    linear = pd.concat([base.iloc[:, :5], z], axis=1)
    for cls in ["person", "nude_hands", "cup", "tray"]:
        for s in ["crop_target_support", "full_target_support", "crop_semantic_margin"]:
            linear[cls + "_" + s] = base[cls] * z[s]
    trees = pd.concat([base, z, g.filter(regex="_support$").reset_index(drop=True)], axis=1)
    trees = trees.loc[:, ~trees.columns.duplicated()]
    return linear, trees


def geometry_features(rows, bundle_root):
    root = bundle_root / "solution_v9"
    cache = {}
    rec = []
    for r in rows.itertuples():
        b = np.array([r.x1, r.y1, r.x2, r.y2])
        f = dict(
            x1=b[0] / 1280,
            y1=b[1] / 720,
            x2=b[2] / 1280,
            y2=b[3] / 720,
            width=(b[2] - b[0]) / 1280,
            height=(b[3] - b[1]) / 720,
        )
        for cls in ["person", "nude_hands", "cup", "tray"]:
            f["cls_" + cls] = int(r.class_name == cls)
        for source in ["grounding", "world"]:
            key = (source, r.frame_id)
            if key not in cache:
                p = root / (source + "_cache") / ("full_" + r.frame_id + ".npz")
                z = np.load(p)
                cache[key] = (z["boxes"], z["probs"])
            boxes, probs = cache[key]
            f.update({source + "_" + k: v for k, v in features(b, boxes, probs, r.class_name).items()})
        rec.append(f)
    result = pd.DataFrame(rec).clip(-3, 3)
    poses = json.loads((bundle_root / "person_v7/output/pose.json").read_text())["frames"]
    pose_rows = rows.copy()
    pose_rows["confidence"] = 0.0
    p = pose_extract(pose_rows, poses).drop(
        columns=["id", "confidence", "x", "y", "width", "height", "aspect"]
    )
    p.loc[rows.class_name.to_numpy() != "person", :] = 0.0
    return pd.concat([result, p.add_prefix("pose_").clip(-3, 3)], axis=1)


def human_aug(tr, h):
    h = h.copy()
    h.class_name = h.class_name.replace({"nude_hand": "nude_hands", "white_napkin": "napkin"})
    h = h[h.class_name.isin(["person", "nude_hands", "cup", "tray"]) & h.frame_id.isin(tr.frame_id)]
    h["x1"] = (h.cx - h.w / 2) * 1280
    h["x2"] = (h.cx + h.w / 2) * 1280
    h["y1"] = (h.cy - h.h / 2) * 720
    h["y2"] = (h.cy + h.h / 2) * 720
    records = []
    for i, r in enumerate(h.itertuples()):
        b = np.array([r.x1, r.y1, r.x2, r.y2])
        wh = b[2:] - b[:2]
        c = (b[2:] + b[:2]) / 2
        variants = [
            b.copy(),
            np.r_[b[:2], b[2], b[1] + 0.8 * wh[1]],
            np.r_[b[:2], b[2], b[1] + 0.55 * wh[1]],
            np.r_[c - 0.65 * wh, c + 0.65 * wh],
            b + np.tile([0.2 * wh[0], 0], 2),
        ]
        gt = h[(h.frame_id == r.frame_id) & (h.class_name == r.class_name)][
            ["x1", "y1", "x2", "y2"]
        ].to_numpy()
        for j, z in enumerate(variants):
            z = np.maximum([0, 0, 0, 0], np.minimum([1280, 720, 1280, 720], z))
            records.append(
                dict(
                    id=f"aug_{i}_{j}",
                    frame_id=r.frame_id,
                    class_name=r.class_name,
                    x1=z[0],
                    y1=z[1],
                    x2=z[2],
                    y2=z[3],
                    quality=iou(z, gt).max(),
                )
            )
    return pd.DataFrame(records)


def quality_targets(train, human):
    h = human.copy()
    h.class_name = h.class_name.replace({"nude_hand": "nude_hands", "white_napkin": "napkin"})
    q = []
    for r in train.itertuples():
        z = h[(h.frame_id == r.frame_id) & (h.class_name == r.class_name)]
        bb = np.array(
            [(z.cx - z.w / 2) * 1280, (z.cy - z.h / 2) * 720, (z.cx + z.w / 2) * 1280, (z.cy + z.h / 2) * 720]
        ).T
        b = np.array([r.x1, r.y1, r.x2, r.y2])
        inter = np.prod(np.maximum(0, np.minimum(b[2:], bb[:, 2:]) - np.maximum(b[:2], bb[:, :2])), axis=1)
        iou = inter / (np.prod(b[2:] - b[:2]) + np.prod(bb[:, 2:] - bb[:, :2], axis=1) - inter + 1e-8)
        q.append(max(iou, default=0))
    return np.array(q)
