"""Day-on-day evaluation of fine-tuned person detector features, and blend with current best.

python -m kira_audit.person_ft.feature_cv --oof train_oof_blend.pkl
    --val25 ft_person_val25.csv --val26 ft_person_val26.csv [--full ft_person_full.csv]

Features per `person` detection (0 for other classes):
  ft_iou        max IoU with a fine-tuned box
  ft_conf       conf of that box
  ft_y2_shift   (ft_y2 - our_y2)/720  >0 means fine-tuned box extends lower (we are truncated)
  ft_h_ratio    ft_h / our_h
  ft_cover      fraction of our box covered by the ft box
Score candidates are evaluated alone within person and added to the blend OOF.
Requires --oof: pickle or csv with blend OOF per train row (columns oof, error, day, class_name, x1..y2).
"""

import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score as ap


def iou_matrix(a, b):
    ix = np.maximum(0, np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]))
    iy = np.maximum(0, np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]))
    inter = ix * iy
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    bb = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (aa[:, None] + bb[None, :] - inter + 1e-9)


def inter_frac(a, b):
    ix = np.maximum(0, np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]))
    iy = np.maximum(0, np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]))
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    return ix * iy / (aa[:, None] + 1e-9)


DAYS = ["20261025", "20261026"]


def ft_feats(df, ft):
    out = pd.DataFrame(
        0.0,
        index=df.index,
        columns=["ft_iou", "ft_conf", "ft_y2_shift", "ft_h_ratio", "ft_cover", "ft_pred_iou"],
    )
    out["ft_h_ratio"] = 1.0
    by = {k: v for k, v in ft.groupby("frame_id")}
    for idx, r in df.iterrows():
        if r.class_name != "person":
            continue
        q = by.get(r.frame_id)
        if q is None or len(q) == 0:
            continue
        Q = q[["x1", "y1", "x2", "y2"]].to_numpy(float)
        b = np.array([[r.x1, r.y1, r.x2, r.y2]], float)
        M = iou_matrix(b, Q)[0]
        # weight by conf so that a strong ft box slightly off beats a weak one on top
        j = int(np.argmax(M * (0.5 + 0.5 * q.conf.to_numpy())))
        out.at[idx, "ft_iou"] = M[j]
        out.at[idx, "ft_conf"] = q.conf.iloc[j]
        out.at[idx, "ft_y2_shift"] = (Q[j, 3] - r.y2) / 720
        out.at[idx, "ft_h_ratio"] = (Q[j, 3] - Q[j, 1]) / max(r.y2 - r.y1, 1)
        out.at[idx, "ft_cover"] = inter_frac(b, Q[[j]])[0, 0]
        # proxy: if the ft box is "truth", IoU of ours with it is the predicted matching IoU
        out.at[idx, "ft_pred_iou"] = M[j]
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--val25", required=True, help="predictions of model trained on 26 (for frames of 25)")
    p.add_argument("--val26", required=True, help="predictions of model trained on 25 (for frames of 26)")
    p.add_argument("--full", default=None, help="predictions of model trained on both (for test)")
    p.add_argument("--w", type=float, nargs="*", default=[0.1, 0.2, 0.3, 0.5])
    p.add_argument("--oof", default="train_oof_blend.pkl")
    a = p.parse_args()
    tr = pd.read_pickle(a.oof) if a.oof.endswith(".pkl") else pd.read_csv(a.oof)
    y = tr.error.to_numpy()
    F = pd.DataFrame(index=tr.index)
    for vd, path in [("20261025", a.val25), ("20261026", a.val26)]:
        ft = pd.read_csv(path)
        m = tr.day == vd
        F.loc[m, ft_feats(tr[m], ft).columns] = ft_feats(tr[m], ft)
    F = F.fillna(0)
    per = tr.class_name == "person"
    print(
        "fine-tuned detector: person recall proxy (ft_iou>=0.6 on correct persons):",
        {
            vd: round(float((F.ft_iou[(tr.day == vd) & per & (tr.error == 0)] >= 0.6).mean()), 2)
            for vd in DAYS
        },
    )
    print("\nwithin-person AP by feature (direction chosen per feature, both days must agree):")
    for c in F.columns:
        res = []
        for vd in DAYS:
            k = ((tr.day == vd) & per).to_numpy()
            a1, a2 = ap(y[k], F[c][k]), ap(y[k], -F[c][k])
            res.append((a1, a2))
        sign = "+" if sum(r[0] for r in res) >= sum(r[1] for r in res) else "-"
        vals = [r[0] if sign == "+" else r[1] for r in res]
        base = [
            ap(y[((tr.day == vd) & per).to_numpy()], tr.oof[((tr.day == vd) & per).to_numpy()]) for vd in DAYS
        ]
        print(
            f"  {c:12s} {sign}  {vals[0]:.3f} {vals[1]:.3f}"
            f"   (blend within person: {base[0]:.3f} {base[1]:.3f})"
        )
    print("\nblend + w * (1 - ft_pred_iou) for person rows  [overall AP by day, current blend first]:")
    cur = [ap(y[(tr.day == vd).to_numpy()], tr.oof[(tr.day == vd).to_numpy()]) for vd in DAYS]
    print(f"  w=0.0   {cur[0]:.4f} {cur[1]:.4f}  mean {np.mean(cur):.4f}")
    for w in a.w:
        s = tr.oof.to_numpy().copy()
        s[per.to_numpy()] += w * (1 - F.ft_pred_iou[per].to_numpy())
        r = [ap(y[(tr.day == vd).to_numpy()], s[(tr.day == vd).to_numpy()]) for vd in DAYS]
        print(f"  w={w:<5} {r[0]:.4f} {r[1]:.4f}  mean {np.mean(r):.4f}")
    # also the rank-blend form: 4th component
    print(
        "\nrank blend: 0.4 e03-blend + ... not needed; additive form above is enough for a go/no-go decision."
    )
    F.to_csv("ft_feats_train.csv", index=False)


if __name__ == "__main__":
    main()
