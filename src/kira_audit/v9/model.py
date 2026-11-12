"""Frozen v9 ensemble; fit_predict is compatible with leave_one_day_out."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from ..submission import rank_to_unit, write_submission
from .bundle import Bundle
from .features import geometry_features, get_features, quality_targets


def stable_rank(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError("Expected a finite one-dimensional score vector")
    return rank_to_unit(np.round(values, 12))


def combine(v8: np.ndarray, appearance: np.ndarray, geometry_error: np.ndarray) -> np.ndarray:
    if not (len(v8) == len(appearance) == len(geometry_error)):
        raise ValueError("Score components must have identical lengths")
    return np.round(
        0.5 * stable_rank(v8) + 0.25 * stable_rank(appearance) + 0.25 * stable_rank(geometry_error), 12
    )


def augmentation_indices(augmentation: pd.DataFrame, fit: pd.DataFrame, valid: pd.DataFrame) -> np.ndarray:
    if set(fit.frame_id) & set(valid.frame_id):
        raise ValueError("Training and validation frames overlap")
    chosen = np.flatnonzero(augmentation.frame_id.isin(fit.frame_id))
    if set(augmentation.iloc[chosen].frame_id) & set(valid.frame_id):
        raise ValueError("Held-out annotations entered augmentation")
    return chosen


def appearance_features(rows: pd.DataFrame, split: str, bundle: Bundle) -> pd.DataFrame:
    pose = bundle.csv(f"person_v7/output/features_{split}.csv")
    _, ground = get_features(rows, bundle.csv(f"solution_v9/grounding_{split}.csv"), pose)
    _, world = get_features(rows, bundle.csv(f"solution_v9/world_{split}.csv"), pose)
    cols = [c for c in world if c.startswith(("crop_", "full_"))]
    return pd.concat([ground, world[cols].add_prefix("world_")], axis=1)


class V9Predictor:
    """Train only on supplied rows, with frozen v8 predictions for the same folds.

    The v8 branch supports the two original leave-one-day-out folds and the final
    all-train fit. Other training subsets are rejected rather than silently using
    OOF predictions produced by a different training set.
    """

    def __init__(self, bundle: Bundle):
        self.bundle = bundle
        self.train, self.test, self.template = bundle.tables()
        self.lookup = {id_: i for i, id_ in enumerate(self.train.id)}
        self.test_lookup = {id_: i for i, id_ in enumerate(self.test.id)}
        self.appearance = appearance_features(self.train, "train", bundle)
        self.test_appearance = None
        self.test_geometry = None
        self.geometry = bundle.csv("solution_v9/full_visual_train.csv")
        self.augmentation = bundle.csv("solution_v9/augmentation_rows.csv")
        self.aug_features = bundle.csv("solution_v9/full_visual_aug.csv")
        self.quality = quality_targets(self.train, bundle.csv("data/human_boxes_train.csv"))
        self.folds = {
            s["name"]: s
            for s in bundle.json("solution_v3/experiment_manifest.json")["splits"]
            if s["name"].startswith("day_")
        }
        self.v8_oof = bundle.csv("delivery_v8/blend_oof.csv")
        self.v8_oof = self.v8_oof[self.v8_oof.model == "v8_equal_rank"]

    def baseline(self, fit: pd.DataFrame, valid: pd.DataFrame) -> np.ndarray:
        if set(valid.id).issubset(self.test_lookup):
            if set(fit.id) != set(self.train.id):
                raise ValueError("Frozen test v8 requires all training rows")
            data = self.bundle.csv("delivery_v8/submission_v8.csv")
        else:
            days = valid.day.unique()
            if len(days) != 1:
                raise ValueError("Use the repository leave_one_day_out validator")
            name = f"day_{days[0]}"
            fold = self.folds[name]
            if set(fit.id) != set(fold["train_ids"]) or set(valid.id) != set(fold["validation_ids"]):
                raise ValueError("Training/validation IDs differ from the frozen v8 fold")
            data = self.v8_oof[self.v8_oof.split == name]
        return np.round(data.set_index("id").loc[valid.id, "score"].to_numpy(), 12)

    def fit_predict(self, fit: pd.DataFrame, valid: pd.DataFrame) -> np.ndarray:
        # Lazy import keeps the repository's small, data-free CI lightweight.
        from catboost import CatBoostClassifier, CatBoostRegressor

        baseline = self.baseline(fit, valid)
        a = np.array([self.lookup[id_] for id_ in fit.id])
        aug = augmentation_indices(self.augmentation, fit, valid)
        if set(valid.id).issubset(self.test_lookup):
            if self.test_appearance is None:
                self.test_appearance = appearance_features(self.test, "test", self.bundle)
                self.test_geometry = geometry_features(self.test, self.bundle.root)
            v = np.array([self.test_lookup[id_] for id_ in valid.id])
            appearance_valid = self.test_appearance.iloc[v]
            geometry_valid = self.test_geometry.iloc[v]
        else:
            v = np.array([self.lookup[id_] for id_ in valid.id])
            appearance_valid = self.appearance.iloc[v]
            geometry_valid = self.geometry.iloc[v]
        common = dict(
            learning_rate=0.025,
            l2_leaf_reg=10,
            random_seed=42,
            thread_count=2,
            verbose=False,
            allow_writing_files=False,
        )
        classifier = CatBoostClassifier(iterations=400, depth=2, **common)
        classifier.fit(self.appearance.iloc[a], fit.error.to_numpy())
        quality = CatBoostRegressor(iterations=500, depth=3, **common)
        quality.fit(
            pd.concat([self.geometry.iloc[a], self.aug_features.iloc[aug]], ignore_index=True),
            np.r_[self.quality[a], self.augmentation.iloc[aug].quality],
            sample_weight=np.r_[np.ones(len(a)), np.full(len(aug), 0.2)],
        )
        return combine(
            baseline, classifier.predict_proba(appearance_valid)[:, 1], -quality.predict(geometry_valid)
        )


def write_checked(ids, scores, template: pd.DataFrame, path: Path) -> pd.DataFrame:
    path.parent.mkdir(parents=True, exist_ok=True)
    submission = write_submission(ids, scores, template, path)
    # Same numeric scores as write_submission, with the frozen CSV representation.
    submission.to_csv(path, index=False, float_format="%.12f")
    return submission


def reproduce(bundle: Bundle, output: Path) -> pd.DataFrame:
    """Exact fast replay from saved component scores; no training or GPU needed."""
    bundle.verify()
    _, _, template = bundle.tables()
    rows = bundle.csv("solution_v9/final/rank_inputs.csv")
    scores = combine(rows.v8_score, rows.appearance_score, rows.geometry_score)
    result = write_checked(rows.id, scores, template, output)
    expected = bundle.json("manifest.json")["submission_sha256"]
    if hashlib.sha256(output.read_bytes()).hexdigest() != expected:
        raise ValueError("Output differs from the frozen submission")
    return result
