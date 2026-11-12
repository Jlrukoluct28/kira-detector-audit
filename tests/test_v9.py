import numpy as np
import pandas as pd
import pytest

from kira_audit.v9.features import features, iou
from kira_audit.v9.model import V9Predictor, augmentation_indices, combine, stable_rank, write_checked


def test_float_rounding_does_not_break_equal_score_ties():
    np.testing.assert_array_equal(stable_rank([0.3, 0.1 + 0.2, 0.4]), [0.5, 0.5, 1.0])


def test_nan_component_is_rejected():
    with pytest.raises(ValueError, match="finite"):
        combine([0.1, np.nan], [0.2, 0.3], [0.4, 0.5])


def test_synthetic_boxes_from_held_out_frames_are_excluded():
    fit = pd.DataFrame({"frame_id": ["train_frame"]})
    valid = pd.DataFrame({"frame_id": ["held_out_frame"]})
    augmented = pd.DataFrame({"frame_id": ["held_out_frame", "train_frame", "other_frame"]})
    np.testing.assert_array_equal(augmentation_indices(augmented, fit, valid), [1])


def test_frame_overlap_is_rejected():
    rows = pd.DataFrame({"frame_id": ["same_frame"]})
    with pytest.raises(ValueError, match="overlap"):
        augmentation_indices(rows, rows, rows)


def test_frozen_oof_cannot_validate_a_different_training_subset():
    model = V9Predictor.__new__(V9Predictor)
    model.test_lookup = {"test_id": 0}
    model.folds = {"day_20261025": {"train_ids": ["train_id"], "validation_ids": ["valid_id"]}}
    fit = pd.DataFrame({"id": ["unexpected_train_id"]})
    valid = pd.DataFrame({"id": ["valid_id"], "day": ["20261025"]})
    with pytest.raises(ValueError, match="differ"):
        model.baseline(fit, valid)


def test_box_support_prefers_class_and_overlap_together():
    box = np.array([10, 20, 30, 60.0])
    boxes = np.array([box, [0, 0, 5, 5], [10, 20, 30, 100]])
    probabilities = np.zeros((3, 10))
    probabilities[:, 0] = [0.7, 0.9, 0.8]
    np.testing.assert_allclose(iou(box, boxes), [1, 0, 0.5])
    evidence = features(box, boxes, probabilities, "person")
    assert evidence["target_support"] == pytest.approx(0.7)
    assert evidence["extension_bottom"] == 0


def test_submission_preserves_template_order_and_twelve_decimal_scores(tmp_path):
    template = pd.DataFrame({"id": ["a", "b"], "score": [0.5, 0.5]})
    output = tmp_path / "submission.csv"
    write_checked(["b", "a"], [0.8, 0.2], template, output)
    assert output.read_text() == "id,score\na,0.200000000000\nb,0.800000000000\n"
