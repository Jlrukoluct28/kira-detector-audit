import numpy as np
import pandas as pd
import pytest

from kira_audit.submission import rank_to_unit, validate, write_submission

TEMPLATE = pd.DataFrame({"id": ["a", "b", "c", "d"], "score": 0.0})


def good():
    return pd.DataFrame({"id": ["d", "c", "b", "a"], "score": [0.1, 0.4, 0.2, 0.9]})


def test_valid_submission_passes_in_any_order():
    assert validate(good(), TEMPLATE) == []


def test_detects_problems():
    assert validate(good().assign(score=[0.1, 2.0, 0.2, 0.9]), TEMPLATE)  # вне [0, 1]
    assert validate(good().assign(score=[0.1, np.nan, 0.2, 0.9]), TEMPLATE)  # NaN
    assert validate(good().iloc[:3], TEMPLATE)  # не хватает id
    assert validate(pd.concat([good(), good().iloc[:1]]), TEMPLATE)  # дубликат
    assert validate(good().rename(columns={"score": "s"}), TEMPLATE)  # колонки
    assert validate(good().assign(score=0.5), TEMPLATE)  # константа


def test_rank_to_unit_keeps_order_and_range():
    out = rank_to_unit([10.0, -5.0, 3.0, 3.0])
    assert out.min() > 0 and out.max() <= 1
    assert out[0] > out[2] == out[3] > out[1]


def test_write_submission_roundtrip(tmp_path):
    path = tmp_path / "s.csv"
    sub = write_submission(["a", "b", "c", "d"], [0.1, 0.2, 0.3, 0.4], TEMPLATE, path)
    assert path.exists() and sub["id"].tolist() == ["a", "b", "c", "d"]


def test_write_submission_rejects_bad_scores(tmp_path):
    with pytest.raises(ValueError):
        write_submission(["a", "b", "c", "d"], [0.1, 0.2, 0.3, 5.0], TEMPLATE, tmp_path / "s.csv")
