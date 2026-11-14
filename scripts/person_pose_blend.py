"""Добавка по позе person поверх любого базового сабмита: CV по дням и сборка файла.

python scripts/person_pose_blend.py --base-test artifacts/person_pose/v13_test.csv \
    --base-oof artifacts/person_pose/v13_oof.csv --out sub/submission_v13_pose.csv

``--base-test``: сабмит базовой модели (``id, score``), обязателен.
``--base-oof``: её предсказания на train по дням (``id, score``); если задан, печатается AP по дням
для базы и для базы с добавкой, а также с весами, выбранными на другом дне.
Признаки позы берутся из ``--pose-dir`` (см. ``kira_audit.person_pose.extract``).
"""

import argparse
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kira_audit.data import load_data, scored  # noqa: E402
from kira_audit.person_pose.features import W_IOU, W_LEG, blend, load_artifacts  # noqa: E402
from kira_audit.rules import normalize_classes  # noqa: E402
from kira_audit.submission import write_submission  # noqa: E402

GRID_IOU, GRID_LEG = [0.1, 0.2, 0.3], [0.1, 0.2, 0.3, 0.5]


def _scores(path: str, ids: pd.Series) -> np.ndarray:
    table = pd.read_csv(path, dtype={"id": str}).set_index("id")
    return table.loc[ids, "score"].to_numpy(dtype=float)


def cv_report(train: pd.DataFrame, base: np.ndarray, pose, keypoints) -> None:
    days = sorted(train["day"].unique())
    y = train["error"].to_numpy()
    mask = {d: (train["day"] == d).to_numpy() for d in days}

    def ap(score: np.ndarray, day: str) -> float:
        return float(average_precision_score(y[mask[day]], score[mask[day]]))

    def line(name: str, values: list[float]) -> str:
        return f"{name:44s} " + " / ".join(f"{v:.4f}" for v in values) + f"   среднее {np.mean(values):.4f}"

    cache = {g: blend(base, train, pose, keypoints, *g) for g in itertools.product(GRID_IOU, GRID_LEG)}
    fixed = blend(base, train, pose, keypoints)
    honest = []
    for day in days:
        other = [d for d in days if d != day][0]
        best = max(cache, key=lambda g: ap(cache[g], other))
        honest.append(ap(cache[best], day))
    print(f"{'':44s} AP по дням ({' / '.join(days)})")
    print(line("база", [ap(base, d) for d in days]))
    print(line(f"база + поза, веса {W_IOU} / {W_LEG}", [ap(fixed, d) for d in days]))
    print(line("база + поза, веса выбраны на другом дне", honest))


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--base-test", required=True)
    parser.add_argument("--base-oof", default=None)
    parser.add_argument("--pose-dir", default="artifacts/person_pose")
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    data = load_data(args.data_root)
    pose, keypoints = load_artifacts(args.pose_dir)
    if args.base_oof:
        train = scored(normalize_classes(data["train"]))
        cv_report(train, _scores(args.base_oof, train["id"]), pose, keypoints)
    if args.out:
        test = normalize_classes(data["test"])
        raw = blend(_scores(args.base_test, test["id"]), test, pose, keypoints)
        score = (raw - raw.min()) / (raw.max() - raw.min())
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        write_submission(test["id"], score, data["template"], args.out)
        print(f"сабмит сохранён: {args.out} ({len(test)} строк)")


if __name__ == "__main__":
    main()
