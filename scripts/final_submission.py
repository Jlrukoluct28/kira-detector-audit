"""Сборка финального сабмита (Public 0.928) из готовых входов.

python scripts/final_submission.py --base sub/submission_v15.csv --out sub/final.csv

--check ФАЙЛ сравнивает результат с ранее отправленным сабмитом.

Входы (в git не лежат, см. docs/FINAL_SOLUTION.md):
* --base: сабмит базовой модели Ники (v15, Public 0.872);
* --pose-dir: признаки позы (kira_audit.person_pose.extract), по умолчанию artifacts/person_pose;
* --imitator: предсказания имитатора, модель full (kira_audit.imitator.train), по умолчанию
  artifacts/imitator/imit_full.csv.
--check сравнивает результат с ранее отправленным файлом.
"""

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kira_audit.data import load_data  # noqa: E402
from kira_audit.final import HAND_SHIFT, IMITATOR_WEIGHT, final_score  # noqa: E402
from kira_audit.person_pose.features import load_artifacts  # noqa: E402
from kira_audit.rules import normalize_classes  # noqa: E402
from kira_audit.submission import write_submission  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--base", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--pose-dir", default="artifacts/person_pose")
    parser.add_argument("--imitator", default="artifacts/imitator/imit_full.csv")
    parser.add_argument("--hand-shift", type=float, default=HAND_SHIFT)
    parser.add_argument("--imitator-weight", type=float, default=IMITATOR_WEIGHT)
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--check", default=None, help="отправленный файл для сравнения")
    args = parser.parse_args()

    data = load_data(args.data_root)
    test = normalize_classes(data["test"])
    base = pd.read_csv(args.base, dtype={"id": str}).set_index("id").loc[test["id"], "score"].to_numpy(float)
    pose, keypoints = load_artifacts(args.pose_dir)
    imitator = pd.read_csv(args.imitator)
    raw = final_score(base, test, pose, keypoints, imitator, args.hand_shift, args.imitator_weight)
    score = (raw - raw.min()) / (raw.max() - raw.min())
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    write_submission(test["id"], score, data["template"], args.out)
    digest = hashlib.sha256(Path(args.out).read_bytes()).hexdigest()
    print(f"сабмит: {args.out} ({len(test)} строк), sha256 {digest}")
    if args.check:
        sent = (
            pd.read_csv(args.check, dtype={"id": str})
            .set_index("id")
            .loc[test["id"], "score"]
            .to_numpy(float)
        )
        diff = float(np.abs(sent - score).max())
        verdict = "СОВПАДАЕТ" if diff < 1e-9 else "ОТЛИЧАЕТСЯ"
        print(f"сравнение с {args.check}: макс. разница {diff:.2e} -> {verdict}")


if __name__ == "__main__":
    main()
