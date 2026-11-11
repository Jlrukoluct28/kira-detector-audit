"""Проверяет submission.csv перед отправкой на Kaggle. Код возврата 1, если есть проблемы.

python scripts/validate_submission.py submission.csv [--data-root ПУТЬ]
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kira_audit.data import load_data  # noqa: E402
from kira_audit.submission import validate  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path")
    parser.add_argument("--data-root", default=None)
    args = parser.parse_args()
    template = load_data(args.data_root)["template"]
    submission = pd.read_csv(args.path, dtype={"id": str})
    problems = validate(submission, template)
    if problems:
        print("НЕ ОТПРАВЛЯТЬ:")
        for problem in problems:
            print(" -", problem)
        return 1
    print(f"OK: {len(submission)} строк, score в [0, 1], id совпадают с sample_submission")
    return 0


if __name__ == "__main__":
    sys.exit(main())
