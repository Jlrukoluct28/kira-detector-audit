"""Воспроизводит бейзлайн на локальной валидации (leave-one-day-out).

python scripts/baseline_cv.py [--data-root ПУТЬ]
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kira_audit.cv import baseline_confidence, leave_one_day_out  # noqa: E402
from kira_audit.data import load_data  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default=None)
    args = parser.parse_args()
    train = load_data(args.data_root)["train"]
    print(leave_one_day_out(train, baseline_confidence).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
