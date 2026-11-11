"""Локальный CV правил (leave-one-day-out) и сборка сабмита.

python scripts/run_cv.py [--data-root ПУТЬ] [--submission submission.csv]

Печатает AP по дням для бейзлайна, E03 без YOLO, каждого нового правила отдельно и итоговой
конфигурации FABLE. Правила без обучения, поэтому fit-часть в leave_one_day_out не используется.
"""

import argparse
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kira_audit.cv import baseline_confidence, leave_one_day_out  # noqa: E402
from kira_audit.data import find_data_root, load_data  # noqa: E402
from kira_audit.rules import E03N, FABLE, load_context, raw_score, score  # noqa: E402
from kira_audit.submission import write_submission  # noqa: E402

CONFIGS = {
    "E03 без YOLO (4 правила)": E03N,
    "E11: + знаковая разница confidence с соседями, вес 0.5": replace(
        E03N, track_signed=True, track_weight=0.5
    ),
    "E12: + рука у края 36 px": replace(E03N, hand_edge_px=FABLE.hand_edge_px),
    "E13: + узкая чашка (< 28 px)": replace(E03N, cup_narrow_px=28.0, cup_narrow_weight=0.2),
    "E14: + узкий person у края кадра (в FABLE не входит)": replace(
        E03N, person_edge_narrow_px=60.0, person_edge_narrow_weight=0.2
    ),
    "FABLE: E11 + E12 + E13": FABLE,
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--submission", default=None, help="куда сохранить submission.csv (FABLE)")
    args = parser.parse_args()

    root = find_data_root(args.data_root)
    data = load_data(root)
    context, stream = load_context(root)
    train = data["train"]

    def row(name: str, fit_predict) -> str:
        res = leave_one_day_out(train, fit_predict)
        ap = res["ap"].to_numpy()
        return f"{name:58s} {ap[0]:.4f} / {ap[1]:.4f}   среднее {ap[-1]:.4f}"

    print(f"{'конфигурация':58s} AP по дням (25.10 / 26.10)")
    print(row("E00: 1 − confidence", baseline_confidence))
    for name, cfg in CONFIGS.items():
        print(row(name, lambda _fit, valid, cfg=cfg: raw_score(valid, context, stream, cfg)))

    if args.submission:
        test = data["test"]
        write_submission(test["id"], score(test, context, stream), data["template"], args.submission)
        print(f"submission сохранён: {args.submission} ({len(test)} строк)")


if __name__ == "__main__":
    main()
