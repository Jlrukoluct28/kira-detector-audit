"""Ведение журналов экспериментов и сабмитов одной командой.

# новый эксперимент (ID, дату, автора, ветку и коммит подставит сама)
python scripts/log.py exp --idea "что сделали" --cv-mean 0.863 --cv-days 0.883 0.843 --status done

# перед отправкой на Kaggle: проверит файл и запишет сабмит (номер за день, хэш файла)
python scripts/log.py sub --exp E20 --file submission.csv --why "зачем отправляем"

# после отправки: проставить Public LB в оба журнала
python scripts/log.py lb --exp E20 --lb 0.731
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kira_audit import logbook  # noqa: E402

EXP_LOG = ROOT / "experiments" / "LOG.md"
SUB_LOG = ROOT / "submissions" / "LOG.md"


def default_author() -> str:
    return logbook.git_user(ROOT) or "?"


def cmd_exp(args: argparse.Namespace) -> int:
    if args.cv is not None:
        cv = args.cv
    elif args.cv_mean is not None:
        cv = logbook.format_cv(args.cv_mean, args.cv_days or [])
    else:
        cv = "?"
    code = args.code
    if code is None:
        info = logbook.git_info(ROOT)
        code = f"`{info[0]}@{info[1]}`" if info else "—"
    exp_id, row = logbook.add_experiment(
        EXP_LOG,
        author=args.author or default_author(),
        idea=args.idea,
        cv=cv,
        code=code,
        status=args.status,
        lb=args.lb,
    )
    print(f"Добавлено {exp_id} в {EXP_LOG.relative_to(ROOT)}:\n{row}")
    return 0


def cmd_sub(args: argparse.Namespace) -> int:
    file_hash = None
    if args.file:
        import pandas as pd

        from kira_audit.data import load_data
        from kira_audit.submission import validate

        template = load_data(args.data_root)["template"]
        submission = pd.read_csv(args.file, dtype={"id": str})
        problems = validate(submission, template)
        if problems:
            print("Файл не прошёл проверку, в журнал ничего не записано:")
            for problem in problems:
                print(" -", problem)
            return 1
        file_hash = logbook.file_digest(args.file)
        print(f"Файл прошёл проверку: {len(submission)} строк, хэш {file_hash}")
    number, _ = logbook.add_submission(
        SUB_LOG,
        exp_id=args.exp,
        author=args.author or default_author(),
        why=args.why,
        file_hash=file_hash,
    )
    left = max(logbook.DAILY_LIMIT - number, 0)
    print(
        f"Записан сабмит №{number} за сегодня (по МСК). По журналу осталось {left} из {logbook.DAILY_LIMIT}. "
        "Сутки у Kaggle могут считаться иначе (обычно по UTC): сверяйтесь с его страницей."
    )
    return 0


def cmd_lb(args: argparse.Namespace) -> int:
    result = logbook.set_lb(EXP_LOG, SUB_LOG, args.exp, args.lb)
    for name, done in result.items():
        print(f"{'обновлено' if done else 'НЕ НАЙДЕНО'}: {name}")
    return 0 if result["experiment"] else 1


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    exp = sub.add_parser("exp", help="добавить эксперимент")
    exp.add_argument("--idea", required=True)
    exp.add_argument("--cv", help="готовая строка, например '0.863 (0.883 / 0.843)'")
    exp.add_argument("--cv-mean", type=float)
    exp.add_argument("--cv-days", type=float, nargs="*")
    exp.add_argument("--code", help="по умолчанию `ветка@коммит`")
    exp.add_argument("--status", default="idea")
    exp.add_argument("--lb", default="—")
    exp.add_argument("--author", help="по умолчанию git config user.name")
    exp.set_defaults(func=cmd_exp)

    sb = sub.add_parser("sub", help="записать сабмит")
    sb.add_argument("--exp", required=True, help="ID эксперимента, например E20")
    sb.add_argument("--why", required=True)
    sb.add_argument("--file", help="submission.csv: будет проверен, в журнал пойдёт его хэш")
    sb.add_argument("--data-root", default=None)
    sb.add_argument("--author")
    sb.set_defaults(func=cmd_sub)

    lb = sub.add_parser("lb", help="проставить Public LB")
    lb.add_argument("--exp", required=True)
    lb.add_argument("--lb", required=True)
    lb.set_defaults(func=cmd_lb)

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
