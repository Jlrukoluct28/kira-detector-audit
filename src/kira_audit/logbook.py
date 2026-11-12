"""Автоматическое ведение experiments/LOG.md и submissions/LOG.md.

Логика отделена от CLI (scripts/log.py), чтобы её можно было тестировать.
Строки таблиц добавляются после последней строки существующей таблицы.
"""

from __future__ import annotations

import hashlib
import re
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path

MSK = timezone(timedelta(hours=3))
EXP_ROW = re.compile(r"^\| (E(\d+)[a-z]?) \|")
SUB_ROW = re.compile(r"^\| (\d{4}-\d{2}-\d{2}|\?) \|")
EXP_COLUMNS = 8  # ID, Дата, Автор, Идея, CV, LB, Код, Статус
SUB_COLUMNS = 6  # Дата, № за день, Кто, Эксперимент, Зачем, Public LB
EMPTY = {"", "—", "-", "?"}
DAILY_LIMIT = 10


def today(now: datetime | None = None) -> str:
    return (now or datetime.now(MSK)).strftime("%Y-%m-%d")


def format_cv(mean: float, days: list[float]) -> str:
    return f"{mean:.3f} ({' / '.join(f'{d:.3f}' for d in days)})"


def file_digest(path: str | Path) -> str:
    return hashlib.sha1(Path(path).read_bytes()).hexdigest()[:8]


def git_info(cwd: str | Path | None = None) -> tuple[str, str] | None:
    """(ветка, короткий хэш) или None, если git недоступен."""
    try:
        branch = subprocess.check_output(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=cwd, text=True, stderr=subprocess.DEVNULL
        ).strip()
        commit = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=cwd, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None
    return branch, commit


def git_user(cwd: str | Path | None = None) -> str | None:
    try:
        name = subprocess.check_output(
            ["git", "config", "user.name"], cwd=cwd, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None
    return name or None


def _esc(text: str) -> str:
    return " ".join(str(text).replace("|", "\\|").split())


def _cells(line: str) -> list[str]:
    return [c.strip() for c in line.strip().strip("|").split("|")]


def _row(cells: list[str]) -> str:
    return "| " + " | ".join(cells) + " |"


def _read(path: str | Path) -> list[str]:
    return Path(path).read_text(encoding="utf-8").splitlines()


def _write(path: str | Path, lines: list[str]) -> None:
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def _outside_fences(lines: list[str]):
    """Строки вне блоков кода (в них лежат шаблоны, а не записи журнала)."""
    inside = False
    for i, line in enumerate(lines):
        if line.lstrip().startswith("```"):
            inside = not inside
            continue
        if not inside:
            yield i, line


def _append_after_table(lines: list[str], pattern: re.Pattern[str], row: str) -> list[str]:
    last = max((i for i, line in _outside_fences(lines) if pattern.match(line)), default=None)
    if last is None:
        raise ValueError("не нашёл таблицу в журнале: проверьте формат файла")
    return lines[: last + 1] + [row] + lines[last + 1 :]


def next_exp_id(lines: list[str]) -> str:
    numbers = [int(m.group(2)) for _, line in _outside_fences(lines) if (m := EXP_ROW.match(line))]
    return f"E{(max(numbers) + 1) if numbers else 1:02d}"


def add_experiment(
    path: str | Path,
    *,
    author: str,
    idea: str,
    cv: str = "?",
    code: str = "—",
    status: str = "idea",
    lb: str = "—",
    date: str | None = None,
) -> tuple[str, str]:
    """Добавляет строку эксперимента. Возвращает (ID, строка)."""
    lines = _read(path)
    exp_id = next_exp_id(lines)
    row = _row([exp_id, date or today(), *(_esc(x) for x in (author, idea, cv, lb, code, status))])
    _write(path, _append_after_table(lines, EXP_ROW, row))
    return exp_id, row


def add_submission(
    path: str | Path,
    *,
    exp_id: str,
    author: str,
    why: str,
    file_hash: str | None = None,
    lb: str = "—",
    date: str | None = None,
) -> tuple[int, int]:
    """Добавляет строку сабмита. Возвращает (номер за день, сколько записано за день)."""
    lines = _read(path)
    day = date or today()
    count_before = sum(
        1 for _, line in _outside_fences(lines) if (m := SUB_ROW.match(line)) and m.group(1) == day
    )
    number = count_before + 1
    reason = _esc(why) + (f" · файл {file_hash}" if file_hash else "")
    row = _row([day, str(number), _esc(author), _esc(exp_id), reason, lb])
    _write(path, _append_after_table(lines, SUB_ROW, row))
    return number, number


def set_lb(exp_path: str | Path, sub_path: str | Path, exp_id: str, lb: str) -> dict[str, bool]:
    """Проставляет Public LB в строке эксперимента и в последней пустой строке его сабмита."""
    result = {"experiment": False, "submission": False}

    lines = _read(exp_path)
    for i, line in _outside_fences(lines):
        if line.startswith(f"| {exp_id} |"):
            cells = _cells(line)
            if len(cells) != EXP_COLUMNS:
                raise ValueError(f"не могу разобрать строку {exp_id}, поправьте вручную")
            cells[5] = _esc(lb)
            lines[i] = _row(cells)
            result["experiment"] = True
            break
    _write(exp_path, lines)

    lines = _read(sub_path)
    for i, line in reversed(list(_outside_fences(lines))):
        if SUB_ROW.match(line):
            cells = _cells(line)
            if len(cells) == SUB_COLUMNS and cells[3] == exp_id and cells[5] in EMPTY:
                cells[5] = _esc(lb)
                lines[i] = _row(cells)
                result["submission"] = True
                break
    _write(sub_path, lines)
    return result
