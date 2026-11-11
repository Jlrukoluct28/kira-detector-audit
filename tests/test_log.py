from kira_audit import logbook

EXP = """# Журнал

| ID | Дата | Автор | Идея | CV | LB | Код | Статус |
|---|---|---|---|---|---|---|---|
| E00a | 2026-11-11 | команда | константа | 0.538 | 0.328 | — | done |
| E00 | 2026-11-11 | команда | бейзлайн | 0.813 | 0.641 | `x` | done |
| E09 | 2026-11-12 | Гошан | приор | 0 | — | — | dead |

Шаблон ниже.
"""

SUB = """# Сабмиты

| Дата | № за день | Кто | Эксперимент | Зачем | Public LB |
|---|---|---|---|---|---|
| 2026-11-11 | ? | команда | E00 | бейзлайн | 0.641 |
| 2026-11-12 | 1 | Гошан | E03 | правила | 0.714 |

**Финал:** выбрать 2.
"""


def make(tmp_path):
    exp, sub = tmp_path / "exp.md", tmp_path / "sub.md"
    exp.write_text(EXP, encoding="utf-8")
    sub.write_text(SUB, encoding="utf-8")
    return exp, sub


def test_next_id_ignores_letter_suffix_and_uses_max(tmp_path):
    exp, _ = make(tmp_path)
    exp_id, _ = logbook.add_experiment(exp, author="я", idea="новая | идея", status="done", date="2026-11-12")
    assert exp_id == "E10"
    text = exp.read_text(encoding="utf-8")
    assert text.index("| E10 |") > text.index("| E09 |")
    assert text.index("| E10 |") < text.index("Шаблон ниже.")
    assert "новая \\| идея" in text  # вертикальная черта экранируется


def test_second_experiment_gets_next_id(tmp_path):
    exp, _ = make(tmp_path)
    logbook.add_experiment(exp, author="я", idea="a")
    exp_id, _ = logbook.add_experiment(exp, author="я", idea="b")
    assert exp_id == "E11"


def test_submission_counts_per_day(tmp_path):
    _, sub = make(tmp_path)
    n1, _ = logbook.add_submission(
        sub, exp_id="E20", author="я", why="проверка", file_hash="abcd1234", date="2026-11-12"
    )
    n2, _ = logbook.add_submission(sub, exp_id="E21", author="я", why="ещё", date="2026-11-12")
    n3, _ = logbook.add_submission(sub, exp_id="E21", author="я", why="другой день", date="2026-11-13")
    assert (n1, n2, n3) == (2, 3, 1)
    text = sub.read_text(encoding="utf-8")
    assert "файл abcd1234" in text
    assert text.index("| E20 |") < text.index("**Финал:**")


def test_set_lb_updates_both_logs(tmp_path):
    exp, sub = make(tmp_path)
    exp_id, _ = logbook.add_experiment(exp, author="я", idea="a")
    logbook.add_submission(sub, exp_id=exp_id, author="я", why="w", date="2026-11-12")
    result = logbook.set_lb(exp, sub, exp_id, "0.731")
    assert result == {"experiment": True, "submission": True}
    assert any(
        line.startswith(f"| {exp_id} |") and " 0.731 " in line
        for line in exp.read_text(encoding="utf-8").splitlines()
    )
    assert any(
        f"| {exp_id} |" in line and line.endswith("| 0.731 |")
        for line in sub.read_text(encoding="utf-8").splitlines()
    )


def test_set_lb_reports_missing(tmp_path):
    exp, sub = make(tmp_path)
    assert logbook.set_lb(exp, sub, "E99", "0.5") == {"experiment": False, "submission": False}


def test_format_cv():
    assert logbook.format_cv(0.8634, [0.8831, 0.8429]) == "0.863 (0.883 / 0.843)"


def test_template_inside_code_fence_is_ignored(tmp_path):
    exp, _ = make(tmp_path)
    text = (
        exp.read_text(encoding="utf-8")
        + "\n```\n| E50 | 2026-11-12 | имя | шаблон | 0 | — | — | idea |\n```\n"
    )
    exp.write_text(text, encoding="utf-8")
    exp_id, _ = logbook.add_experiment(exp, author="я", idea="a")
    assert exp_id == "E10"  # E50 из шаблона не учитывается
    lines = exp.read_text(encoding="utf-8").splitlines()
    assert lines.index(next(x for x in lines if x.startswith("| E10 |"))) < lines.index("Шаблон ниже.")
