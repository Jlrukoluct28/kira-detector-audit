# kira-detector-audit

Командный репозиторий хакатона на Kaggle, кейс **Detector Error Discovery** (данные компании КИРА).

## Задача

Камера в обеденном зале кафе каждые 30 секунд делает кадр, детектор рисует боксы:
`person`, `nude_hands`, `cup`, `tray` (и `table`, но столы не оцениваются).
Детектор ошибается: принимает предмет на стуле за человека, обрезает сидящих по краю стола,
ставит два бокса на один объект, путает класс.

**Нужно:** для каждой детекции тестовых кадров выдать `score` от 0 до 1, чем выше, тем вероятнее ошибка.
Оператор проверяет очередь сверху вниз, поэтому ошибки должны оказаться в начале.

- **Ошибка** (`error = 1`): детекция не сопоставилась с ручным боксом того же класса (IoU ≥ 0,6).
  Это ложные срабатывания, неверный класс, кривая геометрия и дубли.
- **Метрика:** Average Precision (`sklearn.metrics.average_precision_score`). Важен только порядок score.
- **Train:** 25–26 октября, 84 размеченных кадра. **Test:** 27–28 октября, метки скрыты.
- **Лимит:** 10 сабмитов в день. Дедлайн финального сабмита: 14 ноября 2026, 23:59 МСК, выбрать нужно 2 отправки.

Подробности и идеи: [docs/TASK.md](docs/TASK.md), [docs/IDEAS.md](docs/IDEAS.md).

## Финальное решение (Public 0,928)

База Ники (v15) + поза person + поправка на долю ошибок у рук + «имитатор разметчика» для рук.
Описание, проверка и воспроизведение: [docs/FINAL_SOLUTION.md](docs/FINAL_SOLUTION.md).

```bash
python scripts/final_submission.py --base sub/submission_v15.csv --out sub/final.csv
```

Другие документы: [docs/V9_REPRODUCIBILITY.md](docs/V9_REPRODUCIBILITY.md) (веса и архивы базы Ники), [docs/E21-blend.md](docs/E21-blend.md) (смесь Гоши), [docs/E33-sam-person-mask.md](docs/E33-sam-person-mask.md) (маски SAM).

## Быстрый старт

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows;  Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

# 1. Положите данные с Kaggle (вкладка Data) в data/, см. data/README.md
# 2. Воспроизведите бейзлайн на локальной валидации (должно быть mean AP ≈ 0.813)
python scripts/baseline_cv.py
# 3. Тесты и линтер
pytest
ruff check . && ruff format --check .
```

На Kaggle: `DATA_ROOT` определяется сам (ищется папка с `sample_submission.csv`).

## Структура

```
data/            данные (в git НЕ попадают, только data/README.md)
src/kira_audit/  общий код: data.py (загрузка), cv.py (валидация), submission.py (сборка и проверка)
scripts/         baseline_cv.py, validate_submission.py
notebooks/       ноутбуки: eda_<имя>_<тема>.ipynb, exp_<имя>_<идея>.ipynb
experiments/     LOG.md: журнал экспериментов (идея, CV, LB)
submissions/     LOG.md: журнал сабмитов (сами csv в git не кладём)
docs/            описание задачи, идеи
tests/           тесты метрики и валидатора
.claude/skills/  инструкции для ИИ-ассистентов (run-experiment, check-submission)
AGENTS.md        контекст проекта для ИИ-ассистентов
```

## Как работаем

Коротко (полные правила в [CONTRIBUTING.md](CONTRIBUTING.md)):

1. Ветка от свежего `main`: `имя/тема`, например `nika/neighbor-frames`.
2. Идея → эксперимент → запись в `experiments/LOG.md` с **локальным CV** (leave-one-day-out).
3. PR в `main`, ревью лида. В `main` напрямую не пушим.
4. Сабмит на Kaggle только если локальный CV вырос **и** запись в логе уже есть.
   Каждый сабмит записывается в `submissions/LOG.md`.
5. Любой сабмит должен воспроизводиться из репо. Если код жил в Kaggle-ноутбуке, скачайте `.ipynb`
   в `notebooks/` и закоммитьте.

## Правила безопасности

- Данные, картинки, `kaggle.json` и `.env` в git не коммитим (`.gitignore` это уже закрывает).
- Репозиторий приватный. До конца хакатона решение никому вне команды не показываем.
