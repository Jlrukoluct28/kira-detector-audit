# Финальное решение: Public 0,928

Команда, 14.11.2026. Финальные отправки на Kaggle:

| Файл | Public | Что это |
|---|---|---|
| `final_v15_pose_hands-8_imit75.csv` | **0,92800** | полное решение (шаги 1–4) |
| `final_v15_pose_hands-8.csv` | 0,90023 | страховка без имитатора (шаги 1–3) |

## Как устроено

Итоговый score строится поверх ранжирования базовой модели Ники. Каждый шаг меняет только свой класс.

| Шаг | Что делаем | Класс | Public после шага | Код |
|---|---|---|---|---|
| 1 | База: v15 Ники (визуальные признаки Grounding DINO / YOLO-World, геометрия, CatBoost и ExtraTrees) | все | 0,872 | архивы Ники, см. ниже |
| 2 | `+ 0.2 · (1 − IoU с боксом YOLO11x-pose) + 0.2 · (глубина щиколоток ViTPose+ ниже бокса)` | person | 0,886 | `kira_audit.person_pose` (E28) |
| 3 | `− 0.08` для всех рук | nude_hands | 0,900 | `kira_audit.final` (E29) |
| 4 | Руки переставлены между собой: `rank(score) + 0.75 · rank(1 − max(IoU · √conf) с боксами имитатора)` | nude_hands | **0,928** | `kira_audit.imitator`, `kira_audit.final` (E30) |

**Шаг 2.** Разбор OOF v13 показал: из 17 ошибок, которые v13 ставила низко, 14 — геометрия person. Это обрезка сидящего по столу, слишком длинные боксы и ложные person. Pose-модели видят тело целиком: top-down ViTPose дорисовывает ноги под столом. Локально +0,013 на обоих днях (0,937 → 0,950), на Public +0,013.

**Шаг 3.** На тестовых днях доля ошибок другая, чем в train: на Public ≈ 33% против 55%. Модель, обученная на train, расставляет классы между собой «по-тренировочному». Величину сдвига выбрали по трём пробам Public: руки −0,15 / 0 / +0,15 дали 0,8849 / 0,8826 / 0,8363. Максимум параболы через эти точки −0,083, взяли −0,08. Пробы person (−0,15: 0,8671; +0,15: 0,8712) показали, что person стоят на месте. Сдвиг выбран с использованием Public leaderboard. Эти пробы не дают независимой оценки переноса на Private.

**Шаг 4.** «Имитатор разметчика»: YOLO11m, дообученный на ручных боксах train (84 кадра, 9 классов, чтобы модель различала руку, телефон, чашку и тарелку). Если имитатор не рисует руку на месте нашего бокса или рисует её иначе, бокс, скорее всего, не совпадёт с ручным при IoU ≥ 0,6. Места рук в общей очереди не меняются, меняется только порядок внутри рук.

## Как проверяли

- **Локально, день на день** (25.10 / 26.10, AP): v13 0,941 / 0,933 → с позой 0,954 / 0,945. Веса позы, выбранные на другом дне, дают то же.
- **Симулятор Public.** Train пересобирается под тестовые доли ошибок по классам. Доли подобраны по пяти пробам Public, средняя ошибка 0,003. После калибровки симулятор даёт 0,88–0,89 при фактическом Public 0,886. Команда использовала его для сравнения параметров.
- **Имитатор по дням.** Модель на 57 руках (обучена на 26.10) на 25.10 ранжирует руки как наша модель (AP 0,989), и как второе мнение даёт на симуляторе +0,005 с пиком при весе 0,75. Модель на 26 руках (обучена на 25.10) на 26.10 слабая (AP 0,77) и вредит. Полная модель (83 руки) согласуется с нашей моделью на тесте сильнее обеих. Фактический прирост на Public +0,028.

## Воспроизведение

Все команды запускаются из корня репозитория. Используйте те же данные и готовые входы, что и при отправке. Для повторного извлечения признаков понадобятся кадры и веса моделей.

### Сборка из готовых CSV

```bash
python -m pip install -r requirements.txt
python scripts/final_submission.py --data-root "path/to/competition-data" --base sub/submission_v15.csv --out sub/final.csv
python scripts/validate_submission.py sub/final.csv --data-root "path/to/competition-data"
```

| Вход | Путь по умолчанию или параметр |
|---|---|
| Предсказания базовой модели v15 | `--base`, например `sub/submission_v15.csv` |
| `yolo11x_pose.csv` и `vitpose_*.csv` | `artifacts/person_pose/` или `--pose-dir` |
| Боксы имитатора `imit_full.csv` | `artifacts/imitator/imit_full.csv` или `--imitator` |

Код полного пайплайна v15 и готовые входы в текущем дереве Git отсутствуют. Чтобы увидеть максимальную разницу по `score` с эталонным сабмитом, добавьте `--check sub/final_v15_pose_hands-8_imit75.csv`. Для варианта без переранжирования рук задайте `--imitator-weight 0` и передайте пути ко всем входным CSV, включая CSV имитатора.

### Повторное извлечение признаков позы и обучение имитатора

Команды ниже для Bash. В PowerShell задайте переменные как `$env:DATA_ROOT = "path/to/competition-data"` и `$env:PYTHONPATH = "src"`, передавайте `"$env:DATA_ROOT"` в `--data`, создайте каталог через `New-Item -ItemType Directory -Force artifacts/imitator` и копируйте файл через `Copy-Item`.

```bash
python -m pip install -r requirements-person-pose.txt
export DATA_ROOT="path/to/competition-data"
export PYTHONPATH=src

python -m kira_audit.person_pose.extract yolo --data "$DATA_ROOT" --out artifacts/person_pose
python -m kira_audit.person_pose.extract vitpose --data "$DATA_ROOT" --out artifacts/person_pose

python -m kira_audit.imitator.build_dataset --data "$DATA_ROOT" --out imitator_pkg
python -m kira_audit.imitator.train --root imitator_pkg --epochs 80 --folds full
mkdir -p artifacts/imitator
cp imitator_pkg/imit_full.csv artifacts/imitator/
```

Обучение имитатора по умолчанию использует GPU 0 и требует `human_boxes_train.csv` и кадров. При переобучении предсказания могут отличаться от сохранённого результата.

## Внешние модели (публичные веса)

| Модель | Где используется | Веса |
|---|---|---|
| YOLO11x-pose | шаг 2 | https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo11x-pose.pt |
| ViTPose+ base | шаг 2 | https://huggingface.co/usyd-community/vitpose-plus-base |
| YOLO11m (база имитатора) | шаг 4 | https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo11m.pt |
| Grounding DINO tiny, YOLOv8l-Worldv2, YOLO11m-pose, CLIP ViT-B/32 | база Ники | ссылки и ревизии в ветке `Robot-mitski-patch-2`, `V9_REPRODUCIBILITY.md` |

## Что не сработало (кратко)

- Правила по геометрии и серии кадров для person (E14–E17, E24): нет прироста на обоих днях.
- Имитатор как отдельная добавка ко всем классам или к person: минус по дням. Для person на 82 примерах не выучился.
- Наши старые правила (E03, FABLE) поверх v13: шум.
- Растяжение шкал классов и другие сдвиги (person, чашки, подносы): на симуляторе ноль или минус.

Подробности в `experiments/LOG.md` и `submissions/LOG.md`.
