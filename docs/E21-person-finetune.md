# E21: дообучение детектора person под конвенцию разметки

Автор: Гошан. Ветка `gosha/person-finetune`. Статус: код готов, обучение на Kaggle ещё не запущено.

## Зачем
22 из 32 ошибок person в train это обрезка сидящего по столу при confidence 0.85–0.90. Разметчик рисует бокс
на всего человека, включая ноги под столом. Наш детектор и обычный YOLO рисуют до столешницы.
Идея: дообучить YOLO11 на 82 ручных боксах person, чтобы он рисовал по конвенции разметки.
Признак для ранжирования: IoU нашего бокса с боксом дообученного детектора. Низкий IoU = обрезка.

Симуляция: если person ранжировать идеально, Public вырастет с 0.81 до ~0.94. Это главный резерв.

## Что где лежит
- Код: `src/kira_audit/person_ft/` (build_dataset, train, predict, feature_cv).
- Датасет для обучения (картинки + метки, 27 МБ) в git не кладём. Собирается одной командой из данных соревнования:
  `python -m kira_audit.person_ft.build_dataset --data data --out person_ft/dataset`
  или берётся готовым архивом `person_ft_for_nika.zip` у Гоши.
- `dataset/` : 84 кадра train, метки person в формате YOLO, три разбиения:
  - `fold_val25` обучение на 26.10, проверка на 25.10
  - `fold_val26` обучение на 25.10, проверка на 26.10
  - `full` обучение на обоих днях (для test)
- `train.py` : обучение одной модели на одном разбиении
- `predict.py` : прогон обученной модели по всем 212 целевым кадрам train+test
- `feature_cv.py` : честная оценка признака по дням (запускает Гоша, нужны только три csv)

## Шаги на Kaggle

1. Создай датасет: kaggle.com/datasets → New Dataset → загрузи этот zip целиком → назови `person-ft`.
2. Новый ноутбук. Settings справа: Accelerator = GPU T4 x2 (или P100), Internet = On.
   Add Input: соревнование и датасет `person-ft`.
3. Ячейки по порядку:

```
!pip install -q ultralytics
!cp -r /kaggle/input/person-ft/* /kaggle/working/
%cd /kaggle/working
# если в архиве нет папки kira_audit: загрузите src/kira_audit из репо вторым датасетом и скопируйте сюда
# пути к картинкам в yaml уже /kaggle/working/dataset
```

```
# три модели, ~10–15 минут каждая на T4
!python -m kira_audit.person_ft.train --fold fold_val25 --model yolo11s.pt --epochs 40
!python -m kira_audit.person_ft.train --fold fold_val26 --model yolo11s.pt --epochs 40
!python -m kira_audit.person_ft.train --fold full       --model yolo11s.pt --epochs 40
```

```
# имя папки соревнования смотри в правой панели Input, замени rascar-hack-case-1 при необходимости
COMP=/kaggle/input/rascar-hack-case-1
!python -m kira_audit.person_ft.predict --weights runs/fold_val25/weights/best.pt --tag val25 --data $COMP
!python -m kira_audit.person_ft.predict --weights runs/fold_val26/weights/best.pt --tag val26 --data $COMP
!python -m kira_audit.person_ft.predict --weights runs/full/weights/best.pt       --tag full  --data $COMP
```

```
!zip -q ft_person_s.zip ft_person_val25.csv ft_person_val26.csv ft_person_full.csv runs/*/results.csv
```

4. Скачай `ft_person_s.zip` из панели Output и скинь Гоше. Три csv это всё, что нужно для оценки.

## Ожидание и критерий go/no-go
Симуляция на train при доле ошибок как на Public (33%): текущая смесь 0.834, при идеальном ранжировании person 0.941.
Признак идёт в смесь, только если внутри person AP на обоих днях выше, чем у смеси сейчас (0.79 / 0.83).
Обычный YOLO11m без дообучения как признак даёт 0.60 / 0.50, то есть не помогает.

## Что смотреть в логах обучения
В `runs/<fold>/results.csv` колонка `metrics/mAP50-95(B)` на val. Если на fold_val25 и fold_val26 она ниже 0.3,
модель не выучила конвенцию, и признак скорее всего не поможет. Если выше 0.5, шансы хорошие.
Для сравнения: обычный YOLO11m без дообучения находит только 68–81% правильных person с IoU ≥ 0.6.

## Если останется время: второй заход
- `--model yolo11m.pt` вместо s (точнее, дольше в 2 раза)
- `--freeze 0` разморозить всё (риск переобучения выше, но конвенция может выучиться лучше)
- `--epochs 80`
Каждый заход это снова три модели и три csv с новым тегом, например `val25_m`, чтобы не затереть первые.

## Правила соревнования
Публичные веса разрешены с указанием названия и URL. Для отчёта:
YOLO11s, https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11s.pt (ultralytics скачает сам).
Ручная разметка test запрещена, мы её не делаем: обучение только на train-разметке организаторов.
