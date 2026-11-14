# E21: смесь E03 с визуальными компонентами v9. Public 0,813

Авторы: Гошан (E03, смесь, воспроизведение), Ника (признаки Grounding DINO / YOLO-World / pose, ветки
«внешний вид» и «геометрия» из E10). Код: `src/kira_audit/blend.py`.

## Формула

```
score = 0.5 · rank(E03) + 0.25 · rank(внешний вид) + 0.25 · rank(геометрия)
```

Это формула v9 Ники, где база v8 (Public 0,689) заменена на E03 (Public 0,714). Ранг: средний при
равенстве, делённый на N. Веса не подбирались: взяты из v9 как есть.

| Компонента | Что внутри | AP по дням отдельно |
|---|---|---|
| E03 | `1 − confidence` + 6 штрафов: дубль, person внизу кадра, рука у края, чашка без объекта YOLO11m, вспышка confidence относительно соседних кадров, точки ног YOLO11m-pose вне бокса | 0,869 / 0,839 |
| Внешний вид | CatBoostClassifier (глубина 2, 400 итераций) на признаках Grounding DINO tiny и YOLOv8l-World: поддержка своего класса, поддержка чужих классов, их разница; по целому кадру и по кропу ×2 | 0,864 / 0,875 |
| Геометрия | CatBoostRegressor (глубина 3, 500 итераций), target = IoU с ручным боксом. Обучение на train + 1180 вариантах ручных боксов (обрезка до 80 % и 55 % высоты, расширение, сдвиг) с весом 0,2; варианты только из обучающих кадров | 0,850 / 0,877 |
| **Смесь** | | **0,921 / 0,915** |

Ранговая корреляция (Спирмен) между E03 и ветками Ники 0,55–0,62: источники ловят разные ошибки.
По классам смесь поднимает person 0,77 / 0,72 → 0,79 / 0,83, cup до 1,00 / 0,99, nude_hands до 0,99 / 0,91.

## Public

| Сабмит | Локально | Public |
|---|---|---|
| E03 | 0,854 | 0,714 |
| v9 Ники (база v8) | 0,910 | 0,799 |
| **E21** | **0,918** | **0,813** |
| E21 + геометрическое среднее рангов + правило SAM (E25) | 0,925 | 0,764 |

Последняя строка важна: вариант с локальным приростом +0,007 и корреляцией рангов 0,98 с E21 упал на Public
на 0,05. Геометрическое среднее переложило вес с E03 на ветки Ники по person, и на тестовых днях это не
перенеслось. Вывод для Private: не усиливать вес визуальных компонент на person сверх 0,5 / 0,25 / 0,25.

## Воспроизведение

Бандл признаков `artifacts/e21/` в git не кладём (csv, около 5 МБ). Состав:

```
artifacts/e21/
  yolo11m_targets.csv              YOLO11m (COCO) на 212 целевых кадрах, imgsz 1280, conf 0.05
  yolo11m_pose_targets.csv         YOLO11m-pose, боксы и 17 ключевых точек
  nika/solution_v9/grounding_{train,test}.csv, world_{train,test}.csv, pose_geometry_{train,test}.csv
  nika/solution_v9/full_visual_train.csv, full_visual_aug.csv, augmentation_rows.csv
  nika/person_v7/output/features_{train,test}.csv
```

Файлы Ники из её архива `rascar_v9_features_csv.zip`; `augmentation_rows.csv` восстановлен из
`full_visual_aug.csv` (236 ручных боксов × 5 вариантов, координаты совпали до пикселя). YOLO-файлы у Гоши,
пересчёт: `ultralytics` YOLO11m и YOLO11m-pose на кадрах из `train_context.csv` и `test_context.csv`.

```bash
python -m kira_audit.blend cv      --bundle artifacts/e21                 # 0.9206 / 0.9149
python -m kira_audit.blend oof     --bundle artifacts/e21 --out artifacts/e21/oof_e21.csv
python -m kira_audit.blend predict --bundle artifacts/e21 --out submissions/submission_e21.csv
python scripts/validate_submission.py submissions/submission_e21.csv
```

Сабмит из модуля совпадает с отправленным файлом (Спирмен 0,99999; разница в третьем знаке от min-max).

## Внешние модели (публичные веса)

- Grounding DINO tiny: https://huggingface.co/IDEA-Research/grounding-dino-tiny
- YOLOv8l-Worldv2: https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8l-worldv2.pt
- YOLO11m: https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11m.pt
- YOLO11m-pose: https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11m-pose.pt

## Что проверено поверх E21 и отброшено (13.11)

| Идея | Локально (25 / 26) | Решение |
|---|---|---|
| Дообученный YOLO11s person (E22): признак IoU с его боксом | внутри person 0,58 / 0,39; в смеси −0,003 / −0,025 | dead: на 28 боксах 25.10 модель не учится, на 26.10 рисует как исходный детектор |
| SAM 2.1, промпт-точка: низ маски ниже бокса > 0,25 h, вес 0,2 (E26) | 0,921 / 0,921; 7 срабатываний, все ошибки; бутстреп P(gain>0)=1,0 | кандидат на вторую финальную отправку |
| Серии stream (E24), h_ratio_max < 0,8 | +0,007 / −0,001 | dead: 4 из 10 срабатываний верные боксы |
| DINOv2-small эмбеддинги кропов (бокс / контекст / полоса под боксом), логрегрессия (E27) | отдельно 0,69–0,74; в смеси ≤ 0 | dead |
| Регрессор IoU по DINOv2-эмбеддингам 1180 вариантов ручных боксов (E27) | отдельно 0,59–0,76; в смеси −0,01 | dead |
| Геометрическое среднее рангов (E25) | +0,004 / +0,003, P=0,89 | **Public 0,764**: dead, см. выше |
| Веса смеси по классам | нестабильно между днями | dead |
