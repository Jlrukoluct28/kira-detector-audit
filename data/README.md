# Данные

Данные в git **не хранятся** (`.gitignore`). Скачайте их с Kaggle: страница соревнования → вкладка **Data** → Download all,
затем распакуйте в эту папку (или в любую другую и задайте переменную `DATA_ROOT`).

Ожидаемые файлы:

| Файл | Что внутри |
|---|---|
| `train.csv` | детекции train (25–26 окт.) с колонкой `error` |
| `test.csv` | детекции test (27–28 окт.), без `error` |
| `sample_submission.csv` | шаблон: `id,score` для каждой тестовой детекции |
| `train_frames.csv` | кадры: `frame_id, timestamp, camera_id, image_path, image_width, image_height, image_exists, day` |
| `*.jpg` | кадры камеры 1280×720 (имя = `frame_id` + `.jpg`) |
| `baseline.ipynb` | бейзлайн организаторов (`1 − confidence`) |

Файлы с контекстом (соседние кадры ±30 с и «машинный пул» кадров без разметки) тоже лежат в пакете данных.
**TODO:** впишите сюда их названия, когда посмотрите состав архива.

Проверка, что всё на месте:

```bash
python scripts/baseline_cv.py
```
