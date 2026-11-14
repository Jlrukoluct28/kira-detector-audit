# Воспроизведение v9: внешние веса и замороженная база v8

Дополнение к E10 и к экспериментам, использующим те же входы. Код/PR E21 в этой проверке недоступен: его воспроизведение не заявляется.

## Статус общего доступа

Архивы найдены и проверены локально. В общее хранилище ещё не загружены.
`shared_url: null` в `docs/v9-artifacts.json` означает незавершённую публикацию, а не рабочую ссылку.
Предлагаемое место — Release `rascar-v9-repro-inputs-20261112` в существующем репозитории команды.
После загрузки добавить фактические URL в этот документ, JSON и описание PR.
Не перепаковывать исходные ZIP: v9 prepare проверяет SHA256 всего архива.

## Архивы

| Файл | Размер, байт | SHA256 |
|---|---:|---|
| `rascar_v9_solution.zip` | 8512256 | `bde3549c646b258ad517ad13d0910bd1302bf762ad15678a13e96e0e377932b9` |
| `rascar_v8_solution.zip` | 9946724 | `b4846f1e9e2a7d9aac14b0f6e8ee96b3fc83d2eb535fd3149c71173a893e1927` |

`rascar_v9_solution.zip` содержит v8 test/OOF, pose-кэш, визуальные признаки, разбиения и финальные компоненты v9. Это обязательные входы существующего PR, а не только удобный кэш.
`rascar_v8_solution.zip` содержит фиксированные входы v4/pose, формулу v8 и код её восстановления. Он не содержит полного автономного конвейера всех предыдущих моделей от JPG.

## Веса

| Модель | Роль | Прямая ссылка на веса | Версия / контроль |
|---|---|---|---|
| Grounding DINO tiny | v9: признаки полного кадра и кропа | [скачать](https://huggingface.co/IDEA-Research/grounding-dino-tiny/resolve/a2bb814dd30d776dcf7e30523b00659f4f141c71/model.safetensors) | a2bb814dd30d776dcf7e30523b00659f4f141c71 |
| YOLOv8l-Worldv2 | v9: признаки полного кадра и кропа | [скачать](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8l-worldv2.pt) | SHA256: 276b618c2f04e6e08e32f085b3c0e8baf2dbffa46af5119b888423e859a6ee01 |
| CLIP ViT-B/32 | YOLO-World: текстовые эмбеддинги set_classes | [скачать](https://openaipublic.azureedge.net/clip/models/40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af/ViT-B-32.pt) | Код CLIP: 7ffa84b3bfa40c42ecc1c77147a855e69cb2dd40; SHA в URL |
| YOLO11m-pose | v9 pose-признаки и ветка v8 | [скачать](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11m-pose.pt) | v8.3.0; SHA весов в исходном пакете не записан |
| YOLO11m | Предыдущая ветка правил v8 | [скачать](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11m.pt) | v8.3.0; SHA весов в исходном пакете не записан |
| Faster R-CNN ResNet50 FPN V2 COCO_V1 | Предыдущая ветка v4 внутри v8 | [скачать](https://download.pytorch.org/models/fasterrcnn_resnet50_fpn_v2_coco-dd69338a.pth) | torchvision COCO_V1; dd69338a — префикс хеша, не полный SHA256 |

Для Grounding DINO нужны также tokenizer/config/preprocessor из [того же snapshot](https://huggingface.co/IDEA-Research/grounding-dino-tiny/tree/a2bb814dd30d776dcf7e30523b00659f4f141c71); используйте `from_pretrained(..., revision="a2bb814dd30d776dcf7e30523b00659f4f141c71")`, а не только файл весов.
CLIP — транзитивная зависимость YOLO-World, не дополнительная ветка ансамбля.
DINOv2 и отклонённый fine-tune YOLO11n в финальные v8/v9 не входят.
Источники URL основных моделей: исходные README v8/v9; URL CLIP: закреплённый `clip/clip.py`.
Полные SHA для весов YOLO11m/pose в исходных артефактах отсутствуют; заново вычисленные хеши нельзя выдавать за исторически зафиксированные.

## Запуск после получения архивов

Из корня репозитория с исходным PR v9:

```bash
python scripts/reproduce_v8_frozen.py --archive /path/to/rascar_v8_solution.zip --out artifacts/v8-reproduced/submission_v8.csv
python scripts/v9.py prepare --archive /path/to/rascar_v9_solution.zip
python scripts/v9.py cv
python scripts/v9.py predict
```

Новый скрипт v8 использует только стандартную библиотеку, проверяет архив и входные файлы и не исполняет код из ZIP.
Проверенный SHA256 v8: `d953014fb8827df00bd596d854bd12bfd8e0b2667a3092579c05215fc210ce55`.
Он побайтно совпал с `rascar_v9/delivery_v8/submission_v8.csv`.
Проверенный SHA256 v9: `6f175eb414801e526f0816f3f3ab555385e39f75f9328019e366254ced217cbb`.
Он получен запуском оригинального `run_solution.py` из архива; приватный текущий Git checkout и E21 не запускались.

## Границы воспроизводимости

- Точный CSV v9 из сохранённых компонентов: проверено.
- Восстановление базы v8 из сохранённых v4/pose входов: проверено, код добавлен.
- Переобучение v9 на сохранённых признаках и исходных day folds: реализовано в оригинальном PR; повторный запуск текущей ветки здесь недоступен.
- Полная цепочка JPG → v4 → pose/rules → v8 → v9 без замороженных входов: не обеспечена этим исправлением. Для этого нужен отдельный перенос кода предыдущих этапов и проверка весов/окружения.
- E21: наличие того же ZIP снимает описанный блокер входов, но не доказывает воспроизводимость всего E21.
