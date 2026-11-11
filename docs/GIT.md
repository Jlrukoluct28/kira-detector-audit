# Шпаргалка по git для команды

Репозиторий приватный. Работаем через ветки и PR, в `main` напрямую не пушим.

## Один раз

```
git clone https://github.com/Jlrukoluct28/kira-detector-audit.git
cd kira-detector-audit
git config user.name "Ваше Имя"
git config user.email "почта-от-github@example.com"
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Данные из Kaggle (вкладка Data) положите в `data/`, они в git не попадут.

Включите защиту от случайного пуша в `main` (хук лежит в репо):

```
git config core.hooksPath .githooks
```

После этого `git push origin main` будет отклоняться. Лид при необходимости обходит это командой `git push --no-verify`.

## Каждая новая идея

```
git checkout main
git pull                                  # забрать свежий main
git checkout -b nika/neighbor-frames      # ветка: имя/тема латиницей через дефис
```

Работайте, потом:

```
git status                                # посмотреть, что изменилось (jpg и csv тут быть не должно)
git add src/kira_audit/features.py notebooks/exp_nika_neighbor.ipynb experiments/LOG.md
git commit -m "признаки по соседним кадрам, CV 0.85"
git push -u origin nika/neighbor-frames   # первый раз; дальше хватит git push
```

Лучше добавлять файлы по именам, а не `git add .`: так в коммит не попадёт лишнее.

## Pull request

1. После `git push` зайдите на страницу репо на GitHub: появится жёлтая плашка **Compare & pull request**.
2. base: `main`, compare: ваша ветка. Заполните шаблон (CV, номер записи в `experiments/LOG.md`).
3. Лид проверяет и нажимает Merge. После мерджа: `git checkout main && git pull`.

## Если что-то пошло не так

- `rejected ... fetch first` или `non-fast-forward`: сначала `git pull`, потом `git push`.
- `main` ушёл вперёд, пока вы работали: `git fetch origin`, затем `git merge origin/main`, при конфликтах исправьте файлы, `git add` и `git commit`.
- Конфликт в `.ipynb`: вручную не склеиваем. Оставьте свою версию (`git checkout --theirs файл.ipynb` при merge) и перезапустите ноутбук.
- Случайно добавили лишний файл (до коммита): `git restore --staged путь/к/файлу`.
- Не используйте `git push --force` и не пушьте в `main`.

## Если работаете на Kaggle

Ноутбук: File → Download notebook (`.ipynb`), положите в `notebooks/` под именем `exp_<имя>_<идея>.ipynb`,
дальше как обычно (ветка, add, commit, push, PR). Перед скачиванием можно очистить вывод:
Kernel → Restart & Clear Output.

## Имена

- Ветки: `имя/тема`, например `salavat/ci-fix`, `nika/neighbor-frames`.
- Ноутбуки: `eda_имя_тема.ipynb`, `exp_имя_идея.ipynb`.
- Коммиты: коротко, что сделали и, если есть, результат (`добавил IoU с дублями, CV 0.82`).
