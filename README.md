# PhotoRanker

Группировка серий фотографий и ранжирование кадров по качеству. Проектная практика
НИЯУ МИФИ, команда 16. Лицензия — AGPL-3.0-or-later.

Архитектура, решения, формулы и замеры — в [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Установка

Нужен Python 3.14.

```bash
python3.14 -m venv .venv
.venv/bin/python -m pip install -e '.[dev]'
```

## Командная строка

```bash
# импортировать папку как съёмку (оригиналы только читаются)
.venv/bin/photoranker ingest ~/Photos/2026-10-06_wedding --shoot wedding

# посчитать всё недостающее; повторный запуск берёт готовое из кэша
.venv/bin/photoranker analyze wedding --workers 4

# разрешение карты резкости: любое число мегапикселей или full (по умолчанию 8)
.venv/bin/photoranker analyze wedding --sharpness-mp 2.5
.venv/bin/photoranker analyze wedding --sharpness-mp full

# карта резкости одного файла с наложением — проверить алгоритм на своих снимках
.venv/bin/photoranker sharpness IMG_0001.jpg -o overlay.jpg --measure edge_sigma --max-mp 8
```

Каталог хранится в `~/.local/share/photoranker/library.db`; другой путь задаётся через
`--library` или `$PHOTORANKER_LIBRARY`.

## Структура

```
src/photoranker/
  domain/      доменные типы — контракты между стадиями (без ввода-вывода)
  imaging/     заголовки, EXIF, декодирование в канонический кадр
  analysis/    алгоритмы: чистые функции над массивами
  pipeline/    роли, стадии, отпечатки, исполнитель
  stages/      реализации стадий
  storage/     каталог SQLite и сериализация
  ingest.py    импорт съёмки
  cli.py       командная строка
tests/         калибровка приборов на эталонах и свойства на реальных фото
```

## Проверки

```bash
.venv/bin/python -m pytest          # быстрые
.venv/bin/python -m pytest -m slow  # кадры до 68 Мп
.venv/bin/ruff check src tests && .venv/bin/ruff format --check src tests
.venv/bin/mypy
```
