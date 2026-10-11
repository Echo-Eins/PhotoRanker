# PhotoRanker

Группировка серий фотографий и ранжирование кадров по качеству. Проектная практика
НИЯУ МИФИ, команда 16. Лицензия — AGPL-3.0-or-later.

Архитектура, решения, формулы и замеры — в [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md);
правила разметки — в [docs/LABELING.md](docs/LABELING.md); план работ — в
[docs/ROADMAP.md](docs/ROADMAP.md).

## Установка

Нужен Python 3.14.

```bash
python3.14 -m venv .venv
.venv/bin/python -m pip install -e '.[dev,gpu]'   # gpu — NVIDIA; directml — Windows; cpu — без видеокарты
```

Нейросети (детекция и поза YOLO26, эмбеддер серий DINOv2) исполняет ONNX Runtime в
отдельном процессе той же среды, модели лиц и поз животных — OpenCV; см.
[docs/MODELS.md](docs/MODELS.md). Файлы моделей ставятся один раз — закреплённые версии со
сверкой хэша. Модели лиц (YuNet, MediaPipe FaceMesh — около 4 МБ) и поз животных (RTMPose-m,
51 МБ) скачиваются; модели ONNX (YOLO26 и DINOv2, около 600 МБ) пока берутся из каталога
сборки `tools/export_onnx.py` — места публикации у проекта ещё нет:

```bash
.venv/bin/photoranker fetch-models --from КАТАЛОГ_СБОРКИ
```

## Сервер и интерфейс отбора

```bash
.venv/bin/photoranker serve             # этот компьютер: откроет браузер, http://127.0.0.1:8766/
.venv/bin/photoranker serve --network   # и устройства домашней сети: HTTPS, вход кодом сопряжения
```

`photoranker ui` — то же, что `serve` без сети. Сервер — служба с API v1
([docs/SERVER.md](docs/SERVER.md)): задания в каталоге (переживают перезапуск и даже
убитый процесс), загрузка по хэшу с продолжением после обрыва (повторная загрузка той же
карты не передаёт ни байта), анализ потоком по мере загрузки, манифест v1 по JSON Schema
(JSON и CSV, разница по ревизии), события SSE. Устройства в сети входят кодом из 6 цифр
или QR со страницы «Сервер» (⚙ вверху): там же состояние, видеокарта, место на диске и
отзыв устройств. С компьютера сервера:

```bash
.venv/bin/photoranker devices list | pair | revoke ID   # устройства и коды сопряжения
.venv/bin/photoranker backup                            # копия каталога: решения, разметка, устройства
.venv/bin/photoranker gc                                # очистка хранилища загруженных файлов
```

Форматы: JPEG, PNG, HEIC/HEIF, AVIF и RAW (DNG, CR2, CR3, NEF, ARW, RAF, ORF, RW2…). RAW
анализируется по встроенному превью камеры, если оно полноразмерное, иначе — по проявке в
половину разрешения; RAW рядом с JPEG того же имени — не отдельный кадр, а его спутник.

Библиотека съёмок, импорт папки и анализ — кнопками, с прогрессом и остановкой. Сетка
кадров по сериям похожих кадров (до анализа — по паузам во времени; короткие серии
встают в строку подряд, у каждой свой заголовок) с флагами, звёздами, резкостью главной цели
относительно лучших кадров серии и предварительной оценкой: лучший кадр серии (одиночный
кадр без брака — тоже «оставить»; в серии, где брак у всех, — «лучший из брака»), брак,
находки (фокус мимо, шевелёнка, смаз, закрытые глаза, срезанное лицо, пересвет,
недодержка). Фильтры «Лучшие»,
«Брак», порядок «по оценке», «Отобрать лучшие» одним шагом с отменой; в просмотре —
место в серии, находки и почему такая оценка (вклады признаков). Просмотр кадра со слоями
анализа (цели фокуса, лица и глаза, объекты, поза, карта резкости) и 100 % одной
клавишей; при листании масштаб и место сохраняются — удобно проверять глаз по всей
серии. Сравнение 2–4 кадров с синхронным масштабом и «к глазам · 100 %». Экспорт
отобранного списком или копиями. Всё — с клавиатуры (`?` — список клавиш): `P` оставить,
`X` отклонить, `1`–`5` звёзды, `Ctrl+Z` отменить. Решения хранятся в каталоге.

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

Разметка (подробно — в docs/LABELING.md):

```bash
.venv/bin/photoranker label s01_wedding --annotator anna     # страница в браузере
.venv/bin/photoranker labels template s01_wedding --annotator anna
.venv/bin/photoranker labels check data/labels/s01_wedding/anna.csv
.venv/bin/photoranker labels agree data/labels/s01_wedding/anna.csv data/labels/s01_wedding/boris.csv

# система против сведённой разметки: Pairwise F1, Macro-F1, попарные предпочтения —
# те же метрики и тем же кодом, что и согласие разметчиков
.venv/bin/photoranker eval s01_wedding data/labels/s01_wedding/final.csv --details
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
  labels/      разметка: формат, шаблон, проверка, согласие разметчиков
  eval/        метрики — общие для согласия людей и оценки системы
  server/      служба photoranker serve: API v1, задания, загрузка, манифест, сеть и сопряжение
  web/         страницы без сборки: отбор (на API v1) и разметка; данные страницы, превью
src/photoranker_models/   процесс моделей: ONNX Runtime, разбор выхода YOLO26; без зависимостей от photoranker
tools/models_env.py       среда сборки моделей (torch, ultralytics, transformers — точные версии) и исходные веса
tools/export_onnx.py      сборка моделей ONNX (воспроизводимая) и эталон для контрактного теста
tools/series_bench.py     бенчмарк серий на размеченных съёмках с Wikimedia Commons
bench/series/             определения этих съёмок: файлы, время, номера серий
  ingest.py    импорт съёмки
  cli.py       командная строка
tests/         калибровка приборов на эталонах и свойства на реальных фото
```

## Проверки

```bash
.venv/bin/python -m pytest          # быстрые
.venv/bin/python -m pytest -m slow  # кадры до 68 Мп, настоящие модели, браузер (Chrome без окна)
node --test tests/web/*.test.mjs      # чистая логика страниц
.venv/bin/python tools/series_bench.py fetch bench/series/*.json   # превью съёмок бенчмарка (сеть, один раз)
.venv/bin/python tools/series_bench.py eval bench/series/*.json    # Pairwise F1 серий
.venv/bin/ruff check src tests && .venv/bin/ruff format --check src tests
.venv/bin/mypy
```
