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

Нейросети (детекция и поза YOLO26, эмбеддер серий DINOv2, смысл кадра SigLIP 2) исполняет
ONNX Runtime в отдельном процессе той же среды, модели лиц, узнавания людей и поз животных —
OpenCV; см. [docs/MODELS.md](docs/MODELS.md). Файлы моделей ставятся один раз — закреплённые
версии со сверкой хэша. Модели лиц (YuNet, MediaPipe FaceMesh — около 4 МБ), узнавания
людей (SFace, 39 МБ) и поз животных (RTMPose-m, 51 МБ) скачиваются; модели ONNX (YOLO26,
DINOv2 и SigLIP 2, около 1 ГБ) пока берутся из каталога сборки `tools/export_onnx.py` —
места публикации у проекта ещё нет:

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
или QR со страницы «Сервер» (в боковой навигации): там же состояние, видеокарта, место на диске и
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

Рабочее пространство: поиск и продолжение отбора в библиотеке, панель действий для
выделенных кадров, изменяемая ширина сведений, закрепление опорного кадра в сравнении.
Фильтр «Проверить выбор» показывает существующие спорные рекомендации. Перед экспортом
видны число, миниатюры и имена файлов; параметры экспорта запоминаются. Плотность и
движение настраиваются в боковой панели. [Принципы и проверки дизайна](docs/UI_DESIGN.md).

## Группы, места, люди, альбомы

Сервер раскладывает библиотеку на группы со стабильными id
([docs/GROUPS.md](docs/GROUPS.md)): серии и события съёмки (паузы во времени и смена
места), места по GPS с русскими именами из офлайн-справочника GeoNames, тематические
сгустки по смыслу кадра (SigLIP 2: «Закаты», «Свадебный торт», «Собаки»…), животные,
почти дубликаты (другие версии того же снимка), находки и решения как группы («Закрытые
глаза», «Лучшие»), ручные коллекции и умные альбомы с языком запросов:

```
человек:Анна и рейтинг>=4 и событие:Банкет
(место:Казань или место:Свияжск) и не находка:смаз
сгусток:закаты дата:2026-10-01..2026-10-31
```

Правки пользователя (перенести кадр, «это не он», объединить, разделить, имя группы)
хранятся как связи между кадрами и переживают пересчёт с новой версией конвейера. Граф
групп и кадров — `GET /api/v1/graph`, постранично. Узнавание людей по лицам (SFace)
**выключено по умолчанию** и включается только с компьютера сервера; выключение стирает
эмбеддинги лиц, людей, их правки и связи, а каталог очищается `VACUUM`.

```bash
.venv/bin/photoranker fetch-geo         # справочник мест (~/.cache/photoranker/geo); без него — координаты
```

## Атлас

Вся библиотека — пространством (`#/atlas`, кнопка ◈ вверху): кадры карточками-миниатюрами,
рядом — похожие (UMAP по смысловым векторам); раскладки «Сходство», «Время», «Люди»,
«Места», «Качество» и «Свои оси» перетекают друг в друга. Издалека — мозаика цветов самих
снимков, вблизи — миниатюры с рамкой цвета решения. Поиск по именам групп и языку умных
альбомов, Enter — перелёт; рамка и лассо, решения клавишами (P, X, U, Shift + 0–5), лента
времени, мини-карта, граф и рёбра выбранного, экскурсия по событию, адрес вида и
сохранённые виды. Без WebGL или на слабой видеокарте — плоский режим (V) с тем же
набором ([docs/ATLAS.md](docs/ATLAS.md)).

```bash
node tools/atlas_bench.mjs 'http://127.0.0.1:8766/#/atlas?bench=1'   # цена кадра в Chrome
desktop/build.sh webkit 'http://127.0.0.1:8766/#/atlas?bench=1'      # то же в WebKitGTK
```

## Приложение на ПК

Окно (Tauri 2) с тем же интерфейсом, что в браузере, и с доступом к диску: находит сервер в
сети, сопрягается кодом с экрана сервера (сертификат приколот, токен — в хранилище
секретов ОС), замечает вставленную карту памяти («новых 412 кадров — обработать?»),
загружает по хэшам с продолжением после обрыва и раскладывает результат на диск — «Лучшие»,
«Отбор», «Брак», серии, события, люди, места на жёстких ссылках, XMP для Lightroom, darktable
и digiKam, отчёт `_PhotoRanker/index.html`; раскладка отменяется бит в бит и обновляется по
разнице после новых решений ([docs/DESKTOP.md](docs/DESKTOP.md)).

Окно собирается в контейнере (Tauri на Linux требует WebKitGTK 4.1; AppImage несёт его с
собой и запускается без него):

```bash
desktop/build.sh image      # среда сборки (один раз)
desktop/build.sh app        # AppImage и deb → desktop/target-docker/release/bundle/
desktop/build.sh windows    # установщик NSIS для Windows (кросс-сборка)
```

Ядро приложения — то же самое командами, без окна (`cargo build` в `desktop/`):

```bash
photoranker-desktop discover                                   # серверы в сети
photoranker-desktop pair --link 'photoranker://pair?code=…'    # ссылка сопряжения (QR)
photoranker-desktop import <сервер> /run/media/$USER/EOS_DIGITAL --shoot "Свадьба"
photoranker-desktop layout apply <сервер> <съёмка> ~/Фото --source /run/media/$USER/EOS_DIGITAL
photoranker-desktop layout undo ~/Фото/"2026-10-07 Свадьба"
```

Обновления приложения раздаёт свой сервер: `photoranker app-update publish
desktop/target-docker/release/bundle`.

## Приложение для телефона

Android (Kotlin, Compose; Android 10+) на том же API v1: сопряжение по QR с экрана сервера
или кодом (сертификат приколот, токен — в Keystore), сервер в домашней сети находится по
mDNS, удалённый — по адресу через VPN или проброс порта. Отправка альбомов галереи и
папок (карта памяти через переходник) по хэшам с продолжением после обрыва — в фоне, с
уведомлением; то, что на сервере уже есть, не передаётся. Съёмка показывается по сериям,
лучший первым, с причиной словами и областями находок на кадре; решения (лучший /
оставить / брак, звёзды, цветные метки, ключевые слова) уходят на сервер и видны в
браузере и в приложении на ПК. Сравнение двух кадров с общим масштабом, правка серий с
отменой, Атлас (карта кластеров, вид группы, башня) без WebGL, экспорт: поделиться
лучшими, альбом телефона, брак в корзину, таблица CSV, заметка Obsidian с превью
([docs/ANDROID.md](docs/ANDROID.md)).

```bash
android/gradlew -p android :core:test          # ядро без Android: тесты на JVM
android/gradlew -p android :app:assembleDebug  # APK → android/app/build/outputs/apk/debug/
android/gradlew -p android :core:installDist   # ядро командами: probe, pair, import, manifest, events
```

Нужны JDK 17+ и Android SDK (`android/local.properties`: `sdk.dir`); сквозная проверка
ядра с настоящим сервером — `pytest -m slow tests/test_android_core.py`.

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

# жребий тестовых съёмок — один раз, до настройки (data/labels/split.json)
.venv/bin/photoranker labels split s01_wedding s02_hockey … s10_night --test 4

# подбор порогов и весов на съёмках разработки с проверкой переносом (docs/CALIBRATION.md)
.venv/bin/photoranker calibrate s01_wedding=data/labels/s01_wedding/final.csv s03_cats=…

# система против сведённой разметки: Pairwise F1, Macro-F1, попарные предпочтения —
# те же метрики и тем же кодом, что и согласие разметчиков; --ci — 95 % интервалы
.venv/bin/photoranker eval s01_wedding=data/labels/s01_wedding/final.csv --details --ci
# против решений фотографа в приложении (без разметки; согласие завышено)
.venv/bin/photoranker eval s01_wedding --from-decisions
```

Каталог хранится в `~/.local/share/photoranker/library.db` (Windows —
`%LOCALAPPDATA%\PhotoRanker\library.db`, как у сервера приложения на ПК); другой путь
задаётся через `--library` или `$PHOTORANKER_LIBRARY`.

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
desktop/core/             ядро приложения на ПК (Rust): источник, хэши, загрузка, манифест, раскладка, XMP
desktop/app/              окно Tauri 2: посредник к серверу, стартовая страница, значок, обновление
desktop/build.sh          сборка окна и установщиков в контейнере (desktop/docker/)
android/core/             ядро приложения для телефона (Kotlin/JVM): хэши, API v1, сопряжение, загрузка, манифест
android/app/              приложение Android (Compose): серверы, галерея и папки, отправки, сетка съёмки, кадр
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

Единый прогон в существующей среде (Python 3.14, Node.js ≥22 и Rust из
`desktop/Cargo.toml` должны быть в PATH):

```bash
.venv/bin/python tools/check.py
.venv/bin/python tools/check.py --e2e   # также Chrome/Chromium; модели для соответствующих тестов
```

Команда проверяет Python, синтаксис и тесты JS, ядро Rust; `--e2e` добавляет сценарии
браузера, Атласа и восстановления. Тесты с отсутствующими моделями сообщают о пропуске.
Проверка окна Tauri и сборок Windows выполняется отдельно через `desktop/build.sh`
([docs/DESKTOP.md](docs/DESKTOP.md)).

Зависимости проверенной среды Linux x86_64 / Python 3.14 / GPU+dev закреплены с хэшами в
[requirements/linux-py314-gpu.txt](requirements/linux-py314-gpu.txt). Для новой среды:

```bash
python3.14 -m venv .venv
.venv/bin/python -m pip install --require-hashes -r requirements/linux-py314-gpu.txt
.venv/bin/python -m pip install --no-deps -e .
```

Это профиль Linux с NVIDIA; lock среды Windows остаётся в `desktop/windows/lock.json`.
Обновление версий делается явно через `uv pip compile pyproject.toml --extra dev --extra gpu
--python-version 3.14 --python-platform x86_64-unknown-linux-gnu --generate-hashes` с повторным
прогоном проверок. Отдельные команды:

```bash
.venv/bin/python -m pytest          # быстрые
.venv/bin/python -m pytest -m slow  # кадры до 68 Мп, настоящие модели, браузер (Chrome без окна)
node --test tests/web/*.test.mjs      # чистая логика страниц
.venv/bin/python tools/series_bench.py fetch bench/series/*.json   # превью съёмок бенчмарка (сеть, один раз)
.venv/bin/python tools/series_bench.py eval bench/series/*.json    # Pairwise F1 серий
.venv/bin/ruff check src tests && .venv/bin/ruff format --check src tests
.venv/bin/mypy
```
