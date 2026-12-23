"""Английский словарь текстов сервера (docs/I18N.md): ключ — русская строка из кода, значение —
перевод с теми же {подстановками}. PLURALS — формы при числе по ключу «кадр|кадра|кадров».
PATTERNS — шаблоны для текстов, сохранённых по-русски (`i18n.stored`): регулярное выражение
целиком и перевод, группы — в {0}, {1}…

Сохранённые тексты (ход и ошибки заданий, предупреждения, автоматические имена групп) пишутся
по-русски там, где их производят, — у фоновых потоков нет языка запроса. Шаблон для такого
текста — либо регулярное выражение в PATTERNS, либо ключ MESSAGES с подстановками в STORED:
из «копирование {n} файлов» выводится «копирование (.+?) файлов» → «copying {0} files»."""

import re

MESSAGES: dict[str, str] = {
    "нет пропущенных файлов": "no skipped files",
    "выборка не найдена": "selection not found",
    "укажите название выборки": "enter a selection name",
    "выборка с таким названием уже есть": "a selection with this name already exists",
    "нет такой съёмки": "shoot not found",
    # ---- общее: единицы, ошибки «нет …» -------------------------------------------------
    "{n} %": "{n}%",
    "{n} мс": "{n} ms",
    "{n} с": "{n} s",
    "{n} мм": "{n} mm",
    "да": "yes",
    "нет съёмки {id}": "no shoot {id}",
    "в съёмке нет кадра {id}": "no photo {id} in the shoot",
    "нет группы {id}": "no group {id}",
    "нет правки {id}": "no edit {id}",
    "нет задания {id}": "no job {id}",
    "нет задачи {id}": "no task {id}",
    "нет пакета {id}": "no batch {id}",
    "нет устройства {id}": "no device {id}",
    "нет несогласия {id}": "no disagreement {id}",
    "нет кадров: {ids}": "no photos: {ids}",
    "нет такого файла": "no such file",
    "нет такой фотографии": "no such photo",
    "нет такой сборки": "no such build",
    # ---- сервер: доступ и запросы (app.py, devices.py) ----------------------------------
    "только с компьютера, где запущен сервер": "only from the computer running the server",
    "тело запроса больше {mb} МБ": "request body larger than {mb} MB",
    "устройство не сопряжено или отозвано": "the device is not paired or was revoked",
    "неизвестный адрес сервера": "unknown server address",
    "нужен заголовок X-PhotoRanker": "X-PhotoRanker header required",
    "нужно сопряжение с сервером": "pairing with the server required",
    "истекло время ожидания тела запроса": "timed out waiting for the request body",
    "запрос оборван": "the request was cut off",
    "неверный запрос": "invalid request",
    "О программе": "About",
    "Свободная программа: GNU Affero General Public License версии 3 или любой более поздней"
    " (AGPL-3.0-or-later). Вы можете изучать, изменять и распространять её на условиях этой"
    " лицензии; полный текст — в файле LICENSE.": "Free software: GNU Affero General Public"
    " License version 3 or any later version (AGPL-3.0-or-later). You may study, modify and"
    " distribute it under the terms of this license; the full text is in the LICENSE file.",
    "Исходный код этой копии: {path}": "Source code of this copy: {path}",
    "← к библиотеке": "← to the library",
    "чужое устройство отзывается только на компьютере сервера": (
        "another device can only be revoked on the server computer"
    ),
    "Вход — PhotoRanker": "Sign in — PhotoRanker",
    "Сервер «{name}»": "Server “{name}”",
    "Введите код с экрана сервера: «Сервер → Новое устройство».": (
        "Enter the code shown on the server: “Server → New device”."
    ),
    "6 цифр": "6 digits",
    "Имя этого устройства": "Name of this device",
    "Войти": "Sign in",
    "слишком много неверных кодов; попробуйте через час": (
        "too many wrong codes; try again in an hour"
    ),
    "неверный или истёкший код": "wrong or expired code",
    # нижний слой (каталог): переводят обработчики ошибок сервера
    "Решение уже изменено в другом окне. Данные обновлены; проверьте их и повторите действие.": (
        "The decision was already changed in another window. The data has been refreshed;"
        " check it and try again."
    ),
    "«лучше» — про два разных кадра, «не брак» — про один": (
        "“better” is about two different photos, “not a reject” about one"
    ),
    # ---- папки (api/folders.py) ---------------------------------------------------------
    "Изображения": "Pictures",
    "Изображения (OneDrive)": "Pictures (OneDrive)",
    "Рабочий стол": "Desktop",
    "Загрузки": "Downloads",
    "Домашняя папка": "Home folder",
    "Диск {name}": "Drive {name}",
    "Корень диска": "File system root",
    "нужен полный путь папки": "a full folder path is required",
    "укажите полный путь папки": "enter a full folder path",
    "в выборке нет кадров": "the selection has no photos",
    "в выборке больше {n} кадров": "the selection has more than {n} photos",
    "нет такой папки: {path}": "no such folder: {path}",
    "нет доступа к папке {path}": "no access to folder {path}",
    "папка не читается: {error}": "the folder can't be read: {error}",
    "папка экспорта не может лежать внутри съёмки": "the export folder can't be inside the shoot",
    # ---- съёмки, кадры, решения (api/shoots.py, web/library.py, api/media.py) ------------
    "модель VLM не задана: photoranker serve --vlm-model ИМЯ": (
        "no VLM model set: photoranker serve --vlm-model NAME"
    ),
    "удалённая съёмка": "deleted shoot",
    "Кадр не найден в съёмке": "Photo not found in the shoot",
    "{kind} «{name}»": "{kind} “{name}”",
    "карты резкости для кадра нет": "no sharpness map for the photo",
    "исходный файл изменился: запустите проверку новых файлов съёмки": (
        "the source file has changed: run a check for new files in the shoot"
    ),
    "файл не найден: съёмку переместили или удалили?": (
        "file not found: was the shoot moved or deleted?"
    ),
    "оценки съёмки нет: несогласие не с чем сравнить": (
        "the shoot has no assessment: nothing to compare the disagreement with"
    ),
    "размер — от 16 до {max}": "size must be 16 to {max}",
    # ---- задания: виды, ход, ошибки (api/shoots.py, tasks.py, jobs.py) -------------------
    # ход задания — строчными, как по-русски: страница сравнивает «analysis» с собой
    "импорт": "import",
    "анализ": "analysis",
    "пересчёт оценки": "reassessment",
    "спорные серии — модели": "contested series — model",
    "экспорт": "export",
    "очистка хранилища": "storage cleanup",
    "пересчёт групп": "group recalculation",
    "Атлас: раскладка и миниатюры": "Atlas: layout and thumbnails",
    "вопрос консультанту": "asking the consultant",
    "группы": "groups",
    "Атлас": "Atlas",
    "очистка": "cleanup",
    "восстановление": "restoration",
    "чтение файлов": "reading files",
    "проверка файлов": "checking files",
    "ждёт новых кадров": "waiting for new photos",
    "копирование {n} файлов": "copying {n} files",
    "группы съёмки": "shoot groups",
    "группы библиотеки": "library groups",
    "данные Атласа": "Atlas data",
    "этап {k} из {n}: {stages}": "stage {k} of {n}: {stages}",
    "сходство кадров": "photo similarity",
    "смысл кадров": "photo meaning",
    "люди и объекты": "people and objects",
    "позы": "poses",
    "поиск лиц": "face detection",
    "лица": "faces",
    "глаза": "eyes",
    "узнавание лиц": "face recognition",
    "животные": "animals",
    "карта резкости": "sharpness map",
    "главный объект": "main subject",
    "фокус": "focus",
    "экспозиция": "exposure",
    "съёмка удалена": "the shoot was deleted",
    "модели: {error}": "models: {error}",
    "не прочитано файлов при проверке папки: {n}": "files not read while checking the folder: {n}",
    "не хватило видеопамяти: {n} результатов отложено — «Продолжить анализ» досчитает их, когда"
    " видеокарта освободится": "not enough video memory: {n} results postponed — “Resume"
    " analysis” will finish them when the GPU is free",
    "продолжение после перезапуска": "resuming after restart",
    "импорт не останавливается": "import can't be stopped",
    "нет исполнителя заданий {kind}": "no job handler for {kind}",
    "съёмка {name} уже привязана к {path}": "shoot {name} is already linked to {path}",
    # предупреждения настройки анализа (pipeline/setup.py): пишутся без языка запроса
    "нет файлов моделей лиц в {dir} ({names}): лица, пробы лиц, объекты, цели фокуса и серии по"
    " сходству не считаются; скачать — photoranker fetch-models": "face model files are missing"
    " in {dir} ({names}): faces, face probes, subjects, focus targets and similarity series are"
    " not computed; download them with photoranker fetch-models",
    "нет onnxruntime: детекция, поза, объекты и цели фокуса не считаются; установите"
    " photoranker[gpu], [directml] или [cpu] (docs/MODELS.md)": "no onnxruntime: detection,"
    " pose, subjects and focus targets are not computed; install photoranker[gpu], [directml]"
    " or [cpu] (docs/MODELS.md)",
    "нет моделей {names} в {dir}: детекция, поза, объекты и цели фокуса не считаются; установить"
    " — photoranker fetch-models": "models {names} are missing in {dir}: detection, pose,"
    " subjects and focus targets are not computed; install them with photoranker fetch-models",
    "модели {names} в {dir} — не закреплённой версии (повреждены или собраны иначе): детекция,"
    " поза, объекты и цели фокуса не считаются; заменить — photoranker fetch-models --force": (
        "models {names} in {dir} are not the pinned version (damaged or built differently):"
        " detection, pose, subjects and focus targets are not computed; replace them with"
        " photoranker fetch-models --force"
    ),
    "модели {names} — своя сборка (принята fetch-models --own-build по закреплённым весам и"
    " инструментам; байты — не авторской сборки)": "models {names} are an own build (accepted"
    " by fetch-models --own-build from the pinned weights and tools; the bytes are not the"
    " authors' build)",
    "нет эмбеддера кадров {name} в {dir}: серии по сходству не строятся, кадры группируются по"
    " паузам; установить — photoranker fetch-models": "the photo embedder {name} is missing in"
    " {dir}: similarity series are not built, photos are grouped by pauses; install it with"
    " photoranker fetch-models",
    "нет SigLIP 2 ({name}) в {dir}: темы строятся по DINOv2 и без имён; установить — photoranker"
    " fetch-models": "SigLIP 2 ({name}) is missing in {dir}: themes are built from DINOv2 and"
    " without names; install it with photoranker fetch-models",
    "узнавание людей включено, но нет модели {name} в {dir}: люди не считаются; установить —"
    " photoranker fetch-models": "face recognition is on, but the model {name} is missing in"
    " {dir}: people are not computed; install it with photoranker fetch-models",
    # ---- консультант (refine.py) -----------------------------------------------------------
    "не задана модель VLM (--vlm-model)": "no VLM model set (--vlm-model)",
    "адрес модели {url} — не этот компьютер; на снимках люди, поэтому облако — только явным"
    " разрешением (--vlm-allow-remote)": "the model address {url} is not this computer; photos"
    " show people, so the cloud is allowed only with explicit permission (--vlm-allow-remote)",
    "модель VLM недоступна ({url}): {error}": "the VLM model is unavailable ({url}): {error}",
    "неожиданный ответ сервера модели: {answer}": (
        "unexpected response from the model server: {answer}"
    ),
    "вопрос модели: {n} кадров по порядку, лица крупно": (
        "asking the model: {n} photos in order, faces close up"
    ),
    "вопрос модели: {n} кадров по порядку": "asking the model: {n} photos in order",
    "ответ: кадр {n}; проверка — те же кадры в обратном порядке": (
        "answer: photo {n}; checking with the same photos in reverse order"
    ),
    "оценки съёмки нет: сначала анализ": "the shoot has no assessment: run the analysis first",
    "видеопамяти свободно {free} ГБ, модели нужно {need}: видеокарта занята — уточнить позже": (
        "{free} GB of video memory free, the model needs {need}: the GPU is busy — ask later"
    ),
    "консультант, серия №{n} ({k} равноценных)": "consultant, series {n} ({k} equal)",
    "ответ уже есть — не спрашиваю снова": "already answered — not asking again",
    "ответ не разобрать — решает человек": "can't parse the answer — a person decides",
    "лучший — кадр {n}: «{reason}»; проверка совпала, принято": (
        "best — photo {n}: “{reason}”; the check matched, accepted"
    ),
    "кадр {n}, а при обратном порядке — другой: не определилась, решает человек": (
        "photo {n}, but a different one in reverse order: undecided, a person decides"
    ),
    # ---- находки и вклады (domain/findings.py; страница держит тот же словарь) ------------
    "фокус мимо": "missed focus",
    "мягко": "soft",
    "шевелёнка": "camera shake",
    "смаз объекта": "subject motion blur",
    "закрыты глаза": "eyes closed",
    "полузакрыты глаза": "eyes half-closed",
    "выбиты света": "clipped highlights",
    "провалены тени": "crushed shadows",
    "недодержка": "underexposed",
    "пересвет": "overexposed",
    "срезано лицо": "face cut off",
    "край по суставу": "cut at a joint",
    "мягче на экране (от лучшего в серии)": "softer on screen (vs. the best in the series)",
    "мягче при 100 % (от лучшего в серии)": "softer at 100% (vs. the best in the series)",
    "мелкие дефекты резкости — видны при 100 %": "minor sharpness defects — visible at 100%",
    "улыбка": "smile",
    "лица к камере": "faces toward the camera",
    "глаза открыты": "eyes open",
    "экспозиция не как у серии": "exposure differs from the series",
    # ---- манифест: причины решений, группы решений и находок (manifest.py) ---------------
    "{finding} у человека №{n}": "{finding} (person {n})",
    "{finding} у животного №{n}": "{finding} (animal {n})",
    "{finding} у объекта №{n}": "{finding} (subject {n})",
    "тяжёлые находки": "serious issues",
    "Кадр ещё не проанализирован": "Photo not analyzed yet",
    "Брак у всех кадров серии; этот — наименьший: {findings}": (
        "All photos in the series are rejects; this one is the least bad: {findings}"
    ),
    "Брак: {findings}": "Reject: {findings}",
    "Одиночный кадр без брака": "Single photo, not a reject",
    "Лучший в серии из {n}": "Best in a series of {n}",
    "{reason}; из {n} равноценных выбрала модель: {note}": (
        "{reason}; the model chose among {n} equal photos: {note}"
    ),
    "{reason}; равноценных ему — {n}: выбор за вами": "{reason}; {n} equal to it: your choice",
    "Равноценен лучшему: различия только при 100 %": "Equal to the best: differences only at 100%",
    "мягче лучшего на экране: резкость {pct} %": "softer than the best on screen: sharpness {pct}%",
    "резкость при 100 % — {pct} % от лучшего": "sharpness at 100% is {pct}% of the best",
    "ниже лучшего по баллу": "lower score than the best",
    "запасной": "spare",
    "слабее лучшего": "weaker than the best",
    "{rank}-й из {n}, {kind}: {detail}": "#{rank} of {n}, {kind}: {detail}",
    "Другая версия того же снимка: основная — больше пикселей или байт": (
        "Another version of the same photo: the main one has more pixels or bytes"
    ),
    "Оценки нет: модели не установлены": "No assessment: models are not installed",
    "Оценки ещё нет: кадр не попал в расчёт серий": (
        "No assessment yet: the photo was not included in the series calculation"
    ),
    "Лучшие": "Best",
    "Оставить": "Keep",
    "На проверку": "To review",
    "Брак": "Rejects",
    "Дубликаты": "Duplicates",
    "Фокус мимо": "Missed focus",
    "Мягкие кадры": "Soft photos",
    "Шевелёнка": "Camera shake",
    "Смаз объекта": "Subject motion blur",
    "Закрытые глаза": "Closed eyes",
    "Полузакрытые глаза": "Half-closed eyes",
    "Выбитые света": "Clipped highlights",
    "Проваленные тени": "Crushed shadows",
    "Недодержка": "Underexposed",
    "Пересвет": "Overexposed",
    "Срезанные лица": "Cut-off faces",
    "Край по суставу": "Cut at a joint",
    # ---- группы: правки, имена (groups.py, albums.py, regroup.py, graph.py) --------------
    "у коллекции и альбома автоматического имени нет — нужно имя": (
        "collections and albums have no automatic name — a name is required"
    ),
    "в группе не остаётся ни одного кадра, к которому привязать правку": (
        "no photo is left in the group to attach the edit to"
    ),
    "группы вида {kind} не правятся (это вид на данные)": (
        "groups of kind {kind} can't be edited (it's a view of the data)"
    ),
    "не выбрано ни одного кадра": "no photos selected",
    "не в этой группе: {units}": "not in this group: {units}",
    "объединяются группы одного вида и одной съёмки (или обе — библиотеки)": (
        "only groups of the same kind and shoot can be merged (or both from the library)"
    ),
    "группа объединяется сама с собой": "a group can't be merged with itself",
    "выделены кадры не из этой группы": "the selected photos are not from this group",
    "выделено всё: разделять нечего": "everything is selected: nothing to split",
    "у коллекции нужно имя": "a collection needs a name",
    "состав напрямую меняется только у ручной коллекции": (
        "only a manual collection's photos can be changed directly"
    ),
    "удаляются только коллекции и альбомы": "only collections and albums can be deleted",
    "у альбома нужно имя": "an album needs a name",
    "запрос бывает только у альбома": "only an album has a query",
    "запрос: {error}": "query: {error}",
    "limit — от 1 до 5000, cursor — не меньше 0": "limit must be 1 to 5000, cursor at least 0",
    "limit — от 2 до 400": "limit must be 2 to 400",
    "область — library или shoot:<id>": "the scope must be library or shoot:<id>",
    "уровень — groups или photos": "the level must be groups or photos",
    "шагов — 1 или 2": "hops must be 1 or 2",
    "у уровня photos область — shoot:<id> или group:<id>": (
        "for the photos level the scope must be shoot:<id> or group:<id>"
    ),
    "нет кадра или группы {id}": "no photo or group {id}",
    # автоматические имена групп — хранятся по-русски; переводит выдача (groups.shown_name)
    "Без даты": "No date",
    "Неизвестное место": "Unknown place",
    "января": "January",
    "февраля": "February",
    "марта": "March",
    "апреля": "April",
    "мая": "May",
    "июня": "June",
    "июля": "July",
    "августа": "August",
    "сентября": "September",
    "октября": "October",
    "ноября": "November",
    "декабря": "December",
    "утро": "morning",
    "день": "afternoon",
    "вечер": "evening",
    "ночь": "night",
    "Птицы": "Birds",
    "Кошки": "Cats",
    "Собаки": "Dogs",
    "Лошади": "Horses",
    "Овцы": "Sheep",
    "Коровы": "Cows",
    "Слоны": "Elephants",
    "Медведи": "Bears",
    "Зебры": "Zebras",
    "Жирафы": "Giraffes",
    # ---- запросы умных альбомов (query.py) ---------------------------------------------
    "{message} (знак {n})": "{message} (character {n})",
    "не разобрать": "can't parse",
    "нет значения": "no value",
    'кавычки — только у значения: поле:"значение"': 'quotes only around a value: field:"value"',
    "не дата: {value} (ГГГГ-ММ-ДД, ГГГГ-ММ или ГГГГ)": (
        "not a date: {value} (YYYY-MM-DD, YYYY-MM or YYYY)"
    ),
    "у поля «{field}» сравнение — «:»": "field “{field}” is compared with “:”",
    "неизвестное поле «{field}»; есть: {fields}": "unknown field “{field}”; available: {fields}",
    "рейтинг — число, а не {value}": "rating must be a number, not {value}",
    "решение — лучший, оставить, проверить, брак или дубликат": (
        "decision must be best, keep, review, reject or duplicate"
    ),
    "метка — красная, жёлтая, зелёная, синяя или фиолетовая": (
        "label must be red, yellow, green, blue or purple"
    ),
    "неизвестная находка {value}": "unknown issue {value}",
    "запрос оборван: ждём условие": "the query ends too early: a condition is expected",
    "не закрыта скобка": "unclosed parenthesis",
    "лишняя закрывающая скобка": "extra closing parenthesis",
    "ждём условие «поле:значение», а не «{text}»": (
        "expected a “field:value” condition, not “{text}”"
    ),
    "пустой запрос": "empty query",
    "лишнее «{text}»": "unexpected “{text}”",
    # ---- Атлас (api/atlas.py, atlas/*) ----------------------------------------------------
    "нет раскладки {name}": "no layout {name}",
    "узнавание людей выключено или людей нет": "face recognition is off or there are no people",
    "у кадров нет GPS": "the photos have no GPS",
    "раскладки нет": "no layout",
    "страницы этой версии нет (ещё строится или устарела)": (
        "no page of this version (still being built or outdated)"
    ),
    "в области больше 500 съёмок и групп": "more than 500 shoots and groups in the scope",
    "область — library или через запятую shoot:<id> и group:<id>": (
        "the scope must be library or comma-separated shoot:<id> and group:<id>"
    ),
    "раскладка по сходству: UMAP на {n} кадрах": "similarity layout: UMAP on {n} photos",
    "новых кадров: {n} — к соседям": "new photos: {n} — placed next to their neighbors",
    "миниатюры Атласа: {n}": "Atlas thumbnails: {n}",
    "страница миниатюр {n}": "thumbnail page {n}",
    # ---- исправление резкости (restore.py, server/restore.py, api/restore.py) -------------
    "Промах фокуса": "Missed focus",
    "резкость ушла мимо: размыто равномерно, без направления (DPDD)": (
        "focus missed: evenly blurred, without direction (DPDD)"
    ),
    "Смаз, шевелёнка": "Motion blur, camera shake",
    "движение объекта или камеры: края размыты вдоль направления (GoPro)": (
        "subject or camera movement: edges blurred along one direction (GoPro)"
    ),
    "Шум": "Noise",
    "зерно высокой светочувствительности (SIDD, настоящий шум камер)": (
        "high-ISO grain (SIDD, real camera noise)"
    ),
    "Улучшить детали (ИИ)": "Enhance details (AI)",
    "OSEDiff: один шаг диффузии — резкость, мягкость, увеличение до ×4; детали дорисовываются": (
        "OSEDiff: one diffusion step — sharpness, softness, upscaling up to ×4; details are redrawn"
    ),
    "область — четыре числа": "the area must be four numbers",
    "область вне кадра": "the area is outside the photo",
    "восстановление выключено": "restoration is turned off",
    "не хватило видеопамяти: её держат другие программы или идущий анализ — освободите её и"
    " повторите (меньшая область не поможет: плитка та же)": "not enough video memory: other"
    " programs or a running analysis are using it — free it and try again (a smaller area won't"
    " help: the tile is the same)",
    "поставьте компонент «Улучшить детали» (приложение → Компоненты)": (
        "install the “Enhance details” component (app → Components)"
    ),
    "нет среды с torch (tools/models_env.py; serve --torch-python)": (
        "no torch environment (tools/models_env.py; serve --torch-python)"
    ),
    "компонент «Улучшить детали» неполон — поставьте его заново": (
        "the “Enhance details” component is incomplete — install it again"
    ),
    "модель не собрана: tools/export_osediff.py": "the model is not built: tools/export_osediff.py",
    "модели нет: photoranker fetch-models --from КАТАЛОГ": (
        "no model: photoranker fetch-models --from FOLDER"
    ),
    "нет вида исправления {mode}: {modes}": "no restoration mode {mode}: {modes}",
    "«{title}» недоступно: {why}": "“{title}” is unavailable: {why}",
    "увеличение и цепочка — только у «Улучшить детали»": (
        "upscaling and chaining only with “Enhance details”"
    ),
    "увеличение — {scales}": "the upscale must be {scales}",
    "перед улучшением — {modes}": "before enhancing: {modes}",
    "результата нет": "no result",
    "исправление ещё не готово": "the restoration is not ready yet",
    # ---- загрузка (uploads.py, api/uploads.py, objects.py) — телефон и браузеры сети -----
    "не загружено объектов: {n}": "objects not uploaded: {n}",
    "пакет без файлов": "a batch without files",
    "в пакете больше {n} файлов": "more than {n} files in the batch",
    "один путь у клиента объявлен дважды": "a client path is declared twice",
    "{path}: {role} относится к кадру, которого нет ни в пакете, ни в съёмке": (
        "{path}: {role} belongs to a photo that is neither in the batch nor in the shoot"
    ),
    "объект {id} объявлен с разными размерами": "object {id} is declared with different sizes",
    "{path}: больше предела {n} байт": "{path}: larger than the limit of {n} bytes",
    "нужен ровно один из shoot.id и shoot.name": (
        "exactly one of shoot.id and shoot.name is required"
    ),
    "имя съёмки — от 1 до 200 знаков": "a shoot name must be 1 to 200 characters",
    "съёмка «{name}» — папка на диске сервера; загрузка в неё невозможна": (
        "shoot “{name}” is a folder on the server's disk; uploading to it is not possible"
    ),
    "пакет другого устройства": "the batch belongs to another device",
    "пакет отменён": "the batch was cancelled",
    "пакет уже закрыт": "the batch is already closed",
    "управляющие знаки в пути": "control characters in the path",
    "у raw нужен photo — кадр, к которому он относится": (
        "raw needs photo — the photo it belongs to"
    ),
    "photo у primary и copy — их собственный хэш": "photo of primary and copy is their own hash",
    "preview бывает только у primary": "only primary can have a preview",
    "пустой файл — не снимок": "an empty file is not a photo",
    "нужен заголовок Content-Range: bytes S-E/T": "Content-Range header required: bytes S-E/T",
    "Content-Range: конец раньше начала": "Content-Range: end before start",
    "Content-Length должен равняться длине куска из Content-Range": (
        "Content-Length must equal the chunk length from Content-Range"
    ),
    "в пакете объявлен размер {expected}, в Content-Range — {total}": (
        "the batch declares size {expected}, Content-Range says {total}"
    ),
    "объект не объявлен ни в одном открытом пакете (POST /api/v1/batches)": (
        "the object is not declared in any open batch (POST /api/v1/batches)"
    ),
    "тело куска не приходило {n} с": "no chunk body received for {n} s",
    "кусок должен начинаться с байта {n}": "the chunk must start at byte {n}",
    "тело запроса длиннее объявленного куска": "the request body is longer than the declared chunk",
    "кусок оборван: принято {n} из {total} байт": "chunk cut off: received {n} of {total} bytes",
    "адрес объекта — 32 шестнадцатеричных знака (BLAKE2b-128)": (
        "an object address is 32 hex characters (BLAKE2b-128)"
    ),
    "на диске сервера мало места: свободно {free} МБ, нужно {needed} МБ и запас {reserve} МБ": (
        "low disk space on the server: {free} MB free, {needed} MB needed plus a {reserve} MB"
        " reserve"
    ),
    "объект больше предела {n} байт": "the object is larger than the limit of {n} bytes",
    "кусок пуст или больше предела {n} байт": (
        "the chunk is empty or larger than the limit of {n} bytes"
    ),
    "кусок выходит за объявленный размер": "the chunk goes beyond the declared size",
    "кусок этого объекта уже принимается — повторите, когда он закончится": (
        "a chunk of this object is already being received — retry when it finishes"
    ),
    "содержимое не совпало с адресом (BLAKE2b-128): загрузите заново": (
        "the content does not match the address (BLAKE2b-128): upload it again"
    ),
    "не снимок: JPEG, PNG, HEIC/HEIF или RAW": "not a photo: JPEG, PNG, HEIC/HEIF or RAW",
    "размер объекта не совпадает с объявленным раньше": (
        "the object size differs from the one declared earlier"
    ),
    # ---- журнал решений: исполнители (trace.py) ------------------------------------------
    "Карта резкости": "Sharpness map",
    "края по плиткам всего кадра, без нейросети": (
        "edges tile by tile across the whole photo, no neural network"
    ),
    "находит лица": "finds faces",
    "точки лица: открыты ли глаза, улыбка, поворот головы": (
        "face landmarks: eyes open or not, smile, head turn"
    ),
    "Пробы лиц": "Face probes",
    "резкость лиц в полном разрешении": "face sharpness at full resolution",
    "узнаёт одного и того же человека в разных кадрах": "recognizes the same person across photos",
    "люди, животные, предметы и их силуэты": "people, animals, objects and their outlines",
    "позы людей: суставы, обрезка по суставу": "human poses: joints, cropping at a joint",
    "позы и глаза животных": "animal poses and eyes",
    "Сборка объектов": "Subject assembly",
    "сводит ответы моделей в объекты кадра": "combines model outputs into the photo's subjects",
    "Цели фокуса": "Focus targets",
    "резкость того, что важно: глаз, лицо, объект": "sharpness of what matters: eye, face, subject",
    "Экспозиция": "Exposure",
    "яркость главного объекта и фона, выбитое": (
        "brightness of the main subject and background, clipping"
    ),
    "отпечаток кадра: какие кадры — один момент": "photo fingerprint: which photos are one moment",
    "смысл кадра: темы и поиск по словам": "photo meaning: themes and text search",
    "Серии": "Series",
    "группы кадров одного момента: сходство, время, люди": (
        "groups of photos of one moment: similarity, time, people"
    ),
    "Судья": "Judge",
    "правила и веса: лучший, запасной, брак — с причиной": (
        "rules and weights: best, spare, reject — with a reason"
    ),
    "Консультант": "Consultant",
    "визуально-языковая модель: выбор по смыслу": "vision-language model: choice by meaning",
    "Человек": "Person",
    "последнее слово; несогласия идут в калибровку": (
        "has the last word; disagreements go into calibration"
    ),
    "Сервер": "Server",
    "задания, загрузка, хранение": "jobs, uploads, storage",
    "нейросеть": "neural network",
    "измерение": "measurement",
    "правила": "rules",
    "судья": "judge",
    "консультант": "consultant",
    "человек": "person",
    "сервер": "server",
    # классы детектора (COCO)
    "велосипед": "bicycle",
    "машина": "car",
    "мотоцикл": "motorcycle",
    "самолёт": "airplane",
    "автобус": "bus",
    "поезд": "train",
    "грузовик": "truck",
    "лодка": "boat",
    "светофор": "traffic light",
    "гидрант": "fire hydrant",
    "знак «стоп»": "stop sign",
    "паркомат": "parking meter",
    "скамейка": "bench",
    "птица": "bird",
    "кошка": "cat",
    "собака": "dog",
    "лошадь": "horse",
    "овца": "sheep",
    "корова": "cow",
    "слон": "elephant",
    "медведь": "bear",
    "зебра": "zebra",
    "жираф": "giraffe",
    "рюкзак": "backpack",
    "зонт": "umbrella",
    "сумка": "handbag",
    "галстук": "tie",
    "чемодан": "suitcase",
    "фрисби": "frisbee",
    "лыжи": "skis",
    "сноуборд": "snowboard",
    "мяч": "ball",
    "воздушный змей": "kite",
    "бита": "baseball bat",
    "перчатка": "baseball glove",
    "скейтборд": "skateboard",
    "доска для сёрфинга": "surfboard",
    "ракетка": "tennis racket",
    "бутылка": "bottle",
    "бокал": "wine glass",
    "чашка": "cup",
    "вилка": "fork",
    "нож": "knife",
    "ложка": "spoon",
    "миска": "bowl",
    "банан": "banana",
    "яблоко": "apple",
    "бутерброд": "sandwich",
    "апельсин": "orange",
    "брокколи": "broccoli",
    "морковь": "carrot",
    "хот-дог": "hot dog",
    "пицца": "pizza",
    "пончик": "donut",
    "торт": "cake",
    "стул": "chair",
    "диван": "couch",
    "растение": "plant",
    "кровать": "bed",
    "стол": "table",
    "унитаз": "toilet",
    "телевизор": "TV",
    "ноутбук": "laptop",
    "мышь": "mouse",
    "пульт": "remote",
    "клавиатура": "keyboard",
    "телефон": "phone",
    "микроволновка": "microwave",
    "духовка": "oven",
    "тостер": "toaster",
    "раковина": "sink",
    "холодильник": "refrigerator",
    "книга": "book",
    "часы": "clock",
    "ваза": "vase",
    "ножницы": "scissors",
    "плюшевый мишка": "teddy bear",
    "фен": "hair dryer",
    "зубная щётка": "toothbrush",
    # цели фокуса, глаза, границы серий, исходы и решения
    "глаз": "eye",
    "лицо": "face",
    "голова": "head",
    "тело": "body",
    "объект": "subject",
    "заметное место": "salient area",
    "весь кадр": "whole photo",
    "глаза закрыты": "eyes closed",
    "глаза полузакрыты": "eyes half-closed",
    "подмигивает": "winking",
    "глаза не оценить": "eyes can't be assessed",
    "не похож на конец прежней серии": "not similar to the end of the previous series",
    "сменилась крупность людей": "the people's shot size changed",
    "сменился состав группы": "the group of people changed",
    "другая ориентация кадра": "different photo orientation",
    "так решил человек": "a person decided so",
    "лучший": "best",
    "равноценен лучшему": "equal to the best",
    "брак": "reject",
    "оставить": "keep",
    "спорный — посмотреть": "contested — review",
    "дубликат": "duplicate",
    # ---- журнал решений: шаги кадра и хроника съёмки (trace.py) ---------------------------
    "№{n} — {state}": "#{n} — {state}",
    "карта {rows}×{cols} плиток по {tile} px": "map of {rows}×{cols} tiles, {tile} px each",
    "лиц: {n}": "faces: {n}",
    "лиц нет": "no faces",
    "лицо №{n}: уверенность {pct}": "face {n}: confidence {pct}",
    "улыбка {pct}": "smile {pct}",
    "поворот {deg}°": "head turn {deg}°",
    "правый глаз открыт на {pct}": "right eye {pct} open",
    "левый глаз открыт на {pct}": "left eye {pct} open",
    "лицо №{n}: {details}": "face {n}: {details}",
    "лиц нет — проб нет": "no faces — no probes",
    "пробы в полном разрешении: {k} из {n} лиц": "full-resolution probes: {k} of {n} faces",
    "ничего не найдено": "nothing found",
    "найдено: {items}": "found: {items}",
    "поз людей: {n}": "human poses: {n}",
    "людей с позой нет": "no people with a pose",
    "животных с позой: {n}": "animals with a pose: {n}",
    "животных нет": "no animals",
    "объектов нет: судить будет весь кадр": "no subjects: the whole photo will be judged",
    "объектов: {n}; заметнее всех — {who} №{index} (заметность {pct})": (
        "subjects: {n}; most prominent — {who} #{index} (prominence {pct})"
    ),
    "№{index}: {label}, заметность {pct}, лицо найдено": (
        "#{index}: {label}, prominence {pct}, face found"
    ),
    "№{index}: {label}, заметность {pct}": "#{index}: {label}, prominence {pct}",
    "весь кадр: σ краёв {sigma} px": "whole photo: edge σ {sigma} px",
    "цели не найдены — резкость по всему кадру": "no targets found — sharpness of the whole photo",
    "главная цель — {level}: σ краёв {sigma} px": "main target — {level}: edge σ {sigma} px",
    "главная цель — {level} (объект №{n}): σ краёв {sigma} px": (
        "main target — {level} (subject #{n}): edge σ {sigma} px"
    ),
    "целей измерено: {n}": "targets measured: {n}",
    "объект №{n}: яркость {value}": "subject #{n}: brightness {value}",
    "яркость кадра {median}; выбито {clipped}, провалено {crushed}": (
        "photo brightness {median}; clipped {clipped}, crushed {crushed}"
    ),
    "отпечаток из {n} чисел — для сравнения с соседями": (
        "fingerprint of {n} numbers — for comparing with neighbors"
    ),
    "отпечаток из {n} чисел — для тем и поиска по словам": (
        "fingerprint of {n} numbers — for themes and text search"
    ),
    "отпечатков лиц: {n}": "face fingerprints: {n}",
    "готово": "done",
    "{label}: лучший — кадр {n} ({name}): «{reason}»": (
        "{label}: best — photo {n} ({name}): “{reason}”"
    ),
    "модель {model}, вопрос версии {version}": "model {model}, prompt version {version}",
    "проверка — те же кадры в обратном порядке: снова кадр {n}": (
        "check — the same photos in reverse order: photo {n} again"
    ),
    "проверка — те же кадры в обратном порядке: кадр {n} ({name})": (
        "check — the same photos in reverse order: photo {n} ({name})"
    ),
    "совпало — выбор принят": "matched — choice accepted",
    "не совпало — модель не определилась, решает человек": (
        "no match — the model is undecided, a person decides"
    ),
    "не считается: вход с ошибкой": "not computed: an input failed",
    "ждёт: идёт анализ съёмки": "waiting: the shoot is being analyzed",
    "ещё не считалось": "not computed yet",
    "ошибка": "error",
    "кадр ещё не в серии: серии считаются, когда готовы все кадры": (
        "the photo is not in a series yet: series are computed once all photos are ready"
    ),
    "{why}: сходство с прежней серией {similarity} при пороге съёмки {threshold}": (
        "{why}: similarity to the previous series {similarity} with the shoot threshold {threshold}"
    ),
    "отделена от предыдущей — {why}": "split from the previous one — {why}",
    "первая серия своей камеры": "first series of its camera",
    "сходство соседних кадров внутри — {value}": (
        "similarity of neighboring photos inside — {value}"
    ),
    "самый непохожий кадр серии — {value}": "least similar photo of the series — {value}",
    "одиночный кадр: сравнивать не с чем": "single photo: nothing to compare with",
    "серия №{n}: {photos}, этот — {pos}-й по времени": (
        "series {n}: {photos}, this one is #{pos} by time"
    ),
    "оценки ещё нет: ждёт серий и измерений": (
        "no assessment yet: waiting for series and measurements"
    ),
    "кадр пришёл после оценки — она пересчитается": (
        "the photo arrived after the assessment — it will be recalculated"
    ),
    "исход: {outcome}": "outcome: {outcome}",
    "место {rank} из {n}, балл {score}": "place {rank} of {n}, score {score}",
    "снижает балл": "lowers the score",
    "пометка": "note",
    "находка: {text}, сила {pct} — {tag}": "issue: {text}, severity {pct} — {tag}",
    "вклад: {feature} {amount}": "contribution: {feature} {amount}",
    "не согласен с судьёй: этот лучше, чем {name} — пара для калибровки": (
        "disagrees with the judge: this one is better than {name} — a pair for calibration"
    ),
    "не согласен с судьёй: {name} лучше этого — пара для калибровки": (
        "disagrees with the judge: {name} is better than this one — a pair for calibration"
    ),
    "не согласен с судьёй: это не брак — метка для калибровки": (
        "disagrees with the judge: not a reject — a label for calibration"
    ),
    "ещё не смотрел этот кадр": "has not looked at this photo yet",
    "метка {color}": "label {color}",
    "этот компьютер": "this computer",
    "устройство": "device",
    "только несогласие": "disagreement only",
    "решение человека": "person's decision",
    "решение системы": "system's decision",
    "итог: {value} — {source}": "result: {value} — {source}",
    "сомнений нет: кадр один": "no doubt: only one photo",
    "уверен: лучший заметно лучше остальных — консультант не нужен": (
        "confident: the best is clearly better than the rest — no consultant needed"
    ),
    "не звали: судья уверен": "not called: the judge is confident",
    "сомневаюсь: равноценны {photos} — различия только при 100 %; сам не решаю": (
        "in doubt: {photos} are equal — differences only at 100%; not deciding myself"
    ),
    "кандидаты: {list}": "candidates: {list}",
    "серия №{n}": "series {n}",
    "серия": "series",
    "спрашиваю сейчас — ход ниже, в журнале": "asking now — progress below, in the log",
    "можно спросить ({model}): «Спросить модель» в сетке": (
        "can ask ({model}): “Ask the model” in the grid"
    ),
    "не подключён (serve --vlm-model): решает человек": (
        "not connected (serve --vlm-model): a person decides"
    ),
    "съёмка «{name}» создана": "shoot “{name}” created",
    "{who} объявил пакет: файлов {n}": "{who} announced a batch (files: {n})",
    "{who}: пакет загружен целиком": "{who}: batch fully uploaded",
    "посмотрел {photos} — {time} на кадр{where}": "looked at {photos} — {time} per photo{where}",
    "{text}; ошибок {n}": "{text}; errors: {n}",
    "{photos} → серий {n} (одиночных {singles})": "{photos} → series: {n} (single: {singles})",
    "оценил серии: лучших {best}, брак {rejected}, спорных {disputed}": (
        "assessed the series: best {best}, rejects {rejected}, contested {disputed}"
    ),
    "сомневаюсь в серии №{n}: равноценны {names} — сам не решаю": (
        "in doubt about series {n}: {names} are equal — not deciding myself"
    ),
    "кадр присоединён к серии": "photo added to a series",
    "кадр отделён в свою серию": "photo split into its own series",
    "серии объединены": "series merged",
    "правка серий — серии пересчитаны с ней": "series edit — series recalculated with it",
    "решение снято": "decision cleared",
    "не согласен: {a} лучше, чем {b}": "disagrees: {a} is better than {b}",
    "не согласен: {name} — не брак": "disagrees: {name} is not a reject",
    "пара для калибровки": "a pair for calibration",
    "начато: {what}": "started: {what}",
    "{what}: ошибка — {error}": "{what}: error — {error}",
    "{what}: отменено": "{what}: cancelled",
    "{what}: готово{result}": "{what}: done{result}",
    "посчитано результатов {n}": "results computed: {n}",
    "за {time}": "in {time}",
    "спорных {n}": "contested {n}",
    "спрошено {n}": "asked {n}",
    "из памяти {n}": "from cache {n}",
    "не определилась {n}": "undecided {n}",
    # ---- темы словаря SigLIP 2 (tools/siglip_vocabulary.tsv): имена групп «тема» ---------
    "Закаты": "Sunsets",
    "Рассветы": "Sunrises",
    "Море": "Sea",
    "Пляж": "Beach",
    "Горы": "Mountains",
    "Скалы": "Cliffs",
    "Лес": "Forest",
    "Озеро": "Lake",
    "Река": "River",
    "Водопады": "Waterfalls",
    "Поля": "Fields",
    "Пустыня": "Desert",
    "Снежный пейзаж": "Snowy landscape",
    "Зима": "Winter",
    "Осень": "Autumn",
    "Весеннее цветение": "Spring blossom",
    "Цветы": "Flowers",
    "Букеты": "Bouquets",
    "Сад": "Garden",
    "Парк": "Park",
    "Небо и облака": "Sky and clouds",
    "Звёздное небо": "Starry sky",
    "Радуга": "Rainbow",
    "Туман": "Fog",
    "Гроза": "Thunderstorm",
    "Дождь": "Rain",
    "Луна": "Moon",
    "Северное сияние": "Northern lights",
    "Пещеры": "Caves",
    "Вулканы": "Volcanoes",
    "Ночной город": "City at night",
    "Улицы": "Streets",
    "Архитектура": "Architecture",
    "Небоскрёбы": "Skyscrapers",
    "Храмы": "Churches",
    "Мечети": "Mosques",
    "Замки и крепости": "Castles and fortresses",
    "Мосты": "Bridges",
    "Набережные": "Waterfronts",
    "Площади": "Squares",
    "Старый город": "Old town",
    "Деревня": "Village",
    "Метро": "Subway",
    "Вокзалы": "Railway stations",
    "Аэропорт": "Airport",
    "Интерьеры": "Interiors",
    "Кафе": "Cafes",
    "Рестораны": "Restaurants",
    "Музеи": "Museums",
    "Магазины": "Shops",
    "Рынки": "Markets",
    "Граффити": "Graffiti",
    "Фонтаны": "Fountains",
    "Памятники": "Monuments",
    "Руины": "Ruins",
    "Маяки": "Lighthouses",
    "Портреты": "Portraits",
    "Групповые фото": "Group photos",
    "Селфи": "Selfies",
    "Свадьба": "Wedding",
    "Невеста": "Bride",
    "Свадебный торт": "Wedding cake",
    "Кольца": "Rings",
    "Первый танец": "First dance",
    "Банкет": "Banquet",
    "Праздничный стол": "Festive table",
    "Дни рождения": "Birthdays",
    "Торты": "Cakes",
    "Свечи": "Candles",
    "Концерты": "Concerts",
    "Выступления": "Performances",
    "Танцы": "Dancing",
    "Спорт": "Sports",
    "Футбол": "Football",
    "Бег": "Running",
    "Велосипед": "Cycling",
    "Плавание": "Swimming",
    "Лыжи": "Skiing",
    "Сноуборд": "Snowboarding",
    "Йога": "Yoga",
    "Спортзал": "Gym",
    "Дети": "Children",
    "Малыши": "Babies",
    "Школа": "School",
    "Выпускной": "Graduation",
    "Работа и офис": "Work and office",
    "Конференции": "Conferences",
    "Семья": "Family",
    "Пары": "Couples",
    "Прогулки": "Walks",
    "Пикник": "Picnic",
    "Костёр": "Campfire",
    "Кемпинг": "Camping",
    "Походы": "Hiking",
    "Рыбалка": "Fishing",
    "Фестивали": "Festivals",
    "Новый год": "New Year",
    "Фейерверки": "Fireworks",
    "Карнавал": "Carnival",
    "Голуби": "Pigeons",
    "Утки и лебеди": "Ducks and swans",
    "Чайки": "Seagulls",
    "Белки": "Squirrels",
    "Рыбы": "Fish",
    "Бабочки": "Butterflies",
    "Насекомые": "Insects",
    "Зоопарк": "Zoo",
    "Дикие животные": "Wild animals",
    "Еда": "Food",
    "Завтрак": "Breakfast",
    "Кофе": "Coffee",
    "Чай": "Tea",
    "Десерты": "Desserts",
    "Выпечка": "Pastries",
    "Пицца": "Pizza",
    "Суши": "Sushi",
    "Шашлык": "Barbecue",
    "Фрукты": "Fruit",
    "Овощи": "Vegetables",
    "Вино": "Wine",
    "Коктейли": "Cocktails",
    "Пиво": "Beer",
    "Автомобили": "Cars",
    "Ретро-автомобили": "Vintage cars",
    "Мотоциклы": "Motorcycles",
    "Велосипеды": "Bicycles",
    "Поезда": "Trains",
    "Трамваи": "Trams",
    "Самолёты": "Airplanes",
    "Корабли": "Ships",
    "Лодки": "Boats",
    "Яхты": "Yachts",
    "Дороги": "Roads",
    "Книги": "Books",
    "Документы": "Documents",
    "Скриншоты": "Screenshots",
    "Чеки": "Receipts",
    "Игрушки": "Toys",
    "Компьютеры": "Computers",
    "Музыкальные инструменты": "Musical instruments",
    "Рукоделие": "Handicrafts",
    "Картины": "Paintings",
    "Скульптуры": "Sculptures",
    "Чёрно-белые": "Black and white",
    "Силуэты": "Silhouettes",
    "Отражения": "Reflections",
    "Макро": "Macro",
    "Пейзажи": "Landscapes",
    "Панорамы": "Panoramas",
    "Аэросъёмка": "Aerial photos",
    "Подводная съёмка": "Underwater",
    "Ночная съёмка": "Night photos",
}

PLURALS: dict[str, tuple[str, str]] = {
    "кадр|кадра|кадров": ("photo", "photos"),
    "съёмка|съёмки|съёмок": ("shoot", "shoots"),
    "файл|файла|файлов": ("file", "files"),
    "серия|серии|серий": ("series", "series"),
}

# Ключи MESSAGES, которые бывают сохранёнными с подставленными значениями: ход и ошибки заданий
# (пишет поток заданий), предупреждения настройки анализа, ошибки нижних слоёв. Для каждого —
# шаблон: {имя} → (.+?), перевод — тот же из MESSAGES (подстановки — по номеру).
STORED: tuple[str, ...] = (
    "нет съёмки {id}",
    "в съёмке нет кадра {id}",
    "нет группы {id}",
    "нет такой папки: {path}",
    "съёмка {name} уже привязана к {path}",
    "модели: {error}",
    "нет исполнителя заданий {kind}",
    "этап {k} из {n}: {stages}",
    "копирование {n} файлов",
    "не прочитано файлов при проверке папки: {n}",
    "не хватило видеопамяти: {n} результатов отложено — «Продолжить анализ» досчитает их, когда"
    " видеокарта освободится",
    "нет файлов моделей лиц в {dir} ({names}): лица, пробы лиц, объекты, цели фокуса и серии по"
    " сходству не считаются; скачать — photoranker fetch-models",
    "нет моделей {names} в {dir}: детекция, поза, объекты и цели фокуса не считаются; установить"
    " — photoranker fetch-models",
    "модели {names} в {dir} — не закреплённой версии (повреждены или собраны иначе): детекция,"
    " поза, объекты и цели фокуса не считаются; заменить — photoranker fetch-models --force",
    "модели {names} — своя сборка (принята fetch-models --own-build по закреплённым весам и"
    " инструментам; байты — не авторской сборки)",
    "нет эмбеддера кадров {name} в {dir}: серии по сходству не строятся, кадры группируются по"
    " паузам; установить — photoranker fetch-models",
    "нет SigLIP 2 ({name}) в {dir}: темы строятся по DINOv2 и без имён; установить — photoranker"
    " fetch-models",
    "узнавание людей включено, но нет модели {name} в {dir}: люди не считаются; установить —"
    " photoranker fetch-models",
    "адрес модели {url} — не этот компьютер; на снимках люди, поэтому облако — только явным"
    " разрешением (--vlm-allow-remote)",
    "модель VLM недоступна ({url}): {error}",
    "неожиданный ответ сервера модели: {answer}",
    "вопрос модели: {n} кадров по порядку, лица крупно",
    "вопрос модели: {n} кадров по порядку",
    "ответ: кадр {n}; проверка — те же кадры в обратном порядке",
    "видеопамяти свободно {free} ГБ, модели нужно {need}: видеокарта занята — уточнить позже",
    "лучший — кадр {n}: «{reason}»; проверка совпала, принято",
    "кадр {n}, а при обратном порядке — другой: не определилась, решает человек",
    "раскладка по сходству: UMAP на {n} кадрах",
    "новых кадров: {n} — к соседям",
    "миниатюры Атласа: {n}",
    "страница миниатюр {n}",
)

_MONTHS = "января|февраля|марта|апреля|мая|июня|июля|августа|сентября|октября|ноября|декабря"
_PART = "утро|день|вечер|ночь"
# стадии анализа в ходе задания («этап 1 из 2: карта резкости, лица»)
_STAGES = (
    "сходство кадров|смысл кадров|люди и объекты|позы|поиск лиц|лица|глаза|узнавание лиц"
    "|животные|карта резкости|главный объект|фокус|экспозиция"
)


def _from_message(key: str) -> tuple[str, str]:
    """«копирование {n} файлов» → («копирование (.+?) файлов», «copying {0} files»)."""
    parts = re.split(r"\{(\w+)\}", key)
    names = parts[1::2]
    regex = "".join(re.escape(p) if k % 2 == 0 else "(.+?)" for k, p in enumerate(parts))
    english = MESSAGES[key]
    for k, name in enumerate(names):
        english = english.replace("{" + name + "}", "{" + str(k) + "}")
    return regex, english


PATTERNS: list[tuple[str, str]] = [
    # ход консультанта: «консультант, серия №1 (3 равноценных): вопрос модели: …»
    (
        r"консультант, серия №(\d+) \((\d+) равноценных\): (.+)",
        "consultant, series {0} ({1} equal): {2}",
    ),
    *(_from_message(key) for key in STORED),
    # автоматические имена групп
    (r"Тема (\d+)", "Theme {0}"),
    (r"Человек (\d+) · 1 фото", "Person {0} · 1 photo"),
    (r"Человек (\d+) · (\d+) фото", "Person {0} · {1} photos"),
    (r"Серия (\d+)", "Series {0}"),
    (r"(.+) · 1 кадр", "{0} · 1 photo"),
    (r"(.+) · (\d+) кадр(?:а|ов)?", "{0} · {1} photos"),
    (rf"(\d+) ({_MONTHS}), ({_PART})", "{1} {0}, {2}"),
    (rf"(\d+)–(\d+) ({_MONTHS})", "{2} {0}–{1}"),
    (rf"(\d+) ({_MONTHS}) – (\d+) ({_MONTHS})", "{1} {0} – {3} {2}"),
    (
        rf"(\d+ (?:{_MONTHS}), (?:{_PART})|\d+–\d+ (?:{_MONTHS})"
        rf"|\d+ (?:{_MONTHS}) – \d+ (?:{_MONTHS})|Без даты) · (.+)",
        "{0} · {1}",
    ),
    (r"(.+), окрестности", "{0} area"),
    (r"(\d+),(\d+)° с\. ш\., (\d+),(\d+)° в\. д\.", "{0}.{1}° N, {2}.{3}° E"),
    (r"(\d+),(\d+)° с\. ш\., (\d+),(\d+)° з\. д\.", "{0}.{1}° N, {2}.{3}° W"),
    (r"(\d+),(\d+)° ю\. ш\., (\d+),(\d+)° в\. д\.", "{0}.{1}° S, {2}.{3}° E"),
    (r"(\d+),(\d+)° ю\. ш\., (\d+),(\d+)° з\. д\.", "{0}.{1}° S, {2}.{3}° W"),
    (r"(.+) \((\d+)\)", "{0} ({1})"),  # «Закаты (2)», «Казань (2)» — повтор имени
    (rf"({_STAGES}), (.+)", "{0}, {1}"),  # список стадий в ходе анализа
]
