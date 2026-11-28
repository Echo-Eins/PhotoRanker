// Английский словарь: знакомство и справка «Как это работает» — guide.js (docs/I18N.md).
export default {
  // картинки
  'Веер кадров, лучший отмечен звездой': 'A fan of photos, the best one marked with a star',
  'папка или карта': 'folder or card',
  'библиотека': 'library',
  'Снимки из папки переходят в библиотеку': 'Photos from a folder go into the library',
  'лицо': 'face',
  'резкость': 'sharpness',
  'глаза': 'eyes',
  'открыты': 'open',
  'свет': 'light',
  'Нейросети отмечают лицо, глаза, резкость и свет': 'Neural networks mark the face, eyes, sharpness and light',
  'глаза закрыты': 'eyes closed',
  'серия: один момент': 'series: one moment',
  'Серия похожих кадров, лучший отмечен': 'A series of similar photos, the best one marked',
  'люди': 'people',
  'Группы кадров на карте Атласа и связи между ними': 'Groups of photos on the Atlas map and the links between them',
  'отобранное': 'picks',
  'Отмеченные на карте кадры копируются в папку': 'Photos ticked on the map are copied to a folder',
  // шаги
  'Отбор фотографий без рутины': 'Photo culling without the grind',
  'PhotoRanker просматривает съёмку за вас: собирает похожие кадры в серии, выбирает в каждой лучший и объясняет почему. Последнее слово — за вами.':
    'PhotoRanker looks through a shoot for you: it groups similar photos into series, picks the best of each and explains why. The final say is yours.',
  'Работает на вашем компьютере — снимки никуда не отправляются': 'Runs on your computer — your photos are not sent anywhere',
  'Сотни кадров разбираются за минуты': 'Hundreds of photos sorted in minutes',
  'Любое решение можно проверить и поменять': 'Every decision can be checked and changed',
  'Добавьте съёмку': 'Add a shoot',
  'Выберите папку или карту памяти кнопкой «Импорт». Оригиналы остаются на месте — PhotoRanker их только читает.':
    'Choose a folder or memory card with the “Import” button. Originals stay where they are — PhotoRanker only reads them.',
  'JPEG, PNG, HEIC, AVIF и RAW большинства камер': 'JPEG, PNG, HEIC, AVIF and RAW from most cameras',
  'Анализ начинается сразу после импорта': 'Analysis starts right after the import',
  'Ход работы виден вверху справа': 'Progress shows in the top right',
  'Система рассматривает каждый кадр': 'Every photo gets a close look',
  'Нейросети ищут лица и глаза, оценивают резкость и свет. Кадры одного момента собираются в серии.':
    'Neural networks find faces and eyes and rate sharpness and light. Photos of the same moment are grouped into series.',
  'Закрытые глаза, смаз, пересвет отмечаются как находки': 'Closed eyes, blur and overexposure are flagged as issues',
  'Тяжёлую работу делает видеокарта, если она есть': 'The graphics card does the heavy lifting, if you have one',
  'Анализ можно остановить и продолжить — посчитанное сохраняется': 'You can stop and resume the analysis — finished work is kept',
  'Лучший кадр в каждой серии': 'The best photo of every series',
  'В серии отмечен лучший кадр и причина выбора: резче, глаза открыты, лицо к камере. Где кадры почти равны, система говорит, что сомневается, — такие серии стоит посмотреть самому.':
    'Each series shows its best photo and why it won: sharper, eyes open, facing the camera. Where photos are nearly equal, the system says it isn’t sure — those series are worth a look yourself.',
  'P — оставить, X — брак, 1–5 — звёзды': 'P to keep, X to reject, 1–5 for stars',
  'Сравнение кадров бок о бок, с увеличением до 100 %': 'Compare photos side by side, zoomed up to 100%',
  'Журнал решений показывает, как выбирала система (J)': 'The decision log shows how the system chose (J)',
  'Атлас: вся библиотека на одной карте': 'Atlas: your whole library on one map',
  'Кадры собраны в группы по сходству, времени, людям и местам. Кнопка «Съёмки» выбирает, что показать; двойной щелчок по группе — войти в неё.':
    'Photos are grouped by similarity, time, people and places. The “Shoots” button chooses what to show; double-click a group to enter it.',
  'Поиск по имени группы или запросом, например «рейтинг>=4»': 'Search by group name or with a query, for example “rating>=4”',
  'Башня — все кадры группы по спирали, по порядку': 'The tower shows all of a group’s photos on a spiral, in order',
  'Экскурсия — слайд-шоу по событию': 'A tour is a slideshow through an event',
  'Заберите отобранное': 'Take your picks with you',
  'Раскладка на диск в приложении для ПК пишет звёзды и метки в XMP — их видят Lightroom и darktable':
    'Folder layout in the desktop app writes stars and labels to XMP — Lightroom and darktable read them',
  // окно и страница
  'ЗНАКОМСТВО': 'WELCOME',
  'Назад': 'Back',
  'Шаги': 'Steps',
  'Шаг {n} из {total}': 'Step {n} of {total}',
  'Шаг {n}': 'Step {n}',
  'Как это работает': 'How it works',
  'Начать работу': 'Get started',
  'Дальше': 'Next',
  'СПРАВКА': 'HELP',
  'Показать знакомство': 'Show the welcome tour',
  'Как это работает — шаги с картинками': 'How it works — step by step, with pictures',
  'Клавиши': 'Shortcuts',
  'Кто принимает решение': 'Who makes the decision',
  'Решает не одна нейросеть. Семь нейросетей только описывают кадр: лица, глаза, позы, резкость, свет. Судья — правила оценки — выбирает лучший кадр и пишет причину. Если кадры почти равны, он может спросить локальную языковую модель (VLM), а её ответ проверяет повтором с обратным порядком кадров. Ответ изменился — решаете вы. Ваши исправления помогают подстроить судью.':
    'No single neural network decides. Seven networks only describe the photo: faces, eyes, poses, sharpness, light. The judge — a set of scoring rules — picks the best photo and writes down why. When photos are nearly equal, it can ask a local vision-language model (VLM) and checks the answer by asking again with the photos in reverse order. If the answer changes, the call is yours. Your corrections help tune the judge.',
  'Где хранятся снимки': 'Where your photos live',
  'Оригиналы остаются там, откуда их импортировали. PhotoRanker хранит у себя только превью, оценки и ваши решения — на этом компьютере. Без вашего действия ничего не отправляется в интернет.':
    'Originals stay where you imported them from. PhotoRanker keeps only previews, scores and your decisions — on this computer. Nothing goes to the internet unless you make it.',
  'Телефон и другие устройства': 'Phone and other devices',
  'На странице «Сервер» можно сопрячь телефон или другой компьютер кодом и отбирать кадры с них — решения сразу видны везде.':
    'On the “Server” page you can pair a phone or another computer with a code and cull from there — decisions show up everywhere at once.',
  'Выборку для экспорта собирают прямо на карте Атласа: щелчок по кадру — и он с голубой галочкой в выборке. Разом можно добавить оставленные, лучшие или кадры от нужного числа звёзд — хоть из нескольких съёмок.':
    'You build the export selection right on the Atlas map: click a photo and it joins the selection with a blue tick. Add kept photos, the best ones or photos with enough stars in one go — even from several shoots.',
  'Кнопка «Экспорт» на странице съёмки открывает её карту в режиме отбора': 'The Export button on a shoot page opens its map ready for collecting',
  'Исходные файлы не меняются; RAW копируется вместе со своим JPEG': 'Original files are not changed; RAW files are copied with their JPEG',
};
