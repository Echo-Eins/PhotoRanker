// Знакомство и справка «Как это работает» (docs/I18N.md — словарь en-guide.js): шесть шагов
// работы с картинками. При первом запуске (библиотека пуста, знакомство не смотрели) — окном
// поверх экрана, потом — страницей #/guide. На обложке кадры демонстрационной съёмки.
import { demoDialog, parkImage } from './collection.js';
import { LANGS, lang, setLang, t } from './i18n.js';
import { prefs } from './shell.js';

const SEEN = 'welcomeSeen';

// ---- картинки ----

/** Условный снимок: небо, солнце, горы; tone — оттенок (a, b, c, d). */
function photo(x, y, w, h, tone = 'a', extra = '') {
  const sx = x + w * 0.72, sy = y + h * 0.3, r = Math.min(w, h) * 0.11;
  return `<g class="g-photo tone-${tone}" ${extra}>
    <rect x="${x}" y="${y}" width="${w}" height="${h}" rx="${Math.min(w, h) * 0.08}" class="g-sky"/>
    <circle cx="${sx}" cy="${sy}" r="${r}" class="g-sun"/>
    <path d="M${x} ${y + h * 0.78} L${x + w * 0.3} ${y + h * 0.45} L${x + w * 0.52} ${y + h * 0.68} L${x + w * 0.7} ${y + h * 0.52} L${x + w} ${y + h * 0.8} V${y + h} H${x} Z" class="g-hill"/>
  </g>`;
}

/** Условный портрет: голова и плечи; eyes — открыты ли глаза. */
function portrait(x, y, w, h, tone = 'b', eyes = true) {
  const cx = x + w / 2, hy = y + h * 0.42, r = Math.min(w, h) * 0.2;
  const eye = (dx) => (eyes
    ? `<circle cx="${cx + dx}" cy="${hy - r * 0.05}" r="${r * 0.11}" class="g-eye"/>`
    : `<path d="M${cx + dx - r * 0.16} ${hy} q${r * 0.16} ${r * 0.1} ${r * 0.32} 0" class="g-eye-closed"/>`);
  return `<g class="g-photo tone-${tone}">
    <rect x="${x}" y="${y}" width="${w}" height="${h}" rx="${Math.min(w, h) * 0.08}" class="g-sky"/>
    <path d="M${x + w * 0.16} ${y + h} C${x + w * 0.2} ${y + h * 0.72} ${x + w * 0.8} ${y + h * 0.72} ${x + w * 0.84} ${y + h} Z" class="g-body"/>
    <circle cx="${cx}" cy="${hy}" r="${r}" class="g-head"/>${eye(-r * 0.38)}${eye(r * 0.38)}
  </g>`;
}

const svg = (body, label) => `<svg class="guide-art" viewBox="0 0 320 200" role="img" aria-label="${label}">${body}</svg>`;

const ART = {
  welcome: () => svg(`
    <g class="g-fan">
      ${photo(34, 52, 104, 76, 'c', 'transform="rotate(-14 86 90)"')}
      ${photo(78, 40, 104, 76, 'd', 'transform="rotate(-5 130 78)"')}
      ${photo(186, 52, 104, 76, 'a', 'transform="rotate(13 238 90)"')}
    </g>
    <g class="g-hero">${portrait(118, 46, 112, 116, 'b')}
      <rect x="118" y="46" width="112" height="116" rx="9" class="g-best-ring"/>
      <circle cx="226" cy="50" r="15" class="g-badge"/><path d="m226 41 2.8 5.8 6.3.9-4.6 4.4 1.1 6.3-5.6-3-5.6 3 1.1-6.3-4.6-4.4 6.3-.9Z" class="g-star"/>
    </g>
    <circle cx="66" cy="34" r="3" class="g-spark"/><circle cx="280" cy="150" r="4" class="g-spark s2"/><circle cx="262" cy="30" r="2.5" class="g-spark s3"/>`,
  t('Веер кадров, лучший отмечен звездой')),
  import: () => svg(`
    <path d="M22 64h44l12 12h50a8 8 0 0 1 8 8v70a8 8 0 0 1-8 8H22a8 8 0 0 1-8-8V72a8 8 0 0 1 8-8Z" class="g-folder"/>
    <g class="g-fly">${photo(40, 92, 56, 40, 'a')}</g>
    <g class="g-fly f2">${photo(54, 84, 56, 40, 'c')}</g>
    <path d="M150 116h30m-9-9 9 9-9 9" class="g-arrow"/>
    <g class="g-grid">
      ${[0, 1, 2].map((c) => [0, 1].map((r) => photo(196 + c * 38, 70 + r * 46, 32, 38, ['a', 'b', 'c', 'd', 'b', 'a'][c + r * 3])).join('')).join('')}
    </g>
    <text x="75" y="186" class="g-label" text-anchor="middle">${t('папка или карта')}</text>
    <text x="253" y="186" class="g-label" text-anchor="middle">${t('библиотека')}</text>`,
  t('Снимки из папки переходят в библиотеку')),
  analysis: () => svg(`
    ${portrait(28, 22, 150, 156, 'b')}
    <rect x="66" y="50" width="74" height="74" rx="6" class="g-box"/>
    <text x="66" y="44" class="g-tag">${t('лицо')}</text>
    <line x1="28" x2="178" y1="24" y2="24" class="g-scan"/>
    <g transform="translate(196 34)">
      <text y="10" class="g-label">${t('резкость')}</text><rect y="18" width="100" height="8" rx="4" class="g-meter"/><rect y="18" width="82" height="8" rx="4" class="g-meter-on"/>
      <text y="52" class="g-label">${t('глаза')}</text><path d="m2 66 6 6 12-12" class="g-ok"/><text x="28" y="72" class="g-value">${t('открыты')}</text>
      <text y="104" class="g-label">${t('свет')}</text><rect y="112" width="100" height="8" rx="4" class="g-meter"/><rect x="34" y="112" width="40" height="8" rx="4" class="g-meter-on"/>
    </g>`,
  t('Нейросети отмечают лицо, глаза, резкость и свет')),
  series: () => svg(`
    ${[0, 1, 2, 3].map((k) => portrait(14 + k * 76, 52, 66, 80, 'b', k !== 0)).join('')}
    <rect x="166" y="52" width="66" height="80" rx="6" class="g-best-ring"/>
    <rect x="171" y="138" width="56" height="18" rx="9" class="g-chip-best"/><text x="199" y="151" class="g-chip-text" text-anchor="middle">${t('лучший')}</text>
    <rect x="14" y="52" width="66" height="80" rx="6" class="g-reject-ring"/>
    <rect x="2" y="138" width="90" height="18" rx="9" class="g-chip-warn"/><text x="47" y="151" class="g-chip-text" text-anchor="middle">${t('глаза закрыты')}</text>
    <path d="M14 36h294" class="g-bracket"/><text x="160" y="28" class="g-label" text-anchor="middle">${t('серия: один момент')}</text>`,
  t('Серия похожих кадров, лучший отмечен')),
  atlas: () => svg(`
    <path d="M86 92 166 64M166 64l70 48M86 92l64 62" class="g-link"/>
    ${[[86, 92, 42, 'a'], [166, 64, 34, 'c'], [236, 112, 40, 'b'], [150, 154, 26, 'd']].map(([x, y, r, tone]) => `
      <circle cx="${x}" cy="${y}" r="${r}" class="g-hub tone-${tone}"/>
      ${[0, 1, 2, 3, 4, 5].map((k) => { const a = k * 1.05 + r; const d = r * 0.5; return `<rect x="${x + Math.cos(a) * d - 6}" y="${y + Math.sin(a) * d - 5}" width="12" height="10" rx="2" class="g-dot tone-${tone}"/>`; }).join('')}`).join('')}
    <text x="86" y="40" class="g-tag" text-anchor="middle">${t('тема')}</text>
    <text x="166" y="22" class="g-tag" text-anchor="middle">${t('событие')}</text>
    <text x="252" y="64" class="g-tag" text-anchor="middle">${t('люди')}</text>
    <text x="150" y="196" class="g-tag" text-anchor="middle">${t('место')}</text>`,
  t('Группы кадров на карте Атласа и связи между ними')),
  // карта Атласа в режиме отбора: щёлкнутые кадры — с голубой рамкой и галочкой, курсор — на
  // следующем; выборка — в папку
  export: () => svg(`
    <g>${[0, 1, 2].map((c) => [0, 1].map((r) => {
      const on = (c + r) % 2 === 0;
      const x = 18 + c * 48, y = 46 + r * 56;
      return photo(x, y, 42, 48, ['a', 'b', 'c', 'd', 'b', 'a'][c + r * 3]) + (on
        ? `<rect x="${x - 1.5}" y="${y - 1.5}" width="45" height="51" rx="5" class="g-export-ring"/><circle cx="${x + 34}" cy="${y + 9}" r="7" class="g-export"/><path d="m${x + 30.5} ${y + 9} 2.6 2.6 4.4-5" class="g-tick-light"/>`
        : '');
    }).join('')).join('')}</g>
    <path d="M98 128l0 17 4.5-4.2 3.2 7 3-1.4-3.1-6.8 6.1-.2Z" class="g-cursor"/>
    <path d="M170 98h34m-10-10 10 10-10 10" class="g-arrow"/>
    <path d="M222 62h34l10 10h30a7 7 0 0 1 7 7v62a7 7 0 0 1-7 7h-74a7 7 0 0 1-7-7V69a7 7 0 0 1 7-7Z" class="g-folder"/>
    <path d="m244 108 12 12 24-26" class="g-ok big"/>
    <text x="263" y="176" class="g-label" text-anchor="middle">${t('отобранное')}</text>`,
  t('Отмеченные на карте кадры копируются в папку')),
};

// ---- шаги ----

/** Шаги знакомства: заголовок, текст, пункты, картинка. Тексты — по-русски, перевод — t(). */
export function steps() {
  return [
    {
      id: 'welcome',
      title: t('Отбор фотографий без рутины'),
      text: t('PhotoRanker просматривает съёмку за вас: собирает похожие кадры в серии, выбирает в каждой лучший и объясняет почему. Последнее слово — за вами.'),
      points: [
        t('Работает на вашем компьютере — снимки никуда не отправляются'),
        t('Сотни кадров разбираются за минуты'),
        t('Любое решение можно проверить и поменять'),
      ],
    },
    {
      id: 'import',
      title: t('Добавьте съёмку'),
      text: t('Выберите папку или карту памяти кнопкой «Импорт». Оригиналы остаются на месте — PhotoRanker их только читает.'),
      points: [
        t('JPEG, PNG, HEIC, AVIF и RAW большинства камер'),
        t('Анализ начинается сразу после импорта'),
        t('Ход работы виден вверху справа'),
      ],
    },
    {
      id: 'analysis',
      title: t('Система рассматривает каждый кадр'),
      text: t('Нейросети ищут лица и глаза, оценивают резкость и свет. Кадры одного момента собираются в серии.'),
      points: [
        t('Закрытые глаза, смаз, пересвет отмечаются как находки'),
        t('Тяжёлую работу делает видеокарта, если она есть'),
        t('Анализ можно остановить и продолжить — посчитанное сохраняется'),
      ],
    },
    {
      id: 'series',
      title: t('Лучший кадр в каждой серии'),
      text: t('В серии отмечен лучший кадр и причина выбора: резче, глаза открыты, лицо к камере. Где кадры почти равны, система говорит, что сомневается, — такие серии стоит посмотреть самому.'),
      points: [
        t('P — оставить, X — брак, 1–5 — звёзды'),
        t('Сравнение кадров бок о бок, с увеличением до 100 %'),
        t('«По сериям» показывает кандидатов рядом. Клавиша V временно включает слои анализа в просмотре.'),
      ],
    },
    {
      id: 'atlas',
      title: t('Атлас: вся библиотека на одной карте'),
      text: t('Кадры собраны в группы по сходству, времени, людям и местам. Кнопка «Съёмки» выбирает, что показать; двойной щелчок по группе — войти в неё.'),
      points: [
        t('Поиск по имени группы или запросом, например «рейтинг>=4»'),
        t('Башня — все кадры группы по спирали, по порядку'),
        t('Экскурсия — слайд-шоу по событию'),
      ],
    },
    {
      id: 'export',
      title: t('Заберите отобранное'),
      text: t('Выборку для экспорта собирают прямо на карте Атласа: щелчок по кадру — и он с голубой галочкой в выборке. Разом можно добавить оставленные, лучшие или кадры от нужного числа звёзд — хоть из нескольких съёмок.'),
      points: [
        t('В меню «Экспорт» выберите оставленные кадры, выделение или подборку из Атласа'),
        t('Исходные файлы не меняются; RAW копируется вместе со своим JPEG'),
        t('Раскладка на диск в приложении для ПК пишет звёзды и метки в XMP — их видят Lightroom и darktable'),
      ],
    },
  ];
}

const pointsHtml = (s) => `<ul class="guide-points">${s.points.map((p) => `<li>${p}</li>`).join('')}</ul>`;

function langSwitch() {
  return `<div class="guide-lang" role="group" aria-label="${t('Язык')} · Language">${LANGS.map(([k, v]) => `<button type="button" data-lang="${k}" aria-pressed="${k === lang}">${v}</button>`).join('')}</div>`;
}

function bindLang(root) {
  root.querySelectorAll('[data-lang]').forEach((b) => b.addEventListener('click', () => {
    if (b.dataset.lang !== lang) prefs.set(SEEN, false); // после перезагрузки — знакомство на новом языке
    setLang(b.dataset.lang);
  }));
}

// ---- знакомство: окно при первом запуске ----

export const welcomeSeen = () => Boolean(prefs.get(SEEN));

/** Окно знакомства: шаги по одному, ← → и точки — листать, Esc — закрыть. */
export function showWelcome(canImport = Boolean(document.querySelector('.demo-link:not([hidden])'))) {
  document.querySelector('.welcome')?.remove();
  const all = steps();
  let k = 0;
  const box = document.createElement('div');
  box.className = 'welcome';
  box.setAttribute('role', 'dialog');
  box.setAttribute('aria-modal', 'true');
  box.setAttribute('aria-labelledby', 'welcome-title');
  box.innerHTML = `<div class="welcome-card">
      <div class="welcome-top"><span class="dialog-eyebrow">${t('ЗНАКОМСТВО')}</span>${langSwitch()}<button type="button" class="icon-btn welcome-skip" data-close aria-label="${t('Закрыть')}">✕</button></div>
      <div class="welcome-slide" aria-live="polite"></div>
      <div class="welcome-nav">
        <button type="button" class="btn" data-prev>${t('Назад')}</button>
        <div class="welcome-dots" role="tablist" aria-label="${t('Шаги')}">${all.map((s, i) => `<button type="button" role="tab" data-dot="${i}" aria-label="${t('Шаг {n} из {total}', { n: i + 1, total: all.length })}"></button>`).join('')}</div>
        <div class="welcome-actions">${canImport ? `<button type="button" class="btn" data-demo>${t('Демосъёмка')}</button>` : ''}<button type="button" class="btn primary" data-next></button></div>
      </div>
    </div>`;
  const slide = box.querySelector('.welcome-slide');
  const draw = () => {
    const s = all[k];
    slide.innerHTML = `<div class="welcome-art">${k === 0 ? `<div class="welcome-photos">${[28, 84, 100].map(n => `<img alt="" src="${parkImage(n)}">`).join('')}</div>` : ART[s.id]()}</div>
      <div class="welcome-text">${k ? `<span class="welcome-step">${t('Шаг {n} из {total}', { n: k, total: all.length - 1 })}</span>` : ''}
        <h2 id="welcome-title">${s.title}</h2><p>${s.text}</p>${pointsHtml(s)}</div>`;
    box.querySelector('[data-prev]').hidden = k === 0;
    box.querySelector('[data-next]').textContent = k === 0 ? t('Как это работает') : k === all.length - 1 ? t('Начать работу') : t('Дальше');
    box.querySelectorAll('[data-dot]').forEach((d, i) => { d.setAttribute('aria-selected', String(i === k)); d.classList.toggle('on', i === k); });
  };
  const close = () => {
    prefs.set(SEEN, true);
    box.remove();
    document.removeEventListener('keydown', onKey, true);
    window.removeEventListener('hashchange', close);
    restore?.focus?.();
  };
  const go = (to) => { k = Math.max(0, Math.min(all.length - 1, to)); draw(); };
  const onKey = (e) => {
    if (e.key === 'Escape') { e.preventDefault(); e.stopPropagation(); close(); }
    else if (e.key === 'ArrowRight') { e.preventDefault(); e.stopPropagation(); go(k + 1); }
    else if (e.key === 'ArrowLeft') { e.preventDefault(); e.stopPropagation(); go(k - 1); }
    else if (!box.contains(e.target)) e.stopPropagation(); // клавиши экрана под окном не срабатывают
  };
  box.querySelector('[data-demo]')?.addEventListener('click', () => { close(); demoDialog(); });
  box.querySelector('[data-close]').addEventListener('click', close);
  box.querySelector('[data-prev]').addEventListener('click', () => go(k - 1));
  box.querySelector('[data-next]').addEventListener('click', () => (k === all.length - 1 ? close() : go(k + 1)));
  box.querySelectorAll('[data-dot]').forEach((d) => d.addEventListener('click', () => go(Number(d.dataset.dot))));
  box.addEventListener('click', (e) => { if (e.target === box) close(); });
  bindLang(box);
  const restore = document.activeElement;
  document.addEventListener('keydown', onKey, true);
  window.addEventListener('hashchange', close); // ушли на другой экран — окно не висит над ним
  document.body.append(box);
  draw();
  box.querySelector('[data-next]').focus();
}

/** Первый запуск: библиотека пуста и знакомство не смотрели — показать окно. */
export function maybeWelcome(libraryEmpty, canImport) {
  // библиотека перерисовывается и с открытым окном — второе не открывать
  if (libraryEmpty && !welcomeSeen() && !document.querySelector('.welcome')) showWelcome(canImport);
}

// ---- справка: страница #/guide ----

/** Страница «Как это работает»: шаги с картинками, как выбирает система, где снимки. */
export function renderGuide(view, { onKeys } = {}) {
  const all = steps();
  view.innerHTML = `<article class="guide">
    <header class="guide-head">
      <div><span class="dialog-eyebrow">${t('СПРАВКА')}</span><h1>${t('Как это работает')}</h1>
        <p class="guide-lead">${all[0].text}</p></div>
      <div class="guide-head-tools">${langSwitch()}<button type="button" class="btn" data-welcome>${t('Показать знакомство')}</button><button type="button" class="btn" data-keys>${t('Клавиши')}</button></div>
    </header>
    <ol class="guide-steps">${all.slice(1).map((s, i) => `
      <li class="guide-step" id="guide-${s.id}">
        <div class="guide-step-art">${ART[s.id]()}</div>
        <div class="guide-step-text"><span class="welcome-step">${t('Шаг {n}', { n: i + 1 })}</span><h2>${s.title}</h2><p>${s.text}</p>${pointsHtml(s)}</div>
      </li>`).join('')}
    </ol>
    <section class="guide-more">
      <div class="guide-note"><h3>${t('Кто принимает решение')}</h3>
        <p>${t('Решает не одна нейросеть. Семь нейросетей только описывают кадр: лица, глаза, позы, резкость, свет. Судья — правила оценки — выбирает лучший кадр и пишет причину. Если кадры почти равны, он может спросить локальную языковую модель (VLM), а её ответ проверяет повтором с обратным порядком кадров. Ответ изменился — решаете вы. Ваши исправления помогают подстроить судью.')}</p></div>
      <div class="guide-note"><h3>${t('Где хранятся снимки')}</h3>
        <p>${t('Оригиналы остаются там, откуда их импортировали. PhotoRanker хранит у себя только превью, оценки и ваши решения — на этом компьютере. Без вашего действия ничего не отправляется в интернет.')}</p></div>
      <div class="guide-note"><h3>${t('Телефон и другие устройства')}</h3>
        <p>${t('На странице «Сервер» можно сопрячь телефон или другой компьютер кодом и отбирать кадры с них — решения сразу видны везде.')}</p></div>
    </section>
  </article>`;
  view.querySelector('[data-welcome]').addEventListener('click', () => showWelcome());
  view.querySelector('[data-keys]').addEventListener('click', () => onKeys?.());
  bindLang(view);
}
