// Страница разметки съёмки (docs/LABELING.md). Состояние — здесь, логика без DOM — в core.js.
// Источник истины — файл CSV на сервере: каждая правка сохраняется целиком через 0,4 с
// с номером ревизии, чтобы две вкладки не затирали друг друга.
import {
  History,
  cycleLevel,
  decisionsFromSeries,
  formatDelta,
  nextUndecided,
  parseTime,
  previewSize,
  samePartition,
  seriesFromDecisions,
  seriesMembers,
} from './core.js';

// Клавиши — по физическому положению (event.code): русская раскладка не мешает.
const DEFECT_KEYS = {
  KeyF: 'focus_missed',
  KeyD: 'focus_soft',
  KeyS: 'shake',
  KeyM: 'motion',
  KeyU: 'under',
  KeyO: 'over',
  KeyE: 'eyes',
  KeyC: 'cut',
};
const DEFECT_LETTER = Object.fromEntries(Object.entries(DEFECT_KEYS).map(([c, d]) => [d, c.slice(3)]));
const GRADE_KEYS = { Digit1: 1, Digit2: 2, Digit3: 3, Digit4: 4, Numpad1: 1, Numpad2: 2, Numpad3: 3, Numpad4: 4 };
const SAVE_DELAY_MS = 400;
const THUMB = 320;

const state = {
  meta: null,
  photos: [],
  times: [],
  decisions: [], // 'new' | 'same' | null — проход «Серии»
  labels: [], // {grade, defects, comment} — проход «Оценки»
  revision: 0,
  mode: 'series',
  cursor: 0,
  zoom: { on: false, cx: 0.5, cy: 0.5 },
  issues: [],
  progress: null,
  history: new History(),
  save: { timer: null, inFlight: false, pending: false, conflict: false, broken: false, dirty: false },
};
let series = []; // номер серии каждого кадра, выводится из decisions
let members = new Map(); // серия → кадры
let seriesOrder = []; // номера серий по порядку

const $ = (selector) => document.querySelector(selector);

function h(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(props)) {
    if (value === undefined || value === null || value === false) continue;
    if (key === 'class') node.className = value;
    else if (key === 'dataset') Object.assign(node.dataset, value);
    else if (key.startsWith('on')) node.addEventListener(key.slice(2), value);
    else node.setAttribute(key, value === true ? '' : value);
  }
  for (const child of children.flat()) {
    if (child === null || child === undefined || child === false) continue;
    node.append(child instanceof Node ? child : document.createTextNode(String(child)));
  }
  return node;
}

function recompute() {
  series = seriesFromDecisions(state.decisions);
  members = seriesMembers(series);
  seriesOrder = [...members.keys()];
}

function previewUrl(index, px) {
  return `/api/preview/${index}?max=${previewSize(px)}`;
}

function mainPreviewPx(element) {
  const box = element.getBoundingClientRect();
  return Math.max(box.width, box.height) * (window.devicePixelRatio || 1);
}

const prefetched = new Set();
function prefetch(indices, px) {
  for (const i of indices) {
    if (i < 0 || i >= state.photos.length) continue;
    const url = previewUrl(i, px);
    if (prefetched.has(url)) continue;
    prefetched.add(url);
    new Image().src = url;
  }
}

// --- загрузка ------------------------------------------------------------------

async function load() {
  let data;
  try {
    const res = await fetch('/api/session');
    if (!res.ok) throw new Error(`${res.status} ${res.statusText}`);
    data = await res.json();
  } catch (err) {
    showBanner(`Не удалось загрузить разметку: ${err.message}`, 'error');
    return;
  }
  if (data.photos.length === 0) {
    showBanner('В съёмке нет кадров: проверьте папку и повторите photoranker ingest.', 'error');
    return;
  }
  state.meta = data;
  state.photos = data.photos;
  state.times = data.photos.map((p) => parseTime(p.time));
  state.revision = data.revision;
  state.issues = data.issues;
  state.progress = data.progress;
  const fileSeries = data.labels.map((l) => l.series);
  state.decisions = decisionsFromSeries(fileSeries);
  state.labels = data.labels.map((l) => ({ grade: l.grade, defects: { ...l.defects }, comment: l.comment }));
  recompute();
  if (!samePartition(fileSeries, series)) {
    showBanner(
      'В файле были разорванные серии; по правилам серия непрерывна, поэтому они разделены. ' +
        'Изменение запишется при первой правке.',
    );
  }

  $('#shoot').textContent = data.shoot;
  $('#annotator').textContent = data.annotator;
  $('#rules').textContent = data.rulesVersion;
  $('#labels-file').textContent = data.file;
  document.title = `Разметка: ${data.shoot} — ${data.annotator}`;
  buildFilmstrip();
  buildGradeControls();
  buildHelp();

  const firstUndecided = nextUndecided(state.decisions, 0);
  const allSeries = firstUndecided === -1;
  const firstUngraded = state.labels.findIndex((l) => l.grade === null);
  if (allSeries && firstUngraded !== -1) {
    state.mode = 'grade';
    state.cursor = firstUngraded;
  } else {
    state.cursor = allSeries ? 0 : firstUndecided;
  }
  render();
}

// --- правки и сохранение -------------------------------------------------------

function snapshot() {
  return { decisions: state.decisions, labels: state.labels };
}

function change(mutate) {
  state.history.record(snapshot());
  mutate();
  recompute();
  scheduleSave();
  render();
}

function restore(saved) {
  if (!saved) return;
  state.decisions = saved.decisions;
  state.labels = saved.labels;
  recompute();
  scheduleSave();
  render();
}

function payload() {
  return state.photos.map((p, i) => ({
    file: p.file,
    series: series[i],
    grade: state.labels[i].grade,
    defects: state.labels[i].defects,
    comment: state.labels[i].comment,
  }));
}

function setStatus(text, kind = '') {
  const node = $('#status');
  node.textContent = text;
  node.className = `status ${kind}`;
}

function scheduleSave() {
  if (state.save.conflict || state.save.broken) return;
  state.save.dirty = true;
  clearTimeout(state.save.timer);
  state.save.timer = setTimeout(save, SAVE_DELAY_MS);
  setStatus('есть правки…');
}

async function save() {
  if (state.save.inFlight) {
    state.save.pending = true;
    return;
  }
  state.save.inFlight = true;
  state.save.pending = false;
  setStatus('сохраняю…');
  try {
    const res = await fetch('/api/labels', {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ revision: state.revision, labels: payload() }),
    });
    if (res.status === 409) {
      state.save.conflict = true;
      setStatus('не сохранено', 'error');
      showBanner(
        'Файл разметки уже сохранили из другой вкладки. Чтобы не затереть те правки, сохранение ' +
          'здесь остановлено — обновите страницу.',
        'error',
      );
      return;
    }
    if (res.status === 422) {
      const body = await res.json().catch(() => ({}));
      state.save.broken = true;
      setStatus('не сохранено', 'error');
      showBanner(`Сервер отклонил разметку: ${body.error ?? 'неверные данные'}. Обновите страницу.`, 'error');
      return;
    }
    if (!res.ok) throw new Error(`${res.status} ${res.statusText}`);
    const data = await res.json();
    state.revision = data.revision;
    state.issues = data.issues;
    state.progress = data.progress;
    state.save.dirty = state.save.pending;
    setStatus('сохранено', 'ok');
    renderProgress();
    renderIssues();
  } catch (err) {
    setStatus('нет связи — повтор', 'error');
    clearTimeout(state.save.timer);
    state.save.timer = setTimeout(save, 3000);
    console.error(err);
  } finally {
    state.save.inFlight = false;
    if (state.save.pending) save();
  }
}

window.addEventListener('beforeunload', (event) => {
  if (state.save.dirty || state.save.inFlight) {
    event.preventDefault();
    event.returnValue = '';
  }
});

// --- общая отрисовка ------------------------------------------------------------

function showBanner(text, kind = 'warning') {
  $('#banner-text').textContent = text;
  $('#banner').className = `banner ${kind}`;
  $('#banner').hidden = false;
}

/**
 * Переход к оценкам открывает первый неоценённый кадр съёмки (по времени): после прохода
 * «Серии» курсор стоит на последнем кадре, а оценивать начинают с начала. Переход к сериям
 * остаётся на том же кадре — так удобно поправить границу и вернуться. keepCursor —
 * для переходов к конкретному кадру (из списка замечаний).
 */
function setMode(mode, { keepCursor = false } = {}) {
  state.mode = mode;
  if (mode === 'grade' && !keepCursor) {
    const ungraded = state.labels.findIndex((l, i) => series[i] !== null && l.grade === null);
    if (ungraded !== -1) state.cursor = ungraded;
    else if (series[state.cursor] === null) {
      const first = series.findIndex((s) => s !== null);
      if (first !== -1) state.cursor = first;
    }
  }
  if (mode === 'series') state.zoom.on = false;
  render();
}

function render() {
  if (!state.meta) return;
  for (const button of document.querySelectorAll('.modes button')) {
    button.setAttribute('aria-current', String(button.dataset.mode === state.mode));
  }
  $('#series-view').hidden = state.mode !== 'series';
  $('#grade-view').hidden = state.mode !== 'grade';
  if (state.mode === 'series') renderSeriesView();
  else renderGradeView();
  renderProgress();
  renderIssues();
}

function renderProgress() {
  const p = state.progress;
  if (!p) return;
  const done = series.filter((s) => s !== null).length;
  const graded = state.labels.filter((l) => l.grade !== null).length;
  $('#progress').textContent =
    `серии ${done}/${p.total} · оценки ${graded}/${p.total} · серий ${seriesOrder.length}`;
}

function renderIssues() {
  const errors = state.issues.filter((i) => i.severity === 'error').length;
  const warnings = state.issues.length - errors;
  $('#issues-button').textContent =
    state.issues.length === 0 ? 'Проверка: замечаний нет' : `Проверка: ошибок ${errors}, предупреждений ${warnings}`;
  const list = $('#issues-list');
  list.replaceChildren(
    ...state.issues.map((issue) => {
      const target = issue.file ? state.photos.findIndex((p) => p.file === issue.file) : -1;
      const text = issue.text;
      return h(
        'li',
        { class: issue.severity },
        target === -1
          ? text
          : h('button', { type: 'button', class: 'link', onclick: () => jumpTo(target) }, text),
      );
    }),
  );
  if (state.mode === 'grade') renderSeriesIssues();
}

function jumpTo(index) {
  $('#issues-panel').hidden = true;
  state.cursor = index;
  setMode(series[index] === null ? 'series' : 'grade', { keepCursor: true });
}

function caption(index, extra) {
  if (index < 0) return [h('span', { class: 'muted' }, 'начало съёмки')];
  const photo = state.photos[index];
  const prevTime = index > 0 ? state.times[index - 1] : null;
  const delta = prevTime !== null && state.times[index] !== null ? formatDelta(state.times[index] - prevTime) : '';
  return [h('b', {}, photo.file), ` · ${photo.time || 'время неизвестно'}`, delta ? ` · ${delta}` : '', extra ?? ''];
}

// --- проход «Серии» ------------------------------------------------------------

function buildFilmstrip() {
  const strip = $('#filmstrip');
  strip.replaceChildren(
    ...state.photos.map((photo, i) =>
      h(
        'button',
        { type: 'button', class: 'thumb', dataset: { i }, title: photo.file, onclick: () => goTo(i) },
        h('img', { src: previewUrl(i, THUMB), loading: 'lazy', alt: '' }),
        h('span', { class: 'num' }),
      ),
    ),
  );
}

function seriesState(index) {
  const d = state.decisions[index];
  if (d === null) return h('span', { class: 'muted' }, ' · не размечен');
  const s = series[index];
  return d === 'new' || index === 0 ? ` · начало серии ${s}` : ` · серия ${s}`;
}

function renderSeriesView() {
  const i = state.cursor;
  const currentImg = $('#current-img');
  const px = mainPreviewPx(currentImg.parentElement);
  currentImg.src = previewUrl(i, px);
  const prevImg = $('#prev-img');
  if (i > 0) {
    prevImg.src = previewUrl(i - 1, px);
    prevImg.hidden = false;
  } else {
    prevImg.removeAttribute('src');
    prevImg.hidden = true;
  }
  $('#prev-caption').replaceChildren(...caption(i - 1, i > 0 ? seriesState(i - 1) : ''));
  $('#current-caption').replaceChildren(...caption(i, seriesState(i)));

  const thumbs = $('#filmstrip').children;
  for (let k = 0; k < thumbs.length; k += 1) {
    const thumb = thumbs[k];
    const s = series[k];
    const start = s !== null && (k === 0 || series[k - 1] !== s);
    thumb.className = [
      'thumb',
      s === null ? 'undecided' : '',
      s !== null && s % 2 === 0 ? 'alt' : '',
      start ? 'start' : '',
      k === i ? 'current' : '',
    ].join(' ');
    thumb.lastChild.textContent = start ? String(s) : '';
  }
  thumbs[i]?.scrollIntoView({ block: 'nearest', inline: 'center' });
  prefetch([i + 1, i + 2, i + 3], px);
}

function goTo(index) {
  state.cursor = Math.max(0, Math.min(state.photos.length - 1, index));
  render();
}

function decide(decision) {
  const i = state.cursor;
  change(() => {
    state.decisions[i] = decision;
  });
  if (decision !== null && i < state.photos.length - 1) goTo(i + 1);
}

// --- проход «Оценки и дефекты» -------------------------------------------------

function buildGradeControls() {
  $('#grades').replaceChildren(
    ...state.meta.grades.map((g) =>
      h(
        'button',
        { type: 'button', class: `g${g.value}`, dataset: { grade: g.value }, onclick: () => setGrade(g.value) },
        h('b', {}, g.value),
        h('small', {}, g.title),
      ),
    ),
  );
  $('#defects').replaceChildren(
    ...state.meta.defects.map((d) =>
      h(
        'div',
        { class: 'defect', dataset: { defect: d.key } },
        h('kbd', {}, DEFECT_LETTER[d.key]),
        h('span', {}, d.title),
        h(
          'span',
          { class: 'levels', role: 'group', 'aria-label': d.title },
          [0, 1, 2].map((level) =>
            h(
              'button',
              {
                type: 'button',
                dataset: { level },
                title: ['нет', 'видно при 100 %', 'видно на экране целиком'][level],
                onclick: () => setDefect(d.key, level),
              },
              level,
            ),
          ),
        ),
      ),
    ),
  );
  const comment = $('#comment');
  comment.addEventListener('change', () => {
    const i = state.cursor;
    const value = comment.value.trim();
    if (state.labels[i].comment !== value) change(() => {
      state.labels[i].comment = value;
    });
  });
  comment.addEventListener('keydown', (event) => {
    if (event.key === 'Enter' || event.key === 'Escape') {
      event.preventDefault();
      comment.blur();
    }
    event.stopPropagation();
  });
}

function setGrade(grade) {
  const i = state.cursor;
  if (series[i] === null) return;
  change(() => {
    state.labels[i].grade = state.labels[i].grade === grade ? null : grade;
  });
  const list = members.get(series[i]);
  const position = list.indexOf(i);
  if (state.labels[i].grade !== null && position < list.length - 1) {
    state.cursor = list[position + 1];
    render();
  }
}

function setDefect(key, level) {
  const i = state.cursor;
  if (series[i] === null) return;
  change(() => {
    const defects = { ...state.labels[i].defects };
    if (level) defects[key] = level;
    else delete defects[key];
    state.labels[i].defects = defects;
  });
}

function stepInSeries(delta) {
  const s = series[state.cursor];
  if (s === null) return;
  const list = members.get(s);
  const position = list.indexOf(state.cursor) + delta;
  if (position >= 0 && position < list.length) goTo(list[position]);
}

function stepSeries(delta) {
  const s = series[state.cursor];
  const position = s === null ? -1 : seriesOrder.indexOf(s);
  const target = seriesOrder[position + delta];
  if (target === undefined) return;
  const list = members.get(target);
  const ungraded = list.find((i) => state.labels[i].grade === null);
  goTo(ungraded ?? list[0]);
}

function renderGradeView() {
  const i = state.cursor;
  const s = series[i];
  $('#no-series').hidden = s !== null;
  const list = s === null ? [i] : members.get(s);
  const strip = $('#series-strip');
  strip.replaceChildren(
    ...list.map((k) => {
      const label = state.labels[k];
      const marks = Object.entries(label.defects)
        .map(([d, level]) => `${DEFECT_LETTER[d]}${level}`)
        .join(' ');
      return h(
        'button',
        { type: 'button', class: `strip-item${k === i ? ' current' : ''}`, title: state.photos[k].file, onclick: () => goTo(k) },
        h('img', { src: previewUrl(k, THUMB), alt: '' }),
        label.grade !== null ? h('span', { class: `grade-badge g${label.grade}` }, label.grade) : null,
        marks ? h('span', { class: 'defect-marks' }, marks) : null,
      );
    }),
  );
  strip.querySelector('.current')?.scrollIntoView({ block: 'nearest', inline: 'center' });

  const stageImg = $('#stage-img');
  const px = mainPreviewPx($('#stage'));
  stageImg.src = previewUrl(i, px);
  renderZoom();

  $('#series-title').textContent =
    s === null ? 'Без серии' : `Серия ${s} из ${seriesOrder.length} · кадр ${list.indexOf(i) + 1} из ${list.length}`;
  $('#photo-title').replaceChildren(...caption(i));

  const label = state.labels[i];
  for (const button of $('#grades').children) {
    button.setAttribute('aria-pressed', String(Number(button.dataset.grade) === label.grade));
    button.disabled = s === null;
  }
  for (const row of $('#defects').children) {
    const level = label.defects[row.dataset.defect] ?? 0;
    for (const button of row.querySelectorAll('.levels button')) {
      button.setAttribute('aria-pressed', String(Number(button.dataset.level) === level));
      button.disabled = s === null;
    }
  }
  const comment = $('#comment');
  if (document.activeElement !== comment) comment.value = label.comment;
  comment.disabled = s === null;
  renderSeriesIssues();
  prefetch(list, px);
}

function renderSeriesIssues() {
  const s = series[state.cursor];
  if (s === null) {
    $('#series-issues').replaceChildren();
    return;
  }
  const files = new Set(members.get(s).map((k) => state.photos[k].file));
  const own = state.issues.filter(
    (issue) => (issue.file && files.has(issue.file)) || issue.message.includes(`в серии ${s} `),
  );
  $('#series-issues').replaceChildren(...own.map((issue) => h('li', { class: issue.severity }, issue.message)));
}

// --- просмотр 100 % --------------------------------------------------------------

function renderZoom() {
  const stage = $('#stage');
  const img = $('#zoom-img');
  stage.classList.toggle('zoomed', state.zoom.on);
  if (!state.zoom.on) {
    img.hidden = true;
    stage.classList.remove('loading');
    return;
  }
  const url = `/api/original/${state.cursor}`;
  if (img.dataset.src !== url) {
    img.dataset.src = url;
    img.hidden = true;
    stage.classList.add('loading');
    img.onload = () => {
      if (img.dataset.src !== url) return;
      stage.classList.remove('loading');
      img.hidden = false;
      positionZoom();
    };
    img.onerror = () => {
      stage.classList.remove('loading');
      showBanner('Не удалось открыть оригинал кадра: файл переместили или удалили?', 'error');
    };
    img.src = url;
  } else {
    positionZoom();
  }
}

function positionZoom() {
  const img = $('#zoom-img');
  const stage = $('#stage');
  const photo = state.photos[state.cursor];
  const dpr = window.devicePixelRatio || 1;
  const width = photo.width / dpr; // 100 %: пиксель снимка на пиксель экрана
  const height = photo.height / dpr;
  const sw = stage.clientWidth;
  const sh = stage.clientHeight;
  const place = (size, view, center) =>
    size <= view ? (view - size) / 2 : Math.min(0, Math.max(view - size, view / 2 - center * size));
  img.style.width = `${width}px`;
  img.style.height = `${height}px`;
  img.style.transform = `translate(${place(width, sw, state.zoom.cx)}px, ${place(height, sh, state.zoom.cy)}px)`;
}

function toggleZoom(cx, cy) {
  if (series[state.cursor] === null) return;
  state.zoom.on = !state.zoom.on;
  if (state.zoom.on && cx !== undefined) {
    state.zoom.cx = cx;
    state.zoom.cy = cy;
  }
  renderZoom();
}

function installStageHandlers() {
  const stage = $('#stage');
  let drag = null;
  stage.addEventListener('pointerdown', (event) => {
    if (!state.zoom.on) return;
    drag = { x: event.clientX, y: event.clientY, moved: false };
    stage.setPointerCapture(event.pointerId);
    stage.classList.add('dragging');
  });
  stage.addEventListener('pointermove', (event) => {
    if (!drag) return;
    const photo = state.photos[state.cursor];
    const dpr = window.devicePixelRatio || 1;
    const dx = event.clientX - drag.x;
    const dy = event.clientY - drag.y;
    if (Math.abs(dx) + Math.abs(dy) > 3) drag.moved = true;
    drag.x = event.clientX;
    drag.y = event.clientY;
    state.zoom.cx = Math.min(1, Math.max(0, state.zoom.cx - (dx * dpr) / photo.width));
    state.zoom.cy = Math.min(1, Math.max(0, state.zoom.cy - (dy * dpr) / photo.height));
    positionZoom();
  });
  const end = () => {
    stage.classList.remove('dragging');
  };
  stage.addEventListener('pointerup', (event) => {
    const wasDrag = drag?.moved;
    drag = null;
    end();
    if (state.zoom.on && !wasDrag) toggleZoom();
    else if (!state.zoom.on) {
      const box = $('#stage-img').getBoundingClientRect();
      const cx = (event.clientX - box.left) / box.width;
      const cy = (event.clientY - box.top) / box.height;
      if (cx >= 0 && cx <= 1 && cy >= 0 && cy <= 1) toggleZoom(cx, cy);
    }
  });
  stage.addEventListener('pointercancel', () => {
    drag = null;
    end();
  });
  stage.addEventListener(
    'wheel',
    (event) => {
      if (!state.zoom.on) return;
      event.preventDefault();
      const photo = state.photos[state.cursor];
      const dpr = window.devicePixelRatio || 1;
      const horizontal = event.shiftKey ? event.deltaY : event.deltaX;
      const vertical = event.shiftKey ? 0 : event.deltaY;
      state.zoom.cx = Math.min(1, Math.max(0, state.zoom.cx + (horizontal * dpr) / photo.width));
      state.zoom.cy = Math.min(1, Math.max(0, state.zoom.cy + (vertical * dpr) / photo.height));
      positionZoom();
    },
    { passive: false },
  );
  window.addEventListener('resize', () => {
    if (state.zoom.on) positionZoom();
  });
}

// --- клавиши -------------------------------------------------------------------

const HELP = [
  ['Оба прохода', [
    ['Tab', 'переключить проход: серии ↔ оценки'],
    ['Ctrl+Z / Ctrl+Shift+Z', 'отменить / вернуть'],
    ['?', 'эта справка'],
  ]],
  ['1. Серии', [
    ['Пробел', 'та же серия, что предыдущий кадр, и дальше'],
    ['Enter или N', 'новая серия с этого кадра, и дальше'],
    ['← →', 'листать без изменений'],
    ['Backspace', 'снять решение с кадра'],
    ['Home / End', 'в начало / в конец'],
  ]],
  ['2. Оценки и дефекты', [
    ['F D S M U O E C', 'дефект: фокус мимо, мягко всё, шевелёнка, смаз движения, недодержка, пересвет, глаза, кадрирование — по кругу 0 → 1 → 2'],
    ['1 2 3 4', 'оценка: брак, слабый, запасной, лучший — ставится последней, затем следующий кадр'],
    ['← →', 'кадры серии'],
    ['[ ] или PageUp / PageDown', 'предыдущая / следующая серия'],
    ['Z или щелчок', '100 % (оригинал); тащите мышью, колесо — прокрутка; положение сохраняется между кадрами'],
    ['/', 'комментарий; Enter — готово'],
    ['Esc', 'выйти из 100 %'],
  ]],
];

function buildHelp() {
  $('#help-body').replaceChildren(
    ...HELP.flatMap(([title, rows]) => [
      h('h3', {}, title),
      h('table', {}, h('tbody', {}, rows.map(([keys, what]) => h('tr', {}, h('td', {}, h('kbd', {}, keys)), h('td', {}, what))))),
    ]),
  );
}

function onKey(event) {
  if (!state.meta) return;
  const overlayOpen = !$('#help').hidden || !$('#issues-panel').hidden;
  if (event.key === 'Escape' && overlayOpen) {
    $('#help').hidden = true;
    $('#issues-panel').hidden = true;
    return;
  }
  if (overlayOpen) return;
  const ctrl = event.ctrlKey || event.metaKey;
  if (ctrl && event.code === 'KeyZ') {
    event.preventDefault();
    restore(event.shiftKey ? state.history.redo(snapshot()) : state.history.undo(snapshot()));
    return;
  }
  if (ctrl && event.code === 'KeyY') {
    event.preventDefault();
    restore(state.history.redo(snapshot()));
    return;
  }
  if (ctrl || event.altKey) return;
  if (event.key === '?') {
    $('#help').hidden = false;
    return;
  }
  if (event.code === 'Tab') {
    event.preventDefault();
    setMode(state.mode === 'series' ? 'grade' : 'series');
    return;
  }
  const handled = state.mode === 'series' ? seriesKey(event) : gradeKey(event);
  if (handled) event.preventDefault();
}

function seriesKey(event) {
  switch (event.code) {
    case 'Space':
      decide('same');
      return true;
    case 'Enter':
    case 'NumpadEnter':
    case 'KeyN':
      decide('new');
      return true;
    case 'Backspace':
      decide(null);
      return true;
    case 'ArrowRight':
      goTo(state.cursor + 1);
      return true;
    case 'ArrowLeft':
      goTo(state.cursor - 1);
      return true;
    case 'Home':
      goTo(0);
      return true;
    case 'End':
      goTo(state.photos.length - 1);
      return true;
    default:
      return false;
  }
}

function gradeKey(event) {
  if (event.code in GRADE_KEYS) {
    setGrade(GRADE_KEYS[event.code]);
    return true;
  }
  if (event.code in DEFECT_KEYS) {
    const key = DEFECT_KEYS[event.code];
    setDefect(key, cycleLevel(state.labels[state.cursor].defects[key] ?? 0));
    return true;
  }
  switch (event.code) {
    case 'ArrowRight':
      stepInSeries(1);
      return true;
    case 'ArrowLeft':
      stepInSeries(-1);
      return true;
    case 'BracketRight':
    case 'PageDown':
      stepSeries(1);
      return true;
    case 'BracketLeft':
    case 'PageUp':
      stepSeries(-1);
      return true;
    case 'KeyZ':
      toggleZoom();
      return true;
    case 'Slash':
      $('#comment').focus();
      return true;
    case 'Escape':
      if (state.zoom.on) toggleZoom();
      return true;
    default:
      return false;
  }
}

// --- запуск --------------------------------------------------------------------

document.addEventListener('keydown', onKey);
document.addEventListener('DOMContentLoaded', () => {
  for (const button of document.querySelectorAll('.modes button')) {
    button.addEventListener('click', () => setMode(button.dataset.mode));
  }
  $('#help-button').addEventListener('click', () => {
    $('#help').hidden = false;
  });
  $('#issues-button').addEventListener('click', () => {
    $('#issues-panel').hidden = false;
  });
  $('#banner-close').addEventListener('click', () => {
    $('#banner').hidden = true;
  });
  for (const button of document.querySelectorAll('[data-close]')) {
    button.addEventListener('click', () => {
      button.closest('.overlay').hidden = true;
    });
  }
  installStageHandlers();
  load();
});
