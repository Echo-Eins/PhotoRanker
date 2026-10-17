// Общее для экранов: настройки, уведомления, диалоги, фоновые задачи, справка, переходы.
import { api } from './api.js';
import { analysisNotice } from './job-status.js';

const $ = (sel) => document.querySelector(sel);

// ---- настройки (в браузере; недоступное хранилище — не беда) ----
const PREFS_KEY = 'photoranker.ui.v1';
const DEFAULT_PREFS = {
  cell: 260, gap: 3, grouping: 'similar', sort: 'time', flag: 'all', bursts: true, advance: true,
  layers: { heat: false, objects: false, faces: false, targets: true, pose: false }, panel: true,
};
export const prefs = (() => {
  let stored = {};
  try { stored = JSON.parse(localStorage.getItem(PREFS_KEY) ?? '{}') ?? {}; } catch { stored = {}; }
  const value = { ...DEFAULT_PREFS, ...stored, layers: { ...DEFAULT_PREFS.layers, ...(stored.layers ?? {}) } };
  return {
    get: (k) => value[k],
    set(k, v) {
      value[k] = v;
      try { localStorage.setItem(PREFS_KEY, JSON.stringify(value)); } catch { /* приватный режим */ }
    },
  };
})();

// ---- уведомления ----
export function toast(text, kind = 'info', ms = 5000) {
  const el = document.createElement('div');
  el.className = `toast ${kind}`;
  el.setAttribute('role', kind === 'error' ? 'alert' : 'status');
  const span = document.createElement('div');
  span.className = 'text';
  span.textContent = text;
  const close = document.createElement('button');
  close.type = 'button';
  close.textContent = '×';
  close.setAttribute('aria-label', 'Закрыть');
  close.onclick = () => el.remove();
  el.append(span, close);
  $('#toasts').append(el);
  if (ms) setTimeout(() => el.remove(), ms);
  return el;
}

export function reportError(e) {
  console.warn(e);
  toast(e?.message ?? String(e), 'error', 9000);
}

// ---- диалоги ----
/** Форма в модальном окне; onSubmit(FormData) → true — закрыть. Возвращает элемент формы. */
export function openDialog(html, onSubmit) {
  const dlg = $('#dialog');
  dlg.innerHTML = `<form method="dialog">${html}</form>`;
  const form = dlg.querySelector('form');
  const title = form.querySelector('h2');
  if (title) { title.id = 'dialog-title'; dlg.setAttribute('aria-labelledby', title.id); }
  else dlg.removeAttribute('aria-labelledby');
  let busy = false;
  form.addEventListener('submit', async (e) => {
    const submitter = e.submitter;
    if (submitter?.value === 'cancel') return;
    e.preventDefault();
    if (busy) return;
    busy = true;
    const data = new FormData(form);
    const buttons = [...form.querySelectorAll('button:not([type=button])')];
    const disabled = buttons.map((b) => b.disabled);
    buttons.forEach((b) => { if (b.value !== 'cancel') b.disabled = true; });
    form.setAttribute('aria-busy', 'true');
    try {
      if (await onSubmit(data, submitter?.value) && form.isConnected) dlg.close();
    } catch (err) {
      reportError(err);
    } finally {
      busy = false; form.removeAttribute('aria-busy');
      buttons.forEach((b, i) => { b.disabled = disabled[i]; });
    }
  });
  dlg.showModal();
  form.querySelector('input:not([type=hidden]), select, button')?.focus();
  return form;
}

export const escapeHtml = (s) =>
  String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[c]);

// ---- фоновые задачи ----
export const jobs = (() => {
  const listeners = new Set();
  const updates = new Set(); // каждый свежий список заданий (ход анализа на карточках)
  let known = new Map();
  let timer = null;
  let current = [];

  function render() {
    const box = $('#jobs');
    const active = current.filter((j) => j.state === 'running' || j.state === 'queued');
    box.replaceChildren();
    for (const j of active.slice(0, 2)) {
      const el = document.createElement('div');
      el.className = 'job';
      const pct = j.total ? Math.round((100 * j.done) / j.total) : null;
      el.innerHTML = `
        <span class="title" title="${escapeHtml(j.title)}">${escapeHtml(j.title)}</span>
        <span class="progress ${pct === null ? 'indeterminate' : ''}"><i style="width:${pct ?? 0}%"></i></span>
        <span class="muted">${j.state === 'queued' ? 'в очереди' : pct === null ? escapeHtml(j.message || '…') : `${pct}%`}</span>`;
      if (j.cancellable) {
        const b = document.createElement('button');
        b.type = 'button';
        b.className = 'icon-btn';
        b.title = j.cancel_requested ? 'Останавливается…' : 'Остановить';
        b.textContent = '■';
        b.disabled = j.cancel_requested;
        b.onclick = () => api.cancelJob(j.id).then(poll).catch(reportError);
        el.append(b);
      }
      box.append(el);
    }
    if (active.length > 2) box.append(Object.assign(document.createElement('span'), { className: 'muted', textContent: `+${active.length - 2}` }));
  }

  let polling = null;
  function poll() {
    if (polling) return polling;
    polling = pollOnce().finally(() => { polling = null; });
    return polling;
  }
  async function pollOnce() {
    clearTimeout(timer);
    try {
      current = (await api.jobs()).jobs;
      const finished = [];
      for (const j of current) {
        const before = known.get(j.id);
        if (before && (before === 'running' || before === 'queued') && j.state !== before && j.state !== 'running') finished.push(j);
      }
      known = new Map(current.map((j) => [j.id, j.state]));
      render();
      for (const fn of updates) {
        try { fn(current); } catch (e) { console.warn(e); }
      }
      for (const j of finished) for (const fn of listeners) {
        try { fn(j); } catch (e) { console.warn(e); }
      }
    } catch {
      /* сервер перезапускают — попробуем позже */
    }
    const busy = current.some((j) => j.state === 'running' || j.state === 'queued');
    timer = setTimeout(poll, busy ? 1000 : 5000);
  }

  return {
    start: poll,
    poll,
    list: () => current,
    onFinished(fn) { listeners.add(fn); return () => listeners.delete(fn); },
    onUpdate(fn) { updates.add(fn); return () => updates.delete(fn); },
    /** Задача создана — следить чаще и знать её с начала, чтобы поймать завершение. */
    track(job) { known.set(job.id, job.state); return poll(); },
  };
})();

// ---- события сервера (SSE) ----
// Задания, ревизии съёмок, отзыв устройства — сразу, без опроса. Поток рвётся (сервер
// перезапустили, ноутбук уснул) — EventSource переподключается сам, с Last-Event-ID; опрос
// заданий остаётся страховкой.
export const events = (() => {
  const listeners = new Map();
  let source = null;
  function emit(type, data) {
    for (const fn of listeners.get(type) ?? []) {
      try { fn(data); } catch (e) { console.warn(e); }
    }
  }
  return {
    start() {
      if (source || typeof EventSource === 'undefined') return;
      source = new EventSource('/api/v1/events');
      source.addEventListener('open', () => emit('reset', {}));
      for (const type of ['job', 'revision', 'batch', 'object', 'device', 'reset', 'atlas', 'restore']) {
        source.addEventListener(type, (e) => {
          let data = null;
          try { data = JSON.parse(e.data); } catch { data = null; }
          emit(type, data);
        });
      }
    },
    on(type, fn) {
      if (!listeners.has(type)) listeners.set(type, new Set());
      listeners.get(type).add(fn);
      return () => listeners.get(type).delete(fn);
    },
  };
})();

// задание изменилось — список заданий сразу (не дожидаясь опроса); пропущено много — тоже
let jobsSoon = null;
const pollJobsSoon = () => {
  if (jobsSoon) return;
  jobsSoon = setTimeout(() => { jobsSoon = null; jobs.poll(); }, 200);
};
events.on('job', pollJobsSoon);
events.on('reset', pollJobsSoon);
events.on('device', (d) => {
  if (d?.revoked) location.href = '/pair';  // это устройство отозвали на сервере
});

const analysisToasts = new Map();
function updateAnalysisToast(entry) {
  const notice = analysisNotice(entry.job, jobs.list());
  entry.el.className = `toast ${notice.kind}`;
  entry.el.setAttribute('role', notice.kind === 'error' ? 'alert' : 'status');
  entry.el.querySelector('.text').textContent = notice.text;
  if (!notice.pending) {
    analysisToasts.delete(entry.job.id);
    setTimeout(() => entry.el.remove(), notice.kind === 'error' ? 15000 : 9000);
  }
}
jobs.onUpdate(() => {
  for (const [id, entry] of analysisToasts) {
    if (!entry.el.isConnected) analysisToasts.delete(id);
    else updateAnalysisToast(entry);
  }
});

jobs.onFinished((j) => {
  if (j.state === 'failed') return toast(`${j.title}: ошибка\n${j.error ?? ''}`, 'error', 12000);
  if (j.state === 'cancelled') return toast(`${j.title}: остановлено${j.kind === 'analyze' ? ', посчитанное сохранено' : ''}`, 'warn');
  const r = j.result ?? {};
  if (j.kind === 'analyze') {
    const entry = { job: j, el: toast('', 'info', 0) };
    analysisToasts.set(j.id, entry);
    updateAnalysisToast(entry);
  } else if (j.kind === 'ingest') {
    toast(`${j.title}: новых ${r.added}, без изменений ${r.unchanged}, убрано ${r.removed}${r.failed_total ? `, не прочитано ${r.failed_total}` : ''}`, r.failed_total ? 'warn' : 'ok', 9000);
  } else if (j.kind === 'export') {
    const extra = [];
    if (r.conflicts?.length) extra.push(`не перезаписаны (там другие файлы): ${r.conflicts.length}`);
    if (r.missing?.length) extra.push(`исходных файлов нет: ${r.missing.length}`);
    toast(`Экспорт в ${r.dest}: скопировано ${r.copied}, уже были ${r.same}${extra.length ? `\n${extra.join('\n')}` : ''}`, extra.length ? 'warn' : 'ok', 12000);
  }
});

// ---- справка ----
export function showHelp() {
  openDialog(`
    <h2>Клавиши</h2>
    <div class="help-grid">
      <h4>Отбор (в сетке — для всех выделенных)</h4>
      <span><kbd>P</kbd></span><span>оставить</span>
      <span><kbd>X</kbd></span><span>отклонить</span>
      <span><kbd>U</kbd></span><span>снять флаг</span>
      <span><kbd>1</kbd>…<kbd>5</kbd>, <kbd>0</kbd></span><span>звёзды, убрать звёзды</span>
      <span><kbd>Ctrl</kbd>+<kbd>Z</kbd> / <kbd>Ctrl</kbd>+<kbd>Shift</kbd>+<kbd>Z</kbd></span><span>отменить / вернуть</span>
      <h4>Сетка</h4>
      <span><kbd>←</kbd><kbd>→</kbd><kbd>↑</kbd><kbd>↓</kbd></span><span>по кадрам; с <kbd>Shift</kbd> — выделять</span>
      <span>щелчок, <kbd>Ctrl</kbd>+щелчок, <kbd>Shift</kbd>+щелчок</span><span>выбрать, добавить, выбрать подряд</span>
      <span><kbd>Enter</kbd> / двойной щелчок</span><span>открыть кадр</span>
      <span><kbd>C</kbd></span><span>сравнить выделенные (2–4) или серию</span>
      <span><kbd>B</kbd></span><span>серии: показать / скрыть</span>
      <span><kbd>Ctrl</kbd>+<kbd>A</kbd>, <kbd>Esc</kbd></span><span>выделить все, снять выделение</span>
      <h4>Просмотр и сравнение</h4>
      <span><kbd>←</kbd><kbd>→</kbd></span><span>предыдущий / следующий кадр (в сравнении — панель)</span>
      <span><kbd>Z</kbd>, щелчок</span><span>100 % (пиксель снимка на пиксель экрана) — к главной цели или туда, где щёлкнули</span>
      <span>колесо, перетаскивание</span><span>масштаб, сдвиг</span>
      <span><kbd>T</kbd> <kbd>F</kbd> <kbd>O</kbd> <kbd>K</kbd> <kbd>H</kbd></span><span>слои: цели фокуса, лица и глаза, объекты, поза, карта резкости</span>
      <span><kbd>I</kbd></span><span>панель сведений</span>
      <span>Булавка в сравнении</span><span>закрепить опорный кадр; кнопки «Кандидат» меняют соседний кадр</span>
      <span>Разделитель панели</span><span>перетащить или сфокусировать Tab и изменить ширину стрелками</span>
      <span><kbd>G</kbd>, <kbd>Esc</kbd></span><span>к сетке</span>
      <h4>Атлас</h4>
      <span><kbd>Home</kbd>, <kbd>+</kbd>, <kbd>−</kbd></span><span>показать всю карту, приблизить, отдалить</span>
      <span><kbd>Enter</kbd> на подписи группы</span><span>войти в группу; Backspace — на уровень выше</span>
      <span>Перетаскивание подписи</span><span>переместить кластер вместе с кадрами; сброс — в «Виде карты»</span>
      <span>Вид карты</span><span>обложки групп, превью при наведении и видимость связей</span>
    </div>
    <p class="note">Резкость сравнивается с лучшими кадрами той же серии, по цели одного уровня
      (глаз с глазом). «Глаза закрыты» и «смаз» — предварительно: пороги уточнятся по разметке.</p>
    <div class="buttons"><button class="btn primary" value="cancel">Понятно</button></div>`, () => true);
}

export const routes = {
  library: () => '#/',
  shoot: (s) => `#/s/${encodeURIComponent(s)}`,
  photo: (s, p) => `#/s/${encodeURIComponent(s)}/p/${encodeURIComponent(p)}`,
  compare: (s, ps) => `#/s/${encodeURIComponent(s)}/c/${ps.map(encodeURIComponent).join('/')}`,
};
/** Перейти; replace — без новой записи в истории (кнопка «назад» её не вернёт). */
export const go = (hash, replace = false) => {
  if (!replace) {
    location.hash = hash;
    return;
  }
  history.replaceState(null, '', hash);
  window.dispatchEvent(new HashChangeEvent('hashchange'));
};

export function setCrumbs(items) {
  const nav = $('#crumbs');
  nav.replaceChildren();
  items.forEach((it, i) => {
    if (i) nav.append(Object.assign(document.createElement('span'), { className: 'sep', textContent: '›' }));
    const el = it.href ? Object.assign(document.createElement('a'), { href: it.href }) : Object.assign(document.createElement('span'), { className: 'here' });
    el.textContent = it.text;
    if (it.title) el.title = it.title;
    nav.append(el);
  });
}


/** Вернуться в Атлас на место полёта из просмотра кадра (Esc, «Сетка»). */
export const atlasReturn = { hash: null };
