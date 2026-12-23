// Общее для экранов: настройки, уведомления, диалоги, фоновые задачи, справка, переходы.
import { api } from './api.js';
import { t } from './i18n.js';
import { analysisNotice, jobProgress } from './job-status.js';

const $ = (sel) => document.querySelector(sel);

// ---- настройки (в браузере; недоступное хранилище — не беда) ----
const PREFS_KEY = 'photoranker.ui.v1';
const DEFAULT_PREFS = {
  cell: 260, gap: 3, grouping: 'similar', sort: 'time', flag: 'all', bursts: true, advance: true, advice: true,
  layers: { heat: false, objects: false, faces: false, targets: false, pose: false }, panel: true,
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

// ---- режим разработчика: журнал решений (trace-ui.js) — Shift+J или справка ----
const devListeners = new Set();
export const devMode = {
  on: () => Boolean(prefs.get('dev')),
  set(v) {
    prefs.set('dev', Boolean(v));
    document.body.classList.toggle('dev-mode', Boolean(v));
    for (const fn of devListeners) {
      try { fn(Boolean(v)); } catch (e) { console.warn(e); }
    }
  },
  toggle() {
    this.set(!this.on());
    toast(this.on() ? t('Режим разработчика: журнал решений — клавиша J') : t('Режим разработчика выключен'), 'info', 3000);
  },
  onChange(fn) { devListeners.add(fn); return () => devListeners.delete(fn); },
};
document.body.classList.toggle('dev-mode', devMode.on());

// ---- уведомления ----
// Ошибка висит, пока её не закроют крестиком: её надо успеть прочитать и переписать в отчёт.
// Остальное уходит само через ms (0 — тоже висит). Такое же уведомление, уже на экране, не
// повторяется — оно встаёт последним и отсчитывает время заново. Больше TOASTS_MAX — первыми
// уходят старые не-ошибки.
const TOASTS_MAX = 6;

export function toast(text, kind = 'info', ms = 5000, { actions = [] } = {}) {
  const box = $('#toasts');
  const same = [...box.children].find((t) => t.dataset.kind === kind && t.querySelector('.text')?.textContent === text);
  const el = same ?? document.createElement('div');
  clearTimeout(el.closeTimer);
  if (!same) {
    el.className = `toast ${kind}`;
    el.dataset.kind = kind;
    el.setAttribute('role', kind === 'error' ? 'alert' : 'status');
    const span = document.createElement('div');
    span.className = 'text';
    span.textContent = text;
    const close = document.createElement('button');
    close.type = 'button';
    close.className = 'toast-close';
    close.textContent = '×';
    close.title = t('Закрыть');
    close.setAttribute('aria-label', t('Закрыть'));
    close.onclick = () => el.remove();
    el.append(span, close);
    for (const a of actions) addToastAction(el, a);
    if (kind === 'error') addCopyAction(el);
  }
  box.append(el);
  const toasts = [...box.children];
  for (const old of toasts.filter((t) => t.dataset.kind !== 'error').slice(0, Math.max(0, toasts.length - TOASTS_MAX))) old.remove();
  if (ms && kind !== 'error') el.closeTimer = setTimeout(() => el.remove(), ms);
  return el;
}

/** Кнопка под текстом уведомления; keep — уведомление после нажатия остаётся; run может
 *  вернуть новую подпись кнопки (итог действия). */
function addToastAction(el, { label, run, keep = false }) {
  let row = el.querySelector('.toast-actions');
  if (!row) el.append(row = Object.assign(document.createElement('div'), { className: 'toast-actions' }));
  const b = Object.assign(document.createElement('button'), { type: 'button', className: 'btn', textContent: label });
  b.onclick = async () => {
    if (!keep) el.remove();
    const result = await run();
    if (typeof result === 'string') b.textContent = result;
  };
  row.append(b);
  return b;
}

/** Текст ошибки — в отчёт тестировщика: скопировать одним нажатием. */
function addCopyAction(el) {
  if (el.querySelector('[data-copy]')) return;
  const text = el.querySelector('.text');
  const b = addToastAction(el, {
    label: t('Скопировать текст'),
    keep: true,
    run: async () => ((await copyText(text.textContent, text)) ? t('Скопировано') : t('Текст выделен — Ctrl+C')),
  });
  b.dataset.copy = '';
}

/** Текст — в буфер обмена; true — получилось. Нет доступа к буферу — текст в node
 *  выделяется, чтобы скопировать его клавишами. */
async function copyText(text, node = null) {
  try {
    await navigator.clipboard.writeText(text);
    return true;
  } catch {
    if (node) {
      const range = document.createRange();
      range.selectNodeContents(node);
      getSelection().removeAllRanges();
      getSelection().addRange(range);
    }
    return false;
  }
}

export function reportError(e) {
  console.warn(e);
  toast(e?.message ?? String(e), 'error');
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

  // Полоска сверху: до двух заданий, у каждого — заголовок и строка хода («этап 1 из 2 · 31 %»).
  // Всё остальное (перечень моделей этапа, кадры, остальные задания) — в подсказке и в списке
  // по нажатию: в шапке оно не помещается и раньше налезало на соседей.
  let popover = null;
  const activeJobs = () => current.filter((j) => j.state === 'running' || j.state === 'queued');

  function stopButton(j) {
    const b = document.createElement('button');
    b.type = 'button';
    b.className = 'icon-btn job-stop';
    b.title = j.cancel_requested ? t('Останавливается…') : t('Остановить: {title}', { title: j.title });
    b.setAttribute('aria-label', b.title);
    b.textContent = '■';
    b.disabled = j.cancel_requested;
    b.onclick = () => api.cancelJob(j.id).then(poll).catch(reportError);
    return b;
  }

  function progressLine(j, p) {
    const bar = j.state === 'running' && p.pct === null ? 'indeterminate' : '';
    return `<span class="job-line"><span class="progress ${bar}"><i style="width:${p.pct ?? 0}%"></i></span><span class="job-status">${escapeHtml(p.short)}</span></span>`;
  }

  function render() {
    const box = $('#jobs');
    const active = activeJobs();
    box.replaceChildren();
    for (const j of active.slice(0, 2)) {
      const p = jobProgress(j);
      const el = document.createElement('div');
      el.className = 'job';
      el.dataset.state = j.state;
      const open = document.createElement('button');
      open.type = 'button';
      open.className = 'job-open';
      open.title = `${j.title}\n${p.detail}`;
      open.setAttribute('aria-haspopup', 'dialog');
      open.setAttribute('aria-expanded', String(Boolean(popover)));
      open.innerHTML = `<span class="job-title">${escapeHtml(j.title)}</span>${progressLine(j, p)}`;
      open.onclick = togglePopover;
      el.append(open);
      if (j.cancellable) el.append(stopButton(j));
      box.append(el);
    }
    if (active.length > 2) {
      const more = Object.assign(document.createElement('button'), { type: 'button', className: 'btn job-more', textContent: `+${active.length - 2}` });
      more.title = t('Все задания');
      more.setAttribute('aria-haspopup', 'dialog');
      more.onclick = togglePopover;
      box.append(more);
    }
    if (!active.length) closePopover();
    else if (popover) fillPopover(active);
  }

  function fillPopover(active) {
    popover.innerHTML = `<div class="jobs-pop-head"><b>${t('Задания')}</b><a href="#/server">${t('история и ошибки — «Сервер»')}</a></div>`;
    for (const j of active) {
      const p = jobProgress(j);
      const item = Object.assign(document.createElement('div'), { className: 'jobs-pop-item' });
      item.innerHTML = `<div class="jobs-pop-title">${escapeHtml(j.title)}</div><div class="jobs-pop-detail">${escapeHtml(p.detail)}</div>${progressLine(j, p)}`;
      if (j.cancellable) item.append(stopButton(j));
      popover.append(item);
    }
  }

  function onOutside(e) {
    if (!popover?.contains(e.target) && !$('#jobs').contains(e.target)) closePopover();
  }
  function onKey(e) {
    if (e.key === 'Escape' && popover) { e.stopPropagation(); closePopover(); }
  }
  function openPopover() {
    popover = Object.assign(document.createElement('div'), { className: 'jobs-pop', id: 'jobs-pop' });
    popover.setAttribute('role', 'dialog');
    popover.setAttribute('aria-label', t('Задания'));
    document.body.append(popover);
    document.addEventListener('pointerdown', onOutside, true);
    document.addEventListener('keydown', onKey, true);
    window.addEventListener('hashchange', closePopover);
    render();
  }
  function closePopover() {
    if (!popover) return;
    popover.remove();
    popover = null;
    document.removeEventListener('pointerdown', onOutside, true);
    document.removeEventListener('keydown', onKey, true);
    window.removeEventListener('hashchange', closePopover);
    for (const b of document.querySelectorAll('#jobs [aria-expanded]')) b.setAttribute('aria-expanded', 'false');
  }
  function togglePopover() {
    if (popover) closePopover();
    else openPopover();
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
//
// Поток держит соединение, а браузер даёт адресу не больше 6 соединений (HTTP/1.1): шесть
// вкладок, или страницы, ушедшие в кэш «назад» с открытым потоком, — и следующая страница не
// дождётся ни одного ответа. Поэтому поток закрывается, когда страница уходит (pagehide) или
// вкладка скрыта дольше HIDDEN_CLOSE_MS, и открывается снова, когда её показывают; открытие —
// событие reset, по нему экраны досчитывают пропущенное.
const HIDDEN_CLOSE_MS = 30000;
export const events = (() => {
  const listeners = new Map();
  let source = null;
  let started = false;
  let hiddenTimer = null;
  function emit(type, data) {
    for (const fn of listeners.get(type) ?? []) {
      try { fn(data); } catch (e) { console.warn(e); }
    }
  }
  function open() {
    if (source) return;
    source = new EventSource('/api/v1/events');
    source.addEventListener('open', () => emit('reset', {}));
    for (const type of ['job', 'revision', 'batch', 'object', 'device', 'reset', 'atlas', 'restore']) {
      source.addEventListener(type, (e) => {
        let data = null;
        try { data = JSON.parse(e.data); } catch { data = null; }
        emit(type, data);
      });
    }
  }
  function close() {
    source?.close();
    source = null;
  }
  return {
    start() {
      if (started || typeof EventSource === 'undefined') return;
      started = true;
      open();
      document.addEventListener('visibilitychange', () => {
        clearTimeout(hiddenTimer);
        if (document.hidden) hiddenTimer = setTimeout(close, HIDDEN_CLOSE_MS);
        else open();
      });
      window.addEventListener('pagehide', close);
      window.addEventListener('pageshow', (e) => { if (e.persisted && !document.hidden) open(); });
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
  entry.el.dataset.kind = notice.kind;
  entry.el.setAttribute('role', notice.kind === 'error' ? 'alert' : 'status');
  entry.el.querySelector('.text').textContent = notice.text;
  if (!notice.pending) {
    analysisToasts.delete(entry.job.id);
    if (notice.kind === 'error') addCopyAction(entry.el);
    else entry.el.closeTimer = setTimeout(() => entry.el.remove(), 9000);
  }
}
jobs.onUpdate(() => {
  for (const [id, entry] of analysisToasts) {
    if (!entry.el.isConnected) analysisToasts.delete(id);
    else updateAnalysisToast(entry);
  }
});

/** Папка этого компьютера — в Проводнике: в приложении на ПК — его командой, в браузере —
 *  просьбой к серверу (он на этом же компьютере: копирование доступно только отсюда). */
function revealFolder(path) {
  const tauri = window.__TAURI__;
  return (tauri?.core?.invoke ? tauri.core.invoke('reveal', { path }) : api.revealFolder(path)).catch(reportError);
}

jobs.onFinished((j) => {
  if (j.state === 'failed') {
    // анализ продолжается с того же места: посчитанное хранится в каталоге
    const resume = j.kind === 'analyze' && j.shoot_id;
    const actions = resume
      ? [{ label: t('Продолжить анализ'), run: () => api.analyze(j.shoot_id).then(({ job }) => jobs.track(job)).catch(reportError) }]
      : [];
    const more = resume ? `\n${t('Посчитанное сохранено — анализ можно продолжить.')}` : '';
    return toast(`${t('{title}: ошибка', { title: j.title })}\n${j.error ?? ''}${more}`, 'error', 0, { actions });
  }
  if (j.state === 'cancelled') {
    return toast(j.kind === 'analyze' ? t('{title}: остановлено, посчитанное сохранено', { title: j.title }) : t('{title}: остановлено', { title: j.title }), 'warn');
  }
  const r = j.result ?? {};
  if (j.kind === 'analyze') {
    const entry = { job: j, el: toast('', 'info', 0) };
    analysisToasts.set(j.id, entry);
    updateAnalysisToast(entry);
  } else if (j.kind === 'ingest') {
    const open = r.shoot_id ? [{ label: t('Открыть съёмку'), run: () => go(routes.shoot(r.shoot_id)) }] : [];
    const counts = t('{title}: новых {added}, без изменений {unchanged}, убрано {removed}', { title: j.title, added: r.added, unchanged: r.unchanged, removed: r.removed });
    const unread = r.failed_total ? t(', не прочитано {n}', { n: r.failed_total }) : '';
    toast(`${counts}${unread}${r.analyze_job_id ? `\n${t('Анализ запущен — ход вверху справа')}` : ''}`, r.failed_total ? 'warn' : 'ok', 12000, { actions: open });
  } else if (j.kind === 'export') {
    const extra = [];
    if (r.conflicts?.length) extra.push(t('не перезаписаны (там другие файлы): {n}', { n: r.conflicts.length }));
    if (r.missing?.length) extra.push(t('исходных файлов нет: {n}', { n: r.missing.length }));
    if (r.changed?.length) extra.push(t('Изменились после импорта: {n}', { n: r.changed.length }));
    if (r.errors?.length) extra.push(t('Ошибки копирования: {n}', { n: r.errors.length }));
    if (r.gone) extra.push(t('Недоступных кадров: {n}', { n: r.gone }));
    const retry = r.dest && (r.changed?.length || r.errors?.length || r.conflicts?.length || r.missing?.length)
      ? [{ label: t('Повторить пропущенные'), run: async () => { const { job } = await api.retryExport(j.id); await jobs.track(job); } }] : [];
    const head = t('Экспорт в {dest}: скопировано {copied}, уже были {same}', { dest: r.dest, copied: r.copied, same: r.same });
    toast(`${head}${extra.length ? `\n${extra.join('\n')}` : ''}`, extra.length ? 'warn' : 'ok', 15000,
      { actions: r.dest ? [...retry, { label: t('Открыть папку'), keep: true, run: () => revealFolder(r.dest) }] : [] });
  }
});

// ---- справка ----
export function showHelp() {
  const k = (key) => `<kbd>${key}</kbd>`;
  const click = t('щелчок');
  const form = openDialog(`
    <h2>${t('Клавиши')}</h2>
    <p class="help-guide"><a href="#/guide">${t('Как это работает — шаги с картинками')} →</a></p>
    <label class="check dev-toggle"><input type="checkbox" name="dev" ${devMode.on() ? 'checked' : ''}>
      <span><b>${t('Режим разработчика')}</b> — ${t('журнал решений: кто из моделей что увидел, что решил судья, где он засомневался и кого спросил; вживую во время анализа ({j} — панель, {shiftJ} — режим)', { j: k('J'), shiftJ: `${k('Shift')}+${k('J')}` })}</span></label>
    <div class="help-grid">
      <h4>${t('Отбор (в сетке — для всех выделенных)')}</h4>
      <span>${k('P')}</span><span>${t('оставить')}</span>
      <span>${k('X')}</span><span>${t('отклонить')}</span>
      <span>${k('U')}</span><span>${t('снять флаг')}</span>
      <span>${k('1')}…${k('5')}, ${k('0')}</span><span>${t('звёзды, убрать звёзды')}</span>
      <span>${k('A')}</span><span>${t('лучший в серии — кадр в фокусе; остальные без решения — в брак (оставленные {p} запасные не трогаются); затем — следующая серия', { p: k('P') })}</span>
      <span>${k('N')} / ${k('Shift')}+${k('N')}</span><span>${t('к предложению системы в следующей / предыдущей серии без решения; спорные первыми — фильтр «Проверить выбор»')}</span>
      <span>${k('Ctrl')}+${k('Z')} / ${k('Ctrl')}+${k('Shift')}+${k('Z')}</span><span>${t('отменить / вернуть')}</span>
      <h4>${t('Сетка')}</h4>
      <span>${k('←')}${k('→')}${k('↑')}${k('↓')}</span><span>${t('по кадрам; с {shift} — выделять', { shift: k('Shift') })}</span>
      <span>${click}, ${k('Ctrl')}+${click}, ${k('Shift')}+${click}</span><span>${t('выбрать, добавить, выбрать подряд')}</span>
      <span>${k('Enter')} / ${t('двойной щелчок')}</span><span>${t('открыть кадр')}</span>
      <span>${k('C')}</span><span>${t('сравнить выделенные (2–4) или серию')}</span>
      <span>${k('B')}</span><span>${t('серии: показать / скрыть')}</span>
      <span>${k('S')}</span><span>${t('серия: с кадра в фокусе — новая серия')}</span>
      <span>${k('M')}</span><span>${t('серия: объединить с предыдущей; отмена — в уведомлении')}</span>
      <span>${k('Ctrl')}+${k('A')}, ${k('Esc')}</span><span>${t('выделить все, снять выделение')}</span>
      <h4>${t('Просмотр и сравнение')}</h4>
      <span>${k('V')}</span><span>${t('Удерживайте V, чтобы увидеть все слои')}</span>
      <span>${k('L')}</span><span>${t('Показать без панелей (L)')}</span>
      <span>${k('D')}</span><span>${t('Лента кадров (D)')}</span>
      <span>${k('←')}${k('→')}</span><span>${t('предыдущий / следующий кадр (в сравнении — панель)')}</span>
      <span>${k('Z')}, ${click}</span><span>${t('100 % (пиксель снимка на пиксель экрана) — к главной цели или туда, где щёлкнули')}</span>
      <span>${t('колесо, перетаскивание')}</span><span>${t('масштаб, сдвиг')}</span>
      <span>${k('T')} ${k('F')} ${k('O')} ${k('K')} ${k('H')}</span><span>${t('слои: цели фокуса, лица и глаза, объекты, поза, карта резкости')}</span>
      <span>${k('I')}</span><span>${t('панель сведений')}</span>
      <span>${t('Булавка в сравнении')}</span><span>${t('закрепить опорный кадр; кнопки «Кандидат» меняют соседний кадр')}</span>
      <span>${t('Разделитель панели')}</span><span>${t('перетащить или сфокусировать Tab и изменить ширину стрелками')}</span>
      <span>${k('G')}, ${k('Esc')}</span><span>${t('к сетке')}</span>
      <h4>${t('Атлас')}</h4>
      <span>${k('Home')}, ${k('+')}, ${k('−')}</span><span>${t('показать всю карту, приблизить, отдалить')}</span>
      <span>${t('{enter} на подписи группы', { enter: k('Enter') })}</span><span>${t('войти в группу; Backspace — на уровень выше')}</span>
      <span>${t('{b} в группе', { b: k('B') })}</span><span>${t('башня: кадры группы по спирали, колесо — вверх и вниз; кнопка «◈ башня» — в панели группы справа; {esc} — назад', { esc: k('Esc') })}</span>
      <span>${t('Перетаскивание подписи')}</span><span>${t('переместить кластер вместе с кадрами; сброс — в «Виде карты»')}</span>
      <span>${t('Вид карты')}</span><span>${t('обложки групп, превью при наведении и видимость связей')}</span>
      <span>${k('C')}</span><span>${t('экспорт: отбор щелчками — кадр в выборку и обратно; Shift + рамка — сразу много; «Экспортировать…» — в панели справа')}</span>
      <h4>${t('Режим разработчика')}</h4>
      <span>${k('J')}</span><span>${t('в кадре — «Как решала система», в сетке — журнал решений съёмки')}</span>
      <span>${k('Shift')}+${k('J')}</span><span>${t('включить / выключить режим')}</span>
    </div>
    <p class="note">${t('Резкость сравнивается с лучшими кадрами той же серии, по цели одного уровня (глаз с глазом). «Глаза закрыты» и «смаз» — предварительно: пороги уточнятся по разметке.')}</p>
    <div class="buttons"><button class="btn primary" value="cancel">${t('Понятно')}</button></div>`, () => true);
  form.querySelector('input[name=dev]').addEventListener('change', (e) => devMode.set(e.target.checked));
}

export const routes = {
  library: () => '#/',
  shoot: (s) => `#/s/${encodeURIComponent(s)}`,
  review: (s, p) => `#/s/${encodeURIComponent(s)}/review/${encodeURIComponent(p)}`,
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
