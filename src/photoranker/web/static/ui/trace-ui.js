// Журнал решений — режим разработчика (docs/SERVER.md, раздел 11; ANDROID.md, 5в): как
// система выбирала кадр и что происходит со съёмкой сейчас. Система ведёт себя как агент:
// наблюдатели (нейросети, измерения) видят кадр, судья решает и объясняет, в спорной серии
// сам не решает и зовёт консультанта, ответ консультанта проверяется, последнее слово —
// за человеком. Панель кадра (TracePanel) и журнал съёмки (JournalPanel) берут это с
// сервера и обновляются по событиям: идёт анализ — шаги заполняются на глазах.
import { api } from './api.js';
import { formatNumber } from './core.js';
import { icon } from './icons.js';
import { locale, t } from './i18n.js';
import { devMode, escapeHtml, events, prefs } from './shell.js';

const KIND_ICON = { model: 'eye', measure: 'focus', rule: 'layers', judge: 'scale', consultant: 'chat', human: 'person', system: 'server' };
const STATUS_TEXT = {
  ok: t('готово'), error: t('ошибка'), pending: t('ещё не было'), blocked: t('не может: вход с ошибкой'),
  skipped: t('не нужен'), waiting: t('ждёт'), running: t('идёт сейчас'),
};
const STAGE_TITLE = {
  perception: t('Наблюдатели: что увидели'),
  series: t('Серия: с какими кадрами сравнивать'),
  judge: t('Судья: решение и причина'),
  doubt: t('Сомнение'),
  consultant: t('Консультант: выбор по смыслу'),
  human: t('Человек'),
  final: t('Итог'),
};
// виды заданий — как в server/trace.py JOB_RU: события `job` приходят без подписи
const JOB_TEXT = {
  ingest: t('импорт'), analyze: t('анализ'), assess: t('пересчёт оценки'), refine: t('вопрос консультанту'),
  groups: t('группы'), atlas: t('Атлас'), export: t('экспорт'), gc: t('очистка'),
};
const CYCLE = [
  ['perception', t('Видят'), 'eye'],
  ['judge', t('Решает'), 'scale'],
  ['doubt', t('Сомневается'), 'help'],
  ['consultant', t('Спрашивает'), 'chat'],
  ['human', t('Человек'), 'person'],
];

function seconds(s) {
  if (s == null) return '';
  return s < 1 ? t('{n} мс', { n: Math.round(s * 1000) }) : t('{n} с', { n: formatNumber(s, 1) });
}

function clock(iso) {
  if (!iso) return '';
  const d = new Date(iso);
  return Number.isNaN(d.getTime()) ? '' : d.toLocaleTimeString(locale, { hour: '2-digit', minute: '2-digit', second: '2-digit', hour12: false });
}

function jobsLine(list) {
  if (!list?.length) return '';
  return list.map((j) => {
    const pct = j.total ? Math.round((100 * j.done) / j.total) : null;
    const bar = pct == null ? '<span class="trace-bar indeterminate"><i></i></span>' : `<span class="trace-bar"><i style="width:${pct}%"></i></span>`;
    return `<div class="trace-now"><span class="trace-pulse"></span><div><b>${escapeHtml(j.kindText)}</b>${j.state === 'queued' ? ` — ${t('в очереди')}` : ''}${j.message ? `: ${escapeHtml(j.message)}` : ''}${j.total ? ` · ${j.done}/${j.total}` : ''}${bar}</div></div>`;
  }).join('');
}

/** Шаги в строку статуса цикла: какие звенья агента уже сработали для этого кадра. */
function cycleHtml(steps) {
  const by = new Map();
  for (const s of steps) {
    const key = s.stage === 'series' ? 'perception' : s.stage === 'final' ? 'human' : s.stage;
    const prev = by.get(key);
    const rank = { error: 5, running: 4, ok: 3, waiting: 2, pending: 1, blocked: 1, skipped: 0 };
    if (!prev || (rank[s.status] ?? 0) > (rank[prev] ?? 0)) by.set(key, s.status);
  }
  return `<div class="trace-cycle" aria-label="${t('Цикл решения')}">${CYCLE.map(([key, title, ic], i) => {
    const st = by.get(key) ?? 'pending';
    return `${i ? '<span class="trace-arrow">→</span>' : ''}<span class="trace-node ${st}" title="${escapeHtml(STATUS_TEXT[st] ?? st)}">${icon(ic)}<span>${title}</span></span>`;
  }).join('')}</div>`;
}

function stepHtml(s, fresh) {
  const meta = [s.kindText, seconds(s.seconds), s.device].filter(Boolean).join(' · ');
  const details = s.details?.length ? `<ul>${s.details.map((d) => `<li>${escapeHtml(d)}</li>`).join('')}</ul>` : '';
  return `<li class="trace-step ${s.status} kind-${s.kind}${fresh ? ' fresh' : ''}" data-step="${escapeHtml(s.id)}">
    <span class="trace-dot" title="${escapeHtml(STATUS_TEXT[s.status] ?? s.status)}">${icon(KIND_ICON[s.kind] ?? 'image')}</span>
    <div class="trace-body">
      <div class="trace-head"><b title="${escapeHtml(s.what)}">${escapeHtml(s.actor)}</b><span class="trace-meta">${escapeHtml(meta)}</span></div>
      <div class="trace-summary">${escapeHtml(s.summary)}</div>
      ${details ? `<details class="trace-more"><summary>${t('подробнее')}</summary>${details}</details>` : ''}
    </div></li>`;
}

// ---- панель кадра ----

export class TracePanel {
  /** host — куда встать (поверх сцены просмотра); onOpen(photoId) — открыть кадр серии. */
  constructor(host, { onOpen } = {}) {
    this.el = Object.assign(document.createElement('aside'), { className: 'trace-panel' });
    this.el.setAttribute('aria-label', t('Как решала система'));
    this.el.hidden = !(devMode.on() && prefs.get('tracePanel') !== false);
    host.append(this.el);
    this.onOpen = onOpen;
    this.shoot = null;
    this.photo = null;
    this.data = null;
    this.seen = new Map(); // шаг → статус: что изменилось с прошлого показа — подсветить
    this.token = 0;
    this.timer = null;
    this.el.addEventListener('click', (e) => {
      const b = e.target.closest('[data-open]');
      if (b) this.onOpen?.(b.dataset.open);
      if (e.target.closest('[data-close]')) this.toggle(false);
      // свернуть или раскрыть наблюдателей — выбор запоминается (до щелчка details ещё в прежнем виде)
      const group = e.target.closest('.stage-perception > summary')?.parentElement;
      if (group) prefs.set('traceObservers', !group.open);
    });
    for (const type of ['pointerdown', 'wheel', 'dblclick']) this.el.addEventListener(type, (e) => e.stopPropagation());
    this.offs = [
      events.on('revision', (d) => { if (d?.shoot_id === this.shoot) this.soon(); }),
      events.on('job', (j) => { if (j?.shoot_id === this.shoot) this.soon(250); }),
      events.on('reset', () => this.soon()),
      devMode.onChange((on) => { this.el.hidden = !(on && prefs.get('tracePanel') !== false); if (on) this.load(); }),
    ];
  }

  destroy() {
    for (const off of this.offs) off();
    clearTimeout(this.timer);
    this.el.remove();
  }

  toggle(force) {
    if (!devMode.on()) { devMode.set(true); }
    const show = force ?? this.el.hidden;
    this.el.hidden = !show;
    prefs.set('tracePanel', show);
    if (show) this.load();
  }

  show(shoot, photoId) {
    if (this.shoot === shoot && this.photo === photoId) return;
    this.shoot = shoot;
    this.photo = photoId;
    this.data = null;
    this.seen.clear();
    this.render();
    this.load();
  }

  soon(ms = 600) {
    if (this.el.hidden || this.timer) return;
    this.timer = setTimeout(() => { this.timer = null; this.load(); }, ms);
  }

  async load() {
    if (this.el.hidden || !this.shoot || !this.photo) return;
    const token = ++this.token;
    try {
      const data = await api.trace(this.shoot, this.photo);
      if (token !== this.token) return;
      this.data = data;
      this.render();
    } catch (e) {
      if (token === this.token) { this.data = { error: e.message }; this.render(); }
    }
  }

  render() {
    const d = this.data;
    const head = `<header><span class="trace-title">${icon('trace')}${t('Как решала система')}</span><span class="trace-dev">${t('разработчик')}</span>
      <button type="button" class="icon-btn" data-close title="${t('Скрыть (J)')}" aria-label="${t('Скрыть')}">${icon('close')}</button></header>`;
    if (!d) { this.el.innerHTML = `${head}<p class="muted">${t('загружаю…')}</p>`; return; }
    if (d.error) { this.el.innerHTML = `${head}<p class="muted">${escapeHtml(d.error)}</p>`; return; }
    const groups = new Map();
    for (const s of d.steps) {
      if (!groups.has(s.stage)) groups.set(s.stage, []);
      groups.get(s.stage).push(s);
    }
    const fresh = (s) => {
      const before = this.seen.get(s.id);
      return before !== undefined && before !== s.status && s.status === 'ok';
    };
    let body = '';
    for (const [stage, list] of groups) {
      const steps = `<ol>${list.map((s) => stepHtml(s, fresh(s))).join('')}</ol>`;
      if (stage === 'perception') {
        // наблюдателей много: всё готово — свёрнуты в строку, идёт анализ или ошибка — раскрыты
        const ok = list.filter((s) => s.status === 'ok').length;
        const busy = list.some((s) => !['ok', 'skipped'].includes(s.status));
        const open = prefs.get('traceObservers') ?? busy;
        const total = list.reduce((sum, s) => sum + (s.seconds ?? 0), 0);
        const devices = [...new Set(list.map((s) => s.device).filter(Boolean))].join(', ');
        const brief = [t('{n} из {total}', { n: ok, total: list.length }), total ? seconds(total) : '', devices].filter(Boolean).join(' · ');
        body += `<details class="trace-group stage-perception" ${open ? 'open' : ''}><summary><h4>${escapeHtml(STAGE_TITLE[stage])}<span class="trace-count">${escapeHtml(brief)}</span></h4></summary>${steps}</details>`;
        continue;
      }
      body += `<section class="trace-group stage-${stage}"><h4>${escapeHtml(STAGE_TITLE[stage] ?? stage)}</h4>${steps}`;
      if (stage === 'judge' && d.series?.length > 1) {
        const place = (m) => (m.score != null ? t('{name}: место {rank}, балл {score}', { name: m.name, rank: m.rank, score: m.score }) : t('{name}: место {rank}', { name: m.name, rank: m.rank }));
        body += `<div class="trace-series">${d.series.map((m) => `<button type="button" class="${m.self ? 'self' : ''} v-${m.value}" data-open="${escapeHtml(m.id)}" title="${escapeHtml(place(m))}">
          <img alt="" loading="lazy" src="${api.previewUrl(m.id, 128)}"><span>${m.rank}</span></button>`).join('')}</div>`;
      }
      body += '</section>';
    }
    for (const s of d.steps) this.seen.set(s.id, s.status);
    // перерисовка по событиям не сбрасывает прокрутку и раскрытые «подробнее»
    const scroll = this.el.querySelector('.trace-scroll')?.scrollTop ?? 0;
    const more = new Set([...this.el.querySelectorAll('.trace-more[open]')].map((x) => x.closest('.trace-step')?.dataset.step));
    this.el.innerHTML = `${head}<div class="trace-name">${escapeHtml(d.name)}</div>${cycleHtml(d.steps)}${jobsLine(d.jobs)}<div class="trace-scroll">${body}</div>`;
    for (const x of this.el.querySelectorAll('.trace-more')) if (more.has(x.closest('.trace-step')?.dataset.step)) x.open = true;
    const box = this.el.querySelector('.trace-scroll');
    if (box) box.scrollTop = scroll;
  }
}

// ---- журнал съёмки ----

export class JournalPanel {
  constructor(host, shootId, { onOpen } = {}) {
    this.shoot = shootId;
    this.onOpen = onOpen;
    this.el = Object.assign(document.createElement('aside'), { className: 'journal-panel' });
    this.el.setAttribute('aria-label', t('Журнал решений съёмки'));
    this.el.hidden = !(devMode.on() && prefs.get('journalPanel'));
    this.host = host;
    host.append(this.el);
    this.syncHost();
    this.data = null;
    this.live = []; // ход заданий со страницы, пока сервер не записал итог: [{at, text}]
    this.lastMessage = new Map();
    this.timer = null;
    this.token = 0;
    this.el.addEventListener('click', (e) => {
      const b = e.target.closest('[data-open]');
      if (b) this.onOpen?.(b.dataset.open);
      if (e.target.closest('[data-close]')) this.toggle(false);
    });
    this.offs = [
      events.on('revision', (d) => { if (d?.shoot_id === this.shoot) this.soon(); }),
      events.on('job', (j) => this.onJob(j)),
      events.on('reset', () => this.soon()),
      devMode.onChange((on) => {
        this.el.hidden = !(on && prefs.get('journalPanel'));
        this.syncHost();
        if (!this.el.hidden) this.load();
      }),
    ];
    if (!this.el.hidden) this.load();
  }

  /** Сетка уступает место журналу: открыт — у неё правое поле. */
  syncHost() { this.host.classList.toggle('journal-open', !this.el.hidden); }

  destroy() {
    for (const off of this.offs) off();
    clearTimeout(this.timer);
    this.host.classList.remove('journal-open');
    this.el.remove();
  }

  toggle(force) {
    if (!devMode.on()) devMode.set(true);
    const show = force ?? this.el.hidden;
    this.el.hidden = !show;
    prefs.set('journalPanel', show);
    this.syncHost();
    if (show) this.load();
  }

  onJob(j) {
    if (!j || j.shoot_id !== this.shoot) return;
    // каждое новое сообщение задания — строкой «сейчас»: вопросы консультанту, этапы анализа
    const key = `${j.id}`;
    const text = `${JOB_TEXT[j.kind] ?? j.kind}${j.message ? `: ${j.message}` : ''}${j.total ? ` · ${j.done}/${j.total}` : ''}`;
    const msg = j.message ?? '';
    if (this.lastMessage.get(key) !== msg) {
      this.lastMessage.set(key, msg);
      this.live.push({ at: new Date().toISOString(), text, kind: j.kind === 'refine' ? 'consultant' : 'system' });
      if (this.live.length > 60) this.live.shift();
      if (!this.el.hidden) this.render();
    }
    if (['done', 'failed', 'cancelled'].includes(j.state)) this.soon(400);
  }

  soon(ms = 800) {
    if (this.el.hidden || this.timer) return;
    this.timer = setTimeout(() => { this.timer = null; this.load(); }, ms);
  }

  async load() {
    if (this.el.hidden) return;
    const token = ++this.token;
    try {
      const data = await api.journal(this.shoot);
      if (token !== this.token) return;
      this.data = data;
      // записанное сервером заменяет живые строки до его времени
      const last = data.entries.at(-1)?.at;
      if (last) this.live = this.live.filter((x) => x.at > last);
      this.render();
    } catch (e) {
      if (token === this.token) { this.data = { error: e.message }; this.render(); }
    }
  }

  render() {
    const d = this.data;
    const head = `<header><span class="trace-title">${icon('trace')}${t('Журнал решений')}</span><span class="trace-dev">${t('разработчик')}</span>
      <button type="button" class="icon-btn" data-close title="${t('Скрыть (J)')}" aria-label="${t('Скрыть')}">${icon('close')}</button></header>`;
    if (!d) { this.el.innerHTML = `${head}<p class="muted">${t('загружаю…')}</p>`; return; }
    if (d.error) { this.el.innerHTML = `${head}<p class="muted">${escapeHtml(d.error)}</p>`; return; }
    const s = d.summary;
    // звенья цикла: видят → собирают серии → решает и сомневается → спрашивает → человек
    const cards = [
      ['eye', s.observers, t('нейросетей'), t('видели {n} из {total} кадров', { n: s.perceived, total: s.photos })],
      ['layers', s.series ?? '—', t('серий'), t('кадры одного момента')],
      ['help', s.disputed, t('сомнений'), t('судья сам не решил')],
      ['chat', `${s.accepted}/${s.consulted}`, t('консультант'), t('принято / спрошено')],
      ['person', s.human, t('человек'), t('решений')],
    ].map(([ic, big, title, small]) => `<div class="journal-card" title="${escapeHtml(`${title}: ${small}`)}">
      <span class="journal-card-top">${icon(ic)}<b>${escapeHtml(big)}</b></span><em>${title}</em><span>${small}</span></div>`).join('');
    const rows = d.entries.map((e) => `<li class="journal-row kind-${e.kind} level-${e.level}">
      <time>${clock(e.at)}</time><span class="journal-actor">${icon(KIND_ICON[e.kind] ?? 'image')}${escapeHtml(e.actor)}</span>
      <span class="journal-text">${escapeHtml(e.text)}${e.photo ? ` <button type="button" class="link-btn" data-open="${escapeHtml(e.photo)}">${t('открыть')}</button>` : ''}
      ${e.details?.length ? `<small>${e.details.map(escapeHtml).join(' · ')}</small>` : ''}</span></li>`).join('');
    const live = this.live.map((x) => `<li class="journal-row live kind-${x.kind}"><time>${clock(x.at)}</time><span class="journal-actor"><span class="trace-pulse"></span>${t('сейчас')}</span><span class="journal-text">${escapeHtml(x.text)}</span></li>`).join('');
    const list = this.el.querySelector('.journal-list');
    const atBottom = !list || list.scrollHeight - list.scrollTop - list.clientHeight < 40;
    this.el.innerHTML = `${head}<div class="journal-cards">${cards}</div>${jobsLine(d.jobs)}<ol class="journal-list">${rows}${live}</ol>`;
    if (atBottom) {
      const fresh = this.el.querySelector('.journal-list');
      fresh.scrollTop = fresh.scrollHeight;
    }
  }
}
