// Исправление резкости нейросетью в просмотре кадра (docs/RESTORE.md): раздел панели
// «Сведения» и слой над снимком. Где исправить — одним щелчком: главная цель, лицо, объект,
// весь кадр или «указать на снимке» (щелчок ставит область, колесо с Alt и [ ] — её размер;
// область можно перетащить). Вид исправления — по находкам анализа (смаз → «Смаз», промах
// фокуса → «Промах фокуса»), можно сменить. Итог — поверх снимка на месте области:
// ползунок «до / после» (тащить; слева — до, справа — после), \ — показать исходник, пока
// держите; сила — смешивание с исходником; «Сохранить копию» — полный кадр новым файлом
// (исходник не меняется). Переход к другому кадру задачу не отменяет: она досчитывается, итог
// ждёт возвращения к кадру, а о готовности сообщает уведомление со ссылкой на кадр.
import { plural } from './core.js';
import { t } from './i18n.js';
import { escapeHtml, events, toast } from './shell.js';

let statusCache = null;
let statusFetched = 0;
const SNAP_MIN = 192; // меньше область — сети мало контекста
const TAG_PAD = 8; // отступ подписей «до / после» от края области и видимой части сцены, px
const ACTIVE = ['queued', 'running'];
const live = new Set(); // открытые инструменты: их задачу показывают они сами

/** Задачи, запущенные на этой странице и ещё не законченные: закончилась та, которой сейчас не
 * видно (перешли к другому кадру или вышли из просмотра), — уведомление со ссылкой на кадр. */
const started = new Map(); // id задачи → { name, href }
let watchTimer = null;

function shownByTool(id) {
  for (const tool of live) if (tool.task?.id === id) return true;
  return false;
}

function finished(task) {
  const known = started.get(task.id);
  if (!known || ACTIVE.includes(task.state)) return;
  started.delete(task.id);
  if (task.state === 'cancelled' || shownByTool(task.id)) return;
  const open = { label: t('Открыть кадр'), run: () => { location.hash = known.href; } };
  if (task.state === 'done') toast(t('Исправление готово: {name}', { name: known.name }), 'ok', 15000, { actions: [open] });
  else toast(`${t('Исправление не удалось: {name}', { name: known.name })}\n${task.error ?? t('ошибка')}`, 'error', 0, { actions: [open] });
}

/** Страховка к событиям для невидимых задач: поток событий мог оборваться. */
function watch() {
  clearTimeout(watchTimer);
  if (!started.size) return;
  watchTimer = setTimeout(async () => {
    for (const id of [...started.keys()]) {
      if (shownByTool(id)) continue;
      try {
        const r = await fetch(`/api/v1/restore/${id}`);
        if (r.ok) finished(await r.json());
        else if (r.status === 404) started.delete(id); // сервер перезапущен — задачи нет
      } catch { /* сервер перезапускают */ }
    }
    watch();
  }, 3000);
}

events.on('restore', (t) => { if (t) finished(t); });

function fetchStatus() {
  if (!statusCache || Date.now() - statusFetched > 60000) {
    statusFetched = Date.now();
    statusCache = fetch('/api/v1/restore').then((r) => (r.ok ? r.json() : null)).catch(() => null).then((data) => {
      if (!data) statusCache = null;
      return data;
    });
  }
  return statusCache;
}

/** Квадрат стороны side вокруг (cx, cy), внутри кадра w × h. */
function square(cx, cy, side, w, h) {
  const s = Math.max(16, Math.min(side, w, h));
  const x0 = Math.round(Math.max(0, Math.min(w - s, cx - s / 2)));
  const y0 = Math.round(Math.max(0, Math.min(h - s, cy - s / 2)));
  return [x0, y0, x0 + s, y0 + s];
}

/** Рамка с запасом k (лицо и объект — с полем), не меньше SNAP_MIN, внутри кадра. */
function grow(box, k, w, h) {
  const [x0, y0, x1, y1] = box;
  const cx = (x0 + x1) / 2;
  const cy = (y0 + y1) / 2;
  const bw = Math.max(SNAP_MIN, (x1 - x0) * k);
  const bh = Math.max(SNAP_MIN, (y1 - y0) * k);
  return [Math.max(0, Math.round(cx - bw / 2)), Math.max(0, Math.round(cy - bh / 2)), Math.min(w, Math.round(cx + bw / 2)), Math.min(h, Math.round(cy + bh / 2))];
}

export class RestoreTool {
  /** loupe — LoupeView: stage (снимок), details (сведения кадра), photo (запись сводки). */
  constructor(loupe) {
    this.loupe = loupe;
    this.status = null;
    this.mode = null;
    this.userMode = false; // выбран руками — подсказка по находкам не перебивает
    this.scale = 1; // «Улучшить детали»: увеличение
    this.chain = null; // «Улучшить детали»: что сначала убрать Restormer
    this.userChain = false;
    this.box = null; // [x0, y0, x1, y1] канонического кадра
    this.side = 1024;
    this.picking = false;
    this.task = null;
    this.split = 0.5;
    this.strength = 1;
    this.peek = false; // \ — исходник, пока держат
    this.overlay = this.buildOverlay();
    this.offView = loupe.stage.onViewChange(() => this.placeTags());
    live.add(this);
    this.off = events.on('restore', (t) => this.onTask(t));
    const refreshStatus = () => fetchStatus().then((s) => {
      if (!this.destroyed) { this.status = s; this.render(); }
    });
    this.offReset = events.on('reset', () => { statusCache = null; refreshStatus(); });
    refreshStatus();
  }

  get photo() { return this.loupe.stage.photo; }

  // ---- кадр сменился ----

  setPhoto() {
    this.requestGeneration = (this.requestGeneration ?? 0) + 1;
    clearTimeout(this.pollTimer);
    // задача прежнего кадра идёт дальше; о готовности скажет уведомление
    this.task = null;
    this.box = null;
    this.picking = false;
    this.userMode = false;
    this.mode = null;
    this.drawOverlay();
    this.resume(this.photo, this.requestGeneration);
  }

  /** Вернулись к кадру: его последняя задача (идёт, готова или с ошибкой) — снова на снимке. */
  async resume(photo, generation) {
    if (!photo) return;
    let tasks = [];
    try {
      const r = await fetch(`/api/v1/photos/${encodeURIComponent(photo.id)}/restore`);
      if (!r.ok) return;
      ({ tasks } = await r.json());
    } catch { return; }
    // пока ждали ответа, кадр сменили или уже выбрали новую область — не перебивать
    if (this.destroyed || generation !== this.requestGeneration || this.photo?.id !== photo.id || this.task || this.box) return;
    const t = tasks.find((x) => x.state !== 'cancelled');
    if (!t) return;
    this.task = t;
    this.box = t.box;
    this.mode = t.mode;
    this.userMode = true;
    this.scale = t.scale ?? 1;
    this.chain = t.chain ?? null;
    this.userChain = true;
    this.render();
    this.drawOverlay();
    this.poll();
  }

  /** Сведения пришли: вид — по находкам. Область сама не ставится: рамка на каждом кадре
   * мешала бы смотреть, а Enter без выбранной области ничего не запускает. */
  setDetails(d) {
    if (!this.userMode) this.mode = this.suggest(d);
    if (!this.userChain) this.chain = this.suggested(d); // смаз в находках — сначала убрать его
    this.render();
  }

  /** Описание вида из состояния сервера. */
  modeInfo(key = this.mode) {
    return this.status?.modes.find((m) => m.key === key) ?? null;
  }

  /** Наибольшая сторона области у нынешнего вида и увеличения. */
  maxSide() {
    const m = this.modeInfo();
    return Math.floor((m?.maxOut ?? this.status?.maxSide ?? 4096) / (m?.scales?.includes(this.scale) ? this.scale : 1));
  }

  /** Вид по находкам анализа; нет подходящей — null (тогда «Промах фокуса» без отметки). */
  suggested(d) {
    const codes = (d?.verdict?.findings ?? []).map((f) => f.code);
    const map = this.status?.suggest ?? {};
    for (const c of codes) if (map[c]) return map[c];
    return null;
  }

  suggest(d) {
    return this.suggested(d) ?? 'defocus';
  }

  /** Быстрый выбор области: главная цель, лица, объекты, весь кадр. */
  areas(d) {
    const p = this.photo;
    if (!p || !d) return [];
    const { w, h } = p;
    const out = [];
    const r = d.main?.region;
    if (r?.type === 'disk') out.push({ key: 'main', label: t('главная цель'), box: square(r.x, r.y, Math.max(SNAP_MIN, r.r * 6), w, h) });
    else if (r?.box) out.push({ key: 'main', label: t('главная цель'), box: grow(r.box, 1.3, w, h) });
    (d.faces ?? []).slice(0, 4).forEach((f, k) => out.push({ key: `face${k}`, label: t('лицо {n}', { n: k + 1 }), box: grow(f.box, 1.7, w, h) }));
    (d.subjects ?? []).slice(0, 3).forEach((s) => out.push({ key: `subject${s.index}`, label: `${s.label} #${s.index}`, box: grow(s.box, 1.1, w, h) }));
    const max = this.maxSide();
    if (w <= max && h <= max) out.push({ key: 'all', label: t('весь кадр'), box: [0, 0, w, h] });
    return out;
  }

  // ---- раздел панели ----

  /** Раздел в панели: место — заглушка [data-restore] (панель перерисовывается целиком). */
  mount(panel) {
    this.panel = panel;
    this.render();
  }

  render() {
    if (this.destroyed) return;
    const host = this.panel?.querySelector('[data-restore]');
    if (!host) return;
    host.hidden = false;
    const st = this.status;
    if (!st) { host.innerHTML = `<h3>${t('Исправить резкость')}</h3><div class="muted">${t('загрузка…')}</div>`; return; }
    const modes = st.modes.filter((m) => m.available);
    if (!modes.length) {
      // без моделей раздел не занимает панель каждого кадра: как подключить — на странице «Сервер»
      host.innerHTML = '';
      host.hidden = true;
      return;
    }
    if (!modes.some((m) => m.key === this.mode)) this.mode = modes[0].key;
    const suggested = this.suggested(this.loupe.details);
    const d = this.loupe.details;
    const task = this.task;
    const busy = task && ['queued', 'running'].includes(task.state);
    const box = this.box;
    const tiles = box ? this.tilesFor(box) : 0;
    const areas = this.areas(d);
    const max = this.maxSide();
    const info = this.modeInfo();
    const enhance = (info?.scales?.length ?? 0) > 1;
    const chainTitle = (k) => st.modes.find((m) => m.key === k)?.title ?? k;
    const device = task?.device ? ` · ${task.device.startsWith('cuda') ? t('видеокарта') : t('процессор')}` : '';
    host.innerHTML = `
      <h3>${t('Исправить резкость')} <span class="faint">· ${t('нейросеть')}</span></h3>
      <div class="seg rx-modes" role="group" aria-label="${t('Что исправить')}">${st.modes.map((m) => `<button type="button" data-rx-mode="${m.key}" aria-pressed="${m.key === this.mode}" ${m.available ? '' : 'disabled'} title="${escapeHtml(m.available ? m.hint : t('{hint} — недоступно: {why}', { hint: m.hint, why: m.why }))}">${escapeHtml(m.title)}${m.key === suggested ? ` <span class="rx-tip">${t('по находкам')}</span>` : ''}</button>`).join('')}</div>
      <div class="rx-areas">${areas.map((a) => `<button type="button" class="btn" data-rx-area="${a.key}">${escapeHtml(a.label)}</button>`).join('')}
        <button type="button" class="btn${this.picking ? ' on' : ''}" data-rx="pick" title="${t('Щёлкнуть по месту, которое должно стать резким; колесо с Alt и [ ] — размер')}">✛ ${t('указать на снимке')}</button></div>
      ${enhance ? `
      <div class="rx-enhance">
        <span class="seg" role="group" aria-label="${t('Увеличение')}">${info.scales.map((k) => `<button type="button" data-rx-scale="${k}" aria-pressed="${k === this.scale}" title="${k === 1 ? t('без увеличения — вклеить в кадр') : t('итог в {k} раза больше, отдельным файлом; область — до {px} px', { k, px: Math.floor(info.maxOut / k) })}">×${k}</button>`).join('')}</span>
        <label>${t('сначала убрать')} <select data-rx="chain"><option value="">${t('ничего')}</option>${info.chains.map((k) => `<option value="${k}" ${k === this.chain ? 'selected' : ''} ${st.modes.find((m) => m.key === k)?.available ? '' : 'disabled'}>${escapeHtml(chainTitle(k))}</option>`).join('')}</select></label>
      </div>
      <div class="warn rx-generative">${t('Детали дорисовывает нейросеть (OSEDiff): лица, глаза и мелкий текст могут измениться — для печати и показа, а не для решения «резкий ли кадр».')}</div>` : ''}
      <label class="rx-size">${t('Область')} <input type="range" min="128" max="${max}" step="32" value="${Math.min(max, box ? Math.max(box[2] - box[0], box[3] - box[1]) : this.side)}" data-rx="side"> <output>${box ? `${box[2] - box[0]}×${box[3] - box[1]} px` : '—'}</output></label>
      <div class="rx-actions">
        ${busy
          ? `<button type="button" class="btn" data-rx="cancel">${t('Отмена')}</button>`
          : `<button type="button" class="btn primary" data-rx="run" ${box ? '' : 'disabled'}>${t('Исправить')} <kbd>Enter</kbd></button>`}
        <span class="muted rx-plan">${box ? `${plural(tiles, 'плитка', 'плитки', 'плиток')}${device}` : t('выберите область')}</span>
      </div>
      <div class="rx-progress" ${busy ? '' : 'hidden'}><i style="width:${task?.total ? Math.round((100 * task.done) / task.total) : 0}%"></i><span class="muted"></span></div>
      ${task?.state === 'error' ? `<div class="errors">${escapeHtml(task.error ?? t('ошибка'))}</div>` : ''}
      ${task?.state === 'done' ? `
        <label class="rx-strength">${t('Сила')} <input type="range" min="0" max="100" step="5" value="${Math.round(this.strength * 100)}" data-rx="strength"> <output>${Math.round(this.strength * 100)} %</output></label>
        <div class="rx-actions">
          <button type="button" class="btn" data-rx="zoom" title="${t('Область — во весь экран')}">${t('приблизить')}</button>
          <button type="button" class="btn" data-rx="split" title="${t('Ползунок «до / после» — посередине')}">${t('до / после')}</button>
          <button type="button" class="btn primary" data-rx="save">${task.scale > 1 ? t('Сохранить область ×{k}', { k: task.scale }) : t('Сохранить копию')}</button>
        </div>
        ${task.prompt ? `<div class="muted rx-prompt" title="${t('Теги, по которым нейросеть дорисовывала детали')}">${t('теги: {tags}', { tags: escapeHtml(task.prompt.replace(/[ ,]+$/, '')) })}</div>` : ''}
        ${(task.saved ?? []).map((f) => `<div class="rx-saved">${t('сохранено:')} <a href="/api/v1/restore/files/${encodeURIComponent(f)}" download="${escapeHtml(f)}">${escapeHtml(f)}</a></div>`).join('')}` : ''}
      <p class="note">${t('Сеть дорисовывает детали по выученному, а не возвращает утраченное — смотрите итог при 100 % (ползунок на снимке, {key} — исходник, пока держите). Исходник не меняется: сохраняется копия. Лучше всего — смаз и шевелёнка; лёгкая мягкость почти не меняется.', { key: '<kbd>\\</kbd>' })}</p>`;
    this.updateProgress();
  }

  tilesFor(box) {
    const tile = this.status?.tile ?? 512;
    const along = (n, overlap) => {
      const len = Math.max(tile, n);
      if (len <= tile) return 1;
      return Math.ceil((len - tile) / (tile - overlap)) + 1;
    };
    const count = (w, h, overlap) => along(w, overlap) * along(h, overlap);
    const info = this.modeInfo();
    const scale = info?.scales?.includes(this.scale) ? this.scale : 1;
    const w = box[2] - box[0] + 64; // поле контекста 32 px с двух сторон
    const h = box[3] - box[1] + 64;
    let n = count(w * scale, h * scale, info?.overlap ?? 48);
    if ((info?.chains?.length ?? 0) > 0 && this.chain) n += count(w, h, this.modeInfo(this.chain)?.overlap ?? 48);
    return n;
  }

  updateProgress() {
    const bar = this.panel?.querySelector('.rx-progress');
    const task = this.task;
    if (!bar || !task) return;
    bar.hidden = !['queued', 'running'].includes(task.state);
    bar.querySelector('i').style.width = `${task.total ? Math.round((100 * task.done) / task.total) : 0}%`;
    const eta = task.eta != null ? ` · ${t('ещё ≈ {s} с', { s: Math.max(1, Math.round(task.eta)) })}` : '';
    bar.querySelector('span').textContent = task.state === 'queued' ? t('в очереди…') : `${t('{n} из {total}', { n: task.done, total: task.total })}${eta}`;
  }

  /** Щелчки раздела (делегирование: панель перерисовывается). */
  onPanelClick(e) {
    const b = e.target.closest('[data-rx], [data-rx-mode], [data-rx-area], [data-rx-scale]');
    if (!b || !b.closest('[data-restore]')) return false;
    if (b.dataset.rxMode) {
      this.mode = b.dataset.rxMode;
      this.userMode = true;
      this.fitBox();
      this.render();
      return true;
    }
    if (b.dataset.rxScale) {
      this.scale = Number(b.dataset.rxScale);
      this.fitBox();
      this.render();
      return true;
    }
    if (b.dataset.rxArea) {
      const a = this.areas(this.loupe.details).find((x) => x.key === b.dataset.rxArea);
      if (a) { this.box = a.box; this.picking = false; this.clearResult(); this.drawOverlay(); this.render(); this.zoomToBox(); }
      return true;
    }
    switch (b.dataset.rx) {
      case 'pick': this.picking = !this.picking; this.drawOverlay(); this.render(); return true;
      case 'run': this.run(); return true;
      case 'cancel': this.cancel(); return true;
      case 'zoom': this.zoomToBox(); return true;
      case 'split': this.split = 0.5; this.peek = false; this.drawOverlay(); return true;
      case 'save': this.save(); return true;
      default: return false;
    }
  }

  /** Область больше предела нынешнего вида и увеличения — ужать вокруг её середины. */
  fitBox() {
    const p = this.photo;
    if (!p || !this.box) return;
    const max = this.maxSide();
    const [x0, y0, x1, y1] = this.box;
    if (x1 - x0 <= max && y1 - y0 <= max) return;
    const cx = (x0 + x1) / 2;
    const cy = (y0 + y1) / 2;
    const w = Math.min(max, x1 - x0);
    const h = Math.min(max, y1 - y0);
    const nx = Math.round(Math.max(0, Math.min(p.w - w, cx - w / 2)));
    const ny = Math.round(Math.max(0, Math.min(p.h - h, cy - h / 2)));
    this.box = [nx, ny, nx + w, ny + h];
    this.clearResult();
    this.drawOverlay();
  }

  onPanelInput(e) {
    const el = e.target;
    if (!el.closest?.('[data-restore]')) return;
    if (el.dataset.rx === 'chain') {
      this.chain = el.value || null;
      this.userChain = true;
      this.panel.querySelector('.rx-plan').textContent = this.box ? plural(this.tilesFor(this.box), 'плитка', 'плитки', 'плиток') : '';
      return;
    }
    if (el.dataset.rx === 'side') {
      const side = Number(el.value);
      this.side = side;
      const p = this.photo;
      if (p && this.box) {
        const cx = (this.box[0] + this.box[2]) / 2;
        const cy = (this.box[1] + this.box[3]) / 2;
        this.box = square(cx, cy, side, p.w, p.h);
        this.clearResult();
      }
      el.nextElementSibling.textContent = this.box ? `${this.box[2] - this.box[0]}×${this.box[3] - this.box[1]} px` : '—';
      this.panel.querySelector('.rx-plan').textContent = this.box ? plural(this.tilesFor(this.box), 'плитка', 'плитки', 'плиток') : '';
      this.drawOverlay();
    }
    if (el.dataset.rx === 'strength') {
      this.strength = Number(el.value) / 100;
      el.nextElementSibling.textContent = `${el.value} %`;
      this.drawOverlay();
    }
  }

  // ---- задача ----

  async run() {
    const p = this.photo;
    if (!p || !this.box || !this.mode) return;
    this.clearResult();
    const generation = this.requestGeneration = (this.requestGeneration ?? 0) + 1;
    try {
      const r = await fetch(`/api/v1/photos/${encodeURIComponent(p.id)}/restore`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', 'X-PhotoRanker': '1' },
        body: JSON.stringify({
          mode: this.mode,
          box: this.box,
          ...((this.modeInfo()?.scales?.length ?? 0) > 1 ? { scale: this.scale, chain: this.chain || null } : {}),
        }),
      });
      const data = await r.json();
      if (!r.ok) throw new Error(data.error ?? data.detail ?? t('ошибка {status}', { status: r.status }));
      started.set(data.id, { name: String(this.loupe.path ?? p.id).split('/').pop(), href: location.hash });
      watch();
      if (this.destroyed || generation !== this.requestGeneration || this.photo?.id !== p.id) return;
      this.task = data;
      this.picking = false;
      this.render();
      this.drawOverlay();
      this.poll();
    } catch (e) {
      toast(t('Исправление: {error}', { error: e.message }), 'error');
    }
  }

  /** Страховка к событиям: опрос, пока задача идёт (поток событий мог оборваться). */
  poll() {
    clearTimeout(this.pollTimer);
    if (this.destroyed) return;
    const t = this.task;
    if (!t || !['queued', 'running'].includes(t.state)) return;
    this.pollTimer = setTimeout(async () => {
      try {
        const r = await fetch(`/api/v1/restore/${t.id}`);
        if (r.ok) this.onTask(await r.json());
      } catch { /* сервер перезапускают */ }
      this.poll();
    }, 1500);
  }

  onTask(t) {
    if (this.destroyed || !t || !this.task || t.id !== this.task.id) return;
    const was = this.task.state;
    this.task = t;
    if (t.state !== was || t.state === 'done') {
      this.render();
      this.drawOverlay();
      if (t.state === 'done' && was !== 'done') this.zoomToBox(true);
    } else {
      this.updateProgress();
    }
    if (['queued', 'running'].includes(t.state)) this.poll();
  }

  async cancel() {
    if (!this.task) return;
    await fetch(`/api/v1/restore/${this.task.id}`, { method: 'DELETE', headers: { 'X-PhotoRanker': '1' } }).catch(() => {});
  }

  async save() {
    const task = this.task;
    if (!task || task.state !== 'done') return;
    try {
      const r = await fetch(`/api/v1/restore/${task.id}/save`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', 'X-PhotoRanker': '1' },
        body: JSON.stringify({ strength: this.strength }),
      });
      const data = await r.json();
      if (!r.ok) throw new Error(data.error ?? data.detail ?? t('ошибка {status}', { status: r.status }));
      task.saved = [...(task.saved ?? []), data.file];
      this.render();
      const a = Object.assign(document.createElement('a'), { href: data.url, download: data.file });
      document.body.append(a);
      a.click();
      a.remove();
      toast(t('Копия сохранена: {file}', { file: data.file }), 'ok');
    } catch (e) {
      toast(t('Сохранение: {error}', { error: e.message }), 'error');
    }
  }

  clearResult() {
    if (this.task?.state === 'done' || this.task?.state === 'error' || this.task?.state === 'cancelled') this.task = null;
  }

  // ---- слой над снимком ----

  buildOverlay() {
    const box = Object.assign(document.createElement('div'), { className: 'rx-box', hidden: true });
    box.innerHTML = `<img class="rx-after" alt="" draggable="false">
      <span class="rx-split" title="${t('Тащить: слева — до, справа — после')}"><i></i></span>
      <span class="rx-tag rx-tag-before">${t('До')}</span><span class="rx-tag rx-tag-after">${t('После')}</span>
      <span class="rx-tag rx-hint"></span>`;
    this.loupe.stage.canvas.append(box);
    // перетаскивание: рамка — двигает область (пока результата нет), ручка — ползунок
    let drag = null;
    box.addEventListener('pointerdown', (e) => {
      if (e.button !== 0) return;
      e.stopPropagation();
      const split = e.target.closest('.rx-split');
      if (!split && this.task?.state === 'done') return; // на итоге рамку не таскаем
      drag = { split: Boolean(split), x: e.clientX, y: e.clientY, box: [...this.box] };
      try { box.setPointerCapture(e.pointerId); } catch { /* уже отпущен */ }
    });
    box.addEventListener('pointermove', (e) => {
      if (!drag) return;
      e.stopPropagation();
      const s = this.loupe.stage.view.s;
      if (drag.split) {
        const r = box.getBoundingClientRect();
        this.split = Math.min(1, Math.max(0, (e.clientX - r.left) / r.width));
        this.drawOverlay();
        return;
      }
      const p = this.photo;
      const dx = (e.clientX - drag.x) / s;
      const dy = (e.clientY - drag.y) / s;
      const [x0, y0, x1, y1] = drag.box;
      const bw = x1 - x0;
      const bh = y1 - y0;
      const nx = Math.round(Math.max(0, Math.min(p.w - bw, x0 + dx)));
      const ny = Math.round(Math.max(0, Math.min(p.h - bh, y0 + dy)));
      this.box = [nx, ny, nx + bw, ny + bh];
      this.drawOverlay();
    });
    const up = (e) => { if (drag) { e.stopPropagation(); drag = null; } };
    box.addEventListener('pointerup', up);
    box.addEventListener('pointercancel', up);
    box.addEventListener('click', (e) => e.stopPropagation());
    return box;
  }

  drawOverlay() {
    const el = this.overlay;
    const p = this.photo;
    this.loupe.stage.el.classList.toggle('rx-picking', this.picking);
    if (!p || !this.box) { el.hidden = true; return; }
    const [x0, y0, x1, y1] = this.box;
    Object.assign(el.style, { left: `${(100 * x0) / p.w}%`, top: `${(100 * y0) / p.h}%`, width: `${(100 * (x1 - x0)) / p.w}%`, height: `${(100 * (y1 - y0)) / p.h}%` });
    el.hidden = false;
    const task = this.task;
    const done = task?.state === 'done';
    el.classList.toggle('picking', this.picking);
    el.classList.toggle('busy', Boolean(task && ['queued', 'running'].includes(task.state)));
    el.classList.toggle('done', done);
    const img = el.querySelector('.rx-after');
    if (done) {
      const url = `/api/v1/restore/${task.id}/after.jpg`;
      if (img.dataset.src !== url) { img.dataset.src = url; img.src = url; }
      img.hidden = this.peek;
      img.style.opacity = String(this.strength);
      img.style.clipPath = `inset(0 0 0 ${this.split * 100}%)`; // слева — до, справа — после
      el.querySelector('.rx-split').style.left = `${this.split * 100}%`;
    } else {
      img.hidden = true;
      img.removeAttribute('src');
      delete img.dataset.src;
    }
    el.querySelector('.rx-split').hidden = !done;
    el.querySelector('.rx-hint').textContent = done ? '' : this.picking ? t('щёлкните, где должно быть резко') : '';
    this.placeTags();
  }

  /** Подписи «До» и «После» — внутри своих половин и в видимой части сцены: область у края
   * кадра или приближенная не уносит их за край. Половина уже подписи — подпись скрыта; пока
   * держат \, вся область — «До». */
  placeTags() {
    const el = this.overlay;
    const st = this.loupe.stage;
    if (el.hidden || !st.view || !this.box || !this.photo) return;
    const done = this.task?.state === 'done';
    const { s, x, y } = st.view;
    const [x0, y0, x1, y1] = this.box;
    const left = x + x0 * s;
    const top = y + y0 * s;
    const width = (x1 - x0) * s;
    // видимая часть области (её координаты, px): сцена без полосы под панелью снизу
    const vis = {
      l: Math.max(0, -left), r: Math.min(width, st.el.clientWidth - left),
      t: Math.max(0, -top), b: Math.min((y1 - y0) * s, st.el.clientHeight - st.insets.bottom - top),
    };
    // значок масштаба в углу сцены — не под подписью: её правый край левее его
    const badge = st.badge.getBoundingClientRect();
    const scene = st.el.getBoundingClientRect();
    const tagTopOnStage = top + vis.t + TAG_PAD;
    if (badge.width && tagTopOnStage < badge.bottom - scene.top + TAG_PAD) vis.r = Math.min(vis.r, badge.left - scene.left - left - TAG_PAD);
    const cut = this.peek ? vis.r : Math.min(vis.r, Math.max(vis.l, width * this.split));
    const spans = {
      'rx-tag-before': done ? [vis.l, cut] : null,
      'rx-tag-after': done && !this.peek ? [cut, vis.r] : null,
      'rx-hint': el.querySelector('.rx-hint').textContent ? [vis.l, vis.r] : null,
    };
    for (const [cls, span] of Object.entries(spans)) {
      const tag = el.querySelector(`.${cls}`);
      tag.hidden = !span;
      if (!span) continue;
      const w = tag.offsetWidth;
      const h = tag.offsetHeight;
      if (span[1] - span[0] < w + 2 * TAG_PAD || vis.b - vis.t < h + 2 * TAG_PAD) { tag.hidden = true; continue; }
      tag.style.left = `${cls === 'rx-tag-after' ? span[1] - TAG_PAD - w : span[0] + TAG_PAD}px`;
      tag.style.top = `${vis.t + TAG_PAD}px`;
    }
    // ручка ползунка — посередине видимой части по высоте
    el.querySelector('.rx-split').style.setProperty('--rx-knob', `${(vis.t + vis.b) / 2}px`);
  }

  /** Приблизить к области (после итога — к 100 %, если область помещается). */
  zoomToBox(hundred = false) {
    const st = this.loupe.stage;
    if (!this.box || !st.view) return;
    const [x0, y0, x1, y1] = this.box;
    const d = st.dims;
    const fit = Math.min(d.W / ((x1 - x0) * 1.15), d.H / ((y1 - y0) * 1.15));
    const s = hundred ? Math.min(fit, st.s100) : Math.min(fit, st.s100 * 2);
    st.setView({ s, x: d.W / 2 - ((x0 + x1) / 2) * s, y: d.H / 2 - ((y0 + y1) / 2) * s }, true);
  }

  // ---- ввод на снимке ----

  /** Щелчок по снимку (координаты кадра); true — обработан (не масштаб). */
  onStageClick(ix, iy) {
    if (!this.picking) return false;
    const p = this.photo;
    const side = this.box ? Math.max(this.box[2] - this.box[0], this.box[3] - this.box[1]) : this.side;
    this.box = square(ix, iy, side, p.w, p.h);
    this.picking = false;
    this.clearResult();
    this.drawOverlay();
    this.render();
    return true;
  }

  /** Колесо с Alt в выборе области — размер; true — обработано. */
  onStageWheel(e) {
    if (!(this.picking || this.box) || !e.altKey) return false;
    this.resize(e.deltaY < 0 ? 1.15 : 1 / 1.15);
    return true;
  }

  resize(k) {
    const p = this.photo;
    if (!p || !this.box) return;
    const max = this.maxSide();
    const side = Math.max(128, Math.min(max, Math.round(Math.max(this.box[2] - this.box[0], this.box[3] - this.box[1]) * k)));
    this.side = side;
    this.box = square((this.box[0] + this.box[2]) / 2, (this.box[1] + this.box[3]) / 2, side, p.w, p.h);
    this.clearResult();
    this.drawOverlay();
    this.render();
  }

  /** Клавиши: Enter — исправить, [ ] — размер, \ — исходник, пока держат, Esc — выйти из
   * выбора. true — обработана. */
  onKey(e) {
    if (e.ctrlKey || e.metaKey) return false;
    if (e.code === 'Backslash' && this.task?.state === 'done') {
      e.preventDefault();
      if (!this.peek) { this.peek = true; this.drawOverlay(); }
      return true;
    }
    if (e.code === 'Enter' && this.box && !(this.task && ['queued', 'running'].includes(this.task.state))) {
      e.preventDefault();
      this.run();
      return true;
    }
    if ((e.code === 'BracketLeft' || e.code === 'BracketRight') && this.box) {
      e.preventDefault();
      this.resize(e.code === 'BracketRight' ? 1.15 : 1 / 1.15);
      return true;
    }
    if (e.code === 'Escape' && this.picking) {
      this.picking = false;
      this.drawOverlay();
      this.render();
      return true;
    }
    return false;
  }

  onKeyUp(e) {
    if (e.code === 'Backslash' && this.peek) { this.peek = false; this.drawOverlay(); }
  }

  destroy() {
    this.destroyed = true;
    live.delete(this);
    this.requestGeneration = (this.requestGeneration ?? 0) + 1;
    this.offView?.();
    this.off?.();
    this.offReset?.();
    clearTimeout(this.pollTimer);
    this.overlay.remove();
  }
}
