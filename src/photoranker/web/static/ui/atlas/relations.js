// Связи выбранного (docs/ATLAS.md, раздел 5.6): локальный граф кадра или группы на 1–2 шага
// (GET /api/v1/graph/neighbors) — в плавающей панели над сценой, как граф заметок Obsidian.
// Панель не мешает: компактная в углу, крупнее и во весь экран — кнопкой, её можно тащить за
// заголовок, менять размер за угол, свернуть в полоску и закрыть (G, ✕). Внутри — масштаб
// колесом к курсору, сдвиг перетаскиванием, узлы тоже тащатся; кадры — миниатюрами с рамкой
// решения, группы — кругами с подписью; связи — цветом по виду, толщиной по весу; легенда —
// и фильтр видов. Наведение — подсказка и соседи узла ярко; щелчок — выбрать (граф следует за
// выбором, «←» — назад), двойной — открыть кадр или войти в группу.
import { t } from '../i18n.js';
import { plural } from '../core.js';

const KINDS = {
  similar: [t('похож'), '#5aa9ff'],
  duplicate: [t('дубликат'), '#f2545b'],
  time: [t('рядом во времени'), '#d29922'],
  member: [t('состоит в'), '#8b949e'],
  group_similar: [t('похожие группы'), '#a371f7'],
  cooccur: [t('вместе на кадре'), '#3ecf8e'],
  contains: [t('входит в'), '#6e7681'],
};
const GROUP_COLORS = {
  event: '#f5b942', series: '#8b949e', person: '#3ecf8e', place: '#d2a8ff', visual: '#5aa9ff',
  animal: '#79c0ff', manual: '#ffa657', album: '#ffa657',
};
const GROUP_NAMES = {
  event: t('событие'), series: t('серия'), person: t('человек'), place: t('место'), visual: t('тема'),
  animal: t('животное'), manual: t('коллекция'), album: t('альбом'),
};
const DECISION = { best: [t('лучший'), '#3ecf8e'], keep: [t('оставить'), '#5aa9ff'], review: [t('проверить'), '#f5b942'], reject: [t('брак'), '#f2545b'], duplicate: [t('дубликат'), '#a371f7'] };
const SIZES = ['compact', 'large', 'full'];
const PHOTO = 76; // сторона миниатюры кадра, единицы графа
const CENTRE = 150; // выбранного

const esc = (s) => String(s ?? '').replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[c]);

/**
 * Раскладка: центр неподвижен, остальные — сила (отталкивание с учётом размера узлов,
 * пружины связей); детерминированно. nodes: [{ id, r }], edges: [{ a, b, kind, weight }].
 */
export function relationsLayout(nodes, edges, centreId) {
  const at = new Map(nodes.map((n, k) => [n.id, k]));
  const n = nodes.length;
  const x = new Float64Array(n);
  const y = new Float64Array(n);
  // начальные места: группы — ближним кольцом, кадры — дальним, угол — по порядку
  let g = 0; let p = 0;
  const groups = nodes.filter((v) => v.group && v.id !== centreId).length || 1;
  const photos = nodes.filter((v) => !v.group && v.id !== centreId).length || 1;
  nodes.forEach((v, k) => {
    if (v.id === centreId) return;
    const ring = v.group ? 230 : 380;
    const a = v.group ? (2 * Math.PI * g++) / groups : (2 * Math.PI * p++) / photos + 0.3;
    x[k] = Math.cos(a) * ring;
    y[k] = Math.sin(a) * ring;
  });
  const links = edges.map((e) => [at.get(e.a), at.get(e.b), e]).filter(([a, b]) => a !== undefined && b !== undefined);
  const c = at.get(centreId);
  for (let step = 0; step < 360; step++) {
    const cool = 1 - step / 400;
    const fx = new Float64Array(n);
    const fy = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      for (let j = i + 1; j < n; j++) {
        const dx = x[i] - x[j];
        const dy = y[i] - y[j];
        const d = Math.hypot(dx, dy) || 0.01;
        const min = nodes[i].r + nodes[j].r + 18; // зазор между узлами
        const f = 9000 / (d * d) + (d < min ? (min - d) * 0.6 : 0);
        fx[i] += (dx / d) * f; fy[i] += (dy / d) * f;
        fx[j] -= (dx / d) * f; fy[j] -= (dy / d) * f;
      }
    }
    for (const [a, b, e] of links) {
      const dx = x[b] - x[a];
      const dy = y[b] - y[a];
      const d = Math.hypot(dx, dy) || 0.01;
      const rest = nodes[a].r + nodes[b].r + (e.kind === 'member' || e.kind === 'contains' ? 70 : 110 - 60 * Math.min(1, e.weight ?? 0.5));
      const f = (d - rest) * 0.04;
      fx[a] += (dx / d) * f; fy[a] += (dy / d) * f;
      fx[b] -= (dx / d) * f; fy[b] -= (dy / d) * f;
    }
    for (let i = 0; i < n; i++) {
      if (i === c) continue;
      x[i] += Math.max(-30, Math.min(30, fx[i])) * cool;
      y[i] += Math.max(-30, Math.min(30, fy[i])) * cool;
    }
  }
  return nodes.map((v, k) => [x[k], y[k]]);
}

export class RelationsPanel {
  /**
   * stage — сцена Атласа (панель — внутри неё), model — модель (решения кадров),
   * opts: { onPick(id), onOpen(id), onClose(), prefs(), savePrefs(p) }
   */
  constructor(stage, model, opts) {
    this.model = model;
    this.opts = opts;
    this.history = [];
    this.hops = 1;
    this.hidden = new Set(); // скрытые виды связей
    this.el = document.createElement('section');
    this.el.className = 'atlas-rel';
    this.el.hidden = true;
    this.el.setAttribute('aria-label', t('Связи выбранного'));
    this.el.innerHTML = `
      <header class="rel-head" title="${t('Тащить — переместить панель')}">
        <button type="button" class="btn" data-rel="back" title="${t('Назад к прежнему центру')}" disabled>←</button>
        <b class="rel-title">${t('Связи')}</b>
        <span class="rel-hops" role="group" aria-label="${t('Шагов от центра')}"><button type="button" class="btn" data-hops="1">${plural(1, 'шаг', 'шага', 'шагов')}</button><button type="button" class="btn" data-hops="2">${plural(2, 'шаг', 'шага', 'шагов')}</button></span>
        <button type="button" class="btn" data-rel="fit" title="${t('Показать всё')}">⌖</button>
        <button type="button" class="btn" data-rel="size" title="${t('Крупнее')}">⤢</button>
        <button type="button" class="btn" data-rel="min" title="${t('Свернуть в полоску')}">▁</button>
        <button type="button" class="btn" data-rel="close" title="${t('Закрыть (G)')}">✕</button>
      </header>
      <div class="rel-body">
        <svg class="rel-svg" role="img" aria-label="${t('Граф связей')}"><defs><clipPath id="rel-clip" clipPathUnits="objectBoundingBox"><rect width="1" height="1" rx="0.08"/></clipPath></defs><g class="rel-world"></g></svg>
        <div class="rel-tip" hidden></div>
        <p class="rel-status muted"></p>
      </div>
      <footer class="rel-legend" aria-label="${t('Виды связей: щелчок — скрыть или показать')}"></footer>
      <span class="rel-resize" title="${t('Тащить — размер')}"></span>`;
    stage.append(this.el);
    // события панели — её: щелчок, колесо и наведение не уходят сцене (не выбирают кадр под ней)
    for (const type of ['pointerdown', 'pointerup', 'pointermove', 'click', 'dblclick', 'wheel', 'contextmenu']) {
      this.el.addEventListener(type, (e) => e.stopPropagation());
    }
    this.svg = this.el.querySelector('.rel-svg');
    this.world = this.el.querySelector('.rel-world');
    this.tip = this.el.querySelector('.rel-tip');
    const saved = opts.prefs?.() ?? {};
    this.size = SIZES.includes(saved.relSize) ? saved.relSize : 'compact';
    this.box = saved.relBox ?? null; // свои размер и место (перетащили)
    this.view = { x: 0, y: 0, k: 1 };
    this.bind();
    this.applySize();
  }

  get open() { return !this.el.hidden; }

  /** Связи узла (кадр или группа); back — шаг назад по истории (не записывать). */
  async show(node, { back = false } = {}) {
    if (!node) return;
    this.el.hidden = false;
    this.el.classList.remove('min');
    if (!back && this.centre && this.centre !== node) {
      this.history.push(this.centre);
      if (this.history.length > 30) this.history.shift();
    }
    this.centre = node;
    this.el.querySelector('[data-rel=back]').disabled = !this.history.length;
    this.el.querySelectorAll('[data-hops]').forEach((b) => b.classList.toggle('on', Number(b.dataset.hops) === this.hops));
    const token = (this.token = (this.token ?? 0) + 1);
    this.status(t('Связи…'));
    let data;
    try {
      const r = await fetch(`/api/v1/graph/neighbors?node=${encodeURIComponent(node)}&hops=${this.hops}&limit=${this.hops === 2 ? 120 : 60}`);
      data = await r.json();
      if (!r.ok) throw new Error(data.error ?? data.detail ?? t('ошибка {status}', { status: r.status }));
    } catch (e) {
      if (token === this.token) this.status(t('Связей не получить: {why}', { why: e.message }));
      return;
    }
    if (token !== this.token) return; // пока ждали — выбрали другой
    this.data = data;
    this.render();
    this.fit();
    this.status('');
  }

  hide() {
    this.el.hidden = true;
    this.tip.hidden = true;
    this.token = (this.token ?? 0) + 1;
  }

  status(text) { this.el.querySelector('.rel-status').textContent = text; }

  decisionOf(id) {
    const i = this.model.index.get(id);
    return i == null ? null : this.model.decisionNames[this.model.decision[i]];
  }

  render() {
    const { nodes, edges, center } = this.data;
    const shown = nodes.map((n) => ({ ...n, group: n.type !== 'photo', r: n.type === 'photo' ? (n.id === center ? CENTRE : PHOTO) / 2 * 1.15 : 18 + Math.min(16, Math.sqrt(n.size ?? 1) * 1.6) }));
    const pos = relationsLayout(shown, edges, center);
    this.nodes = shown.map((n, k) => ({ ...n, x: pos[k][0], y: pos[k][1] }));
    this.at = new Map(this.nodes.map((n) => [n.id, n]));
    this.edges = edges.filter((e) => this.at.has(e.a) && this.at.has(e.b));
    this.drawEdges();
    const out = [];
    for (const n of this.nodes) {
      const title = n.group ? `${n.name}` : '';
      if (n.group) {
        out.push(`<g class="rel-node group ${esc(n.kind)}${n.id === center ? ' centre' : ''}" data-id="${esc(n.id)}" transform="translate(${n.x},${n.y})">
          <circle r="${n.r}" fill="${GROUP_COLORS[n.kind] ?? '#8b949e'}" vector-effect="non-scaling-stroke"/><text class="rel-label" y="${n.r}" dy="1.1em">${esc(title)}</text></g>`);
      } else {
        const s = n.id === center ? CENTRE : PHOTO;
        const d = this.decisionOf(n.id);
        const ring = DECISION[d]?.[1] ?? '#6e7681';
        out.push(`<g class="rel-node photo${n.id === center ? ' centre' : ''}" data-id="${esc(n.id)}" transform="translate(${n.x},${n.y})">
          <rect class="rel-ring" x="${-s / 2 - 3}" y="${-s / 2 - 3}" width="${s + 6}" height="${s + 6}" rx="${s * 0.09}" fill="${ring}"/>
          <image href="/api/v1/photos/${encodeURIComponent(n.id)}/preview?max=${n.id === center ? 320 : 256}" x="${-s / 2}" y="${-s / 2}" width="${s}" height="${s}" preserveAspectRatio="xMidYMid slice" clip-path="url(#rel-clip)"/></g>`);
      }
    }
    this.world.querySelector('.rel-nodes')?.remove();
    const g = document.createElementNS('http://www.w3.org/2000/svg', 'g');
    g.classList.add('rel-nodes');
    g.innerHTML = out.join('');
    this.world.append(g);
    this.renderLegend();
    this.applyFilter();
    const c = this.at.get(center);
    this.el.querySelector('.rel-title').textContent = `${t('Связи')}: ${c ? (c.group ? c.name : t('кадр')) : ''} · ${this.nodes.length - 1}`;
  }

  drawEdges() {
    let g = this.world.querySelector('.rel-edges');
    if (!g) {
      g = document.createElementNS('http://www.w3.org/2000/svg', 'g');
      g.classList.add('rel-edges');
      this.world.prepend(g);
    }
    g.innerHTML = this.edges.map((e, k) => {
      const a = this.at.get(e.a); const b = this.at.get(e.b);
      const w = 1.2 + 3 * Math.min(1, Math.max(0, e.weight ?? 0.5));
      return `<line data-k="${k}" class="rel-edge ${esc(e.kind)}" x1="${a.x}" y1="${a.y}" x2="${b.x}" y2="${b.y}" stroke="${KINDS[e.kind]?.[1] ?? '#6e7681'}" stroke-width="${w}" vector-effect="non-scaling-stroke"/>`;
    }).join('');
  }

  renderLegend() {
    const counts = new Map();
    for (const e of this.edges) counts.set(e.kind, (counts.get(e.kind) ?? 0) + 1);
    this.el.querySelector('.rel-legend').innerHTML = [...counts].map(([kind, c]) => `<button type="button" class="rel-kind${this.hidden.has(kind) ? ' off' : ''}" data-kind="${esc(kind)}" aria-pressed="${!this.hidden.has(kind)}"><i style="background:${KINDS[kind]?.[1] ?? '#6e7681'}"></i>${esc(KINDS[kind]?.[0] ?? kind)} <span class="muted">${c}</span></button>`).join('')
      || `<span class="muted">${t('связей нет')}</span>`;
  }

  /** Скрытые виды связей: их рёбра не видны, узлы, к которым от центра не дойти, — бледные. */
  applyFilter() {
    const on = this.edges.map((e) => !this.hidden.has(e.kind));
    this.world.querySelectorAll('.rel-edge').forEach((el) => { el.style.display = on[Number(el.dataset.k)] ? '' : 'none'; });
    const reach = new Set([this.data.center]);
    for (let changed = true; changed;) {
      changed = false;
      this.edges.forEach((e, k) => {
        if (!on[k]) return;
        if (reach.has(e.a) && !reach.has(e.b)) { reach.add(e.b); changed = true; }
        if (reach.has(e.b) && !reach.has(e.a)) { reach.add(e.a); changed = true; }
      });
    }
    this.world.querySelectorAll('.rel-node').forEach((el) => el.classList.toggle('faded', !reach.has(el.dataset.id)));
  }

  // ---- вид: масштаб и сдвиг ----

  applyView() {
    const { x, y, k } = this.view;
    this.world.setAttribute('transform', `translate(${x},${y}) scale(${k})`);
    this.svg.style.setProperty('--rel-k', String(k)); // подписи — одного размера на экране
    this.svg.classList.toggle('small', k < 0.45); // мелко — подписи групп прячутся
  }

  fit() {
    if (!this.nodes?.length) return;
    const r = this.svg.getBoundingClientRect();
    let x0 = Infinity; let x1 = -Infinity; let y0 = Infinity; let y1 = -Infinity;
    for (const n of this.nodes) {
      x0 = Math.min(x0, n.x - n.r); x1 = Math.max(x1, n.x + n.r);
      y0 = Math.min(y0, n.y - n.r); y1 = Math.max(y1, n.y + n.r + 18);
    }
    const k = Math.min(2, Math.min((r.width - 24) / Math.max(1, x1 - x0), (r.height - 24) / Math.max(1, y1 - y0)));
    this.view = { k, x: r.width / 2 - ((x0 + x1) / 2) * k, y: r.height / 2 - ((y0 + y1) / 2) * k };
    this.applyView();
  }

  zoomAt(px, py, f) {
    const k = Math.max(0.15, Math.min(6, this.view.k * f));
    const g = k / this.view.k;
    this.view = { k, x: px - (px - this.view.x) * g, y: py - (py - this.view.y) * g };
    this.applyView();
  }

  // ---- размер и место панели ----

  applySize() {
    this.el.dataset.size = this.size;
    const own = this.size === 'compact' && this.box;
    for (const p of ['left', 'top', 'width', 'height']) this.el.style[p] = own ? `${this.box[p]}px` : '';
    this.el.classList.toggle('placed', Boolean(own));
    this.el.querySelector('[data-rel=size]').textContent = this.size === 'full' ? '⤡' : '⤢';
    this.el.querySelector('[data-rel=size]').title = this.size === 'full' ? t('Меньше') : t('Крупнее');
    if (this.nodes) requestAnimationFrame(() => this.fit());
  }

  saveBox() {
    const r = this.el.getBoundingClientRect();
    const s = this.el.parentElement.getBoundingClientRect();
    this.box = { left: Math.round(r.left - s.left), top: Math.round(r.top - s.top), width: Math.round(r.width), height: Math.round(r.height) };
    this.size = 'compact';
    this.opts.savePrefs?.({ relSize: this.size, relBox: this.box });
    this.applySize();
  }

  bind() {
    const $ = (s) => this.el.querySelector(s);
    $('[data-rel=close]').addEventListener('click', () => this.opts.onClose?.());
    $('[data-rel=min]').addEventListener('click', () => this.el.classList.toggle('min'));
    $('[data-rel=fit]').addEventListener('click', () => this.fit());
    $('[data-rel=back]').addEventListener('click', () => {
      const prev = this.history.pop();
      if (prev) { this.opts.onPick?.(prev, { back: true }); this.show(prev, { back: true }); }
    });
    $('[data-rel=size]').addEventListener('click', () => {
      this.size = this.size === 'full' ? 'compact' : SIZES[SIZES.indexOf(this.size) + 1];
      this.opts.savePrefs?.({ relSize: this.size });
      this.applySize();
    });
    this.el.querySelectorAll('[data-hops]').forEach((b) => b.addEventListener('click', () => {
      this.hops = Number(b.dataset.hops);
      if (this.centre) { const c = this.centre; this.centre = null; this.show(c, { back: true }); }
    }));
    $('.rel-legend').addEventListener('click', (e) => {
      const b = e.target.closest('[data-kind]');
      if (!b) return;
      const kind = b.dataset.kind;
      if (this.hidden.has(kind)) this.hidden.delete(kind); else this.hidden.add(kind);
      this.renderLegend();
      this.applyFilter();
    });
    // перетаскивание панели за заголовок (кнопки — не тащат) и размер — за угол
    const drag = (handle, onMove) => {
      handle.addEventListener('pointerdown', (e) => {
        if (e.button !== 0 || e.target.closest('button')) return;
        e.preventDefault();
        e.stopPropagation();
        const start = { x: e.clientX, y: e.clientY, r: this.el.getBoundingClientRect(), s: this.el.parentElement.getBoundingClientRect() };
        try { handle.setPointerCapture(e.pointerId); } catch { /* уже отпущен */ }
        const move = (ev) => onMove(ev, start);
        const up = () => { handle.removeEventListener('pointermove', move); handle.removeEventListener('pointerup', up); this.saveBox(); };
        handle.addEventListener('pointermove', move);
        handle.addEventListener('pointerup', up);
      });
    };
    const place = (left, top, width, height, s) => {
      const w = Math.max(320, Math.min(s.width - 8, width));
      const h = Math.max(220, Math.min(s.height - 8, height));
      this.el.classList.add('placed');
      this.el.dataset.size = 'compact';
      Object.assign(this.el.style, {
        left: `${Math.max(4, Math.min(s.width - w - 4, left))}px`, top: `${Math.max(4, Math.min(s.height - h - 4, top))}px`, width: `${w}px`, height: `${h}px`,
      });
    };
    drag($('.rel-head'), (e, st) => place(st.r.left - st.s.left + e.clientX - st.x, st.r.top - st.s.top + e.clientY - st.y, st.r.width, st.r.height, st.s));
    drag($('.rel-resize'), (e, st) => {
      const dx = e.clientX - st.x; const dy = e.clientY - st.y; // угол — левый верхний: правый нижний край стоит
      place(st.r.left - st.s.left + dx, st.r.top - st.s.top + dy, st.r.width - dx, st.r.height - dy, st.s);
    });
    // сцена графа: колесо — масштаб к курсору, перетаскивание пустого — сдвиг, узла — узел
    this.svg.addEventListener('wheel', (e) => {
      e.preventDefault();
      e.stopPropagation();
      const r = this.svg.getBoundingClientRect();
      this.zoomAt(e.clientX - r.left, e.clientY - r.top, Math.exp(-Math.max(-300, Math.min(300, e.deltaY)) * 0.0022));
    }, { passive: false });
    let down = null;
    this.svg.addEventListener('pointerdown', (e) => {
      if (e.button !== 0) return;
      e.stopPropagation();
      const node = e.target.closest('.rel-node');
      down = { x: e.clientX, y: e.clientY, view: { ...this.view }, node: node ? this.at.get(node.dataset.id) : null, moved: 0 };
      if (down.node) down.start = [down.node.x, down.node.y];
      try { this.svg.setPointerCapture(e.pointerId); } catch { /* уже отпущен */ }
    });
    this.svg.addEventListener('pointermove', (e) => {
      if (!down) { this.hoverAt(e); return; }
      const dx = e.clientX - down.x; const dy = e.clientY - down.y;
      down.moved = Math.max(down.moved, Math.hypot(dx, dy));
      if (down.moved < 4) return;
      if (down.node) {
        down.node.x = down.start[0] + dx / this.view.k;
        down.node.y = down.start[1] + dy / this.view.k;
        this.world.querySelector(`.rel-node[data-id="${CSS.escape(down.node.id)}"]`)?.setAttribute('transform', `translate(${down.node.x},${down.node.y})`);
        this.drawEdges();
        this.applyFilter();
      } else {
        this.view = { ...down.view, x: down.view.x + dx, y: down.view.y + dy };
        this.applyView();
      }
    });
    this.svg.addEventListener('pointerup', (e) => {
      const was = down;
      down = null;
      if (!was || was.moved >= 4 || !was.node) return;
      if (e.shiftKey && !was.node.group) { this.opts.onOpen?.(was.node.id); return; }
      if (was.node.id !== this.centre) this.opts.onPick?.(was.node.id);
    });
    this.svg.addEventListener('dblclick', (e) => {
      const node = e.target.closest('.rel-node');
      if (node) this.opts.onOpen?.(node.dataset.id);
    });
    this.svg.addEventListener('pointerleave', () => { this.tip.hidden = true; this.highlight(null); });
  }

  /** Наведение: подсказка, узел и его соседи — ярко, остальное приглушено. */
  hoverAt(e) {
    const el = e.target.closest?.('.rel-node');
    const n = el ? this.at.get(el.dataset.id) : null;
    this.highlight(n);
    if (!n) { this.tip.hidden = true; return; }
    const kinds = this.edges.filter((x) => (x.a === n.id || x.b === n.id) && (x.a === this.centre || x.b === this.centre)).map((x) => KINDS[x.kind]?.[0] ?? x.kind);
    const d = n.group ? null : this.decisionOf(n.id);
    this.tip.innerHTML = n.group
      ? `<b>${esc(n.name)}</b><br><span class="muted">${esc(GROUP_NAMES[n.kind] ?? n.kind)} · ${plural(n.size, 'кадр', 'кадра', 'кадров')}</span>${kinds.length ? `<br>${esc(kinds.join(', '))}` : ''}<br><span class="muted">${t('щелчок — центр, двойной — перелёт')}</span>`
      : `<img alt="" src="/api/v1/photos/${encodeURIComponent(n.id)}/preview?max=320"><br>${d ? `<b style="color:${DECISION[d]?.[1]}">${esc(DECISION[d]?.[0] ?? d)}</b>` : `<span class="muted">${t('вне области Атласа')}</span>`}${kinds.length ? ` · ${esc(kinds.join(', '))}` : ''}<br><span class="muted">${t('щелчок — выбрать, двойной или Shift — открыть')}</span>`;
    const r = this.el.querySelector('.rel-body').getBoundingClientRect();
    const left = Math.min(r.width - 230, e.clientX - r.left + 14);
    this.tip.style.transform = `translate(${Math.max(4, left)}px, ${Math.max(4, Math.min(r.height - 120, e.clientY - r.top + 14))}px)`;
    this.tip.hidden = false;
  }

  highlight(n) {
    if ((n?.id ?? null) === this.lit) return;
    this.lit = n?.id ?? null;
    const near = new Set(n ? [n.id] : []);
    if (n) for (const e of this.edges) { if (e.a === n.id) near.add(e.b); if (e.b === n.id) near.add(e.a); }
    this.svg.classList.toggle('lit', Boolean(n));
    this.world.querySelectorAll('.rel-node').forEach((el) => el.classList.toggle('near', near.has(el.dataset.id)));
    this.world.querySelectorAll('.rel-edge').forEach((el) => {
      const e = this.edges[Number(el.dataset.k)];
      el.classList.toggle('near', Boolean(n) && (e.a === n.id || e.b === n.id));
    });
  }

  destroy() {
    this.token = (this.token ?? 0) + 1;
    this.el.remove();
  }
}
