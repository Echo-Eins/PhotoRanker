// Плоский режим Атласа (docs/ATLAS.md, разделы 1 и 4): Canvas 2D, тот же интерфейс, что у
// сцены 3D (позиции, цвета, видимость, перелёты, проекция, выбор), поэтому выделение, поиск,
// лента, мини-карта, граф и экскурсия работают и здесь — модель одна. Для слабой или
// программной видеокарты и по желанию.

import { EDGE_COLORS, EXPORT_COLOR, fitCell } from './model.js';

const BG = '#07090f';
const MAX_CARDS = 2500;

/** Плоскость раскладки: две главные компоненты позиций (у «Мест» — карта сверху, у
 * «Качества» и «Своих осей» — первые две оси). */
export function flatten(pos, layout) {
  const n = pos.length / 3;
  const out = new Float32Array(n * 2);
  if (layout === 'places') {
    for (let i = 0; i < n; i++) { out[i * 2] = pos[i * 3]; out[i * 2 + 1] = pos[i * 3 + 2]; }
    return out;
  }
  if (layout === 'quality' || layout === 'custom') {
    for (let i = 0; i < n; i++) { out[i * 2] = pos[i * 3]; out[i * 2 + 1] = -pos[i * 3 + 1]; }
    return out;
  }
  // PCA 3 → 2: ковариация 3×3, два старших собственных вектора степенным методом
  const mean = [0, 0, 0];
  for (let i = 0; i < n; i++) for (let d = 0; d < 3; d++) mean[d] += pos[i * 3 + d] / Math.max(n, 1);
  const c = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
  for (let i = 0; i < n; i++) {
    const v = [pos[i * 3] - mean[0], pos[i * 3 + 1] - mean[1], pos[i * 3 + 2] - mean[2]];
    for (let a = 0; a < 3; a++) for (let b = 0; b < 3; b++) c[a][b] += v[a] * v[b];
  }
  const power = (mat, deflate) => {
    let v = [0.577, 0.577, 0.577];
    for (let k = 0; k < 60; k++) {
      let w = [0, 1, 2].map((a) => mat[a][0] * v[0] + mat[a][1] * v[1] + mat[a][2] * v[2]);
      if (deflate) { const dot = w[0] * deflate[0] + w[1] * deflate[1] + w[2] * deflate[2]; w = w.map((x, a) => x - dot * deflate[a]); }
      const len = Math.hypot(...w) || 1;
      v = w.map((x) => x / len);
    }
    return v;
  };
  const e1 = power(c, null);
  const e2 = power(c, e1);
  for (let i = 0; i < n; i++) {
    const v = [pos[i * 3] - mean[0], pos[i * 3 + 1] - mean[1], pos[i * 3 + 2] - mean[2]];
    out[i * 2] = v[0] * e1[0] + v[1] * e1[1] + v[2] * e1[2];
    out[i * 2 + 1] = v[0] * e2[0] + v[1] * e2[1] + v[2] * e2[2];
  }
  return out;
}

function easeInOut(t) { return t < 0.5 ? 4 * t * t * t : 1 - (-2 * t + 2) ** 3 / 2; }

export class Flat2D {
  constructor(container, model, opts = {}) {
    this.kind = '2d';
    this.model = model;
    this.container = container;
    this.reduceMotion = opts.reduceMotion ?? false;
    this.canvas = document.createElement('canvas');
    this.canvas.className = 'atlas-canvas';
    container.append(this.canvas);
    this.ctx = this.canvas.getContext('2d');
    this.listeners = new Set();
    this.view = { x: 0, y: 0, scale: 3 }; // центр в единицах раскладки и пикселей на единицу
    this.pages = new Map(); // страница → Image
    this.animations = new Set();
    this.dirty = true;
    this.flat = null;
    this.resize();
    this.resizeObserver = new ResizeObserver(() => this.resize());
    this.resizeObserver.observe(container);
    this.bindPointer();
    this.loop = this.loop.bind(this);
    this.raf = requestAnimationFrame(this.loop);
  }

  onChange(fn) { this.listeners.add(fn); return () => this.listeners.delete(fn); }
  invalidate() { this.dirty = true; for (const fn of this.listeners) fn(); }

  resize() {
    const r = this.container.getBoundingClientRect();
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    this.width = Math.max(1, r.width);
    this.height = Math.max(1, r.height);
    this.canvas.width = Math.round(this.width * dpr);
    this.canvas.height = Math.round(this.height * dpr);
    this.canvas.style.width = `${this.width}px`;
    this.canvas.style.height = `${this.height}px`;
    this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    this.invalidate();
  }

  bindPointer() {
    let drag = null;
    this.canvas.addEventListener('pointerdown', (e) => {
      if (e.shiftKey || e.button !== 0 && e.button !== 2) return; // Shift — выделение (select.js)
      drag = { x: e.clientX, y: e.clientY, vx: this.view.x, vy: this.view.y };
      this.canvas.setPointerCapture(e.pointerId);
    });
    this.canvas.addEventListener('pointermove', (e) => {
      if (!drag) return;
      this.view.x = drag.vx - (e.clientX - drag.x) / this.view.scale;
      this.view.y = drag.vy - (e.clientY - drag.y) / this.view.scale;
      this.invalidate();
    });
    this.canvas.addEventListener('pointerup', () => { drag = null; });
    this.canvas.addEventListener('wheel', (e) => {
      e.preventDefault();
      // масштаб — к курсору
      const r = this.canvas.getBoundingClientRect();
      const px = e.clientX - r.left;
      const py = e.clientY - r.top;
      const before = this.unproject(px, py);
      this.view.scale = Math.min(400, Math.max(0.3, this.view.scale * Math.exp(-e.deltaY * 0.0015)));
      const after = this.unproject(px, py);
      this.view.x += before[0] - after[0];
      this.view.y += before[1] - after[1];
      this.invalidate();
    }, { passive: false });
  }

  unproject(px, py) {
    return [this.view.x + (px - this.width / 2) / this.view.scale, this.view.y + (py - this.height / 2) / this.view.scale];
  }

  build(pageImages) {
    this.pages = pageImages;
    this.buckets = null;
    this.invalidate();
  }

  /** Новые данные модели на месте: прежние перетекают, новые встают на свои (как в 3D). */
  update(pageImages, pos) {
    const prev = this.currentFlat();
    this.build(pageImages);
    const next = flatten(pos, this.model.layout);
    let from = null;
    if (prev) {
      from = next.slice();
      from.set(prev.subarray(0, Math.min(prev.length, next.length)));
    }
    this.setPositions(pos, true, from);
  }

  setPage(page, img) {
    this.pages.set(page, img);
    this.invalidate();
  }

  setPositions(pos, animate = true, from = null) {
    const next = flatten(pos, this.model.layout);
    const prev = from ?? this.currentFlat();
    this.positions = pos;
    if (animate && !this.reduceMotion && prev && prev.length === next.length) {
      this.fromFlat = prev;
      this.flat = next;
      this.morph = 0;
      this.animate(650, (t) => { this.morph = t; });
    } else {
      this.flat = next;
      this.fromFlat = null;
      this.morph = 1;
    }
    this.invalidate();
  }

  currentFlat() {
    if (!this.flat) return null;
    if (!this.fromFlat || this.morph >= 1) return this.flat;
    const t = easeInOut(this.morph);
    const out = new Float32Array(this.flat.length);
    for (let k = 0; k < out.length; k++) out[k] = this.fromFlat[k] + (this.flat[k] - this.fromFlat[k]) * t;
    return out;
  }

  refreshColors() { this.buckets = null; this.invalidate(); }
  refreshState() { this.buckets = null; this.invalidate(); }

  /** Локальные рёбра модели: время — пунктиром, бегущим к более позднему кадру. */
  refreshEdges() {
    if (this.edgeAnim) { this.animations.delete(this.edgeAnim); this.edgeAnim = null; }
    const m = this.model;
    if (!this.reduceMotion && (m.edges ?? []).some((e) => e.kind === 'time')) {
      this.edgeAnim = () => { this.dirty = true; };
      this.animations.add(this.edgeAnim);
    }
    this.invalidate();
  }

  drawEdges(sx, sy) {
    const m = this.model;
    const list = m.edges ?? [];
    if (!list.length) return;
    const { ctx } = this;
    const css = (c) => `rgb(${(c[0] * 255) | 0},${(c[1] * 255) | 0},${(c[2] * 255) | 0})`;
    // как в 3D: 2 пикселя цвета и тёмная окантовка — ребро видно и поверх пёстрых снимков
    for (const [width, rim] of [[4, true], [2, false]]) {
      ctx.lineWidth = width;
      for (const e of list) {
        if (!m.visible[e.a] || !m.visible[e.b]) continue;
        ctx.strokeStyle = rim ? 'rgba(3,3,6,0.75)' : css(EDGE_COLORS[e.kind]);
        if (e.kind === 'time') {
          ctx.setLineDash([9, 7]);
          ctx.lineDashOffset = this.reduceMotion ? 0 : -((performance.now() / 40) % 16);
        } else {
          ctx.setLineDash([]);
        }
        ctx.beginPath();
        ctx.moveTo(sx(e.a), sy(e.a));
        ctx.lineTo(sx(e.b), sy(e.b));
        ctx.stroke();
      }
    }
    ctx.setLineDash([]);
  }

  /** Точки по цветам (с учётом подсветки поиска) и порядок отрисовки — один раз на смену
   * данных, а не в каждом кадре: 20 000 смен fillStyle стоят сотни миллисекунд. */
  prepare() {
    const m = this.model;
    const buckets = new Map();
    const best = m.decisionNames.indexOf('best');
    const c = m.colors;
    // по 16 уровней на канал: глаз в точке разницы не видит, а цветов (и смен fillStyle) — не
    // больше 4096 даже в режиме «снимок», где у каждого кадра свой цвет
    const hex = (x) => (Math.max(0, Math.min(15, Math.round(x * 15))) * 17).toString(16).padStart(2, '0');
    for (let i = 0; i < m.n; i++) {
      if (!m.visible[i] || m.selected[i] || m.exported?.[i]) continue;
      const k = m.highlight && !m.highlight[i] ? 0.18 : 1;
      const key = `#${hex(c[i * 3] * k)}${hex(c[i * 3 + 1] * k)}${hex(c[i * 3 + 2] * k)}`;
      if (!buckets.has(key)) buckets.set(key, []);
      buckets.get(key).push(i);
    }
    const selected = [];
    const exported = [];
    for (let i = 0; i < m.n; i++) if (m.visible[i] && m.selected[i]) selected.push(i);
    for (let i = 0; i < m.n; i++) if (m.visible[i] && !m.selected[i] && m.exported?.[i]) exported.push(i);
    // карточки: лучшие — поверх
    const cards = [];
    for (let i = 0; i < m.n; i++) if (m.visible[i]) cards.push(i);
    cards.sort((a, b) => (m.decision[a] === best) - (m.decision[b] === best));
    this.buckets = { colors: [...buckets.entries()], selected, exported, cards };
  }

  cameraState() {
    const v = this.view;
    return [v.x, v.y, v.scale, 0, 0, 0].map((x) => Math.round(x * 100) / 100);
  }

  setCameraState(s) {
    if (!s || s.length < 3) return;
    this.view = { x: s[0], y: s[1], scale: s[2] || 3 };
    this.invalidate();
  }

  bounds(indices) {
    const f = this.flat;
    if (!f || !indices.length) return null;
    let x = 0; let y = 0;
    for (const i of indices) { x += f[i * 2]; y += f[i * 2 + 1]; }
    x /= indices.length; y /= indices.length;
    let r = 0;
    for (const i of indices) r = Math.max(r, Math.hypot(f[i * 2] - x, f[i * 2 + 1] - y));
    return { centre: [x, y, 0], radius: r + 1.5 };
  }

  flyTo(centre, radius, ms = 600) {
    const end = { x: centre[0], y: centre[1], scale: Math.min(400, Math.max(0.3, (Math.min(this.width, this.height) * 0.42) / Math.max(radius, 1.5))) };
    if (this.reduceMotion || ms <= 0) { this.view = end; this.invalidate(); return Promise.resolve(); }
    const start = { ...this.view };
    return this.animate(ms, (k) => {
      const e = easeInOut(k);
      this.view = {
        x: start.x + (end.x - start.x) * e,
        y: start.y + (end.y - start.y) * e,
        scale: Math.exp(Math.log(start.scale) + (Math.log(end.scale) - Math.log(start.scale)) * e),
      };
    });
  }

  move(dx, dy) {
    const step = 40 / this.view.scale;
    this.view.x += dx * step;
    this.view.y -= dy * step;
    this.invalidate();
  }

  projectAll() {
    const f = this.currentFlat();
    const n = this.model.n;
    const out = new Float32Array(n * 3);
    if (!f) return out;
    for (let i = 0; i < n; i++) {
      const x = (f[i * 2] - this.view.x) * this.view.scale + this.width / 2;
      const y = (f[i * 2 + 1] - this.view.y) * this.view.scale + this.height / 2;
      out[i * 3] = x;
      out[i * 3 + 1] = y;
      out[i * 3 + 2] = this.model.visible[i] && x > -20 && y > -20 && x < this.width + 20 && y < this.height + 20 ? 1 : 0;
    }
    return out;
  }

  pick(px, py, proj = this.projectAll()) {
    let best = -1;
    let bestD = Infinity;
    const r = Math.max(6, this.cardPx() / 2);
    for (let i = 0; i < this.model.n; i++) {
      if (!proj[i * 3 + 2]) continue;
      const d = Math.hypot(proj[i * 3] - px, proj[i * 3 + 1] - py);
      if (d <= r * this.model.sizes[i] && d < bestD) { bestD = d; best = i; }
    }
    return best;
  }

  projectPoint(p) {
    const x = (p[0] - this.view.x) * this.view.scale + this.width / 2;
    const y = (p[1] - this.view.y) * this.view.scale + this.height / 2;
    return [x, y, x > -50 && y > -50 && x < this.width + 50 && y < this.height + 50];
  }

  depthOf() { return 1; }

  cardPx() { return Math.min(96, 1.6 * this.view.scale); }

  animate(ms, step) {
    return new Promise((resolve) => {
      const start = performance.now();
      const anim = (now) => {
        const k = this.reduceMotion ? 1 : Math.min(1, (now - start) / ms);
        step(k);
        if (k >= 1) { this.animations.delete(anim); resolve(); }
      };
      this.animations.add(anim);
      this.invalidate();
    });
  }

  loop(now) {
    this.raf = requestAnimationFrame(this.loop);
    for (const a of [...this.animations]) a(now);
    if (!this.dirty && !this.animations.size) return;
    this.dirty = false;
    const t0 = performance.now();
    this.draw();
    this.onFrame?.(t0);
    for (const fn of this.listeners) fn();
  }

  draw() {
    const { ctx, model: m } = this;
    ctx.fillStyle = BG;
    ctx.fillRect(0, 0, this.width, this.height);
    const f = this.currentFlat();
    if (!f) return;
    if (!this.buckets) this.prepare();
    const { view } = this;
    const cx = this.width / 2 - view.x * view.scale;
    const cy = this.height / 2 - view.y * view.scale;
    const sx = (i) => f[i * 2] * view.scale + cx;
    const sy = (i) => f[i * 2 + 1] * view.scale + cy;
    const onScreen = (x, y, pad) => x > -pad && y > -pad && x < this.width + pad && y < this.height + pad;
    const size = this.cardPx();
    // карточки — когда они различимы и их на экране немного; иначе точки (Canvas 2D —
    // запасной путь для слабой видеокарты: 20 000 drawImage в кадре ему не по силам)
    let shown = 0;
    if (size >= 14 && this.pages.size > 0) {
      for (const i of this.buckets.cards) {
        if (onScreen(sx(i), sy(i), size) && ++shown > MAX_CARDS) break;
      }
    }
    const cards = size >= 14 && this.pages.size > 0 && shown <= MAX_CARDS;
    if (!cards) {
      // точки: один путь на цвет
      const r = Math.max(1.2, Math.min(4, size / 4));
      for (const [color, list] of this.buckets.colors) {
        ctx.fillStyle = color;
        ctx.beginPath();
        for (const i of list) {
          const x = sx(i); const y = sy(i);
          if (onScreen(x, y, r)) ctx.rect(x - r, y - r, r * 2, r * 2);
        }
        ctx.fill();
      }
      ctx.fillStyle = EXPORT_COLOR; // в выборке для экспорта — голубые и крупнее
      ctx.beginPath();
      for (const i of this.buckets.exported) ctx.rect(sx(i) - r * 1.3, sy(i) - r * 1.3, r * 2.6, r * 2.6);
      ctx.fill();
      ctx.fillStyle = '#ffffff';
      ctx.beginPath();
      for (const i of this.buckets.selected) ctx.rect(sx(i) - r * 1.5, sy(i) - r * 1.5, r * 3, r * 3);
      ctx.fill();
      this.drawEdges(sx, sy);
      return;
    }
    const perPage = m.texture.per_row ** 2;
    const c = m.colors;
    for (const i of this.buckets.cards) {
      const x = sx(i); const y = sy(i);
      const s = size * m.sizes[i] * (m.selected[i] ? 1.25 : 1);
      if (!onScreen(x, y, s)) continue;
      const k = m.highlight && !m.highlight[i] ? 0.18 : 1;
      const page = m.cell[i] >= 0 ? this.pages.get(Math.floor(m.cell[i] / perPage)) : null;
      // рамка — свой цвет (в режиме «снимок» — решение); без миниатюры — точка цвета признака
      const fr = page ? m.frames : c;
      const color = `rgb(${(fr[i * 3] * 255 * k) | 0},${(fr[i * 3 + 1] * 255 * k) | 0},${(fr[i * 3 + 2] * 255 * k) | 0})`;
      if (page) {
        const local = m.cell[i] - Math.floor(m.cell[i] / perPage) * perPage;
        // страница может быть уменьшенной (пока полная в пути): клетки — в её масштабе
        const sc = page.width / m.texture.page;
        const tx = (local % m.texture.per_row) * m.texture.cell;
        const ty = Math.floor(local / m.texture.per_row) * m.texture.cell;
        const [fw, fh] = fitCell(m.w[i], m.h[i], m.texture.cell);
        const dw = fw >= fh ? s : (s * fw) / fh;
        const dh = fw >= fh ? (s * fh) / fw : s;
        ctx.globalAlpha = k;
        ctx.drawImage(page, tx * sc, ty * sc, fw * sc, fh * sc, x - dw / 2, y - dh / 2, dw, dh);
        ctx.globalAlpha = 1;
        const ex = m.exported?.[i];
        ctx.strokeStyle = m.selected[i] ? '#ffffff' : ex ? EXPORT_COLOR : color;
        ctx.lineWidth = m.selected[i] || ex ? 3 : 1;
        ctx.strokeRect(x - dw / 2, y - dh / 2, dw, dh);
        if (ex && Math.min(dw, dh) > 28) {
          // значок выборки: голубой круг с галочкой в правом верхнем углу
          const br = Math.min(10, Math.min(dw, dh) * 0.14);
          const bx = x + dw / 2 - br - 4; const by = y - dh / 2 + br + 4;
          ctx.fillStyle = EXPORT_COLOR;
          ctx.beginPath(); ctx.arc(bx, by, br, 0, Math.PI * 2); ctx.fill();
          ctx.strokeStyle = '#ffffff'; ctx.lineWidth = Math.max(1.5, br * 0.26);
          ctx.beginPath(); ctx.moveTo(bx - br * 0.42, by); ctx.lineTo(bx - br * 0.1, by + br * 0.32); ctx.lineTo(bx + br * 0.42, by - br * 0.3); ctx.stroke();
        }
      } else {
        ctx.fillStyle = m.selected[i] ? '#ffffff' : m.exported?.[i] ? EXPORT_COLOR : color;
        ctx.fillRect(x - 3, y - 3, 6, 6);
      }
    }
    this.drawEdges(sx, sy);
  }

  destroy() {
    cancelAnimationFrame(this.raf);
    this.resizeObserver.disconnect();
    this.canvas.remove();
  }
}

