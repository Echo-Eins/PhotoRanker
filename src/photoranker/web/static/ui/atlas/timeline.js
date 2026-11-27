// Лента времени (PLATFORM, 6.4): гистограмма кадров по времени; выделение на ней — фильтр,
// двойной щелчок — снять.
import { t } from '../i18n.js';

export class Timeline {
  constructor(canvas, model) {
    this.canvas = canvas;
    this.model = model;
    this.ctx = canvas.getContext('2d');
    this.offs = [model.on('visibility', () => this.draw()), model.on('data', () => this.rebin()), model.on('highlight', () => this.draw())];
    this.drag = null;
    canvas.addEventListener('pointerdown', (e) => {
      this.drag = { x0: this.x(e), x1: this.x(e) };
      canvas.setPointerCapture(e.pointerId);
    });
    canvas.addEventListener('pointermove', (e) => {
      if (this.drag) { this.drag.x1 = this.x(e); this.draw(); }
      else canvas.title = this.describe(this.timeAt(this.x(e)));
    });
    canvas.addEventListener('pointerup', () => {
      if (!this.drag) return;
      const { x0, x1 } = this.drag;
      this.drag = null;
      if (Math.abs(x1 - x0) < 3) return this.draw();
      const a = this.timeAt(Math.min(x0, x1));
      const b = this.timeAt(Math.max(x0, x1));
      model.setTimeRange([a, b]);
    });
    canvas.addEventListener('dblclick', () => model.setTimeRange(null));
    this.ro = new ResizeObserver(() => this.resize());
    this.ro.observe(canvas);
    this.rebin();
  }

  x(e) { return e.clientX - this.canvas.getBoundingClientRect().left; }

  resize() {
    const r = this.canvas.getBoundingClientRect();
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    this.canvas.width = Math.round(r.width * dpr);
    this.canvas.height = Math.round(r.height * dpr);
    this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    this.w = r.width;
    this.h = r.height;
    this.draw();
  }

  rebin() {
    const t = this.model.t;
    let lo = Infinity; let hi = -Infinity;
    for (const x of t) if (Number.isFinite(x)) { lo = Math.min(lo, x); hi = Math.max(hi, x); }
    this.lo = lo;
    this.hi = hi > lo ? hi : lo + 1;
    this.draw();
  }

  timeAt(x) { return this.lo + (Math.max(0, Math.min(this.w, x)) / this.w) * (this.hi - this.lo); }
  xAt(t) { return ((t - this.lo) / (this.hi - this.lo)) * this.w; }

  describe(t) {
    if (!Number.isFinite(t)) return '';
    return new Date(t * 1000).toLocaleString('ru-RU', { timeZone: 'UTC', dateStyle: 'medium', timeStyle: 'short' });
  }

  draw() {
    const { ctx, model: m } = this;
    if (!this.w) return;
    ctx.clearRect(0, 0, this.w, this.h);
    if (!Number.isFinite(this.lo)) {
      ctx.fillStyle = '#7d879c';
      ctx.fillText(t('у кадров нет времени съёмки'), 8, this.h / 2 + 4);
      return;
    }
    const bins = Math.max(20, Math.min(400, Math.floor(this.w / 3)));
    const all = new Float32Array(bins);
    const lit = new Float32Array(bins);
    const focus = m.focusGroup ? new Set(m.focusGroup.members) : null;
    for (let i = 0; i < m.n; i++) {
      const t = m.t[i];
      if (!Number.isFinite(t) || (focus && !focus.has(i))) continue;
      const b = Math.min(bins - 1, Math.floor(((t - this.lo) / (this.hi - this.lo)) * bins));
      all[b]++;
      if (!m.highlight || m.highlight[i]) lit[b]++;
    }
    const max = Math.max(1, ...all);
    const bw = this.w / bins;
    for (let b = 0; b < bins; b++) {
      const hAll = (Math.sqrt(all[b]) / Math.sqrt(max)) * (this.h - 6);
      const hLit = (Math.sqrt(lit[b]) / Math.sqrt(max)) * (this.h - 6);
      ctx.fillStyle = '#2b3445';
      ctx.fillRect(b * bw, this.h - hAll, Math.max(1, bw - 1), hAll);
      ctx.fillStyle = '#5aa9ff';
      ctx.fillRect(b * bw, this.h - hLit, Math.max(1, bw - 1), hLit);
    }
    const range = this.drag ? [this.timeAt(Math.min(this.drag.x0, this.drag.x1)), this.timeAt(Math.max(this.drag.x0, this.drag.x1))] : m.timeRange;
    if (range) {
      const a = this.xAt(range[0]);
      const b = this.xAt(range[1]);
      ctx.fillStyle = 'rgba(90,169,255,0.18)';
      ctx.fillRect(a, 0, b - a, this.h);
      ctx.strokeStyle = '#5aa9ff';
      ctx.strokeRect(a + 0.5, 0.5, b - a - 1, this.h - 1);
    }
  }

  destroy() { this.offs.forEach((f) => f()); this.ro.disconnect(); }
}
