// Мини-карта (PLATFORM, 6.4): проекция сверху и рамка обзора; щелчок — перелёт.

export class Minimap {
  constructor(canvas, model, getRenderer) {
    this.canvas = canvas;
    this.model = model;
    this.getRenderer = getRenderer;
    this.ctx = canvas.getContext('2d');
    this.size = 168;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = this.size * dpr;
    canvas.height = this.size * dpr;
    canvas.style.width = `${this.size}px`;
    canvas.style.height = `${this.size}px`;
    this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    canvas.addEventListener('click', (e) => {
      const r = canvas.getBoundingClientRect();
      const [x, z] = this.unmap(e.clientX - r.left, e.clientY - r.top);
      const rend = this.getRenderer();
      if (rend.view) rend.flyTo([x, z, 0], Math.min(rend.width, rend.height) / (2 * rend.view.scale));
      else {
        const t = rend.controls.target;
        rend.flyTo([x, t.y, z], Math.max(10, rend.camera.position.distanceTo(t) * 0.35));
      }
    });
  }

  /** Точки — заново при смене раскладки; рамка — каждый кадр. */
  rebuild() {
    const r = this.getRenderer();
    if (!r) return;
    const pts = this.coords(r);
    if (!pts) return;
    this.source = r.layout ?? r.positions;
    this.version = r.layoutVersion;
    this.lastRebuild = performance.now();
    // центр и размах — по фактическим границам (раскладки рядами лежат не вокруг нуля)
    let x0 = Infinity; let y0 = Infinity; let x1 = -Infinity; let y1 = -Infinity;
    for (let k = 0; k < pts.length; k += 2) {
      if (!this.model.visible[k / 2]) continue;
      const x = pts[k]; const y = pts[k + 1];
      if (!Number.isFinite(x) || !Number.isFinite(y)) continue;
      if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y;
    }
    if (!Number.isFinite(x0)) { x0 = -1; x1 = 1; y0 = -1; y1 = 1; }
    this.cx = (x0 + x1) / 2;
    this.cy = (y0 + y1) / 2;
    this.scale = (this.size - 12) / Math.max(x1 - x0, y1 - y0, 1e-6);
    const off = this.background ?? document.createElement('canvas');
    off.width = this.size;
    off.height = this.size;
    const c = off.getContext('2d');
    c.fillStyle = '#0b0f18';
    c.fillRect(0, 0, this.size, this.size);
    const col = this.model.colors;
    for (let i = 0; i < this.model.n; i++) {
      if (!this.model.visible[i] || !Number.isFinite(pts[i * 2])) continue;
      const [x, y] = this.map(pts[i * 2], pts[i * 2 + 1]);
      c.fillStyle = `rgb(${col[i * 3] * 255 | 0},${col[i * 3 + 1] * 255 | 0},${col[i * 3 + 2] * 255 | 0})`;
      c.fillRect(x, y, 1, 1);
    }
    this.background = off;
    this.cameraKey = null;
    this.draw();
  }

  coords(r) {
    // Конечная раскладка. currentFlat() в начале перетекания ещё содержит старую карту.
    if (r.view) return r.kind === 'graph' ? r.to : r.flat;
    if (!r.positions) return null;
    const p = r.positions;
    const out = new Float32Array((p.length / 3) * 2);
    for (let i = 0; i < p.length / 3; i++) { out[i * 2] = p[i * 3]; out[i * 2 + 1] = p[i * 3 + 2]; }
    return out;
  }

  map(x, z) { return [this.size / 2 + (x - (this.cx ?? 0)) * this.scale, this.size / 2 + (z - (this.cy ?? 0)) * this.scale]; }
  unmap(px, py) { return [(px - this.size / 2) / this.scale + (this.cx ?? 0), (py - this.size / 2) / this.scale + (this.cy ?? 0)]; }

  draw() {
    const r = this.getRenderer();
    if (!r || this.canvas.hidden || this.canvas.classList.contains('under-tower')) return;
    if ((this.source !== (r.layout ?? r.positions) || this.version !== r.layoutVersion)
      && (!(r.draggingHub >= 0) || performance.now() - this.lastRebuild >= 80)) { this.rebuild(); return; }
    if (!this.background) return;
    const key = [...r.cameraState(), r.width, r.height].join(',');
    if (this.cameraKey === key) return;
    this.cameraKey = key;
    const { ctx } = this;
    ctx.drawImage(this.background, 0, 0);
    ctx.strokeStyle = '#5aa9ff';
    ctx.lineWidth = 1.5;
    if (r.view) {
      const w = r.width / r.view.scale;
      const h = r.height / r.view.scale;
      const [x, y] = this.map(r.view.x - w / 2, r.view.y - h / 2);
      ctx.strokeRect(x, y, w * this.scale, h * this.scale);
    } else {
      const t = r.controls.target;
      const p = r.camera.position;
      const dist = p.distanceTo(t);
      const reach = Math.tan(((r.camera.fov / 2) * Math.PI) / 180) * dist;
      const [cx, cy] = this.map(t.x, t.z);
      ctx.beginPath();
      ctx.arc(cx, cy, Math.max(3, reach * this.scale), 0, Math.PI * 2);
      ctx.stroke();
      const [px, py] = this.map(p.x, p.z);
      ctx.fillStyle = '#ffffff';
      ctx.fillRect(px - 2, py - 2, 4, 4);
    }
  }
}
