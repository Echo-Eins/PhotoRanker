// Подписи групп поверх сцены (docs/ATLAS.md, раздел 4): HTML — чёткий текст и кириллица без
// шрифтов-текстур; по приоритету (размер и близость), наложения отбрасываются.

const MAX_LABELS = 40;

export class Labels {
  constructor(layer, model, renderer, onPick) {
    this.layer = layer;
    this.model = model;
    this.renderer = renderer;
    this.onPick = onPick;
    this.pool = [];
    this.scheduled = false;
    this.off = renderer.onChange(() => this.schedule());
  }

  schedule() {
    if (this.scheduled) return;
    this.scheduled = true;
    requestAnimationFrame(() => { this.scheduled = false; this.update(); });
  }

  kinds() {
    const focus = this.model.focusGroup;
    if (!focus) return new Set(['event', 'visual', 'place']);
    if (focus.kind === 'event') return new Set(['series', 'person']);
    return new Set(['series', 'person', 'place', 'animal']);
  }

  update() {
    const m = this.model;
    const r = this.renderer;
    const centres = r.centres ?? (r.positions ? m.centers(r.positions) : null);
    if (!centres) return;
    const kinds = this.kinds();
    const focus = m.focusGroup;
    const cands = [];
    for (const g of m.groups) {
      if (!kinds.has(g.kind) || g === focus) continue;
      let vis = 0;
      for (const i of g.members) if (m.visible[i]) vis++;
      if (!vis) continue;
      const k = g.index * 4;
      const p = r.kind === '2d' ? centres2d(r, g) : [centres[k], centres[k + 1], centres[k + 2]];
      if (!p) continue;
      const [x, y, on] = r.projectPoint(p);
      if (!on) continue;
      const depth = r.kind === '2d' ? 1 : Math.max(1, r.depthOf(p));
      const hi = m.highlight ? g.members.some((i) => m.highlight[i]) : true;
      cands.push({ g, x, y, prio: (Math.sqrt(vis) / depth) * (hi ? 1 : 0.2), depth, hi });
    }
    cands.sort((a, b) => b.prio - a.prio);
    const placed = [];
    const shown = [];
    for (const c of cands) {
      if (shown.length >= MAX_LABELS) break;
      const w = Math.min(220, 8 + c.g.name.length * 7);
      const box = [c.x - w / 2, c.y - 22, c.x + w / 2, c.y - 4];
      if (placed.some((b) => !(box[2] < b[0] || box[0] > b[2] || box[3] < b[1] || box[1] > b[3]))) continue;
      placed.push(box);
      shown.push({ ...c, w });
    }
    while (this.pool.length < shown.length) {
      const el = document.createElement('button');
      el.type = 'button';
      el.className = 'atlas-label';
      el.addEventListener('click', () => this.onPick?.(Number(el.dataset.group), false));
      el.addEventListener('dblclick', () => this.onPick?.(Number(el.dataset.group), true));
      this.layer.append(el);
      this.pool.push(el);
    }
    this.pool.forEach((el, k) => {
      const c = shown[k];
      if (!c) { el.hidden = true; return; }
      el.hidden = false;
      el.dataset.group = String(c.g.index);
      if (el.textContent !== c.g.name) el.textContent = c.g.name;
      el.title = `${c.g.name} · ${c.g.size} кадров`;
      el.style.transform = `translate(${Math.round(c.x)}px, ${Math.round(c.y - 14)}px) translateX(-50%)`;
      // туман по глубине: дальние тусклее
      el.style.opacity = String(c.hi ? Math.max(0.35, Math.min(1, 160 / c.depth)) : 0.25);
      el.classList.toggle('kind-' + c.g.kind, true);
    });
  }

  destroy() { this.off(); this.pool.forEach((el) => el.remove()); }
}

function centres2d(r, g) {
  const b = r.bounds(g.members);
  return b ? b.centre : null;
}
