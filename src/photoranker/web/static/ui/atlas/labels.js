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

  /** Граф: подпись узла — вплотную над его кадрами; крупнее — у крупных узлов; мелкие
   * появляются, когда их диск на экране достаточно велик (как в Obsidian). */
  updateGraph() {
    const r = this.renderer;
    const L = r.layout;
    if (!L) return;
    const cands = [];
    L.hubs.forEach((h, k) => {
      const [x, y] = r.toScreen(h.labelX, h.labelY);
      const wpx = (h.shape === 'disc' ? h.r * 2 : h.w) * r.view.scale;
      if (x < -200 || x > r.width + 200 || y < -40 || y > r.height + 60) return;
      const big = h.members.length;
      if (wpx < 26 && big < 200) return;
      const level = big >= 1000 ? 3 : big >= 200 ? 2 : 1;
      cands.push({ h, k, x, y, prio: big * Math.min(1, wpx / 60) + (r.hoverHub === k ? 1e9 : 0), level, wpx });
    });
    cands.sort((a, b) => b.prio - a.prio);
    const placed = [];
    const shown = [];
    for (const c of cands) {
      if (shown.length >= 80) break;
      const chars = c.h.name.length + String(c.h.members.length).length + 2;
      const w = Math.min(320, 10 + chars * (c.level === 3 ? 8.6 : c.level === 2 ? 7.6 : 6.8));
      const hgt = c.level === 3 ? 24 : 20;
      const box = c.h.kind === 'section' ? [c.x, c.y - hgt, c.x + w, c.y] : [c.x - w / 2, c.y - hgt, c.x + w / 2, c.y];
      if (placed.some((b) => !(box[2] < b[0] || box[0] > b[2] || box[3] < b[1] || box[1] > b[3]))) continue;
      placed.push(box);
      shown.push(c);
    }
    // внутри диска (его подпись ушла за край): название узла — закреплённым вверху
    const [cx, cy] = r.unproject(r.width / 2, r.height / 2);
    const inside = L.hubs.findIndex((h) => (h.shape === 'disc'
      ? Math.hypot(cx - h.x, cy - h.y) <= h.r
      : Math.abs(cx - h.x) <= h.w / 2 && Math.abs(cy - h.y) <= h.h / 2));
    const pinnedHub = inside >= 0 && !shown.some((c) => c.k === inside) ? inside : -1;
    if (pinnedHub >= 0) {
      const h = L.hubs[pinnedHub];
      shown.push({ h, k: pinnedHub, x: r.width / 2, y: 8, level: 3, pinned: true });
    }
    this.ensurePool(shown.length);
    this.pool.forEach((el, j) => {
      const c = shown[j];
      if (!c) { el.hidden = true; return; }
      el.hidden = false;
      el.dataset.hub = String(c.k);
      el.dataset.group = String(c.h.group);
      const text = `${c.h.name} · ${c.h.members.length}`;
      if (el.textContent !== text) el.textContent = text;
      el.title = c.h.core < c.h.members.length
        ? `${c.h.name}: ${c.h.core} кадров сгустка и ${c.h.members.length - c.h.core} ближайших по смыслу (снаружи)`
        : `${c.h.name}: ${c.h.members.length} кадров`;
      el.className = `atlas-label graph level-${c.level} kind-${c.h.kind}${c.pinned ? ' pinned' : ''}`;
      // раздел вида группы — подпись слева над своим блоком; узел — по центру над диском
      const left = c.h.kind === 'section' && !c.pinned;
      el.style.transform = c.pinned
        ? `translate(${Math.round(c.x)}px, ${Math.round(c.y)}px) translate(-50%, 0)`
        : `translate(${Math.round(c.x)}px, ${Math.round(c.y)}px) translate(${left ? '0' : '-50%'}, -100%)`;
      el.style.opacity = r.hoverHub >= 0 && r.hoverHub !== c.k && !r.neighbours(r.hoverHub).has(c.k) ? '0.35' : '1';
    });
  }

  ensurePool(count) {
    while (this.pool.length < count) {
      const el = document.createElement('button');
      el.type = 'button';
      el.className = 'atlas-label';
      el.addEventListener('click', () => this.onPick?.(this.target(el), false));
      el.addEventListener('dblclick', () => this.onPick?.(this.target(el), true));
      el.addEventListener('mouseenter', () => this.renderer.setHoverHub?.(Number(el.dataset.hub ?? -1)));
      el.addEventListener('mouseleave', () => this.renderer.setHoverHub?.(-1));
      this.layer.append(el);
      this.pool.push(el);
    }
  }

  target(el) {
    return { group: Number(el.dataset.group ?? -1), hub: el.dataset.hub != null ? Number(el.dataset.hub) : -1 };
  }

  update() {
    if (this.renderer.kind === 'graph') return this.updateGraph();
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
    this.ensurePool(shown.length);
    this.pool.forEach((el, k) => {
      const c = shown[k];
      if (!c) { el.hidden = true; return; }
      el.hidden = false;
      el.className = 'atlas-label';
      delete el.dataset.hub;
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
