// Подписи групп поверх сцены (docs/ATLAS.md, раздел 4): HTML — чёткий текст и кириллица без
// шрифтов-текстур; по приоритету (размер и близость), наложения отбрасываются.

import { escapeHtml } from '../shell.js';
import { previewUrl } from './prefetch.js';
import { t } from '../i18n.js';
import { plural } from '../core.js';

const MAX_LABELS = 40;

// Порог зависит от предыдущего состояния. Прозрачность меняется по времени, а не по масштабу.
export function showCover(h, width, scale, wasCover) {
  if (h.kind === 'section') return false;
  const span = (h.shape === 'disc' ? width : Math.max(width, h.h * scale)) + 0.7 * scale;
  const margin = wasCover ? 6 : 0;
  return span >= 49 - margin && span <= 78 + margin && scale < (wasCover ? 18 : 16);
}

export class Labels {
  constructor(layer, model, renderer, onPick) {
    this.layer = layer;
    this.model = model;
    this.renderer = renderer;
    this.onPick = onPick;
    this.pool = [];
    this.covers = true;
    this.compact = new Set();
    this.coverIds = {};
    this.ghosts = new Set();
    this.scheduled = false;
    this.off = renderer.onChange(() => this.schedule());
  }

  schedule() {
    if (this.scheduled) return;
    this.scheduled = true;
    requestAnimationFrame(() => { this.scheduled = false; if (!this.destroyed) this.update(); });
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
      const wpx = (h.shape === 'disc' ? h.r * 2 : h.w) * r.view.scale;
      const compact = this.covers && showCover(h, wpx, r.view.scale, this.compact.has(h.key));
      if (compact) this.compact.add(h.key);
      else this.compact.delete(h.key);
      const t = r.morph.value * r.morph.value * (3 - 2 * r.morph.value);
      const from = r.hubMesh?.geometry.attributes.aFrom.array;
      const dx = from ? (from[k * 2] - h.x) * (1 - t) : 0;
      const dy = from ? (from[k * 2 + 1] - h.y) * (1 - t) : 0;
      const [x, y] = r.toScreen((compact ? h.x : h.labelX) + dx, (compact ? h.y : h.labelY) + dy);
      if (x < -200 || x > r.width + 200 || y < -40 || y > r.height + 60) return;
      const big = h.members.length;
      if (wpx < 26 && big < 200) return;
      const level = big >= 1000 ? 3 : big >= 200 ? 2 : 1;
      cands.push({ h, k, x, y, prio: big * Math.min(1, wpx / 60) + (r.activeHub === k ? 1e9 : 0), level, wpx, compact });
    });
    cands.sort((a, b) => b.prio - a.prio);
    const placed = [];
    const shown = [];
    for (const c of cands) {
      if (shown.length >= 80) break;
      const extra = c.h.core && c.h.core < c.h.members.length ? String(c.h.core).length + 2 : 0;
      const chars = c.h.name.length + String(c.h.members.length).length + extra + 2;
      const w = c.compact ? Math.max(128, Math.min(164, c.wpx)) : Math.min(320, 28 + chars * (c.level === 3 ? 8.6 : c.level === 2 ? 7.6 : 6.8));
      const hgt = c.compact ? 106 : c.level === 3 ? 32 : 28;
      c.width = w;
      const box = c.compact ? [c.x - w / 2 - 6, c.y - hgt / 2 - 6, c.x + w / 2 + 6, c.y + hgt / 2 + 6]
        : c.h.kind === 'section' ? [c.x, c.y - hgt, c.x + w, c.y] : [c.x - w / 2, c.y - hgt, c.x + w / 2, c.y];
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
    // При наведении приоритеты меняются. Кнопка остаётся у своего узла: иначе
    // фокус или нажатие могли перейти на чужой кластер между двумя кадрами.
    const byHub = new Map(this.pool.filter((el) => el.dataset.hub != null).map((el) => [Number(el.dataset.hub), el]));
    const assigned = shown.map((c) => byHub.get(c.k));
    const used = new Set(assigned.filter(Boolean));
    const free = this.pool.filter((el) => !used.has(el));
    assigned.forEach((el, j) => { if (!el) { assigned[j] = free.shift(); used.add(assigned[j]); } });
    this.pool.forEach((el) => { if (!used.has(el)) { el.hidden = true; delete el.dataset.hub; } });
    const neighbours = r.activeHub >= 0 ? r.neighbours(r.activeHub) : null;
    assigned.forEach((el, j) => {
      const c = shown[j];
      const changesShape = !el.hidden && el.dataset.key === c.h.key && el.classList.contains('cluster-overview') !== Boolean(c.compact);
      const animate = changesShape && !r.reduceMotion;
      if (animate) {
        const ghost = el.cloneNode(true);
        ghost.classList.remove('atlas-label');
        ghost.classList.add('label-ghost');
        ghost.inert = true;
        ghost.removeAttribute('data-hub');
        ghost.setAttribute('aria-hidden', 'true');
        this.layer.append(ghost);
        this.ghosts.add(ghost);
        ghost.animate([{ opacity: Number(el.style.opacity) }, { opacity: 0 }], { duration: 108, easing: 'ease-out', fill: 'forwards' }).onfinish = () => {
          ghost.remove();
          this.ghosts.delete(ghost);
        };
      }
      el.dataset.key = c.h.key;
      el.hidden = false;
      el.dataset.hub = String(c.k);
      el.dataset.group = String(c.h.group);
      const near = c.h.core > 0 ? c.h.members.length - c.h.core : 0;
      const count = near ? `${c.h.core} <small>+${near}</small>` : c.h.members.length;
      const text = `<span class="cluster-title">${escapeHtml(c.h.name)}</span><span class="cluster-count">${count}</span>`;
      const group = this.model.groups[c.h.group];
      const chosen = group && this.model.index.get(this.coverIds[group.id]);
      const centre = chosen != null && L.hubOf[chosen] === c.k ? chosen : c.h.members[Math.floor(c.h.members.length / 2)];
      const leftCover = c.h.members[0] === centre ? c.h.members[1] : c.h.members[0];
      const rightCover = c.h.members.at(-1) === centre ? c.h.members.at(-2) : c.h.members.at(-1);
      const samples = [leftCover, centre, rightCover].filter((i, j, all) => i != null && all.indexOf(i) === j);
      const covers = c.compact ? `<span class="cluster-covers">${samples.map((i) => `<img alt="" loading="lazy" draggable="false" src="${previewUrl(this.model.ids[i], 320)}">`).join('')}</span>` : '';
      const html = covers + `<span class="cluster-caption">${text}</span>`;
      // Не менять DOM на каждом кадре полёта: изображения и фокус остаются на месте.
      if (el.dataset.content !== html) { el.innerHTML = html; el.dataset.content = html; }
      el.title = near > 0
        ? t('{name}: {core} кадров темы и {near} ближайших по смыслу (снаружи)', { name: c.h.name, core: c.h.core, near: c.h.members.length - c.h.core })
        : `${c.h.name}: ${plural(c.h.members.length, 'кадр', 'кадра', 'кадров')}`;
      el.className = `atlas-label graph level-${c.level} kind-${c.h.kind}${c.pinned ? ' pinned' : ''}${c.compact ? ' cluster-overview' : ''}${L.mode !== 'focus' ? ' draggable' : ''}${r.draggingHub === c.k ? ' dragging' : ''}`;
      if (L.mode !== 'focus') el.title += ` · ${t('Перетащите за подпись; двойной щелчок — войти')}`;
      el.style.width = c.compact ? `${c.width}px` : '';
      // раздел вида группы — подпись слева над своим блоком; узел — по центру над диском
      const left = c.h.kind === 'section' && !c.pinned;
      el.style.transform = c.pinned
        ? `translate(${Math.round(c.x)}px, ${Math.round(c.y)}px) translate(-50%, 0)`
        : `translate(${Math.round(c.x)}px, ${Math.round(c.y)}px) translate(${left ? '0' : '-50%'}, ${c.compact ? '-50%' : '-100%'})`;
      const opacity = neighbours && !neighbours.has(c.k) ? 0.35 : 1;
      el.classList.toggle('is-current', c.k === r.activeHub);
      el.style.opacity = String(opacity);
      if (changesShape) {
        el.getAnimations().filter(a => a.id === 'label-in').forEach(a => a.cancel());
        if (animate) el.animate([{ opacity: 0.3 }, { opacity }], { id: 'label-in', duration: 165, easing: 'ease-out' });
      }
    });
  }

  ensurePool(count) {
    while (this.pool.length < count) {
      const el = document.createElement('button');
      el.type = 'button';
      el.className = 'atlas-label';
      el.style.width = ''; delete el.dataset.content;
      el.addEventListener('click', e => {
        if (e.detail > 1) return;
        this.onPick?.(this.target(el), false);
      });
      el.addEventListener('dblclick', () => this.onPick?.(this.target(el), true));
      el.addEventListener('keydown', (e) => {
        if (e.key !== 'Enter') return;
        e.preventDefault(); e.stopPropagation(); this.onPick?.(this.target(el), true);
      });
      el.addEventListener('mouseenter', () => this.renderer.setHoverHub?.(Number(el.dataset.hub ?? -1)));
      el.addEventListener('mouseleave', () => this.renderer.setHoverHub?.(-1));
      el.addEventListener('focus', () => this.renderer.setHoverHub?.(Number(el.dataset.hub ?? -1)));
      el.addEventListener('blur', () => this.renderer.setHoverHub?.(-1));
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
      el.title = `${c.g.name} · ${plural(c.g.size, 'кадр', 'кадра', 'кадров')}`;
      el.style.transform = `translate(${Math.round(c.x)}px, ${Math.round(c.y - 14)}px) translateX(-50%)`;
      // туман по глубине: дальние тусклее
      el.style.opacity = String(c.hi ? Math.max(0.35, Math.min(1, 160 / c.depth)) : 0.25);
      el.classList.toggle('kind-' + c.g.kind, true);
    });
  }

  destroy() {
    this.destroyed = true;
    this.off();
    this.pool.forEach(el => el.remove());
    this.ghosts.forEach(el => el.remove());
  }
}

function centres2d(r, g) {
  const b = r.bounds(g.members);
  return b ? b.centre : null;
}
