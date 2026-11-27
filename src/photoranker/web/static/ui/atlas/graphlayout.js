// Раскладка графа Атласа (docs/ATLAS.md, раздел 5): узлы — группы (сгустки, события, люди,
// места, решения), кадры — плотным диском или блоком на целочисленной решётке вокруг своего
// узла. Наложений нет по устройству: у каждого кадра своя клетка (сторона клетки — единица
// мира), узлы не пересекаются (сила отталкивания и окончательное разведение). Всё
// детерминировано: тот же вход — те же координаты (без случайности; совпавшие точки
// разводятся золотым углом по номеру).
//
// Чистые функции без DOM и WebGL — их проверяет tests/web/graphlayout_test.mjs.

import { locale, t } from '../i18n.js';

/** Вид группы-узла по раскладке; null — без узлов (свои оси: точечная диаграмма). */
export const HUB_KIND = {
  similarity: 'visual', time: 'event', people: 'person', places: 'place', quality: 'decision', custom: null,
};
const DISC_MODES = new Set(['similarity', 'people', 'places']);
const DECISION_ORDER = ['best', 'keep', 'review', 'duplicate', 'reject'];
const DECISION_TITLES = { best: t('Лучшие'), keep: t('Оставить'), review: t('Проверить'), duplicate: t('Дубликаты'), reject: t('Брак') };
const ORPHAN_TITLES = { visual: t('Без темы'), event: t('Без времени'), person: t('Без людей'), place: t('Без места') };
export const GAP = 2.2; // зазор между узлами, клеток
const LINK_GAP = 7; // длина связи между краями связанных узлов, клеток
const BLOCK_ASPECT = 1.5; // блок «Время» и «Качество» — шире, чем выше (экран шире)
const FORCE_ITER = 320;
const MAX_FORCE_HUBS = 1500; // больше узлов — раскладка рядами (сила — O(n²))

// ---- решётка диска: клетки по удалению от центра ----
let discCache = new Float32Array(0);
/** Первые n клеток целочисленной решётки, по возрастанию удаления от центра (при равном —
 * по углу): диск растёт кольцами, середина заполнена всегда. */
export function discCells(n) {
  if (discCache.length / 2 >= n) return discCache;
  let r = Math.max(4, Math.ceil(Math.sqrt(n / Math.PI)) + 2);
  for (;;) {
    const pts = [];
    for (let y = -r; y <= r; y++) for (let x = -r; x <= r; x++) if (x * x + y * y <= r * r) pts.push([x, y]);
    if (pts.length >= n) {
      pts.sort((a, b) => (a[0] * a[0] + a[1] * a[1]) - (b[0] * b[0] + b[1] * b[1]) || Math.atan2(a[1], a[0]) - Math.atan2(b[1], b[0]));
      discCache = new Float32Array(pts.length * 2);
      pts.forEach(([x, y], k) => { discCache[k * 2] = x; discCache[k * 2 + 1] = y; });
      return discCache;
    }
    r = Math.ceil(r * 1.3);
  }
}

/** Радиус диска из n клеток (до внешнего края клетки). */
export function discRadius(n) {
  if (n <= 0) return 0.5;
  const cells = discCells(n);
  const k = n - 1;
  return Math.hypot(cells[k * 2], cells[k * 2 + 1]) + Math.SQRT1_2;
}

/** Блок из n клеток в порядке чтения: [столбцы, строки]. */
export function blockShape(n) {
  const cols = Math.max(1, Math.min(n, Math.ceil(Math.sqrt(n * BLOCK_ASPECT))));
  return [cols, Math.max(1, Math.ceil(n / cols))];
}

/**
 * Раскладка.
 * @param {object} m — данные модели: n, visible, groups ({index, kind, name, members, gone}),
 *   photoGroups, decision, decisionNames, score, t, sim (Float32Array n×3 «Сходства» или null),
 *   gps (массив [lat, lon] | null или null), hubEdges ([{a, b, w, kind}] — номера групп),
 *   customAxes ([номера-признаки → массивы значений] для «своих осей»)
 * @param {string} mode — раскладка (similarity, time, people, places, quality, custom)
 */
export function graphLayout(m, mode) {
  const kind = HUB_KIND[mode];
  const pos = new Float32Array(m.n * 2).fill(NaN);
  const hubOf = new Int32Array(m.n).fill(-1);
  const soft = new Uint8Array(m.n);
  const visible = [];
  for (let i = 0; i < m.n; i++) if (m.visible[i]) visible.push(i);
  if (kind === null) return scatter(m, visible, pos, hubOf, soft);

  // ---- кадры по узлам ----
  const hubs = [];
  const byKey = new Map();
  const hubFor = (key, make) => {
    let h = byKey.get(key);
    if (h === undefined) {
      h = hubs.length;
      byKey.set(key, h);
      hubs.push({ key, members: [], core: 0, ...make() });
    }
    return h;
  };
  const firstOf = (i, k) => {
    for (const g of m.photoGroups[i]) if (m.groups[g].kind === k && !m.groups[g].gone) return g;
    return -1;
  };
  const orphans = [];
  for (const i of visible) {
    if (kind === 'decision') {
      const d = m.decisionNames[m.decision[i]] ?? 'review';
      hubOf[i] = hubFor(`decision:${d}`, () => ({ name: DECISION_TITLES[d] ?? d, kind: 'decision', group: -1, decision: d }));
      continue;
    }
    const g = firstOf(i, kind);
    if (g < 0) { orphans.push(i); continue; }
    hubOf[i] = hubFor(`group:${g}`, () => ({ name: m.groups[g].name, kind, group: g }));
  }
  for (const i of visible) if (hubOf[i] >= 0) hubs[hubOf[i]].members.push(i);
  for (const h of hubs) h.core = h.members.length;
  // без группы: в «Сходстве» — к ближайшему по смыслу сгустку (внешние кольца его диска, это
  // видно); дальше трёх его радиусов или без векторов — в узел «Без темы»
  const distOf = new Float32Array(m.n);
  if (orphans.length) {
    const near = kind === 'visual' && m.sim && hubs.length ? nearestHub(m.sim, hubs, orphans, distOf) : null;
    for (let k = 0; k < orphans.length; k++) {
      const i = orphans[k];
      let h = near ? near[k] : -1;
      if (h >= 0) soft[i] = 1;
      else h = hubFor(`orphans:${kind}`, () => ({ name: ORPHAN_TITLES[kind] ?? t('Прочее'), kind: 'orphans', group: -1 }));
      hubOf[i] = h;
      hubs[h].members.push(i);
    }
  }

  // ---- порядок внутри узла и форма ----
  const rank = new Int8Array(m.n);
  for (let i = 0; i < m.n; i++) {
    const d = m.decisionNames[m.decision[i]];
    const r = DECISION_ORDER.indexOf(d);
    rank[i] = r < 0 ? 2 : r;
  }
  const score = (i) => (Number.isFinite(m.score[i]) ? m.score[i] : -Infinity);
  const time = (i) => (Number.isFinite(m.t[i]) ? m.t[i] : Infinity);
  const disc = DISC_MODES.has(mode);
  for (const h of hubs) {
    if (mode === 'time') h.members.sort((a, b) => time(a) - time(b) || a - b);
    else if (mode === 'quality') h.members.sort((a, b) => score(b) - score(a) || a - b);
    else {
      // ядро: лучшие в середине; соседи по смыслу — снаружи, ближние первыми
      h.members.sort((a, b) => soft[a] - soft[b] || (soft[a] ? distOf[a] - distOf[b] : rank[a] - rank[b] || score(b) - score(a)) || a - b);
    }
    if (disc) {
      h.shape = 'disc';
      h.r = discRadius(h.members.length);
      h.coreR = h.core < h.members.length ? discRadius(h.core) : h.r;
    } else {
      h.shape = 'block';
      [h.cols, h.rows] = blockShape(h.members.length);
      h.w = h.cols;
      h.h = h.rows;
      h.r = Math.hypot(h.w, h.h) / 2;
    }
    h.t0 = h.members.reduce((a, i) => Math.min(a, time(i)), Infinity);
  }

  // ---- места узлов ----
  if (disc && hubs.length <= MAX_FORCE_HUBS) placeForce(m, mode, hubs);
  else placeRows(mode, hubs);

  // ---- кадры по клеткам ----
  for (const h of hubs) {
    if (h.shape === 'disc') {
      const cells = discCells(h.members.length);
      h.members.forEach((i, k) => { pos[i * 2] = h.x + cells[k * 2]; pos[i * 2 + 1] = h.y + cells[k * 2 + 1]; });
    } else {
      // блок: левый верхний угол клетки (0, 0) — в (x − w/2 + 0.5, y − h/2 + 0.5)
      const x0 = h.x - h.w / 2 + 0.5;
      const y0 = h.y - h.h / 2 + 0.5;
      h.members.forEach((i, k) => { pos[i * 2] = x0 + (k % h.cols); pos[i * 2 + 1] = y0 + Math.floor(k / h.cols); });
    }
    // подпись — вплотную над верхним рядом своих кадров (у диска крайние клетки — по
    // диагонали, описанная окружность выше ряда на 1–2 клетки)
    let top = Infinity;
    for (const i of h.members) top = Math.min(top, pos[i * 2 + 1]);
    h.labelX = h.x;
    h.labelY = top - 0.9;
  }

  // ---- связи узлов ----
  const hubOfGroup = new Map();
  hubs.forEach((h, k) => { if (h.group >= 0) hubOfGroup.set(h.group, k); });
  const edges = [];
  if (mode === 'similarity' || mode === 'people') {
    for (const e of m.hubEdges ?? []) {
      const a = hubOfGroup.get(e.a);
      const b = hubOfGroup.get(e.b);
      if (a !== undefined && b !== undefined && a !== b) edges.push({ a, b, w: e.w, kind: e.kind });
    }
  }
  return { mode, hubs, pos, hubOf, soft, edges, bounds: boundsOf(pos, hubs) };
}

/** Ближайший сгусток каждого кадра без сгустка (по «Сходству» в 3D); −1 — далеко. */
function nearestHub(sim, hubs, orphans, distOf) {
  const cx = new Float64Array(hubs.length * 3);
  const spread = new Float64Array(hubs.length);
  hubs.forEach((h, k) => {
    let x = 0; let y = 0; let z = 0;
    for (const i of h.members) { x += sim[i * 3]; y += sim[i * 3 + 1]; z += sim[i * 3 + 2]; }
    const c = Math.max(1, h.members.length);
    cx[k * 3] = x / c; cx[k * 3 + 1] = y / c; cx[k * 3 + 2] = z / c;
    let s = 0;
    for (const i of h.members) s += (sim[i * 3] - cx[k * 3]) ** 2 + (sim[i * 3 + 1] - cx[k * 3 + 1]) ** 2 + (sim[i * 3 + 2] - cx[k * 3 + 2]) ** 2;
    spread[k] = Math.sqrt(s / c);
  });
  let typical = 0;
  for (let k = 0; k < hubs.length; k++) typical += spread[k];
  typical = Math.max(1e-3, typical / hubs.length);
  const out = new Int32Array(orphans.length).fill(-1);
  orphans.forEach((i, j) => {
    let best = -1;
    let bd = Infinity;
    for (let k = 0; k < hubs.length; k++) {
      const d = (sim[i * 3] - cx[k * 3]) ** 2 + (sim[i * 3 + 1] - cx[k * 3 + 1]) ** 2 + (sim[i * 3 + 2] - cx[k * 3 + 2]) ** 2;
      if (d < bd) { bd = d; best = k; }
    }
    const d = Math.sqrt(bd);
    distOf[i] = d;
    // дальше трёх «разбросов» сгустка (у малых — типичного) — это уже не его соседство
    if (best >= 0 && d <= 3 * Math.max(spread[best], typical)) out[j] = best;
  });
  return out;
}

/** Узлы-диски: начальные места по смыслу (центры сгустков, география), затем сила:
 * связи стягивают похожие узлы, столкновения разводят, слабое притяжение к началу. */
function placeForce(m, mode, hubs) {
  const n = hubs.length;
  const seeds = new Float64Array(n * 2);
  if (mode === 'similarity' && m.sim) {
    const c = hubs.map((h) => centroid(m.sim, h.members.slice(0, h.core || h.members.length)));
    const p = pca2(c);
    p.forEach(([x, y], k) => { seeds[k * 2] = x; seeds[k * 2 + 1] = y; });
  } else if (mode === 'places' && m.gps) {
    const geo = hubs.map((h) => meanGps(m.gps, h.members));
    const known = geo.filter(Boolean);
    const lat0 = known.reduce((a, g) => a + g[0], 0) / Math.max(1, known.length);
    const lon0 = known.reduce((a, g) => a + g[1], 0) / Math.max(1, known.length);
    geo.forEach((g, k) => {
      if (!g) return void golden(seeds, k, n);
      // азимутальная с логарифмом расстояния — город и другая страна в одном кадре
      const dx = (g[1] - lon0) * Math.cos((lat0 * Math.PI) / 180);
      const dy = -(g[0] - lat0);
      const d = Math.hypot(dx, dy);
      const s = d > 0 ? Math.log1p(d * 50) / d : 0;
      seeds[k * 2] = dx * s;
      seeds[k * 2 + 1] = dy * s;
    });
  } else {
    for (let k = 0; k < n; k++) golden(seeds, k, n);
  }
  // масштаб начальных мест — под суммарную площадь узлов
  let area = 0;
  for (const h of hubs) area += (h.r + GAP + LINK_GAP / 2) ** 2;
  const target = Math.sqrt(area) * 1.15;
  let spread = 0;
  for (let k = 0; k < n; k++) spread = Math.max(spread, Math.hypot(seeds[k * 2], seeds[k * 2 + 1]));
  const sc = spread > 1e-9 ? target / spread : 1;
  const x = new Float64Array(n);
  const y = new Float64Array(n);
  for (let k = 0; k < n; k++) {
    x[k] = seeds[k * 2] * sc;
    y[k] = seeds[k * 2 + 1] * sc;
    seeds[k * 2] = x[k];
    seeds[k * 2 + 1] = y[k];
  }
  separateCoincident(x, y);
  const mass = hubs.map((h) => h.r * h.r + 1);
  const links = [];
  if (mode === 'similarity' || mode === 'people') {
    const of = new Map();
    hubs.forEach((h, k) => { if (h.group >= 0) of.set(h.group, k); });
    for (const e of m.hubEdges ?? []) {
      const a = of.get(e.a);
      const b = of.get(e.b);
      if (a !== undefined && b !== undefined && a !== b) links.push([a, b, Math.max(0.1, Math.min(1, e.w ?? 0.5))]);
    }
  }
  for (let it = 0; it < FORCE_ITER; it++) {
    const alpha = 1 - it / FORCE_ITER;
    for (const [a, b, w] of links) {
      const dx = x[b] - x[a];
      const dy = y[b] - y[a];
      const d = Math.hypot(dx, dy) || 1e-6;
      // связь должна быть видна: узлы-диски велики, вплотную она сжалась бы в несколько пикселей
      const rest = hubs[a].r + hubs[b].r + LINK_GAP + 0.25 * (hubs[a].r + hubs[b].r);
      const f = ((d - rest) / d) * 0.08 * w * alpha;
      const ma = mass[b] / (mass[a] + mass[b]);
      x[a] += dx * f * ma; y[a] += dy * f * ma;
      x[b] -= dx * f * (1 - ma); y[b] -= dy * f * (1 - ma);
    }
    for (let k = 0; k < n; k++) {
      // к своему месту по смыслу и слабо — к началу (компактность)
      x[k] += (seeds[k * 2] - x[k]) * 0.03 * alpha - x[k] * 0.004 * alpha;
      y[k] += (seeds[k * 2 + 1] - y[k]) * 0.03 * alpha - y[k] * 0.004 * alpha;
    }
    collide(x, y, hubs, mass, 1, ROUND_MARGIN);
  }
  // до конца: с запасом на округление к решётке (центр сдвигается не больше чем на √½, два
  // узла сближаются не больше чем на √2)
  for (let pass = 0; pass < 500 && collide(x, y, hubs, mass, 1, ROUND_MARGIN); pass++);
  hubs.forEach((h, k) => { h.x = Math.round(x[k]); h.y = Math.round(y[k]); });
  for (let pass = 0; pass < 500; pass++) {
    for (let k = 0; k < n; k++) { x[k] = hubs[k].x; y[k] = hubs[k].y; }
    if (!collide(x, y, hubs, mass, 1, ROUND_MARGIN)) break;
    hubs.forEach((h, k) => { h.x = Math.round(x[k]); h.y = Math.round(y[k]); });
  }
}
const ROUND_MARGIN = 1.5;

/** Развести пересекающиеся узлы; true — было что разводить. */
function collide(x, y, hubs, mass, strength, extra = 0) {
  let any = false;
  const n = hubs.length;
  for (let a = 0; a < n; a++) {
    for (let b = a + 1; b < n; b++) {
      const min = hubs[a].r + hubs[b].r + GAP + extra;
      let dx = x[b] - x[a];
      let dy = y[b] - y[a];
      if (Math.abs(dx) >= min || Math.abs(dy) >= min) continue;
      let d = Math.hypot(dx, dy);
      if (d >= min) continue;
      any = true;
      if (d < 1e-9) { const t = (a + 1) * 2.399963; dx = Math.cos(t); dy = Math.sin(t); d = 1; }
      const push = ((min - d) / d) * strength;
      const ma = mass[b] / (mass[a] + mass[b]);
      x[a] -= dx * push * ma; y[a] -= dy * push * ma;
      x[b] += dx * push * (1 - ma); y[b] += dy * push * (1 - ma);
    }
  }
  return any;
}

function separateCoincident(x, y) {
  const seen = new Map();
  for (let k = 0; k < x.length; k++) {
    const key = `${x[k].toFixed(6)},${y[k].toFixed(6)}`;
    const c = seen.get(key) ?? 0;
    if (c) { const t = k * 2.399963; x[k] += Math.cos(t) * 0.5 * c; y[k] += Math.sin(t) * 0.5 * c; }
    seen.set(key, c + 1);
  }
}

/** Узлы-блоки рядами по порядку (время событий, решения), как текст: слева направо. */
function placeRows(mode, hubs) {
  const order = hubs.map((_, k) => k);
  if (mode === 'quality') order.sort((a, b) => DECISION_ORDER.indexOf(hubs[a].decision) - DECISION_ORDER.indexOf(hubs[b].decision));
  else order.sort((a, b) => hubs[a].t0 - hubs[b].t0 || (hubs[a].kind === 'orphans') - (hubs[b].kind === 'orphans') || a - b);
  let area = 0;
  let widest = 0;
  for (const h of hubs) {
    const w = h.shape === 'disc' ? h.r * 2 : h.w;
    const hh = h.shape === 'disc' ? h.r * 2 : h.h;
    area += (w + GAP * 2) * (hh + GAP * 2);
    widest = Math.max(widest, w);
  }
  const rowW = Math.max(widest, Math.sqrt(area) * 1.6);
  let cx = 0;
  let cy = 0;
  let rowH = 0;
  for (const k of order) {
    const h = hubs[k];
    const w = h.shape === 'disc' ? h.r * 2 : h.w;
    const hh = h.shape === 'disc' ? h.r * 2 : h.h;
    if (cx > 0 && cx + w > rowW) { cx = 0; cy += rowH + GAP * 2 + 1; rowH = 0; }
    // центр — на половине клетки, если сторона нечётная: кадры встают в целые клетки
    h.x = cx + w / 2;
    h.y = cy + hh / 2;
    if (h.shape === 'block') { h.x = Math.round(h.x - (h.w % 2) / 2) + (h.w % 2) / 2; h.y = Math.round(h.y - (h.h % 2) / 2) + (h.h % 2) / 2; } else { h.x = Math.round(h.x); h.y = Math.round(h.y); }
    cx += w + GAP * 2;
    rowH = Math.max(rowH, hh);
  }
}

/** Свои оси: две оси по квантилям, кадр — в ближайшую свободную клетку (наложений нет). */
function scatter(m, visible, pos, hubOf, soft) {
  const n = visible.length;
  const side = Math.max(4, Math.ceil(Math.sqrt(n * 2.2)));
  const pad = Math.ceil(Math.sqrt(n)) + 4; // свободное поле вокруг: сюда вытесняются густые места
  const W = side + pad * 2;
  const taken = new Uint8Array(W * W);
  const [ax, ay] = m.customAxes ?? [null, null];
  const order = [...visible].sort((a, b) => (m.score[b] || 0) - (m.score[a] || 0) || a - b);
  for (const i of order) {
    const tx = pad + Math.round((ax?.[i] ?? 0.5) * (side - 1));
    const ty = pad + Math.round((1 - (ay?.[i] ?? 0.5)) * (side - 1));
    const [cx, cy] = nearestFree(taken, W, tx, ty);
    taken[cy * W + cx] = 1;
    pos[i * 2] = cx - pad;
    pos[i * 2 + 1] = cy - pad;
  }
  return { mode: 'custom', hubs: [], pos, hubOf, soft, edges: [], bounds: boundsOf(pos, []), axes: side };
}

/** Ближайшая свободная клетка: кольцами по Чебышёву, в кольце — ближайшая по Евклиду. */
function nearestFree(taken, W, x, y) {
  if (!taken[y * W + x]) return [x, y];
  for (let r = 1; r < W; r++) {
    let best = -1;
    let bd = Infinity;
    for (let dy = -r; dy <= r; dy++) {
      const yy = y + dy;
      if (yy < 0 || yy >= W) continue;
      const step = Math.abs(dy) === r ? 1 : 2 * r; // внутренние строки кольца — только края
      for (let dx = -r; dx <= r; dx += step) {
        const xx = x + dx;
        if (xx < 0 || xx >= W || taken[yy * W + xx]) continue;
        const d = dx * dx + dy * dy;
        if (d < bd) { bd = d; best = yy * W + xx; }
      }
    }
    if (best >= 0) return [best % W, Math.floor(best / W)];
  }
  throw new Error(t('поле своих осей переполнено'));
}

function boundsOf(pos, hubs) {
  let x0 = Infinity; let y0 = Infinity; let x1 = -Infinity; let y1 = -Infinity;
  for (let k = 0; k < pos.length; k += 2) {
    const x = pos[k];
    if (Number.isNaN(x)) continue;
    const y = pos[k + 1];
    if (x < x0) x0 = x; if (x > x1) x1 = x;
    if (y < y0) y0 = y; if (y > y1) y1 = y;
  }
  for (const h of hubs) { y0 = Math.min(y0, h.labelY - 2); }
  if (!Number.isFinite(x0)) return { x0: -1, y0: -1, x1: 1, y1: 1 };
  return { x0: x0 - 0.5, y0: y0 - 0.5, x1: x1 + 0.5, y1: y1 + 0.5 };
}

function centroid(sim, members) {
  const c = [0, 0, 0];
  for (const i of members) { c[0] += sim[i * 3]; c[1] += sim[i * 3 + 1]; c[2] += sim[i * 3 + 2]; }
  const k = Math.max(1, members.length);
  return c.map((v) => v / k);
}

function meanGps(gps, members) {
  let la = 0; let lo = 0; let k = 0;
  for (const i of members) { const g = gps[i]; if (g) { la += g[0]; lo += g[1]; k++; } }
  return k ? [la / k, lo / k] : null;
}

/** Две главные компоненты набора точек (степенной итерацией; знак — к первой точке). */
function pca2(points) {
  const n = points.length;
  if (n < 3) return points.map((_, k) => [Math.cos(k * 2.4), Math.sin(k * 2.4)]);
  const d = points[0].length;
  const mean = new Array(d).fill(0);
  for (const p of points) for (let j = 0; j < d; j++) mean[j] += p[j] / n;
  const X = points.map((p) => p.map((v, j) => v - mean[j]));
  const cov = Array.from({ length: d }, () => new Array(d).fill(0));
  for (const r of X) for (let a = 0; a < d; a++) for (let b = 0; b < d; b++) cov[a][b] += r[a] * r[b];
  const comps = [];
  for (let c = 0; c < 2; c++) {
    let v = Array.from({ length: d }, (_, j) => 1 / Math.sqrt(d) + j * 1e-3);
    for (let it = 0; it < 100; it++) {
      let w = cov.map((row) => row.reduce((s, x, j) => s + x * v[j], 0));
      for (const u of comps) { const dot = w.reduce((s, x, j) => s + x * u[j], 0); w = w.map((x, j) => x - dot * u[j]); }
      const norm = Math.hypot(...w) || 1;
      v = w.map((x) => x / norm);
    }
    comps.push(v);
  }
  return X.map((r) => comps.map((u) => r.reduce((s, x, j) => s + x * u[j], 0)));
}

function golden(seeds, k, n) {
  const r = Math.sqrt((k + 0.5) / Math.max(1, n));
  const t = k * 2.399963;
  seeds[k * 2] = Math.cos(t) * r;
  seeds[k * 2 + 1] = Math.sin(t) * r;
}

/** Пересекаются ли кадры (клетки) — для проверок: true — наложение есть. */
export function overlaps(pos, size = 1) {
  const seen = new Map();
  for (let k = 0; k < pos.length; k += 2) {
    if (Number.isNaN(pos[k])) continue;
    const key = `${Math.round(pos[k] / size * 2)},${Math.round(pos[k + 1] / size * 2)}`;
    if (seen.has(key)) return true;
    seen.set(key, k);
  }
  // соседи ближе стороны клетки (решётки разных узлов не совпадают по сетке)
  const cells = new Map();
  for (let k = 0; k < pos.length; k += 2) {
    if (Number.isNaN(pos[k])) continue;
    const cx = Math.floor(pos[k]);
    const cy = Math.floor(pos[k + 1]);
    for (let dy = -1; dy <= 1; dy++) {
      for (let dx = -1; dx <= 1; dx++) {
        for (const j of cells.get(`${cx + dx},${cy + dy}`) ?? []) {
          if (Math.abs(pos[j] - pos[k]) < size - 1e-6 && Math.abs(pos[j + 1] - pos[k + 1]) < size - 1e-6) return true;
        }
      }
    }
    const key = `${cx},${cy}`;
    if (!cells.has(key)) cells.set(key, []);
    cells.get(key).push(k);
  }
  return false;
}

// ---- вид группы: её кадры по выбранному порядку, разделами сверху вниз ----

/** Порядки кадров внутри группы (вид группы и «башня»). */
export const ORDERS = {
  defects: t('брак сверху'),
  quality: t('по качеству'),
  similar: t('по сходству'),
  time: t('по времени'),
  blur: t('по резкости: мягкие сверху'),
  exposure: t('по экспозиции: крайние сверху'),
};
const SECTION_GAP = 1.8; // строк между разделами: место подписи раздела

/**
 * Последовательность кадров группы и её разделы: { seq: [кадр…], sections: [{ title, start,
 * end }] } (end — не включая). Брак сверху — Брак, Проверить, Дубликаты, затем остальные от
 * лучших; по сходству — цепочка ближайших по смыслу (похожие подряд), разделы — на скачках;
 * по времени — по дням (в один день — по часам).
 */
export function focusSequence(m, members, order) {
  const score = (i) => (Number.isFinite(m.score[i]) ? m.score[i] : -Infinity);
  const time = (i) => (Number.isFinite(m.t[i]) ? m.t[i] : Infinity);
  const dec = (i) => m.decisionNames[m.decision[i]] ?? 'review';
  const byScore = (a, b) => score(b) - score(a) || time(a) - time(b) || a - b;
  const sections = [];
  let seq = [];
  const section = (title, list) => {
    if (!list.length) return;
    sections.push({ title, start: seq.length, end: seq.length + list.length });
    seq = seq.concat(list);
  };
  if (order === 'defects' || order === 'quality') {
    const of = (d) => members.filter((i) => dec(i) === d);
    if (order === 'defects') {
      // брак — сначала худшие (что выбросить — видно первым); проверить и дубликаты — от лучших
      section(DECISION_TITLES.reject, of('reject').sort((a, b) => score(a) - score(b) || a - b));
      section(DECISION_TITLES.review, of('review').sort(byScore));
      section(DECISION_TITLES.duplicate, of('duplicate').sort(byScore));
      section(t('Остальные — по качеству'), members.filter((i) => ['best', 'keep'].includes(dec(i))).sort(byScore));
    } else {
      for (const d of ['best', 'keep', 'review', 'duplicate', 'reject']) section(DECISION_TITLES[d], of(d).sort(byScore));
    }
    const rest = members.filter((i) => !['reject', 'review', 'duplicate', 'best', 'keep'].includes(dec(i)));
    section(t('Без решения'), rest.sort(byScore));
  } else if (order === 'similar' && m.sim) {
    const chain = similarityChain(m.sim, members, score);
    // разделы — где следующий кадр заметно дальше обычного шага цепочки
    const steps = [];
    for (let k = 1; k < chain.length; k++) steps.push(dist3(m.sim, chain[k - 1], chain[k]));
    const typical = median(steps) || 1;
    let start = 0;
    let part = 1;
    for (let k = 1; k <= chain.length; k++) {
      const jump = k < chain.length && steps[k - 1] > typical * 3 && k - start >= 4;
      if (k === chain.length || jump) {
        section(t('Похожие · {n}', { n: part++ }), chain.slice(start, k));
        start = k;
      }
    }
  } else if (order === 'time') {
    const sorted = [...members].sort((a, b) => time(a) - time(b) || a - b);
    const known = sorted.filter((i) => Number.isFinite(m.t[i]));
    const day = (i) => new Date(m.t[i] * 1000).toISOString().slice(0, 10);
    const oneDay = known.length && day(known[0]) === day(known[known.length - 1]);
    const keyOf = (i) => (oneDay ? new Date(m.t[i] * 1000).toISOString().slice(0, 13) : day(i));
    const title = (i) => {
      const d = new Date(m.t[i] * 1000);
      const opts = oneDay ? { timeZone: 'UTC', day: 'numeric', month: 'long', hour: '2-digit', minute: '2-digit' } : { timeZone: 'UTC', day: 'numeric', month: 'long', year: 'numeric' };
      return d.toLocaleString(locale, opts);
    };
    let start = 0;
    for (let k = 1; k <= known.length; k++) {
      if (k === known.length || keyOf(known[k]) !== keyOf(known[start])) {
        section(title(known[start]), known.slice(start, k));
        start = k;
      }
    }
    section(ORPHAN_TITLES.event, sorted.filter((i) => !Number.isFinite(m.t[i])));
  } else if (order === 'blur') {
    const blur = (i) => (Number.isFinite(m.blur?.[i]) ? m.blur[i] : -Infinity);
    section(t('Мягкие сверху'), members.filter((i) => Number.isFinite(m.blur?.[i])).sort((a, b) => blur(b) - blur(a) || a - b));
    section(t('Без оценки резкости'), members.filter((i) => !Number.isFinite(m.blur?.[i])).sort(byScore));
  } else if (order === 'exposure') {
    // экспозиция объекта — медиана яркости 0…1; крайние (тёмные и пересвеченные) — сверху
    const off = (i) => (Number.isFinite(m.exposure[i]) ? Math.abs(m.exposure[i] - 0.5) : -1);
    section(t('Крайние сверху'), members.filter((i) => Number.isFinite(m.exposure[i])).sort((a, b) => off(b) - off(a) || a - b));
    section(t('Без оценки экспозиции'), members.filter((i) => !Number.isFinite(m.exposure[i])).sort(byScore));
  } else {
    section(t('По качеству'), [...members].sort(byScore));
  }
  return { seq, sections };
}

/**
 * Цепочка ближайших по смыслу (жадно, от лучшего кадра): соседи в цепочке — похожие.
 * Ближайший ищется по сетке в пространстве «Сходства» (кольцами от клетки кадра), а когда
 * кадров осталось мало — перебором: 15 000 кадров — доли секунды, а не n².
 */
export function similarityChain(sim, members, score) {
  const n = members.length;
  if (n < 3) return [...members];
  let start = 0;
  for (let k = 1; k < n; k++) if (score(members[k]) > score(members[start]) || (score(members[k]) === score(members[start]) && members[k] < members[start])) start = k;
  const alive = new Uint8Array(n).fill(1);
  const lo = [Infinity, Infinity, Infinity];
  const hi = [-Infinity, -Infinity, -Infinity];
  for (const i of members) for (let d = 0; d < 3; d++) { lo[d] = Math.min(lo[d], sim[i * 3 + d]); hi[d] = Math.max(hi[d], sim[i * 3 + d]); }
  const span = hi.map((h, d) => Math.max(h - lo[d], 1e-6));
  // клетка — около двух кадров; по каждой оси не больше 64 клеток
  const cell = Math.max(Math.cbrt((span[0] * span[1] * span[2]) / (n / 2)), Math.max(...span) / 64);
  const dims = span.map((w) => Math.max(1, Math.min(64, Math.ceil(w / cell))));
  const at = (k, d) => Math.min(dims[d] - 1, Math.floor((sim[members[k] * 3 + d] - lo[d]) / cell));
  const cellOf = new Int32Array(n);
  const buckets = new Map();
  for (let k = 0; k < n; k++) {
    const c = (at(k, 0) * dims[1] + at(k, 1)) * dims[2] + at(k, 2);
    cellOf[k] = c;
    if (!buckets.has(c)) buckets.set(c, []);
    buckets.get(c).push(k);
  }
  let left = n;
  const take = (k) => {
    alive[k] = 0;
    left--;
  };
  const better = (k, d, best, bd) => d < bd || (d === bd && best >= 0 && members[k] < members[best]);
  const nearest = (cur) => {
    const a = members[cur];
    let best = -1;
    let bd = Infinity;
    if (left <= 256) {
      for (let k = 0; k < n; k++) {
        if (!alive[k]) continue;
        const d = dist3(sim, a, members[k]);
        if (better(k, d, best, bd)) { bd = d; best = k; }
      }
      return best;
    }
    const c0 = [at(cur, 0), at(cur, 1), at(cur, 2)];
    const maxR = Math.max(...dims);
    for (let r = 0; r <= maxR; r++) {
      for (let x = c0[0] - r; x <= c0[0] + r; x++) {
        if (x < 0 || x >= dims[0]) continue;
        for (let y = c0[1] - r; y <= c0[1] + r; y++) {
          if (y < 0 || y >= dims[1]) continue;
          for (let z = c0[2] - r; z <= c0[2] + r; z++) {
            if (z < 0 || z >= dims[2]) continue;
            if (Math.max(Math.abs(x - c0[0]), Math.abs(y - c0[1]), Math.abs(z - c0[2])) !== r) continue;
            const list = buckets.get((x * dims[1] + y) * dims[2] + z);
            if (!list) continue;
            for (const k of list) {
              if (!alive[k]) continue;
              const d = dist3(sim, a, members[k]);
              if (better(k, d, best, bd)) { bd = d; best = k; }
            }
          }
        }
      }
      // всё, что дальше кольца r, — не ближе r клеток: найденный ближе — он и есть
      if (best >= 0 && bd < r * cell) return best;
    }
    return best;
  };
  const out = [members[start]];
  take(start);
  let cur = start;
  while (left > 0) {
    const next = nearest(cur);
    take(next);
    out.push(members[next]);
    cur = next;
  }
  return out;
}

function dist3(sim, a, b) {
  return Math.hypot(sim[a * 3] - sim[b * 3], sim[a * 3 + 1] - sim[b * 3 + 1], sim[a * 3 + 2] - sim[b * 3 + 2]);
}

function median(xs) {
  if (!xs.length) return 0;
  const s = [...xs].sort((a, b) => a - b);
  return s[Math.floor(s.length / 2)];
}

/**
 * Вид группы: её (видимые) кадры блоками-разделами сверху вниз, ширина — под пропорции экрана
 * (aspect = ширина / высота сцены). Узлы — разделы (подписи — над ними).
 */
export function focusLayout(m, order, aspect = 1.6) {
  const pos = new Float32Array(m.n * 2).fill(NaN);
  const hubOf = new Int32Array(m.n).fill(-1);
  const soft = new Uint8Array(m.n);
  const members = [];
  for (let i = 0; i < m.n; i++) if (m.visible[i]) members.push(i);
  const { seq, sections } = focusSequence(m, members, order);
  const cols = Math.max(4, Math.min(seq.length || 1, Math.round(Math.sqrt(seq.length * Math.max(0.5, aspect) * 0.85))));
  const hubs = [];
  let y = 0;
  sections.forEach((sec, k) => {
    const list = seq.slice(sec.start, sec.end);
    const rows = Math.ceil(list.length / cols);
    const w = Math.min(cols, list.length);
    list.forEach((i, j) => {
      pos[i * 2] = (j % cols) + 0.5;
      pos[i * 2 + 1] = y + Math.floor(j / cols) + 0.5;
      hubOf[i] = k;
    });
    hubs.push({
      key: `section:${order}:${k}`, name: sec.title, kind: 'section', group: -1, members: list, core: list.length,
      shape: 'block', cols, rows, w, h: rows, x: w / 2, y: y + rows / 2, r: Math.hypot(w, rows) / 2,
      labelX: 0, labelY: y - 0.45, t0: 0,
    });
    y += rows + SECTION_GAP;
  });
  return { mode: 'focus', order, hubs, pos, hubOf, soft, edges: [], bounds: boundsOf(pos, hubs), sequence: seq, sections, cols };
}

// ---- башня группы (tower.js): кадры по спирали на стене цилиндра ----

export const PITCH = 1.14; // шаг по витку: карточка (1) и зазор
export const RISE = 1.24; // подъём витка: карточка и зазор
export const TOWER_GAP = 1.0; // над разделом башни: кольцо и подпись

/**
 * Места кадров башни: k-й по порядку — угол θ (непрерывный, по витку) и высота y (вниз от 0).
 * Разделы начинаются с нового витка (θ кратен 2π) и ниже на TOWER_GAP.
 * Возвращает { P, R, theta, y, sections: [{ title, start, end, y, theta }], height }.
 */
export function towerLayout(count, sections) {
  const P = count <= 8 ? Math.max(count, 4) : count <= 60 ? 12 : count <= 400 ? 18 : 24;
  const R = (P * PITCH) / (2 * Math.PI);
  const theta = new Float32Array(count);
  const y = new Float32Array(count);
  const out = [];
  let v = 0; // номер места на спирали (пропуски — до начала витка раздела)
  let gaps = 0;
  const parts = sections.length ? sections : [{ title: '', start: 0, end: count }];
  parts.forEach((sec, s) => {
    if (s > 0) {
      v = Math.ceil(v / P) * P;
      gaps++;
    }
    const top = -(v / P) * RISE - gaps * TOWER_GAP;
    out.push({ title: sec.title, start: sec.start, end: sec.end, y: top + 0.5 + TOWER_GAP * 0.5, theta: (2 * Math.PI * v) / P });
    for (let k = sec.start; k < sec.end; k++, v++) {
      theta[k] = (2 * Math.PI * v) / P;
      y[k] = -(v / P) * RISE - gaps * TOWER_GAP;
    }
  });
  const height = count ? -y[count - 1] + 1 : 1;
  return { P, R, theta, y, sections: out, height };
}

/** Угол и высота взгляда для дробного места s (0…count−1) — между соседними кадрами. */
export function towerAt(T, s) {
  const n = T.theta.length;
  if (!n) return [0, 0];
  const c = Math.max(0, Math.min(n - 1, s));
  const k = Math.min(n - 2, Math.floor(c));
  if (k < 0) return [T.theta[0], T.y[0]];
  const f = c - k;
  return [T.theta[k] + (T.theta[k + 1] - T.theta[k]) * f, T.y[k] + (T.y[k + 1] - T.y[k]) * f];
}
