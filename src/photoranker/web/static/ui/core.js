// Чистая логика интерфейса отбора — без DOM, проверяется `node --test tests/web/ui-core.test.mjs`.

/** Кадры подряд с паузой не больше gap секунд — одна серия. Без времени — отдельная группа
 *  в конце. gap ≤ 0 — всё одной группой. Кадры — в порядке времени (как отдаёт сервер). */
export function groupBursts(photos, gapSeconds) {
  const timed = photos.filter((p) => p.ts !== null && p.ts !== undefined);
  const untimed = photos.filter((p) => p.ts === null || p.ts === undefined);
  const groups = [];
  if (gapSeconds <= 0) {
    if (photos.length) groups.push({ key: 'all', title: null, photos: [...photos] });
    return groups;
  }
  let current = null;
  let last = null;
  for (const p of timed) {
    if (current === null || p.ts - last > gapSeconds) {
      current = { key: `t${p.ts}`, title: null, start: p.ts, photos: [] };
      groups.push(current);
    }
    current.photos.push(p);
    last = p.ts;
  }
  if (untimed.length) groups.push({ key: 'untimed', title: 'Без времени съёмки', photos: untimed });
  return groups;
}

/** Серии по сходству (номер серии считает сервер). Группа — в порядке её первого кадра,
 *  кадры внутри — как пришли (по времени). Кадры без номера (импортированы после анализа
 *  или анализ не дошёл) — отдельной группой в конце. */
export function groupSeries(photos) {
  const byIndex = new Map();
  const groups = [];
  const outside = [];
  for (const p of photos) {
    if (p.series === null || p.series === undefined) {
      outside.push(p);
      continue;
    }
    let g = byIndex.get(p.series);
    if (!g) {
      g = { key: `s${p.series}`, title: null, photos: [] };
      byIndex.set(p.series, g);
      groups.push(g);
    }
    g.photos.push(p);
  }
  if (outside.length) groups.push({ key: 'outside', title: 'Вне серий — нужен анализ', photos: outside });
  return groups;
}

/** Как группировать: grouping — 'similar' (по сходству; если серий нет — по паузам),
 *  'gap' (пауза ≤ gap секунд), 'none'. → {kind: 'similar'|'gap'|'none', groups}. */
export function groupPhotos(photos, { grouping, gap }) {
  if (grouping === 'none' || !(gap > 0 || grouping === 'similar')) {
    return { kind: 'none', groups: groupBursts(photos, 0) };
  }
  if (grouping === 'similar' && photos.some((p) => p.series !== null && p.series !== undefined)) {
    return { kind: 'similar', groups: groupSeries(photos) };
  }
  return { kind: 'gap', groups: groupBursts(photos, gap > 0 ? gap : 3) };
}

export const GRADES = ['sharp', 'ok', 'soft'];
export const GRADE_LIMITS = { sharp: 1.15, ok: 1.4 }; // σ / лучший σ той же цели в серии

/** Резкость главной цели относительно лучших кадров серии. Сравниваются только кадры с
 *  целью одного уровня (глаз с глазом): σ глаза и σ тела — разные величины. Кадр, которому
 *  не с чем сравнить, — без оценки. → Map(path → {grade, ratio, best}). */
export function gradeSharpness(groups) {
  const out = new Map();
  for (const g of groups) {
    const byLevel = new Map();
    for (const p of g.photos) {
      const m = p.main;
      if (!m || m.sigma === null || m.sigma === undefined) continue;
      if (!byLevel.has(m.level)) byLevel.set(m.level, []);
      byLevel.get(m.level).push(p);
    }
    for (const same of byLevel.values()) {
      if (same.length < 2) continue;
      const best = Math.min(...same.map((p) => p.main.sigma));
      for (const p of same) {
        const ratio = p.main.sigma / best;
        const grade = ratio <= GRADE_LIMITS.sharp ? 'sharp' : ratio <= GRADE_LIMITS.ok ? 'ok' : 'soft';
        out.set(p.path, { grade, ratio, best });
      }
    }
  }
  return out;
}

export const FLAG_FILTERS = {
  all: () => true,
  picks: (p) => p.flag === 'pick',
  unflagged: (p) => p.flag === 'none',
  rejects: (p) => p.flag === 'reject',
  kept: (p) => p.flag !== 'reject',
};

/** Находки: код → слова для людей (photoranker.domain.findings). */
export const FINDING_TEXT = {
  'focus.missed': 'фокус мимо',
  'focus.soft_overall': 'мягко',
  'blur.camera_shake': 'шевелёнка',
  'blur.subject_motion': 'смаз объекта',
  'eyes.closed': 'закрыты глаза',
  'eyes.half_closed': 'полузакрыты глаза',
  'exposure.highlights_clipped': 'выбиты света',
  'exposure.shadows_crushed': 'провалены тени',
  'exposure.subject_under': 'недодержка',
  'exposure.subject_over': 'пересвет',
  'framing.subject_cut': 'срезано лицо',
  'framing.cut_at_joint': 'край по суставу',
};

/** Признаки ранжирования: имя → слова (photoranker.analysis.ranking). */
export const FEATURE_TEXT = {
  'focus.target_rel': 'резкость главного (от лучшего в серии)',
  'focus.frame_rel': 'резкость кадра (от лучшего в серии)',
  ...FINDING_TEXT,
};

export const findingText = (code) => FINDING_TEXT[code] ?? code;
export const featureText = (name) => FEATURE_TEXT[name] ?? name;

/** Есть ли у кадра находка с кодом, начинающимся с prefix ('eyes.', 'focus.', …). */
export function hasFinding(p, prefix) {
  return Boolean(p.verdict?.findings.some(([code]) => code.startsWith(prefix)));
}

/** Кого «Отобрать лучшие» отметит «оставить»: best — лучшие кадры серий и одиночные кадры
 *  без брака; least — лучший из брака в сериях, где брак у всех (только по выбору
 *  фотографа). Кадры, по которым уже есть решение, не трогаются. */
export function pickCandidates(photos) {
  const free = photos.filter((p) => p.flag === 'none');
  return { best: free.filter((p) => p.verdict?.best), least: free.filter((p) => p.verdict?.leastBad) };
}

/** filter: {flag, closedEyes, soft, best, rejected, unanalyzed}. С оценками ранжирования
 *  «глаза» и «нерезкие» — по находкам; без них — по предварительным пометкам. */
export function matches(p, filter, grades) {
  if (!(FLAG_FILTERS[filter.flag] ?? FLAG_FILTERS.all)(p)) return false;
  if (filter.closedEyes && !(p.verdict ? hasFinding(p, 'eyes.') : p.closed > 0)) return false;
  if (filter.soft) {
    const soft = p.verdict ? hasFinding(p, 'focus.') || hasFinding(p, 'blur.') : grades.get(p.path)?.grade === 'soft';
    if (!soft) return false;
  }
  if (filter.best && !p.verdict?.best) return false;
  if (filter.rejected && !p.verdict?.rejected) return false;
  if (filter.disputed && !(p.verdict?.disputed || p.verdict?.leastBad)) return false;
  if (filter.unanalyzed && p.analysis === 'done') return false;
  return true;
}

/** Порядок внутри группы: время (как пришло); резкость — сначала лучшие по серии, затем
 *  по σ; оценка — по месту в серии (ранжирование). Кадры без оценки — в конце, по времени. */
export function sortPhotos(photos, sort, grades) {
  if (sort === 'rank') {
    return photos
      .map((p, i) => [p.verdict ? p.verdict.rank : Infinity, i, p])
      .sort(([a, i], [b, j]) => a - b || i - j)
      .map(([, , p]) => p);
  }
  if (sort !== 'sharpness') return [...photos];
  const key = (p) => {
    const g = grades.get(p.path);
    if (g) return [0, g.ratio, p.main.sigma];
    if (p.main && p.main.sigma !== null) return [1, Infinity, p.main.sigma];
    return [2, Infinity, Infinity];
  };
  return photos
    .map((p, i) => [key(p), i, p])
    .sort(([a, i], [b, j]) => a[0] - b[0] || a[1] - b[1] || a[2] - b[2] || i - j)
    .map(([, , p]) => p);
}

/** Группы, готовые к показу: отфильтрованы, отсортированы, пустые убраны.
 *  kind — какая группировка на деле применилась (см. groupPhotos). */
export function arrange(photos, { grouping = 'gap', gap, sort, filter }) {
  const { kind, groups } = groupPhotos(photos, { grouping, gap });
  const grades = gradeSharpness(groups);
  const shown = [];
  for (const g of groups) {
    const kept = sortPhotos(g.photos.filter((p) => matches(p, filter, grades)), sort, grades);
    if (kept.length) shown.push({ ...g, photos: kept, total: g.photos.length });
  }
  return { kind, groups: shown, grades };
}

/** Раскладка виртуальной сетки. Столбцы равные; короткие группы (не длиннее строки)
 *  укладываются в строку подряд — одиночные серии не съедают по целой строке; группа
 *  длиннее строки занимает целые строки, следующая начинается с новой. Над строкой, где
 *  начинается хотя бы одна группа, — полоса заголовков: у каждой группы свой, над её
 *  ячейками (heads: {group, col, count}). Строка ячеек: start — индекс первой в flat. */
export function gridLayout(groups, { width, cell, gap, header, showHeaders }) {
  const columns = Math.max(1, Math.floor((width + gap) / (cell + gap)));
  const lines = [];
  const flat = [];
  let cur = null;
  const open = (packable) => { cur = { heads: [], items: [], start: flat.length, packable }; };
  const flush = () => {
    if (cur) lines.push(cur);
    cur = null;
  };
  const put = (g, items, head) => {
    if (head) cur.heads.push({ group: g, col: cur.items.length, count: items.length });
    cur.items.push(...items);
    flat.push(...items);
  };
  for (const g of groups) {
    const n = g.photos.length;
    if (n <= columns) {
      if (!cur || !cur.packable || columns - cur.items.length < n) {
        flush();
        open(true);
      }
      put(g, g.photos, true);
    } else {
      flush();
      for (let i = 0; i < n; i += columns) {
        open(false);
        put(g, g.photos.slice(i, i + columns), i === 0);
        flush();
      }
    }
  }
  flush();
  const rows = [];
  let y = gap;
  for (const l of lines) {
    if (showHeaders && l.heads.length) {
      rows.push({ kind: 'header', y, h: header, heads: l.heads });
      y += header;
    }
    rows.push({ kind: 'cells', y, h: cell, start: l.start, items: l.items });
    y += cell + gap;
  }
  return { rows, flat, columns, height: y };
}

/** Строки, которые видны в окне [top, top+height) с запасом overscan пикселей. */
export function visibleRows(layout, top, height, overscan = 400) {
  const from = top - overscan;
  const to = top + height + overscan;
  return layout.rows.filter((r) => r.y + r.h >= from && r.y <= to);
}

/** Куда переходит фокус по клавише: по ячейкам с учётом разрывов между группами. */
export function moveFocus(layout, index, key) {
  const n = layout.flat.length;
  if (!n) return -1;
  const i = Math.min(Math.max(index, 0), n - 1);
  const cellRows = layout.rows.filter((r) => r.kind === 'cells');
  const rowOf = cellRows.findIndex((r) => i >= r.start && i < r.start + r.items.length);
  const col = i - cellRows[rowOf].start;
  const pageRows = 4;
  const toRow = (k) => {
    const r = cellRows[Math.min(Math.max(k, 0), cellRows.length - 1)];
    return r.start + Math.min(col, r.items.length - 1);
  };
  switch (key) {
    case 'ArrowRight': return Math.min(i + 1, n - 1);
    case 'ArrowLeft': return Math.max(i - 1, 0);
    case 'ArrowDown': return toRow(rowOf + 1);
    case 'ArrowUp': return toRow(rowOf - 1);
    case 'PageDown': return toRow(rowOf + pageRows);
    case 'PageUp': return toRow(rowOf - pageRows);
    case 'Home': return 0;
    case 'End': return n - 1;
    default: return i;
  }
}

/** Выделение от a до b включительно (индексы в плоском порядке). */
export function rangeSelect(layout, a, b) {
  const [lo, hi] = a <= b ? [a, b] : [b, a];
  return layout.flat.slice(lo, hi + 1).map((p) => p.path);
}

/** Клавиша → действие; null — клавишу интерфейс не трогает. По физической клавише
 *  (e.code): P, X, U и цифры работают в любой раскладке. */
export function keyAction(e) {
  const mod = e.ctrlKey || e.metaKey;
  const code = e.code || '';
  if (mod && !e.altKey) {
    if (code === 'KeyZ') return { type: e.shiftKey ? 'redo' : 'undo' };
    if (code === 'KeyY') return { type: 'redo' };
    if (code === 'KeyA') return { type: 'selectAll' };
    return null;
  }
  if (mod || e.altKey) return null;
  const digit = /^(?:Digit|Numpad)([0-5])$/.exec(code);
  if (digit) return { type: 'rate', rating: Number(digit[1]) };
  const byCode = {
    KeyP: { type: 'flag', flag: 'pick' },
    KeyX: { type: 'flag', flag: 'reject' },
    KeyU: { type: 'flag', flag: 'none' },
    KeyC: { type: 'compare' },
    KeyZ: { type: 'zoom' },
    KeyH: { type: 'layer', layer: 'heat' },
    KeyO: { type: 'layer', layer: 'objects' },
    KeyF: { type: 'layer', layer: 'faces' },
    KeyT: { type: 'layer', layer: 'targets' },
    KeyK: { type: 'layer', layer: 'pose' },
    KeyI: { type: 'panel' },
    KeyG: { type: 'grid' },
    KeyB: { type: 'bursts' },
    Enter: { type: 'open' },
    NumpadEnter: { type: 'open' },
    Space: { type: 'open' },
    Escape: { type: 'back' },
  };
  if (code === 'Slash' && e.shiftKey) return { type: 'help' };
  if (e.key === '?') return { type: 'help' };
  if (byCode[code]) return byCode[code];
  if (['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown', 'Home', 'End', 'PageUp', 'PageDown'].includes(code)) {
    return { type: 'move', key: code, extend: e.shiftKey };
  }
  return null;
}

/** История решений: каждый шаг — пачка изменений [{path, before, after}]. */
export class History {
  constructor(limit = 500) {
    this.limit = limit;
    this.done = [];
    this.undone = [];
  }
  push(changes) {
    const real = changes.filter((c) => c.before.flag !== c.after.flag || c.before.rating !== c.after.rating);
    if (!real.length) return null;
    this.done.push(real);
    if (this.done.length > this.limit) this.done.shift();
    this.undone = [];
    return real;
  }
  undo() {
    const step = this.done.pop();
    if (!step) return null;
    this.undone.push(step);
    return step.map((c) => ({ path: c.path, ...c.before }));
  }
  redo() {
    const step = this.undone.pop();
    if (!step) return null;
    this.done.push(step);
    return step.map((c) => ({ path: c.path, ...c.after }));
  }
}

/** Решение для пачки кадров: действие flag/rate → изменения [{path, before, after}]. */
export function decide(photos, action) {
  return photos.map((p) => {
    const before = { flag: p.flag, rating: p.rating };
    const after = { ...before };
    if (action.type === 'flag') after.flag = action.flag;
    if (action.type === 'rate') after.rating = action.rating;
    return { path: p.path, before, after };
  });
}

// ---- масштаб и сдвиг снимка ----
// view = {s, x, y}: s — пикселей экрана (CSS) на пиксель кадра, (x, y) — где на сцене лежит
// левый верхний угол кадра.

/** Вписать кадр w×h в сцену W×H. */
export function fitView(w, h, W, H, pad = 0) {
  const s = Math.min((W - 2 * pad) / w, (H - 2 * pad) / h);
  return { s, x: (W - w * s) / 2, y: (H - h * s) / 2 };
}

/** Масштаб s вокруг точки сцены (px, py): точка кадра под ней остаётся под ней. */
export function zoomAround(view, s, px, py) {
  const ix = (px - view.x) / view.s;
  const iy = (py - view.y) / view.s;
  return { s, x: px - ix * s, y: py - iy * s };
}

/** Точка кадра (ix, iy) — в центр сцены при масштабе s. */
export function centerOn(ix, iy, s, W, H) {
  return { s, x: W / 2 - ix * s, y: H / 2 - iy * s };
}

/** Не давать утащить кадр за край: если кадр больше сцены — края не отходят внутрь,
 *  если меньше — он по центру. */
export function clampView(view, w, h, W, H) {
  const cw = w * view.s;
  const ch = h * view.s;
  const x = cw <= W ? (W - cw) / 2 : Math.min(0, Math.max(W - cw, view.x));
  const y = ch <= H ? (H - ch) / 2 : Math.min(0, Math.max(H - ch, view.y));
  return { s: view.s, x, y };
}

/** Тот же участок кадра в другой панели сравнения: по долям кадра, а не по пикселям —
 *  кадры серии бывают разного размера (повёрнутые, обрезанные). */
export function syncView(view, from, to) {
  const k = (view.s * from.w) / to.w;
  const cx = (from.W / 2 - view.x) / (view.s * from.w);
  const cy = (from.H / 2 - view.y) / (view.s * from.h);
  return { s: k, x: to.W / 2 - cx * to.w * k, y: to.H / 2 - cy * to.h * k };
}

/** Центр сцены в долях кадра. */
export function viewCenter(view, dims) {
  return [(dims.W / 2 - view.x) / (view.s * dims.w), (dims.H / 2 - view.y) / (view.s * dims.h)];
}

/** Повторить в другой панели то же движение, а не ту же точку: после «к глазам» панели
 *  стоят каждая на своём глазу, и сдвиг одной сдвигает остальные на ту же долю кадра,
 *  масштаб — в то же число раз. */
export function relativeSync(other, otherDims, before, after, dims) {
  const k = after.s / before.s;
  const [bx, by] = viewCenter(before, dims);
  const [ax, ay] = viewCenter(after, dims);
  const [ox, oy] = viewCenter(other, otherDims);
  const s = other.s * k;
  const cx = ox + (ax - bx);
  const cy = oy + (ay - by);
  return { s, x: otherDims.W / 2 - cx * otherDims.w * s, y: otherDims.H / 2 - cy * otherDims.h * s };
}

// ---- подписи ----

const LEVEL_NAMES = { eye: 'глаз', face: 'лицо', head: 'голова', body: 'тело', object: 'предмет', frame: 'кадр' };
export const levelName = (level) => LEVEL_NAMES[level] ?? level;

export function formatNumber(v, digits = 2) {
  return v === null || v === undefined ? '—' : v.toFixed(digits).replace('.', ',');
}

export function formatTime(iso) {
  if (!iso) return '';
  return iso.slice(11, 19);
}

export function formatDate(iso) {
  if (!iso) return '';
  const [y, m, d] = iso.slice(0, 10).split('-');
  return `${d}.${m}.${y}`;
}

export function plural(n, one, few, many) {
  const n10 = n % 10;
  const n100 = n % 100;
  const word = n10 === 1 && n100 !== 11 ? one : n10 >= 2 && n10 <= 4 && (n100 < 12 || n100 > 14) ? few : many;
  return `${n} ${word}`;
}
