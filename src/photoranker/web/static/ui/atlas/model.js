// Модель Атласа (docs/ATLAS.md, раздел 1): всё, кроме рисования, — столбцы кадров, раскладки,
// фильтры, поиск, выделение, уровни, цвет и размер. Граф и плоский режим — два
// рисовальщика одной модели: что умеет один, умеет и другой.

import { phraseSearch } from './search.js';
import { DecisionJournal } from '../decisions.js';
import { t } from '../i18n.js';
import { api } from '../api.js';
import { findingText } from '../core.js';

export const LAYOUTS = [
  ['similarity', t('Сходство')],
  ['time', t('Время')],
  ['people', t('Люди')],
  ['places', t('Места')],
  ['quality', t('Качество')],
  ['custom', t('Свои оси')],
];
export const DECISION_NAMES = { best: t('лучший'), keep: t('оставить'), review: t('проверить'), reject: t('брак'), duplicate: t('дубликат') };
// цвет рамки решения: зелёный — лучший и оставить, жёлтый — проверить, красный — брак, серый — дубликат
// кадр в выборке для экспорта (exportset.js) — как в шейдере графа (graph2d.js, EXPORT_GLSL)
export const EXPORT_COLOR = '#54a3ff';
export const DECISION_COLORS = { best: [0.25, 0.73, 0.31], keep: [0.25, 0.6, 0.35], review: [0.82, 0.6, 0.13], reject: [0.97, 0.32, 0.29], duplicate: [0.5, 0.52, 0.56] };
// палитра групп, различимая при дальтонизме (Okabe–Ito) и её продолжение
export const PALETTE = [
  [0.9, 0.62, 0.0], [0.34, 0.71, 0.91], [0.0, 0.62, 0.45], [0.94, 0.89, 0.26], [0.0, 0.45, 0.7],
  [0.84, 0.37, 0.0], [0.8, 0.47, 0.65], [0.6, 0.6, 0.6], [0.55, 0.34, 0.65], [0.36, 0.78, 0.66],
];
export const KIND_NAMES = {
  event: t('События'), series: t('Серии'), place: t('Места'), visual: t('Темы'), person: t('Люди'),
  animal: t('Животные'), manual: t('Коллекции'), album: t('Альбомы'),
};
export const FEATURES = {
  t: t('время'), score: t('балл'), sharpness: t('резкость цели'), exposure: t('экспозиция'),
  rating: t('рейтинг'), decision: t('решение'),
};

const DPR_FLOOR = 0.5;

/** Простой источник событий. */
class Emitter {
  constructor() { this.handlers = new Map(); }
  on(type, fn) {
    if (!this.handlers.has(type)) this.handlers.set(type, new Set());
    this.handlers.get(type).add(fn);
    return () => this.handlers.get(type)?.delete(fn);
  }
  emit(type, data) {
    for (const fn of this.handlers.get(type) ?? []) {
      try { fn(data); } catch (e) { console.warn(e); }
    }
  }
}

/** Шкала 0…1 (−50…50) по квантилям lo–hi; ref — по каким кадрам строить шкалу (внутри
 * группы — по её кадрам: «высокий балл» — среди них, а не среди всей библиотеки). */
export function quantileAxis(values, lo = 2, hi = 98, ref = null) {
  const ok = [];
  if (ref) { for (const i of ref) if (Number.isFinite(values[i])) ok.push(values[i]); } else for (const v of values) if (Number.isFinite(v)) ok.push(v);
  ok.sort((a, b) => a - b);
  const q = (p) => ok[Math.min(ok.length - 1, Math.max(0, Math.round((p / 100) * (ok.length - 1))))];
  const a = ok.length ? q(lo) : 0;
  const b = ok.length ? q(hi) : 1;
  const span = b > a ? b - a : 1;
  const out = new Float32Array(values.length);
  for (let i = 0; i < values.length; i++) {
    const v = values[i];
    out[i] = Number.isFinite(v) ? Math.min(1, Math.max(0, (v - a) / span)) * 100 - 50 : -58;
  }
  return out;
}

/** Размер миниатюры в клетке — как atlas/textures.py fit(): длинная сторона — cell, короткая —
 * по пропорции; половины — к чётному, как round() в Python (иначе край клетки на пиксель врёт). */
export function fitCell(w, h, cell) {
  const round = (x) => {
    const f = Math.floor(x);
    const d = x - f;
    if (Math.abs(d - 0.5) < 1e-9) return f % 2 === 0 ? f : f + 1;
    return Math.round(x);
  };
  if (w <= 0 || h <= 0) return [cell, cell];
  if (w >= h) return [cell, Math.max(1, round((cell * h) / w))];
  return [Math.max(1, round((cell * w) / h)), cell];
}

/** Рёбра между кадрами в пространстве и их цвета (sRGB): похожие, почти дубликаты, соседи по
 * времени в событии. */
export const EDGE_KINDS = ['similar', 'duplicate', 'time'];
// не цвета рамок решений (зелёный, жёлтый, красный, серый): ребро не спутать с рамкой
export const EDGE_COLORS = { similar: [0.34, 0.71, 0.91], duplicate: [0.8, 0.47, 0.65], time: [1.0, 0.92, 0.55] };

export class AtlasModel extends Emitter {
  constructor(scope) {
    super();
    this.scope = scope;
    this.layout = 'similarity';
    this.focusOrder = 'defects';
    this.layouts = new Map(); // имя → Float32Array(N*3)
    this.exact = new Map(); // имя → раскладка окончательная (не временная)
    this.customAxes = ['score', 'sharpness', 't'];
    this.colorBy = 'photo'; // вдали — мозаика самих снимков, рамка вблизи — решение
    this.sizeBy = 'none';
    this.timeRange = null; // [t0, t1] — фильтр ленты времени
    this.focus = []; // стек групп: уровни «библиотека › событие › серия»
    this.highlight = null; // Uint8Array — совпадения поиска (null — поиска нет)
    /** @type {((shoot: string, id: string) => boolean) | null} в выборке ли кадр (exportset.js) */
    this.exportHas = null;
    this.exported = new Uint8Array(0); // 1 — кадр в выборке для экспорта (markExported)
    this.exportedCount = 0;
    this.etag = null;
    this.userDecisions = new Map();
    this.history = new DecisionJournal({
      prepare: async (keys) => {
        if (!keys.length) return;
        const data = await api.readDecisions(keys.map((key) => {
          const [shoot_id, photo_id] = JSON.parse(key);
          return { shoot_id, photo_id };
        }));
        this.userDecisions.clear();
        for (const { shoot_id, photo_id, ...value } of data.items) this.userDecisions.set(JSON.stringify([shoot_id, photo_id]), value);
      },
      read: (key) => this.userDecisions.get(key),
      paint: (items) => { for (const { key, value } of items) Object.assign(this.userDecisions.get(key) ?? {}, value); },
      write: async (items) => {
        const r = await api.decideMany(items.map(({ key, ...patch }) => {
          const [shoot_id, photo_id] = JSON.parse(key);
          return { shoot_id, photo_id, ...patch };
        }));
        return r.items.map(({ shoot_id, photo_id, ...value }) => ({ key: JSON.stringify([shoot_id, photo_id]), value }));
      },

    });
  }

  /** Данные с сервера: первый раз — снимок целиком, дальше — разница с имеющимся (только
   * изменившиеся и новые строки; номера прежних кадров в пределах базы не меняются).
   * false — ничего нового. */
  load() {
    if (this.loading) { this.loadAgain = true; return this.loading; }
    this.loading = (async () => {
      let changed = false;
      do {
        this.loadAgain = false;
        changed = await this.loadOnce() || changed;
      } while (this.loadAgain);
      return changed;
    })().finally(() => { this.loading = null; });
    return this.loading;
  }

  async loadOnce() {
    const q = new URLSearchParams({ scope: this.scope });
    if (this.raw) {
      q.set('since', String(this.seq));
      q.set('base', this.base);
    }
    const headers = this.etag ? { 'If-None-Match': this.etag } : {};
    const r = await fetch(`/api/v1/atlas?${q}`, { headers });
    if (r.status === 304) return false;
    if (!r.ok) throw new Error((await r.json().catch(() => ({}))).error ?? t('Атлас: ошибка {status}', { status: r.status }));
    const d = await r.json();
    const same = Boolean(this.raw) && d.base === this.base;
    if (d.delta && same) {
      // строки по возрастанию: новые (номер ≥ длины) встают в конец по порядку
      const raw = this.raw;
      const rows = d.delta.rows;
      for (const [name, values] of Object.entries(d.photos)) {
        const col = raw.photos[name] ?? (raw.photos[name] = []);
        rows.forEach((i, j) => { col[i] = values[j]; });
      }
      for (const key of Object.keys(d)) if (key !== 'photos' && key !== 'delta') raw[key] = d[key];
      this.lastDelta = { rows: rows.length, added: d.n - this.n };
    } else {
      this.raw = d;
      this.lastDelta = null;
    }
    this.etag = r.headers.get('ETag');
    this.base = d.base;
    this.seq = d.seq;
    this.ingest(this.raw, { keep: same });
    return true;
  }

  /** keep — та же база: выделение, фокус, рёбра и тона прежних кадров сохраняются. */
  ingest(d, { keep = false } = {}) {
    const p = d.photos;
    const n = p.id.length;
    const old = keep && this.n ? { n: this.n, selected: this.selected, tone: this.tone } : null;
    this.n = n;
    this.revision = d.revision;
    this.vectors = d.vectors;
    this.ids = p.id;
    this.index = new Map(p.id.map((id, i) => [id, i]));
    this.shoots = d.shoots;
    this.shoot = Uint16Array.from(p.shoot);
    this.t = Float64Array.from(p.t, (x) => (x == null ? NaN : x));
    this.decisionNames = d.decisions;
    this.decision = Uint8Array.from(p.decision);
    this.rating = Int8Array.from(p.rating);
    this.pick = Uint8Array.from(p.pick ?? []); // оставлен человеком (P) — как флаг pick отбора
    const f32 = (xs) => Float32Array.from(xs, (x) => (x == null ? NaN : x));
    this.score = f32(p.score);
    this.sharpness = f32(p.sharpness);
    this.blur = f32(p.blur ?? []); // ширина размытия цели (больше — мягче); нет — NaN
    this.exposure = f32(p.exposure);
    this.w = Uint16Array.from(p.w);
    this.h = Uint16Array.from(p.h);
    this.cell = Int32Array.from(p.cell);
    // средние цвета миниатюр — по страницам (ingestTones); у новых кадров — пока нет
    this.tone = null;
    if (old?.tone) {
      this.tone = new Float32Array(n * 3).fill(-1);
      this.tone.set(old.tone.subarray(0, Math.min(old.tone.length, n * 3)));
    }
    if (!old) {
      this.edges = []; // локальные рёбра {a, b, kind, weight} — номера кадров этих данных
      this.edgeCache = new Map(); // кадр → его рёбра (номера в пределах базы постоянны)
    }
    this.photoGroups = p.groups;
    this.findings = p.findings;
    this.groups = d.groups.map((g, i) => ({ ...g, index: i, members: [] }));
    for (let i = 0; i < n; i++) for (const g of p.groups[i]) this.groups[g].members.push(i);
    this.byKind = {};
    for (const g of this.groups) if (!g.gone) (this.byKind[g.kind] ??= []).push(g);
    // группа кадра по виду — первая (событие, серия, место, сгусток)
    this.of = {};
    for (const kind of ['event', 'series', 'place', 'visual']) {
      const arr = new Int32Array(n).fill(-1);
      for (const g of this.byKind[kind] ?? []) for (const i of g.members) if (arr[i] < 0) arr[i] = g.index;
      this.of[kind] = arr;
    }
    this.pages = d.pages;
    this.texture = d.texture;
    this.available = new Map(d.layouts.map((l) => [l.name, l]));
    this.exactAll = d.exact;
    this.selected = new Uint8Array(n);
    if (old) this.selected.set(old.selected.subarray(0, Math.min(old.n, n)));
    this.selectedCount = this.selected.reduce((a, b) => a + b, 0);
    this.markExported(false);
    this.visible = new Uint8Array(n).fill(1);
    if (old) {
      this.focus = this.focus.filter((g) => g < this.groups.length && !this.groups[g].gone);
    } else {
      this.focus = this.focus.filter((g) => g < this.groups.length);
    }
    this.layouts.clear();
    this.recolor();
    this.emit('data');
  }

  // ---- раскладки ----
  async positions(name = this.layout) {
    if (name === 'custom') return this.customPositions();
    if (this.layouts.has(name)) return this.layouts.get(name);
    const r = await fetch(`/api/v1/atlas/layout/${name}?scope=${encodeURIComponent(this.scope)}`);
    if (!r.ok) throw new Error((await r.json().catch(() => ({}))).error ?? t('раскладки «{name}» нет', { name }));
    const pos = new Float32Array(await r.arrayBuffer());
    this.layouts.set(name, pos);
    this.exact.set(name, r.headers.get('X-Atlas-Exact') === '1');
    return pos;
  }

  feature(name) {
    const n = this.n;
    switch (name) {
      case 't': return Array.from(this.t);
      case 'score': return Array.from(this.score);
      case 'sharpness': return Array.from(this.sharpness);
      case 'exposure': return Array.from(this.exposure);
      case 'rating': return Array.from(this.rating, (r) => (r < 0 ? NaN : r));
      case 'decision': return Array.from(this.decision);
      default: return new Array(n).fill(NaN);
    }
  }

  customPositions() {
    const axes = this.customAxes.map((f) => quantileAxis(this.feature(f)));
    const out = new Float32Array(this.n * 3);
    for (let i = 0; i < this.n; i++) {
      out[i * 3] = axes[0][i];
      out[i * 3 + 1] = axes[1][i];
      out[i * 3 + 2] = axes[2][i];
    }
    return out;
  }

  async setLayout(name) {
    if (name !== 'custom' && this.available.get(name)?.available === false) throw new Error(this.available.get(name).why);
    const pos = await this.positions(name);
    this.layout = name;
    this.emit('layout', { name, pos });
    return pos;
  }

  /** Центры групп в раскладке: среднее кадров группы, радиус — 90-й перцентиль. */
  centers(pos) {
    const out = new Float32Array(this.groups.length * 4);
    for (const g of this.groups) {
      let x = 0; let y = 0; let z = 0;
      for (const i of g.members) { x += pos[i * 3]; y += pos[i * 3 + 1]; z += pos[i * 3 + 2]; }
      const m = Math.max(1, g.members.length);
      x /= m; y /= m; z /= m;
      const d = g.members.map((i) => Math.hypot(pos[i * 3] - x, pos[i * 3 + 1] - y, pos[i * 3 + 2] - z)).sort((a, b) => a - b);
      out.set([x, y, z, d.length ? d[Math.floor(d.length * 0.9)] : 1], g.index * 4);
    }
    return out;
  }

  // ---- фильтры и уровни ----
  setTimeRange(range) {
    this.timeRange = range;
    this.refilter();
  }

  get focusGroup() { return this.focus.length ? this.groups[this.focus[this.focus.length - 1]] : null; }

  enter(groupIndex) {
    if (this.focus[this.focus.length - 1] === groupIndex) return;
    this.focus.push(groupIndex);
    this.refilter();
    this.emit('focus');
  }

  up() {
    if (!this.focus.length) return false;
    this.focus.pop();
    this.refilter();
    this.emit('focus');
    return true;
  }

  setFocus(stack) {
    this.focus = stack.filter((g) => g >= 0 && g < this.groups.length);
    this.refilter();
    this.emit('focus');
  }

  /** Видимые кадры: лента времени и уровень (кадры группы в фокусе). */
  refilter() {
    const vis = this.visible;
    const g = this.focusGroup;
    const inFocus = g ? new Uint8Array(this.n) : null;
    if (g) for (const i of g.members) inFocus[i] = 1;
    const [t0, t1] = this.timeRange ?? [-Infinity, Infinity];
    for (let i = 0; i < this.n; i++) {
      const t = this.t[i];
      const okTime = !this.timeRange || (Number.isFinite(t) && t >= t0 && t <= t1);
      vis[i] = okTime && (!inFocus || inFocus[i]) ? 1 : 0;
    }
    this.emit('visibility');
    // цвет внутри группы — по её видимым кадрам: вошли, вышли, сменился отрезок времени
    if ((g || this.scopedColors) && this.colors) this.recolor();
  }

  crumbs() {
    return [{ text: t('Библиотека'), level: 0 }, ...this.focus.map((g, k) => ({ text: this.groups[g].name, level: k + 1 }))];
  }

  // ---- выделение ----
  select(indices, mode = 'replace') {
    if (mode === 'replace') this.selected.fill(0);
    for (const i of indices) this.selected[i] = mode === 'remove' ? 0 : 1;
    this.selectedCount = this.selected.reduce((a, b) => a + b, 0);
    this.emit('selection');
  }

  selectedIndices() {
    const out = [];
    for (let i = 0; i < this.n; i++) if (this.selected[i]) out.push(i);
    return out;
  }

  // ---- выборка для экспорта (exportset.js): отметки кадров на карте ----
  /** Кадр — ключом выборки: съёмка и кадр. */
  entry(i) {
    return { shoot: this.shoots[this.shoot[i]].id, id: this.ids[i] };
  }

  /** Отметки «в выборке» — заново по всем кадрам: has(съёмка, кадр); emit — сообщить видам. */
  markExported(emit = true) {
    const has = this.exportHas;
    const out = new Uint8Array(this.n);
    let count = 0;
    if (has) for (let i = 0; i < this.n; i++) if (has(this.shoots[this.shoot[i]].id, this.ids[i])) { out[i] = 1; count++; }
    this.exported = out;
    this.exportedCount = count;
    if (emit) this.emit('exported');
  }

  // ---- локальные рёбра (раздел 4): у выделенных и под курсором, не все сразу (F0, а, вывод 5) ----
  /** Рёбра кадров `indices` из /api/v1/graph/neighbors — только между кадрами Атласа; у рёбер
   * времени a — раньше b (пунктир бежит в будущее). Ответ на устаревший запрос отбрасывается. */
  async loadEdges(indices) {
    const key = indices.join(',');
    this.edgesKey = key;
    const lists = await Promise.all(indices.map((i) => this.neighborsOf(i)));
    if (this.edgesKey !== key) return;
    const seen = new Set();
    const out = [];
    for (const list of lists) {
      for (const e of list) {
        let { a, b } = e;
        if (e.kind === 'time' && this.t[a] > this.t[b]) [a, b] = [b, a];
        const k = `${Math.min(a, b)}-${Math.max(a, b)}-${e.kind}`;
        if (seen.has(k)) continue;
        seen.add(k);
        out.push({ a, b, kind: e.kind, weight: e.weight });
      }
    }
    this.edges = out;
    this.emit('edges');
  }

  async neighborsOf(i) {
    const id = this.ids[i];
    const cached = this.edgeCache.get(id);
    if (cached) return cached;
    let list = [];
    try {
      const r = await fetch(`/api/v1/graph/neighbors?node=${encodeURIComponent(id)}&hops=1&limit=24`);
      if (r.ok) {
        const g = await r.json();
        list = g.edges
          .filter((e) => EDGE_KINDS.includes(e.kind))
          .map((e) => ({ a: this.index.get(e.a), b: this.index.get(e.b), kind: e.kind, weight: e.weight }))
          .filter((e) => e.a != null && e.b != null);
      }
    } catch {
      return []; // сервер недоступен — без рёбер, не запоминая
    }
    this.edgeCache.set(id, list);
    if (this.edgeCache.size > 300) this.edgeCache.delete(this.edgeCache.keys().next().value);
    return list;
  }

  // ---- поиск: имена групп и язык запросов умных альбомов ----
  async search(q) {
    const token = (this.searchToken = (this.searchToken ?? 0) + 1);
    const query = q.trim();
    if (!query) {
      this.highlight = null;
      this.results = [];
      this.emit('highlight');
      return [];
    }
    const low = query.toLocaleLowerCase('ru');
    const words = (name) => name.toLocaleLowerCase('ru').split(/[\s,·()«»"-]+/).filter(Boolean);
    const groups = this.groups
      .filter((g) => !g.gone)
      .filter((g) => g.name.toLocaleLowerCase('ru').startsWith(low) || words(g.name).some((w) => w.startsWith(low)))
      .sort((a, b) => (KIND_ORDER[a.kind] ?? 9) - (KIND_ORDER[b.kind] ?? 9) || b.size - a.size);
    const mask = new Uint8Array(this.n);
    for (const g of groups) for (const i of g.members) mask[i] = 1;
    const structured = /[:<>=]/.test(query);
    let photos = structured ? [] : phraseSearch(this, low) ?? [];
    if (structured) {
      // все совпадения (а не первые 500): подсветка — по всем кадрам области
      const r = await fetch(`/api/v1/query?limit=0&q=${encodeURIComponent(query)}`).then((x) => x.json());
      if (token !== this.searchToken) return this.results; // набрали дальше — этот ответ устарел
      if (!r.ok) throw new Error(t('запрос: {error} (знак {pos})', { error: r.error, pos: r.position + 1 }));
      photos = r.photos.map((id) => this.index.get(id)).filter((i) => i != null);
    }
    for (const i of photos) mask[i] = 1;
    this.highlight = mask;
    this.results = [...groups.map((g) => ({ kind: 'group', group: g })), ...(photos.length ? [{ kind: 'photos', photos }] : [])];
    this.emit('highlight');
    return this.results;
  }

  // ---- цвет и размер ----
  /** Кадры, по которым строятся шкалы цвета и легенда: внутри группы (вид группы, башня) —
   * её видимые кадры (балл «высокий» — среди них; цвета — только её событий, людей, сгустков,
   * без номеров групп всей библиотеки); на уровне библиотеки — null (все). */
  colorScope() {
    const g = this.focusGroup;
    if (!g) return null;
    const out = [];
    for (const i of g.members) if (this.visible[i]) out.push(i);
    return out.length ? out : null;
  }

  /** Группа кадра вида kind (для цвета): событие, место, сгусток, серия — одна; человек — первый. */
  groupOf(kind, i) {
    if (kind === 'person') {
      const g = this.photoGroups[i].find((k) => this.groups[k].kind === 'person');
      return g ?? -1;
    }
    return this.of[kind]?.[i] ?? -1;
  }

  recolor() {
    const n = this.n;
    const col = new Float32Array(n * 3);
    const frame = new Float32Array(n * 3);
    const size = new Float32Array(n).fill(1);
    const by = this.colorBy;
    const scope = this.colorScope();
    this.scopedColors = Boolean(scope);
    const pal = (k) => PALETTE[((k % PALETTE.length) + PALETTE.length) % PALETTE.length];
    // внутри группы цвета групп — по их месту среди её кадров (крупнейшая — первый цвет):
    // соседние по номеру в библиотеке группы не получают похожих цветов, а чужих нет вовсе
    const rank = new Map();
    if (scope && ['event', 'place', 'visual', 'series', 'person'].includes(by)) {
      const counts = new Map();
      for (const i of scope) {
        const g = this.groupOf(by, i);
        if (g >= 0) counts.set(g, (counts.get(g) ?? 0) + 1);
      }
      [...counts].sort((a, b) => b[1] - a[1] || a[0] - b[0]).forEach(([g], k) => rank.set(g, k));
    }
    const palOf = (g) => pal(scope ? (rank.get(g) ?? PALETTE.length - 1) : g);
    const ramp = (x) => {
      // от синего через жёлтый к зелёному: «плохо — хорошо», не только красный/зелёный
      const v = Math.min(1, Math.max(0, x));
      return v < 0.5 ? [0.27 + v * 1.1, 0.4 + v * 0.8, 0.85 - v * 1.2] : [0.82 - (v - 0.5) * 1.1, 0.8 - (v - 0.5) * 0.15, 0.25 + (v - 0.5) * 0.1];
    };
    const qScore = quantileAxis(this.score, 2, 98, scope);
    for (let i = 0; i < n; i++) {
      let c;
      const dc = DECISION_COLORS[this.decisionNames[this.decision[i]]] ?? [0.6, 0.6, 0.6];
      if (by === 'photo') c = this.tone && this.tone[i * 3] >= 0 ? this.tone.subarray(i * 3, i * 3 + 3) : [0.35, 0.37, 0.42];
      else if (by === 'decision') c = dc;
      else if (['event', 'place', 'visual', 'series', 'person'].includes(by)) {
        const g = this.groupOf(by, i);
        c = g < 0 ? [0.35, 0.37, 0.42] : palOf(g);
      } else if (by === 'finding') c = this.findings[i].length ? pal(FINDING_ORDER(this.findings[i][0])) : [0.35, 0.37, 0.42];
      else if (by === 'score') c = Number.isFinite(this.score[i]) ? ramp((qScore[i] + 50) / 100) : [0.35, 0.37, 0.42];
      else if (by === 'rating') c = this.rating[i] < 0 ? DECISION_COLORS.reject : ramp(this.rating[i] / 5);
      else c = [0.7, 0.72, 0.78];
      col.set(c, i * 3);
      frame.set(by === 'photo' ? dc : c, i * 3);
      if (this.sizeBy === 'score') size[i] = Number.isFinite(this.score[i]) ? 0.6 + (qScore[i] + 50) / 100 : 0.6;
      else if (this.sizeBy === 'rating') size[i] = this.rating[i] < 0 ? 0.5 : 0.7 + this.rating[i] * 0.12;
      // уровень «серия»: лучший крупнее, брак мельче
      const d = this.decisionNames[this.decision[i]];
      if (d === 'best') size[i] *= 1.35;
      else if (d === 'reject') size[i] *= 0.7;
    }
    this.colors = col;
    this.frames = frame;
    this.sizes = size;
    this.colorsVersion = (this.colorsVersion ?? 0) + 1;
    this.legend = this.makeLegend(col, scope);
    this.emit('colors');
  }

  /** Что значат цвета сейчас: [{ label, color, count, test(i) }] — для легенды (щелчок —
   * подсветить эти кадры). Группы — крупнейшие десять и «прочие». */
  makeLegend(col, scope = null) {
    const by = this.colorBy;
    const n = this.n;
    const out = [];
    const grey = [0.35, 0.37, 0.42];
    // внутри группы — считаются только её кадры (и подсветка по строке — только их)
    const all = scope ?? null;
    const inScope = scope ? new Uint8Array(n) : null;
    if (scope) for (const i of scope) inScope[i] = 1;
    const each = (fn) => { if (all) { for (const i of all) fn(i); } else for (let i = 0; i < n; i++) fn(i); };
    const count = (test) => { let c = 0; each((i) => { if (test(i)) c++; }); return c; };
    const first = (test) => { if (all) return all.find(test); for (let i = 0; i < n; i++) if (test(i)) return i; return undefined; };
    const limit = (test) => (inScope ? (i) => inScope[i] === 1 && test(i) : test);
    if (by === 'decision') {
      this.decisionNames.forEach((d, k) => {
        const test = limit((i) => this.decision[i] === k);
        const c = count(test);
        if (c || !scope) out.push({ label: DECISION_NAMES[d] ?? d, color: DECISION_COLORS[d] ?? grey, count: c, test });
      });
    } else if (['event', 'place', 'visual', 'series', 'person'].includes(by)) {
      const kind = by;
      // группы по числу кадров — в области (внутри группы — только встречающиеся в ней)
      const counts = new Map();
      each((i) => { const g = this.groupOf(kind, i); if (g >= 0) counts.set(g, (counts.get(g) ?? 0) + 1); });
      const groups = [...counts].filter(([g]) => !this.groups[g]?.gone).sort((a, b) => b[1] - a[1] || a[0] - b[0]);
      for (const [k, c] of groups.slice(0, 10)) {
        const at = limit((i) => this.groupOf(kind, i) === k);
        const i0 = first(at);
        out.push({ label: this.groups[k].name, color: i0 != null ? Array.from(col.subarray(i0 * 3, i0 * 3 + 3)) : grey, count: c, test: at, group: k });
      }
      if (groups.length > 10) {
        const top = new Set(groups.slice(0, 10).map(([g]) => g));
        const rest = limit((i) => { const g = this.groupOf(kind, i); return g >= 0 && !top.has(g); });
        out.push({ label: t('ещё {n}', { n: groups.length - 10 }), color: null, count: count(rest), test: rest });
      }
      const none = limit((i) => this.groupOf(kind, i) < 0);
      const c = count(none);
      if (c) out.push({ label: t('нет'), color: grey, count: c, test: none });
    } else if (by === 'score' || by === 'rating') {
      const q = by === 'score' ? quantileAxis(this.score, 2, 98, scope) : null;
      const value = (i) => (by === 'score' ? (Number.isFinite(this.score[i]) ? (q[i] + 50) / 100 : NaN) : (this.rating[i] > 0 ? this.rating[i] / 5 : NaN));
      const bins = [[0, 0.34, t('низкий')], [0.34, 0.67, t('средний')], [0.67, 1.01, t('высокий')]];
      for (const [lo, hi, label] of bins) {
        const test = limit((i) => { const v = value(i); return v >= lo && v < hi; });
        const i0 = first(test);
        out.push({ label: scope && by === 'score' ? t('{label} в группе', { label }) : label, color: i0 != null ? Array.from(col.subarray(i0 * 3, i0 * 3 + 3)) : grey, count: count(test), test });
      }
      const none = limit((i) => Number.isNaN(value(i)));
      const c = count(none);
      if (c) out.push({ label: by === 'score' ? t('без балла') : t('без звёзд'), color: grey, count: c, test: none });
    } else if (by === 'finding') {
      const codes = new Map();
      each((i) => { if (this.findings[i].length) codes.set(this.findings[i][0], (codes.get(this.findings[i][0]) ?? 0) + 1); });
      for (const [code, c] of [...codes].sort((a, b) => b[1] - a[1]).slice(0, 10)) {
        const test = limit((i) => this.findings[i][0] === code);
        const i0 = first(test);
        out.push({ label: t(findingText(code)), color: Array.from(col.subarray(i0 * 3, i0 * 3 + 3)), count: c, test });
      }
      const none = limit((i) => !this.findings[i].length);
      out.push({ label: t('без находок'), color: grey, count: count(none), test: none });
    }
    return out;
  }

  /** Подсветить кадры по проверке (легенда); null — снять. */
  highlightBy(test) {
    if (!test) { this.highlight = null; this.emit('highlight'); return; }
    const mask = new Uint8Array(this.n);
    for (let i = 0; i < this.n; i++) if (test(i)) mask[i] = 1;
    this.highlight = mask;
    this.emit('highlight');
  }

  /** Есть ли что показать признаком (цвет и размер): пункт без данных — недоступен. */
  hasFeature(name) {
    switch (name) {
      case 'rating': return this.rating.some((r) => r > 0);
      case 'score': return this.score.some((v) => Number.isFinite(v));
      case 'person': case 'place': case 'event': case 'visual': case 'series':
        return (this.byKind[name] ?? []).some((g) => g.members.length);
      case 'finding': return this.findings.some((f) => f.length);
      default: return true;
    }
  }

  /** Связи групп (сходство сгустков, люди вместе на кадре) — для узлов графа; по снимку. */
  async groupEdges() {
    if (this.groupEdgesFor === this.seq && this.groupEdgesCache) return this.groupEdgesCache;
    const out = [];
    // связи — в самом снимке (сервер собирает их фоном): общий граф во время задания отвечает
    // секундами; отдельный запрос — только для сервера старее
    if (Array.isArray(this.raw?.hub_edges)) {
      for (const [a, b, weight, kind] of this.raw.hub_edges) {
        // сходство сгустков — косинус центров не ниже 0,8: на 0…1 растягивается этот отрезок
        const w = kind === 'group_similar' ? Math.max(0, Math.min(1, (weight - 0.78) / 0.22)) : Math.max(0, Math.min(1, weight));
        if (this.groups[a] && this.groups[b]) out.push({ a, b, w, kind });
      }
      this.groupEdgesFor = this.seq;
      this.groupEdgesCache = out;
      return out;
    }
    try {
      const index = new Map(this.groups.map((g) => [g.id, g.index]));
      let cursor = 0;
      for (let page = 0; page < 20; page++) {
        const r = await fetch(`/api/v1/graph?level=groups&scope=${encodeURIComponent(this.scope)}&limit=5000&cursor=${cursor}`);
        if (!r.ok) break;
        const d = await r.json();
        for (const e of d.edges ?? []) {
          const a = index.get(e.a ?? e.source);
          const b = index.get(e.b ?? e.target);
          // сходство сгустков — косинус центров не ниже 0,8: на 0…1 растягивается этот отрезок
          const w = e.kind === 'group_similar' ? Math.max(0, Math.min(1, ((e.weight ?? 0.9) - 0.78) / 0.22)) : Math.max(0, Math.min(1, e.weight ?? 0.5));
          if (a !== undefined && b !== undefined) out.push({ a, b, w, kind: e.kind });
        }
        if (d.next == null) break;
        cursor = d.next;
      }
    } catch { /* без связей — узлы всё равно разложатся */ }
    this.groupEdgesFor = this.seq;
    this.groupEdgesCache = out;
    return out;
  }

  setColorBy(by) { this.colorBy = by; this.recolor(); }

  /** Средний цвет каждой миниатюры (режим «снимок») по загруженным страницам атласа:
   * страница уменьшается до 8 точек на клетку, среднее — в линейном свете, по той части
   * клетки, которую занимает миниатюра (остальное — фон страницы). */
  ingestTones(images) {
    const n = this.n;
    const tone = new Float32Array(n * 3).fill(-1);
    const { cell, per_row: perRow } = this.texture;
    const perPage = perRow * perRow;
    const k = 8;
    const side = perRow * k;
    const canvas = document.createElement('canvas');
    canvas.width = side;
    canvas.height = side;
    const ctx = canvas.getContext('2d', { willReadFrequently: true });
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = 'high';
    const lin = new Float32Array(256);
    for (let v = 0; v < 256; v++) { const x = v / 255; lin[v] = x <= 0.04045 ? x / 12.92 : ((x + 0.055) / 1.055) ** 2.4; }
    const srgb = (x) => (x <= 0.0031308 ? x * 12.92 : 1.055 * x ** (1 / 2.4) - 0.055);
    const byPage = new Map();
    for (let i = 0; i < n; i++) {
      if (this.cell[i] < 0) continue;
      const p = Math.floor(this.cell[i] / perPage);
      if (!byPage.has(p)) byPage.set(p, []);
      byPage.get(p).push(i);
    }
    for (const [p, members] of byPage) {
      const img = images.get(p);
      if (!img) continue;
      ctx.clearRect(0, 0, side, side);
      ctx.drawImage(img, 0, 0, side, side);
      const data = ctx.getImageData(0, 0, side, side).data;
      for (const i of members) {
        const local = this.cell[i] - p * perPage;
        const x0 = (local % perRow) * k;
        const y0 = Math.floor(local / perRow) * k;
        const [fw, fh] = fitCell(this.w[i], this.h[i], cell);
        const w = Math.max(1, Math.floor((fw / cell) * k));
        const h = Math.max(1, Math.floor((fh / cell) * k));
        let r = 0; let g = 0; let b = 0;
        for (let y = y0; y < y0 + h; y++) {
          for (let x = x0; x < x0 + w; x++) {
            const o = (y * side + x) * 4;
            r += lin[data[o]]; g += lin[data[o + 1]]; b += lin[data[o + 2]];
          }
        }
        const a = w * h;
        tone[i * 3] = srgb(r / a); tone[i * 3 + 1] = srgb(g / a); tone[i * 3 + 2] = srgb(b / a);
      }
    }
    this.tone = tone;
    this.recolor();
  }
  setSizeBy(by) { this.sizeBy = by; this.recolor(); }

  /** Вся пачка, включая разные съёмки, сохраняется атомарно общей командой. */
  async decide(indices, change) {
    const keys = indices.map((i) => JSON.stringify([this.shoots[this.shoot[i]].id, this.ids[i]]));
    return this.history.execute(keys, change);
  }

  undo() { return this.history.undo(); }
  redo() { return this.history.redo(); }

}

export const KIND_ORDER = { event: 0, place: 1, person: 2, visual: 3, animal: 4, series: 5, manual: 6, album: 7 };
const FINDING_ORDER = (code) => {
  let h = 0;
  for (const ch of code) h = (h * 31 + ch.charCodeAt(0)) >>> 0;
  return h;
};
export { DPR_FLOOR };
