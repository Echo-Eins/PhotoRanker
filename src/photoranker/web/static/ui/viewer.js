// Просмотр кадра и сравнение: масштаб до 100 %, слои анализа, панель сведений.
import { filmControls, layerPreview, setPresentation } from './presentation.js';
import { markViewed } from './viewed.js';
import { api } from './api.js';
import {
  centerOn, clampView, compareNumbers, compareText, compareVerdicts, disagreementOptions, featureText, feedbackText, findingText, fitView, formatNumber, keyAction,
  levelName, nextSeriesTarget, OUTCOME_TEXT, plural, relativeSync,
  sharpnessPercent, sharpnessShort, sharpnessText, syncView, zoomAround,
} from './core.js';
import { t } from './i18n.js';
import { atlasReturn, devMode, escapeHtml, go, openDialog, prefs, reportError, routes, setCrumbs, toast } from './shell.js';
import { RestoreTool } from './restore-ui.js';
import { TracePanel } from './trace-ui.js';
import { flagMark, photoTitle, pickForCompare, starsHtml } from './shoot.js';
import { icon } from './icons.js';
import { adviceOn, motionReduced, rememberView, resizePanel } from './workbench.js';

const SVG = 'http://www.w3.org/2000/svg';
const PREVIEWS = [1280, 1920, 2560, 3840];
const LAYERS = [
  ['targets', t('Цели фокуса'), 'T'],
  ['faces', t('Лица и глаза'), 'F'],
  ['objects', t('Объекты'), 'O'],
  ['pose', t('Поза'), 'K'],
  ['heat', t('Карта резкости'), 'H'],
];
const dpr = () => window.devicePixelRatio || 1;
const ZOOM_OUT = 0.25; // отдалить можно до четверти «вписать»: кадр целиком и поля вокруг
const NO_INSETS = Object.freeze({ top: 0, right: 0, bottom: 0, left: 0 });
const DOCK_GAP = 12; // между вписанным кадром и панелью снизу, px

// ---- сцена: снимок с масштабом и слоями ----

export class Stage {
  constructor(el, { onUserView } = {}) {
    this.el = el;
    this.el.classList.add('stage');
    this.onUserView = onUserView;
    this.canvas = Object.assign(document.createElement('div'), { className: 'canvas' });
    this.lo = Object.assign(document.createElement('img'), { alt: '', decoding: 'async', draggable: false });
    this.hi = Object.assign(document.createElement('img'), { alt: '', className: 'hi', decoding: 'async', draggable: false });
    this.svg = document.createElementNS(SVG, 'svg');
    this.svg.setAttribute('preserveAspectRatio', 'none');
    this.canvas.append(this.lo, this.hi, this.svg);
    this.badge = Object.assign(document.createElement('span'), { className: 'zoom-badge' });
    this.loading = Object.assign(document.createElement('button'), { type: 'button', className: 'loading', textContent: t('загрузка оригинала…'), hidden: true });
    this.el.append(this.canvas, this.badge, this.loading);
    this.photo = null;
    this.shootId = null;
    this.insets = NO_INSETS;
    this.viewListeners = new Set();
    this.lo.onload = () => {
      this.previewCanvas?.remove(); this.previewCanvas = null;
      performance.mark('photo:preview-ready');
      if (this.el.isConnected && !document.hidden) markViewed(this.shootId, this.photo?.id);
    };
    this.view = null;
    this.hi.onload = () => {
      this.hi.classList.add('ready');
      this.loading.hidden = true;
      this.originalFailed = false;
      if (this.view) this.badge.textContent = `${Math.round(this.view.s * dpr() * 100)} %`;
    };
    this.hi.onerror = () => {
      this.originalFailed = true;
      this.loading.hidden = false;
      this.loading.disabled = false;
      this.loading.textContent = t('Оригинал не загрузился — повторить');
      this.badge.textContent = `${Math.round((this.view?.s ?? 1) * dpr() * 100)} % · ${t('превью')}`;
    };
    this.loading.onpointerdown = (e) => e.stopPropagation();
    this.loading.onclick = (e) => { e.stopPropagation(); this.loadOriginal(); };
    this.lo.onerror = () => {
      if (this.hi.classList.contains('ready')) return;
      this.loading.hidden = false;
      this.loading.disabled = false;
      this.loading.textContent = t('Превью не загрузилось — открыть оригинал');
    };
    this.bindPointer();
    this.resizer = new ResizeObserver(() => this.onResize());
    this.resizer.observe(this.el);
  }

  destroy() {
    this.lo.onload = this.lo.onerror = this.hi.onload = this.hi.onerror = null;
    this.lo.removeAttribute('src');
    this.hi.removeAttribute('src');
    this.resizer.disconnect();
  }

  get dims() {
    return { w: this.photo.w, h: this.photo.h, W: this.el.clientWidth, H: this.el.clientHeight };
  }

  /** Часть сцены, не закрытая плавающими панелями: «вписать» и края кадра — по ней. */
  get inner() {
    const { W, H } = this.dims;
    const i = this.insets;
    return { x: i.left, y: i.top, W: Math.max(1, W - i.left - i.right), H: Math.max(1, H - i.top - i.bottom) };
  }

  /** Вид «вписать»: кадр целиком в свободной части сцены. */
  get fitTarget() {
    const d = this.dims;
    const a = this.inner;
    const v = fitView(d.w, d.h, a.W, a.H);
    return { s: v.s, x: v.x + a.x, y: v.y + a.y };
  }

  get fitS() { return this.fitTarget.s; }

  /** Поля сцены под плавающими панелями (px); вписанный кадр на них не заходит. */
  setInsets(insets) {
    const next = { ...NO_INSETS, ...insets };
    if (['top', 'right', 'bottom', 'left'].every((k) => Math.abs(next[k] - this.insets[k]) < 0.5)) return;
    this.insets = next;
    if (!this.photo || !this.view) return;
    if (this.fitted) this.fit();
    else this.setView(this.view);
  }

  /** Подписка на каждое изменение вида (масштаб, сдвиг, размер сцены); возвращает отписку. */
  onViewChange(fn) {
    this.viewListeners.add(fn);
    return () => this.viewListeners.delete(fn);
  }

  get s100() { return 1 / dpr(); }
  /** Приближен или отдалён ли кадр (не «вписать»). Вписанность хранится явно: после изменения размера сцены (панели
   *  сравнения появляются по одной) масштаб «вписать» другой, и по масштабу её не понять. */
  get zoomed() { return Boolean(this.view) && !this.fitted; }

  /** Показать кадр; keepView — сохранить масштаб и место (по долям кадра), если приближен. */
  setPhoto(photo, { keepView = false } = {}) {
    this.canvas.getAnimations().forEach(a => a.cancel());
    this.previewCanvas?.remove(); this.previewCanvas = null;
    const prev = this.photo && this.view ? { view: this.view, dims: this.dims, zoomed: this.zoomed } : null;
    this.photo = photo;
    const d = this.dims;
    const need = Math.max(d.W, d.H) * dpr();
    const size = PREVIEWS.find((s) => s >= need) ?? PREVIEWS.at(-1);
    this.loRes = Math.min(size, Math.max(photo.w, photo.h));
    this.lo.src = api.previewUrl(photo.id, size);
    this.lo.fetchPriority = 'high';
    if (photo.canvas) {
      this.previewCanvas = photo.canvas;
      photo.canvas.classList.add('instant-photo');
      this.canvas.prepend(photo.canvas);
      performance.mark('photo:placeholder-ready');
    }
    this.hi.classList.remove('ready');
    this.hi.removeAttribute('src');
    this.hiWanted = false;
    this.originalFailed = false;
    this.loading.hidden = true;
    this.svg.setAttribute('viewBox', `0 0 ${photo.w} ${photo.h}`);
    this.svg.replaceChildren();
    if (keepView && prev?.zoomed) {
      this.setView(syncView(prev.view, prev.dims, d));
    } else {
      this.fit();
    }
  }

  fit() {
    this.setView(this.fitTarget, false, true);
  }

  onResize() {
    if (!this.photo || !this.view) return;
    if (this.fitted) this.fit();
    else this.setView(this.view);
  }

  setView(v, user = false, fitted = false) {
    if (!this.photo) return;
    const d = this.dims;
    const before = this.view;
    const fitS = this.fitS;
    const a = this.inner;
    const scale = Math.min(Math.max(v.s, Math.min(fitS, this.s100) * ZOOM_OUT), Math.max(fitS, this.s100 * 8));
    // края кадра — по свободной части сцены: вписанный кадр не уходит под панель снизу
    const c = clampView({ s: scale, x: v.x - a.x, y: v.y - a.y }, d.w, d.h, a.W, a.H);
    this.view = { s: c.s, x: c.x + a.x, y: c.y + a.y };
    this.fitted = fitted || Math.abs(this.view.s - fitS) <= fitS * 0.001;
    const { s, x, y } = this.view;
    Object.assign(this.canvas.style, { left: `${x}px`, top: `${y}px`, width: `${d.w * s}px`, height: `${d.h * s}px` });
    this.svg.style.fontSize = `${12 / s}px`;
    this.el.classList.toggle('zoomed', this.zoomed && s > fitS);
    this.el.classList.toggle('zoomed-out', this.zoomed && s < fitS);
    this.badge.textContent = `${Math.round(s * dpr() * 100)} %${this.hiWanted && !this.hi.classList.contains('ready') ? ` · ${t('превью')}` : ''}`;
    if (!this.hiWanted && Math.max(d.w, d.h) * s * dpr() > this.loRes * 1.05) {
      this.loadOriginal();
    }
    if (user) this.canvas.getAnimations().forEach(a => a.cancel());
    if (user && before && this.onUserView) this.onUserView(before, this.view);
    for (const fn of this.viewListeners) {
      try { fn(this.view); } catch (e) { console.warn(e); }
    }
  }

  loadOriginal() {
    if (!this.photo) return;
    this.hiWanted = true;
    this.originalFailed = false;
    this.loading.textContent = t('загрузка оригинала…');
    this.loading.hidden = false;
    this.loading.disabled = true;
    this.hi.src = api.originalUrl(this.photo.id);
    this.badge.textContent = `${Math.round((this.view?.s ?? 1) * dpr() * 100)} % · ${t('превью')}`;
  }

  /** 100 % вокруг точки сцены или обратно к «вписать». */
  toggleZoom(px, py, user = true) {
    if (this.zoomed) this.setView(this.fitTarget, user, true);
    else this.setView(zoomAround(this.view, this.s100, px, py), user);
  }

  /** 100 % с точкой кадра в центре свободной части сцены. */
  zoomToPoint(ix, iy, user = true) {
    const a = this.inner;
    const v = centerOn(ix, iy, this.s100, a.W, a.H);
    this.setView({ s: v.s, x: v.x + a.x, y: v.y + a.y }, user);
  }

  bindPointer() {
    let start = null;
    let dragged = false;
    this.el.addEventListener('pointerdown', (e) => {
      if (e.button !== 0 || !this.view) return;
      start = { x: e.clientX, y: e.clientY, view: this.view };
      dragged = false;
      this.el.setPointerCapture(e.pointerId);
    });
    this.el.addEventListener('pointermove', (e) => {
      if (!start) return;
      const dx = e.clientX - start.x;
      const dy = e.clientY - start.y;
      if (!dragged && Math.hypot(dx, dy) < 4) return;
      dragged = true;
      if (!this.zoomed) return;
      this.el.classList.add('dragging');
      this.setView({ s: start.view.s, x: start.view.x + dx, y: start.view.y + dy }, true);
    });
    const end = (e) => {
      if (!start) return;
      this.el.classList.remove('dragging');
      if (!dragged && e.type === 'pointerup') {
        const r = this.el.getBoundingClientRect();
        const px = e.clientX - r.left;
        const py = e.clientY - r.top;
        // щелчок — сначала тому, кто попросил (выбор области исправления), иначе масштаб
        const ix = (px - this.view.x) / this.view.s;
        const iy = (py - this.view.y) / this.view.s;
        if (!this.onClick?.(ix, iy, e)) this.toggleZoom(px, py);
      }
      start = null;
    };
    this.el.addEventListener('pointerup', end);
    this.el.addEventListener('pointercancel', end);
    this.el.addEventListener('wheel', (e) => {
      if (!this.view) return;
      e.preventDefault();
      if (this.onWheel?.(e)) return; // колесо с Alt — размер области исправления
      const r = this.el.getBoundingClientRect();
      const k = Math.exp(-e.deltaY * (e.deltaMode === 1 ? 0.05 : 0.0015));
      const fitS = this.fitS;
      let s = this.view.s * k;
      // «вписать» — с остановкой: колесо, проходящее через него, сначала встаёт на него
      if ((this.view.s > fitS * 1.001 && s < fitS) || (this.view.s < fitS * 0.999 && s > fitS)) s = fitS;
      if (s === fitS) return this.setView(this.fitTarget, true, true);
      this.setView(zoomAround(this.view, s, e.clientX - r.left, e.clientY - r.top), true);
    }, { passive: false });
  }
}

// ---- слои анализа ----

const EDGES = [
  ['nose', 'eye_left'], ['nose', 'eye_right'], ['eye_left', 'ear_left'], ['eye_right', 'ear_right'],
  ['shoulder_left', 'shoulder_right'], ['shoulder_left', 'elbow_left'], ['elbow_left', 'wrist_left'],
  ['shoulder_right', 'elbow_right'], ['elbow_right', 'wrist_right'], ['shoulder_left', 'hip_left'],
  ['shoulder_right', 'hip_right'], ['hip_left', 'hip_right'], ['hip_left', 'knee_left'],
  ['knee_left', 'ankle_left'], ['hip_right', 'knee_right'], ['knee_right', 'ankle_right'],
  // четвероногие (AP-10K): шея, хвост и по три точки на ногу
  ['eye_left', 'neck'], ['eye_right', 'neck'], ['neck', 'tail_root'], ['neck', 'shoulder_left'],
  ['neck', 'shoulder_right'], ['elbow_left', 'paw_front_left'], ['elbow_right', 'paw_front_right'],
  ['tail_root', 'hip_left'], ['tail_root', 'hip_right'], ['knee_left', 'paw_back_left'],
  ['knee_right', 'paw_back_right'],
];
const CATEGORY_COLORS = { person: '#5aa9ff', animal: '#c084fc', object: '#a8aab1' };
const maskCache = new WeakMap();

function el(name, attrs = {}, text) {
  const node = document.createElementNS(SVG, name);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  if (text !== undefined) node.textContent = text;
  return node;
}

function maskUrl(mask, color) {
  const cached = maskCache.get(mask);
  if (cached) return cached;
  const canvas = document.createElement('canvas');
  canvas.width = mask.w;
  canvas.height = mask.h;
  const ctx = canvas.getContext('2d');
  const img = ctx.createImageData(mask.w, mask.h);
  const [r, g, b] = [1, 3, 5].map((i) => parseInt(color.slice(i, i + 2), 16));
  for (let i = 0; i < mask.w * mask.h; i++) {
    const byte = parseInt(mask.bits.slice((i >> 3) * 2, (i >> 3) * 2 + 2), 16);
    if (byte & (0x80 >> (i & 7))) img.data.set([r, g, b, 92], i * 4);
  }
  ctx.putImageData(img, 0, 0);
  const url = canvas.toDataURL();
  maskCache.set(mask, url);
  return url;
}

/** Подпись: above — над точкой (цели), below — под ней (лица), inside — внутри рамки
 *  сверху (объекты): так подписи разных слоёв одной фигуры не ложатся друг на друга. */
function label(x, y, text, cls = '', place = 'above') {
  const dy = { above: '-0.45em', below: '1.15em', inside: '1.25em' }[place];
  const dx = place === 'inside' ? '0.4em' : '0';
  return el('text', { x, y, dx, dy, class: `ov-label ${cls}` }, text);
}

/** Подписи слоёв без наложений: каждая — над своей областью, если там занято — под ней, в
 *  пределах кадра; места нет — подписи нет (область и подсказка остаются). Размер — в
 *  единицах кадра при нынешнем масштабе (шрифт сцены — 12 px экрана). */
class LabelPlacer {
  constructor(svg) {
    this.svg = svg;
    this.font = parseFloat(svg.style.fontSize) || 12;
    const vb = svg.viewBox?.baseVal;
    this.W = vb?.width || Infinity;
    this.H = vb?.height || Infinity;
    this.boxes = [];
  }

  /** top, bottom — верх и низ области по y; x — её левый край. */
  place(x, top, bottom, text, cls, title) {
    const f = this.font;
    const w = text.length * f * 0.58 + f * 0.3;
    const h = f * 1.25;
    const clampX = Math.min(Math.max(x, 0), Math.max(0, this.W - w));
    for (const y of [top - h - f * 0.15, bottom + f * 0.15]) {
      const box = { x: clampX, y: Math.min(Math.max(y, 0), Math.max(0, this.H - h)), w, h };
      if (this.boxes.some((b) => box.x < b.x + b.w && b.x < box.x + box.w && box.y < b.y + b.h && b.y < box.y + box.h)) continue;
      this.boxes.push(box);
      const node = el('text', { x: box.x, y: box.y + f, class: `ov-label ${cls}` }, text);
      if (title) node.append(el('title', {}, title));
      this.svg.append(node);
      return true;
    }
    return false;
  }
}

function regionBounds(region) {
  if (region.type === 'disk') return [region.x - region.r, region.y - region.r, region.y + region.r];
  const [x0, y0, , y1] = region.box;
  return [x0, y0, y1];
}

function regionShape(region, cls) {
  if (region.type === 'disk') return el('circle', { cx: region.x, cy: region.y, r: region.r, class: cls });
  const [x0, y0, x1, y1] = region.box;
  return el('rect', { x: x0, y: y0, width: x1 - x0, height: y1 - y0, class: cls });
}

/** Слои над кадром; grade — резкость главной цели от лучшего в серии (подпись главной цели). */
export function drawLayers(svg, details, layers, grade = null) {
  svg.replaceChildren();
  svg.dataset.labelFont = svg.style.fontSize;
  if (!details) return;
  const labels = new LabelPlacer(svg);
  const pending = []; // подписи — после фигур, главная цель первой
  if (layers.heat && details.heatmap) {
    const [x0, y0, x1, y1] = details.heatmap.extent;
    svg.append(el('image', {
      href: api.heatmapUrl(details.id, details.heatmap.version), x: x0, y: y0, width: x1 - x0, height: y1 - y0,
      preserveAspectRatio: 'none', class: 'ov-heat',
    }));
  }
  if (layers.objects) {
    for (const s of details.subjects) {
      const color = CATEGORY_COLORS[s.category] ?? '#a8aab1';
      if (s.mask) {
        const [x0, y0, x1, y1] = s.mask.box;
        svg.append(el('image', { href: maskUrl(s.mask, color), x: x0, y: y0, width: x1 - x0, height: y1 - y0, preserveAspectRatio: 'none' }));
      }
      const [x0, y0, x1, y1] = s.box;
      svg.append(el('rect', { x: x0, y: y0, width: x1 - x0, height: y1 - y0, class: 'ov-box', stroke: color }));
      svg.append(label(x0, y0, `#${s.index} ${s.label} ${Math.round(s.score * 100)}%`, '', 'inside'));
    }
  }
  if (layers.pose) {
    for (const s of details.subjects) {
      if (!s.keypoints) continue;
      const at = new Map(s.keypoints.roles.map((r, i) => [r, s.keypoints.points[i]]));
      for (const [a, b] of EDGES) {
        const p = at.get(a);
        const q = at.get(b);
        if (p && q && p[2] >= 0.3 && q[2] >= 0.3) svg.append(el('line', { x1: p[0], y1: p[1], x2: q[0], y2: q[1], class: 'ov-bone' }));
      }
      for (const [, p] of at) if (p[2] >= 0.3) svg.append(el('line', { x1: p[0], y1: p[1], x2: p[0], y2: p[1], class: 'ov-joint' }));
    }
  }
  if (layers.faces) {
    for (const f of details.faces) {
      const [x0, y0, x1, y1] = f.box;
      svg.append(el('rect', { x: x0, y: y0, width: x1 - x0, height: y1 - y0, class: `ov-face ${f.state}` }));
      for (const e of f.eyes) {
        const state = e.state ?? 'unknown';
        svg.append(el('circle', { cx: e.x, cy: e.y, r: e.r, class: `ov-eye ${state}` }));
      }
      const text = { open: t('глаза открыты'), half: t('глаза полузакрыты?'), closed: t('глаза закрыты?'), wink: t('подмигивает'), unknown: t('глаза: не оценить') }[f.state];
      pending.push({ prio: f.state === 'open' ? 3 : 1, at: [x0, y1, y1 + 1], text, cls: f.state });
    }
  }
  if (layers.targets) {
    const main = details.main ? JSON.stringify(details.main.region) : null;
    for (const tg of details.targets) {
      const isMain = main === JSON.stringify(tg.region);
      const sigma = t('{level}: σ {sigma} px — ширина края, меньше — резче', { level: levelName(tg.level), sigma: formatNumber(tg.sigma) });
      const shape = tg.region.type === 'mask'
        ? el('rect', { x: tg.region.box[0], y: tg.region.box[1], width: tg.region.box[2] - tg.region.box[0], height: tg.region.box[3] - tg.region.box[1], class: 'ov-target body' })
        : regionShape(tg.region, `ov-target ${isMain ? 'main' : ''}`);
      shape.append(el('title', {}, sigma));
      svg.append(shape);
      if (tg.level === 'eye' && !isMain) continue; // глаза мелкие: подпись — только у главного
      const word = levelName(tg.level);
      const sharp = isMain && grade ? sharpnessShort(grade) : '';
      const at = tg.region.type === 'mask' ? [tg.region.box[0], tg.region.box[1], tg.region.box[3]] : regionBounds(tg.region);
      pending.push({ prio: isMain ? 0 : 2, at, text: sharp ? `${word} · ${sharp}` : word, cls: isMain ? 'target main' : 'target', title: sigma });
    }
  }
  pending.sort((a, b) => a.prio - b.prio);
  for (const it of pending) labels.place(it.at[0], it.at[1], it.at[2], it.text, it.cls, it.title);
}

/** Подписи слоёв — по масштабу на момент рисования: при заметной смене масштаба (полтора раза)
 *  они раскладываются заново, иначе мелкий план сводит их друг на друга. */
function relabelOnZoom(stage, redraw) {
  return stage.onViewChange(() => {
    const was = parseFloat(stage.svg.dataset.labelFont);
    const now = parseFloat(stage.svg.style.fontSize);
    if (was > 0 && now > 0 && Math.abs(Math.log(now / was)) > Math.log(1.5)) redraw();
  });
}

// ---- панель сведений ----

/** Подробности находки словами — по её доказательствам (analysis.findings). */
export function findingDetail(f, mainSubject) {
  const e = f.evidence ?? {};
  if (f.code.startsWith('focus.')) {
    const rel = e.ratio ? t('мягче лучшего в серии в {k} раза', { k: formatNumber(e.ratio) }) : '';
    const where = f.code === 'focus.missed' && e.frame_sigma && e.sigma
      ? `; ${t('резче всего другая часть кадра — в {k} раза резче главной цели', { k: formatNumber(e.sigma / e.frame_sigma, 1) })}` : '';
    return rel + where;
  }
  if (f.code.startsWith('blur.')) {
    return e.ratio ? t('направление {angle}°, края вдоль шире в {k} раза', { angle: formatNumber(e.angle, 0), k: formatNumber(e.ratio) }) : '';
  }
  if (f.code.startsWith('eyes.')) return f.subject === mainSubject ? t('у главного человека') : t('у человека #{n}', { n: f.subject });
  if (f.code === 'exposure.subject_over') return t('выбито {pct} % главного объекта', { pct: formatNumber(100 * e.clipped, 0) });
  if (f.code === 'exposure.subject_under') {
    return t('светлые тона объекта {subject}, кадра {frame} (из 1)', { subject: formatNumber(e.p95), frame: formatNumber(e.frame_p95) });
  }
  return '';
}

/** Раздел «Экспозиция»: тона главного объекта (кожа лица или маска) и кадра. */
export function exposureHtml(ex, mainSubject) {
  const row = (name, tone) => (tone ? `<tr><td>${name}</td><td class="num">${formatNumber(tone.p50)}</td><td class="num">${formatNumber(tone.p95)}</td>
    <td class="num">${formatNumber(100 * tone.clipped, 1)} %</td><td class="num">${formatNumber(100 * tone.crushed, 1)} %</td></tr>` : '');
  const main = ex.subjects.find((s) => s.index === mainSubject);
  const rows = [
    main?.face ? row(t('кожа лица #{n}', { n: mainSubject }), main.face) : main?.body ? row(t('объект #{n}', { n: mainSubject }), main.body) : '',
    row(t('фон'), ex.background),
    row(t('кадр'), ex.frame),
  ].join('');
  return `<section><h3>${t('Экспозиция')}</h3><table class="targets"><thead><tr><th></th><th>${t('медиана')}</th><th>${t('светлые')}</th><th>${t('выбито')}</th><th>${t('провал')}</th></tr></thead>
    <tbody>${rows}</tbody></table>
    <p class="note">${t('Яркость 0–1; «светлые» — 95-й процентиль. Пересвет — выбито ≥ 5 % главного объекта; недодержка — темны и он, и весь кадр (почти чёрный объект — силуэт по замыслу).')}</p></section>`;
}

/** Раздел «Оценка в серии»: место, брак или лучший, находки и почему — вклады признаков. */
export function verdictHtml(v, disagree = '', equals = 0) {
  if (!v.analyzed) return `<section><h3>${t('Оценка в серии')}</h3><div class="muted">${t('кадр не проанализирован — оценки нет')}</div></section>`;
  // среди равноценных место ничего не говорит: различия только при 100 %
  const place = v.disputed && equals >= 2 && (v.best || v.outcome === 'equal') ? t('один из {n} равноценных', { n: equals })
    : v.of > 1 ? t('место {rank} из {of}', { rank: v.rank, of: v.of }) : t('одиночный кадр');
  // те же правила, что у значков сетки: зелёный — бесспорный лучший и выбор модели
  const status = v.leastBad ? `<span class="verdict least">${t('лучший из брака')}</span>`
    : v.rejected ? `<span class="verdict bad">${t('брак')}</span>`
      : v.best && v.of > 1 && v.note ? `<span class="verdict best">${t('выбор модели')}</span>`
        : v.best && v.of > 1 && v.disputed ? `<span class="verdict maybe">${t('лучший?')}</span>`
          : v.best ? `<span class="verdict best">${v.of > 1 ? t('лучший в серии') : t('оставить')}</span>`
            : v.outcome ? `<span class="verdict${v.outcome === 'equal' ? ' equal' : ''}">${OUTCOME_TEXT[v.outcome] ?? ''}</span>` : '';
  const findings = v.findings.length
    ? `<ul class="findings">${v.findings.map((f) => `<li data-diagnostic="${f.code.startsWith('eyes.') ? 'faces' : f.code.startsWith('crop.') ? 'pose' : f.code.startsWith('blur.') ? 'heat' : 'targets'}"><b>${findingText(f.code)}</b>
        <span class="sev" title="${t('тяжесть {v}', { v: formatNumber(f.severity) })}"><i style="width:${Math.round(f.severity * 100)}%"></i></span>
        <span class="muted">${escapeHtml(findingDetail(f, v.mainSubject))}</span></li>`).join('')}</ul>`
    : `<div class="muted">${t('находок нет')}</div>`;
  const why = v.contributions.length
    ? `<table class="why"><tbody>${v.contributions.map((c) => `<tr><td class="num ${c.amount >= 0 ? 'plus' : 'minus'}">${c.amount >= 0 ? '+' : '−'}${formatNumber(Math.abs(c.amount))}</td><td>${featureText(c.feature)}</td></tr>`).join('')}</tbody></table>`
    : '';
  const disputed = v.leastBad ? `<div class="warn">${t('в серии брак у всех кадров, у этого — наименьший; оставить ли его, решать вам')}</div>`
    : v.best && v.note ? `<div class="sub">${t('из равноценных этот кадр выбрала модель: «{note}»', { note: escapeHtml(v.note) })}</div>`
    : v.disputed && (v.best || v.outcome === 'equal') ? `<div class="warn">${v.best ? t('у лучшего есть равноценные: различия только при 100 % — выбор за вами') : t('этот кадр равноценен лучшему: различия только при 100 % — выбор за вами')}</div>` : '';
  return `<section class="recommendation advice"><div class="eyebrow">${t('Рекомендация системы')}</div><h3>${t('Оценка в серии')}</h3>
    <div class="big-metric"><span class="value">${place}</span>${status}</div>${disputed}
    ${findings}${why ? `<details class="panel-fold" data-fold="reasons"><summary>${t('Почему такая оценка')}</summary>${why}<div class="sub">${t('балл {v}', { v: formatNumber(v.score) })}</div></details>` : ''}
    ${disagree}<p class="note">${t('Оценка предварительная: правила и веса ручные, до обучения на разметке.')}</p></section>`;
}

/** Несогласие с оценкой кадра: записанные (с отменой) и кнопка, если есть с чем спорить. */
function disagreeHtml(p, st, feedback) {
  const byId = new Map(st.photos.map((q) => [q.id, q]));
  const own = (feedback ?? []).filter((f) => f.photo_id === p.id);
  const done = own.map((f) => `<div class="feedback-item"><span class="muted">${escapeHtml(feedbackText(f, byId))}</span>
    <button type="button" class="link-btn" data-unfeedback="${f.id}">${t('отменить')}</button></div>`).join('');
  const can = feedback !== null && disagreementOptions(p, st.photos, feedback).length;
  return `<div class="disagree">${done}${can ? `<button type="button" class="btn quiet" data-disagree title="${t('Записать, в чём система ошиблась: эти пары подстраивают оценку под ваш отбор (калибровка)')}">${t('Не согласен…')}</button>` : ''}</div>`;
}

function panelHtml(p, d, st, feedback = null) {
  const grade = st.grade(p.path);
  const kv = (rows) => `<dl class="kv">${rows.filter(([, v]) => v !== null && v !== undefined && v !== '').map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`).join('')}</dl>`;
  const parts = [];
  parts.push(`<section><h2>${escapeHtml(p.path)}</h2>
    <div class="sub">${[p.time ? p.time.replace('T', ' ').slice(0, 19) : '', escapeHtml(p.camera), escapeHtml(p.exposure)].filter(Boolean).join(' · ')}</div></section>`);
  parts.push(`<section class="personal-decision"><h3>${t('Ваше решение')}</h3><div class="decision">
      <button type="button" class="btn flag-btn pick" data-flag="pick" aria-pressed="${p.flag === 'pick'}">✓ ${t('Оставить')} <kbd>P</kbd></button>
      <button type="button" class="btn flag-btn reject" data-flag="reject" aria-pressed="${p.flag === 'reject'}">✕ ${t('Отклонить')} <kbd>X</kbd></button>
      <span class="star-btns">${[1, 2, 3, 4, 5].map((n) => `<button type="button" data-rating="${n}" class="${n <= p.rating ? 'on' : ''}" aria-label="${plural(n, 'звезда', 'звезды', 'звёзд')}">★</button>`).join('')}</span>
    </div></section>`);
  if (!d) {
    parts.push(`<section class="muted">${t('загрузка сведений…')}</section>`);
    return parts.join('');
  }
  if (d.verdict) {
    const equals = st.photos.filter((q) => q.series === p.series && q.verdict?.analyzed && !q.verdict.rejected
      && (q.verdict.outcome === 'equal' || (q.verdict.best && q.verdict.disputed))).length;
    parts.push(verdictHtml(d.verdict, disagreeHtml(p, st, feedback), equals));
  }
  // исправление — сразу за находками: что не так и чем помочь (restore-ui.js)
  parts.push('<section class="restore-tool" data-restore></section>');
  const advancedAt = parts.length;
  if (d.exposure) parts.push(exposureHtml(d.exposure, d.verdict?.mainSubject ?? null));
  if (d.main) {
    const m = d.main;
    const rel = sharpnessText(grade);
    const mo = d.motion;
    const motion = mo ? `<div class="warn">${t('похоже на смаз ({level}): направление {angle}°, края вдоль шире в {k} раза — предварительно', { level: levelName(mo.level), angle: formatNumber(mo.angle, 0), k: formatNumber(mo.ratio) })}</div>` : '';
    parts.push(`<section><h3>${t('Резкость главной цели')}</h3>
      <div class="big-metric"><span class="value">${grade ? (grade.ratio <= 1.0001 ? t('лучший') : `${sharpnessPercent(grade.ratio)} %`) : '—'}</span><span class="muted">${levelName(m.level)} · ${t('объект #{n}', { n: m.subject })}</span></div>
      <div class="sub">${rel}</div>${motion}
      ${kv([[t('σ края'), `${formatNumber(m.sigma)} px`], [t('log₂ отношения'), formatNumber(m.logRatio)], [t('опора'), t('{n} краёв', { n: formatNumber(m.support, 0) })], [t('мерили'), m.probe ? t('проба, полное разрешение') : t('карта кадра (×{k})', { k: formatNumber(m.scale) })]])}
      <p class="note">${t('Резкость — относительно лучшего кадра серии по той же цели: вдвое более широкий край — 50 %. σ — ширина края в пикселях кадра: меньше — резче.')}</p></section>`);
  } else if (d.roles.focus?.status !== 'ok') {
    parts.push(`<section><h3>${t('Резкость')}</h3><div class="muted">${d.roles.sharpness_map ? t('цели фокуса не посчитаны (нужны модели GPU)') : t('кадр не проанализирован')}</div></section>`);
  }
  if (d.frame) {
    parts.push(`<section><h3>${t('Кадр целиком')}</h3>${kv([[t('σ краёв'), `${formatNumber(d.frame.sigma)} px`], [t('log₂ отношения'), formatNumber(d.frame.logRatio)]])}
      ${d.frame.motion ? `<div class="warn">${t('похоже на смаз всего кадра ({angle}°)', { angle: formatNumber(d.frame.motion.angle, 0) })}</div>` : ''}</section>`);
  }
  if (d.faces.length) {
    const states = { open: t('открыты'), half: t('полузакрыты?'), closed: t('закрыты?'), wink: t('подмигивает'), unknown: t('не оценить') };
    const side = { right: t('пр.'), left: t('лев.') };
    parts.push(`<section><h3>${t('Глаза')} <span class="faint">· ${t('предварительно')}</span></h3>${d.faces.map((f, i) => `
      <div class="face-row"><span>${t('лицо {n}', { n: i + 1 })}</span><span class="state ${f.state}">${states[f.state]}</span>
      <span class="muted">${f.eyes.map((e) => `${e.side === 'right' ? side.right : side.left} ${e.openness === null ? '—' : formatNumber(e.openness)}/${e.aperture === null ? '—' : formatNumber(e.aperture)}`).join(' · ')}${f.smile === null ? '' : ` · ${t('улыбка {v}', { v: formatNumber(f.smile) })}`}${f.yaw !== null && Math.abs(f.yaw) >= st.thresholds.eyeProfileYaw ? ` · ${t('в профиль ({angle}°) — по ближнему глазу', { angle: formatNumber(Math.abs(f.yaw), 0) })}` : ''}</span></div>`).join('')}
      <p class="note">${t('открытость (модель) / просвет век; сомкнут глаз, у которого низки обе меры (при улыбке — только явное моргание: прищур от улыбки — норма); закрыт — если просвет совсем мал или моргание больше половины, иначе полузакрыт (не брак); если между веками видна радужка (взгляд вниз) — полузакрыт. Один глаз закрыт при открытом втором — подмигивание, не дефект. У лиц мельче {px} px глаза не оцениваются.', { px: st.thresholds.eyeMinFace })}</p></section>`);
  }
  if (d.targets.length) {
    const main = d.main ? JSON.stringify(d.main.region) : null;
    parts.push(`<section><h3>${t('Цели фокуса')}</h3><table class="targets"><thead><tr><th>${t('цель')}</th><th class="num">σ, px</th><th class="num">log₂</th><th class="num">${t('опора')}</th><th></th></tr></thead><tbody>
      ${d.targets.map((tg) => `<tr class="${JSON.stringify(tg.region) === main ? 'main' : ''}"><td>${levelName(tg.level)} #${tg.subject}</td><td class="num">${formatNumber(tg.sigma)}</td><td class="num">${formatNumber(tg.logRatio)}</td><td class="num">${formatNumber(tg.support, 0)}</td><td class="faint">${tg.probe ? t('проба') : t('карта')}</td></tr>`).join('')}
      </tbody></table></section>`);
  }
  if (d.subjects.length) {
    parts.push(`<section><h3>${t('Объекты')}</h3>${kv(d.subjects.slice(0, 12).map((s) => [`#${s.index}`, `${escapeHtml(s.label)} · ${Math.round(s.score * 100)}% · ${t('заметность {v}', { v: formatNumber(s.prominence) })}`]))}</section>`);
  }
  const errors = Object.entries(d.roles).filter(([, r]) => r?.status === 'error');
  const missing = Object.entries(d.roles).filter(([, r]) => r === null).map(([k]) => k);
  if (errors.length || missing.length) {
    parts.push(`<section><h3>${t('Анализ')}</h3>${missing.length ? `<div class="muted">${t('не посчитано: {list}', { list: missing.join(', ') })}</div>` : ''}
      ${errors.map(([k, r]) => `<div class="errors">${k}: ${escapeHtml(r.error)}</div>`).join('')}</section>`);
  }
  const flash = d.file.flash === null ? '' : d.file.flash ? t('сработала') : t('не сработала');
  parts.push(`<section>${kv([[t('файл'), `${formatNumber(d.file.bytes / 2 ** 20, 1)} ${t('МБ')} · ${d.w}×${d.h}`], [t('объектив'), escapeHtml(d.file.lens ?? '')], [t('вспышка'), flash]])}
    ${d.file.exists ? '' : `<div class="warn">${t('файл не найден на диске')}</div>`}</section>`);
  return parts.slice(0, advancedAt).join('') + `<details class="panel-fold measurements" data-fold="measurements"><summary>${t('Измерения и сведения о файле')}</summary><div class="measurement-sections">${parts.slice(advancedAt).join('')}</div></details>`;
}

function layerChips(onToggle) {
  const box = document.createElement('div');
  box.className = 'seg layer-chips';
  box.setAttribute('role', 'group');
  box.setAttribute('aria-label', t('Слои'));
  box.title = t('Удерживайте V, чтобы увидеть все слои');
  const buttons = {};
  for (const [key, text, k] of LAYERS) {
    const b = Object.assign(document.createElement('button'), { type: 'button', title: `${text} (${k})` });
    b.textContent = text;
    b.onclick = () => onToggle(key);
    buttons[key] = b;
    box.append(b);
  }
  const sync = () => {
    const layers = prefs.get('layers');
    for (const [key, b] of Object.entries(buttons)) b.setAttribute('aria-pressed', String(Boolean(layers[key])));
  };
  sync();
  return { el: box, sync };
}

function toggleLayer(key) {
  const layers = { ...prefs.get('layers') };
  layers[key] = !layers[key];
  prefs.set('layers', layers);
}

function prefetch(photo) {
  if (!photo) return;
  const need = Math.max(window.innerWidth, window.innerHeight) * dpr();
  const size = PREVIEWS.find((s) => s >= need) ?? PREVIEWS.at(-1);
  new Image().src = api.previewUrl(photo.id, size);
}

// ---- просмотр одного кадра ----

export class LoupeView {
  constructor(root, st, path, initialStage = null) {
    this.st = st;
    this.root = root;
    this.path = path;
    this.token = 0;
    const box = Object.assign(document.createElement('div'), { className: 'loupe' });
    const stageEl = initialStage?.el ?? document.createElement('div');
    stageEl.classList.remove('photo-opening');
    this.stage = initialStage ?? new Stage(stageEl);
    this.legend = Object.assign(document.createElement('div'), { className: 'legend', hidden: true });
    this.legend.innerHTML = `<span>${t('резко')}</span><span class="scale"></span><span>${t('мягко')}</span>`;
    stageEl.append(this.legend);
    this.panel = Object.assign(document.createElement('aside'), { className: 'panel' });
    this.panel.hidden = innerWidth <= 900 || !prefs.get('panel');
    this.film = Object.assign(document.createElement('div'), { className: 'filmstrip' });
    box.append(stageEl, this.panel, this.film);
    root.append(box);
    this.controls = new AbortController();
    this.visibleLayers = layerPreview(() => this.drawLayers(), this.controls.signal, this.panel);
    this.stage.shootId = st.id;
    if (initialStage?.lo.complete && initialStage.lo.naturalWidth) markViewed(st.id, initialStage.photo.id);
    this.filmToggle = filmControls(this.film, this.controls.signal);
    this.removeResizer = resizePanel(this.panel);
    this.panel.addEventListener('toggle', (e) => {
      if (e.target.matches('details[data-fold]')) prefs.set(`fold.${e.target.dataset.fold}`, e.target.open);
    }, true);
    this.dock = Object.assign(document.createElement('div'), { className: 'photo-dock' });
    this.dock.innerHTML = `<button type="button" class="btn" data-action="pick" title="${t('Оставить (P)')}">${icon('check')}<span>${t('Оставить')}</span></button>
      <button type="button" class="btn" data-action="reject" title="${t('Отклонить (X)')}">${icon('close')}<span>${t('Отклонить')}</span></button>
      <span class="dock-divider"></span><button type="button" class="icon-btn" data-action="fit" title="${t('Вписать кадр')}" aria-label="${t('Вписать кадр')}">${icon('focus')}</button>
      <button type="button" class="btn" data-action="zoom" title="${t('Главная цель в масштабе 100 % (Z)')}">100 %</button>`;
    for (const type of ['pointerdown', 'pointerup', 'dblclick', 'wheel']) this.dock.addEventListener(type, (e) => e.stopPropagation());
    this.dock.onclick = (e) => {
      const action = e.target.closest('[data-action]')?.dataset.action;
      if (action === 'fit') this.stage.fit();
      else if (action === 'zoom') this.zoomToMain();
      else if (action) this.decide({ type: 'flag', flag: this.st.byPath.get(this.path).flag === action ? 'none' : action }).catch(reportError);
    };
    stageEl.append(this.dock);
    // журнал решений (режим разработчика) — слева поверх сцены; вписанный кадр его обходит
    this.trace = new TracePanel(stageEl, { onOpen: (photoId) => this.show(this.st.resolve(photoId)) });
    // «вписать» — над панелью снизу: она не закрывает край кадра
    const dockInset = () => {
      const sr = stageEl.getBoundingClientRect();
      const dr = this.dock.getBoundingClientRect();
      const tr = this.trace.el.hidden ? null : this.trace.el.getBoundingClientRect();
      this.stage.setInsets({
        bottom: dr.height && !document.body.classList.contains('immersive') ? Math.max(0, sr.bottom - dr.top + DOCK_GAP) : 0,
        left: tr?.width ? Math.max(0, tr.right - sr.left + DOCK_GAP) : 0,
      });
    };
    window.addEventListener('presentationchange', dockInset, { signal: this.controls.signal });
    this.dockObserver = new ResizeObserver(dockInset);
    this.dockObserver.observe(this.dock);
    this.dockObserver.observe(this.trace.el);
    dockInset();
    this.restore = new RestoreTool(this);
    this.stage.onClick = (ix, iy) => this.restore.onStageClick(ix, iy);
    this.stage.onWheel = (e) => this.restore.onStageWheel(e);
    this.panel.addEventListener('click', (e) => this.onPanelClick(e).catch(reportError));
    this.panel.addEventListener('input', (e) => this.restore.onPanelInput(e));
    this.keyup = (e) => this.restore.onKeyUp(e);
    window.addEventListener('keyup', this.keyup);
    this.film.addEventListener('click', (e) => {
      const b = e.target.closest('button[data-path]');
      if (b) this.show(b.dataset.path);
    });
    this.buildToolbar();
    this.unsubscribe = st.subscribe(() => this.refresh());
    this.unrelabel = relabelOnZoom(this.stage, () => this.drawLayers());
    this.feedback = null; // несогласия с оценкой; null — ещё не загружены
    this.loadFeedback();
    this.show(path);
  }

  loadFeedback() {
    api.feedback(this.st.id).then((r) => {
      if (this.destroyed) return;
      this.feedback = r.items;
      this.refresh();
    }).catch(() => {}); // сервер без несогласий — кнопки просто нет
  }

  /** «Не согласен…»: что именно не так (этот лучше лучшего, не брак) и, по желанию, оставить
   *  кадр; несогласие — пара для калибровки, решение — как обычно. */
  disagree() {
    const p = this.st.byPath.get(this.path);
    const options = disagreementOptions(p, this.st.photos, this.feedback ?? []);
    if (!options.length) return;
    openDialog(`<h2>${t('Не согласен с оценкой')}</h2>
      <p class="muted">${t('По таким отметкам калибровка подстраивает оценку под ваш отбор.')}</p>
      ${options.map((o, i) => `<label class="radio"><input type="radio" name="kind" value="${i}" ${i === 0 ? 'checked' : ''}> ${escapeHtml(o.text)}</label>`).join('')}
      <label class="radio"><input type="checkbox" name="keep" ${p.flag === 'pick' ? '' : 'checked'}> ${t('и оставить этот кадр ({p})', { p: '<kbd>P</kbd>' })}</label>
      <div class="buttons"><button class="btn" value="cancel" formnovalidate>${t('Отмена')}</button><button class="btn primary" value="ok">${t('Записать')}</button></div>`,
    async (data) => {
      const o = options[Number(data.get('kind') ?? 0)];
      await api.addFeedback(this.st.id, o.kind, p.id, o.other?.id ?? null);
      if (data.get('keep') && p.flag !== 'pick') await this.st.decide([p.path], { type: 'flag', flag: 'pick' });
      toast(t('Записано: пара для калибровки'), 'info', 3000);
      this.loadFeedback();
      return true;
    });
  }

  destroy() {
    this.destroyed = true;
    this.token++;
    this.unsubscribe();
    this.unrelabel();
    window.removeEventListener('keyup', this.keyup);
    this.restore.destroy();
    this.controls.abort();
    this.removeResizer();
    this.dockObserver.disconnect();
    this.trace.destroy();
    this.stage.destroy();
  }

  buildToolbar() {
    const tb = document.querySelector('#toolbar');
    const back = Object.assign(document.createElement('a'), { className: 'btn', href: routes.shoot(this.st.id), textContent: `▦ ${t('Сетка')}` });
    back.title = t('К сетке (G)');
    back.style.textDecoration = 'none';
    back.innerHTML = `${icon('grid')}${t('Сетка')}`;
    const prev = Object.assign(document.createElement('button'), { type: 'button', className: 'icon-btn', textContent: '‹', title: t('Предыдущий (←)') });
    const next = Object.assign(document.createElement('button'), { type: 'button', className: 'icon-btn', textContent: '›', title: t('Следующий (→)') });
    prev.onclick = () => this.step(-1);
    next.onclick = () => this.step(1);
    prev.innerHTML = icon('left'); next.innerHTML = icon('right');
    prev.setAttribute('aria-label', prev.title); next.setAttribute('aria-label', next.title);
    this.position = Object.assign(document.createElement('span'), { className: 'muted' });
    this.layers = layerChips((key) => {
      toggleLayer(key);
      this.layers.sync();
      this.drawLayers();
    });
    const info = Object.assign(document.createElement('button'), { type: 'button', className: 'btn', textContent: t('Сведения'), title: t('Панель сведений (I)') });
    info.onclick = () => this.togglePanel();
    info.innerHTML = `${icon('panel')}<span>${t('Сведения')}</span>`;
    info.classList.add('inspector-toggle'); info.setAttribute('aria-label', t('Панель сведений'));
    this.info = info;
    info.setAttribute('aria-pressed', String(!this.panel.hidden));
    info.classList.add('push');
    const trace = Object.assign(document.createElement('button'), { type: 'button', className: 'btn dev-only', title: t('Как решала система (J)') });
    trace.innerHTML = `${icon('trace')}<span>${t('Ход решения')}</span>`;
    trace.onclick = () => this.trace.toggle();
    tb.append(back, prev, this.position, next, this.layers.el, trace, this.filmToggle, info);
  }

  index() {
    return this.st.order().findIndex((p) => p.path === this.path);
  }

  step(delta) {
    const order = this.st.order();
    if (!order.length) return;
    let i = this.index();
    if (i < 0) i = Math.min(this.lastIndex ?? 0, order.length - 1);
    else i = Math.min(Math.max(i + delta, 0), order.length - 1);
    this.show(order[i].path);
  }

  show(path) {
    const p = this.st.byPath.get(path);
    if (!p) {
      toast(t('Кадр не найден в съёмке'), 'warn');
      return go(routes.shoot(this.st.id), true);
    }
    const changed = path !== this.path || !this.stage.photo;
    this.path = path;
    rememberView(this.st.shoot, path);
    this.st.focus = path;
    this.st.anchor = path;
    this.st.selection = new Set([path]);
    if (location.hash !== routes.photo(this.st.id, path)) history.replaceState(null, '', routes.photo(this.st.id, path));
    if (changed || this.stage.photo?.id !== p.id) {
      this.stage.setPhoto(p, { keepView: true });
      this.restore?.setPhoto();
    }
    this.stage.photo = p;
    this.lastIndex = this.index();
    this.trace?.show(this.st.id, p.id);
    this.refresh();
    const order = this.st.order();
    const i = this.index();
    prefetch(order[i + 1]);
    prefetch(order[i - 1]);
  }

  loadDetails() {
    this.detailsVersion = this.st.detailsVersion;
    this.detailsPath = this.path;
    const token = ++this.token;
    this.st.details(this.path).then((d) => {
      if (this.destroyed || token !== this.token) return;
      this.details = d;
      this.refresh();
      this.restore.setDetails(d);
    }).catch((e) => { if (!this.destroyed && token === this.token) reportError(e); });
  }

  refresh() {
    if (this.destroyed) return;
    if (this.st.byPath.has(this.path) && (this.detailsPath !== this.path || this.detailsVersion !== this.st.detailsVersion)) {
      if (this.detailsPath !== this.path || this.stage.photo?.id !== this.st.byPath.get(this.path)?.id) this.details = null;
      this.loadDetails();
    }

    const p = this.st.byPath.get(this.path);
    if (!p) {
      toast(t('Кадр больше не входит в съёмку'), 'info');
      go(routes.shoot(this.st.id), true);
      return;
    }
    if (this.stage.photo?.id !== p.id) {
      this.stage.setPhoto(p, { keepView: true });
      this.restore.setPhoto();
    }
    setCrumbs([
      { text: t('Библиотека'), href: routes.library() },
      { text: this.st.shoot.name, href: routes.shoot(this.st.id) },
      { text: p.path.split('/').at(-1), title: p.path },
    ]);
    const order = this.st.order();
    const i = this.index();
    this.position.textContent = i >= 0 ? t('{n} из {total}', { n: i + 1, total: order.length }) : t('вне фильтра');
    this.panel.innerHTML = panelHtml(p, this.details ? { ...this.details, flag: p.flag, rating: p.rating } : null, this.st, this.feedback);
    this.panel.querySelectorAll('details[data-fold]').forEach((d) => { d.open = Boolean(prefs.get(`fold.${d.dataset.fold}`)); });
    this.dock.querySelectorAll('[data-action=pick], [data-action=reject]').forEach((b) => b.setAttribute('aria-pressed', String(p.flag === b.dataset.action)));
    this.restore?.mount(this.panel);
    this.drawLayers();
    this.renderFilm(p);
  }

  drawLayers() {
    const layers = this.visibleLayers();
    drawLayers(this.stage.svg, this.details, layers, this.st.grade(this.path));
    this.legend.hidden = !(layers.heat && this.details?.heatmap);
  }

  renderFilm(current) {
    const order = this.st.order();
    const i = order.findIndex((p) => p.path === current.path);
    const from = Math.max(0, i - 15);
    const items = order.slice(from, Math.max(from + 31, i + 16));
    const burst = this.st.burstOf(current.path);
    const inBurst = new Set(burst ? burst.photos.map((p) => p.path) : []);
    this.film.innerHTML = items.map((p, k) => {
      const prev = items[k - 1];
      const gap = prev && inBurst.has(prev.path) !== inBurst.has(p.path) ? '<span class="gap"></span>' : '';
      return `${gap}<button type="button" data-path="${escapeHtml(p.path)}" class="${p.path === current.path ? 'current' : ''} ${p.flag}" title="${escapeHtml(photoTitle(p, this.st.grade(p.path)))}">
        <img alt="" loading="lazy" src="${api.previewUrl(p.id, 320)}">${p.flag !== 'none' ? `<span class="mini-flag ${p.flag}"></span>` : ''}</button>`;
    }).join('');
    this.film.querySelector('.current')?.scrollIntoView({ block: 'nearest', inline: 'center' });
  }

  togglePanel() {
    const before = this.stage.canvas.getBoundingClientRect();
    if (document.body.classList.contains('focus-mode')) {
      setPresentation(false);
      this.panel.hidden = false;
    } else this.panel.hidden = !this.panel.hidden;
    prefs.set('panel', !this.panel.hidden);
    this.info.setAttribute('aria-pressed', String(!this.panel.hidden));
    this.stage.onResize();
    if (!motionReduced()) {
      if (!this.panel.hidden) this.panel.animate([{ opacity: 0, translate: '20px 0' }, { opacity: 1, translate: '0 0' }], { duration: 190, easing: 'ease-out' });
      if (this.stage.fitted) {
        const after = this.stage.canvas.getBoundingClientRect();
        this.stage.canvas.animate([
          { transformOrigin: '0 0', transform: `translate(${before.x - after.x}px,${before.y - after.y}px) scale(${before.width / after.width})` },
          { transformOrigin: '0 0', transform: 'none' },
        ], { duration: 190, easing: 'cubic-bezier(.2,.72,.24,1)' });
      }
    }
  }

  async onPanelClick(e) {
    if (this.restore.onPanelClick(e)) return;
    const b = e.target.closest('button');
    if (!b) return;
    const p = this.st.byPath.get(this.path);
    if (b.dataset.disagree !== undefined) return this.disagree();
    if (b.dataset.unfeedback) {
      await api.removeFeedback(this.st.id, Number(b.dataset.unfeedback));
      return this.loadFeedback();
    }
    if (b.dataset.flag) await this.decide({ type: 'flag', flag: p.flag === b.dataset.flag ? 'none' : b.dataset.flag });
    if (b.dataset.rating) {
      const n = Number(b.dataset.rating);
      await this.decide({ type: 'rate', rating: p.rating === n ? 0 : n });
    }
  }

  async decide(action, advance = prefs.get('advance')) {
    const before = this.index();
    const path = this.path;
    await this.st.decide([path], action);
    if (!advance || this.destroyed || this.path !== path) return;
    const order = this.st.order();
    if (!order.length) return go(routes.shoot(this.st.id));
    const stays = this.index() >= 0;
    this.show(order[Math.min(stays ? before + 1 : Math.max(before, 0), order.length - 1)].path);
  }

  zoomToMain() {
    const st = this.stage;
    if (st.zoomed) return st.fit();
    const r = this.details?.main?.region;
    if (r?.type === 'disk') return st.zoomToPoint(r.x, r.y);
    if (r?.box) return st.zoomToPoint((r.box[0] + r.box[2]) / 2, (r.box[1] + r.box[3]) / 2);
    const d = st.dims;
    st.toggleZoom(d.W / 2, d.H / 2);
  }

  async onKey(e) {
    if (e.repeat && ['KeyA', 'KeyP', 'KeyX'].includes(e.code)) return;
    if (this.restore.onKey(e)) return; // Enter, [ ], \, Esc — инструменту исправления, если он занят
    const a = keyAction(e);
    if (!a) return;
    e.preventDefault();
    switch (a.type) {
      case 'move':
        if (a.key === 'ArrowLeft' || a.key === 'ArrowUp' || a.key === 'PageUp') this.step(-1);
        else if (a.key === 'Home') this.step(-Infinity);
        else if (a.key === 'End') this.step(Infinity);
        else this.step(1);
        return;
      case 'flag':
      case 'rate':
        return this.decide(a);
      case 'accept': {
        // лучший в серии — этот кадр; дальше — предложение следующей серии без решения
        const next = await this.st.acceptSeries(this.path).catch(reportError);
        if (next) this.show(next);
        return;
      }
      case 'nextSeries': {
        const next = nextSeriesTarget(this.st.arranged().groups, this.path, a.back, adviceOn());
        if (next) this.show(next);
        else toast(a.back ? t('Раньше серий без решения нет') : t('Дальше серий без решения нет'), 'info', 2000);
        return;
      }
      case 'undo': return this.st.undo();
      case 'redo': return this.st.redo();
      case 'zoom': return this.zoomToMain();
      case 'layer':
        toggleLayer(a.layer);
        this.layers.sync();
        return this.drawLayers();
      case 'panel': return this.togglePanel();
      case 'trace': return this.trace.toggle();
      case 'devmode': return devMode.toggle();
      case 'grid':
      case 'back':
        // открыт из Атласа — обратно на место полёта
        if (atlasReturn.hash) return go(atlasReturn.hash);
        return go(routes.shoot(this.st.id));
      case 'compare': {
        const g = this.st.burstOf(this.path);
        if (!g || g.photos.length < 2) return toast(t('В серии один кадр'), 'info', 2000);
        return go(routes.compare(this.st.id, pickForCompare(this.st, g, this.path)));
      }
      default:
    }
  }
}

// ---- сравнение ----

export class CompareView {
  constructor(root, st, paths) {
    this.st = st;
    this.paths = paths.filter((p) => st.byPath.has(p)).slice(0, 4);
    if (this.paths.length < 2) {
      toast(t('Для сравнения нужно 2–4 кадра'), 'warn');
      go(routes.shoot(st.id), true);
      return;
    }
    this.active = 0;
    this.pinned = null;
    this.syncing = false;
    this.box = Object.assign(document.createElement('div'), { className: `compare n${this.paths.length}` });
    root.append(this.box);
    this.controls = new AbortController();
    this.visibleLayers = layerPreview(() => this.refresh(), this.controls.signal);
    this.panes = this.paths.map((path, i) => this.makePane(path, i));
    setCrumbs([
      { text: t('Библиотека'), href: routes.library() },
      { text: st.shoot.name, href: routes.shoot(st.id) },
      { text: t('сравнение {n} кадров', { n: this.paths.length }) },
    ]);
    this.buildToolbar();
    this.unsubscribe = st.subscribe(() => this.refresh());
    this.refresh();
  }

  destroy() {
    this.destroyed = true;
    this.unsubscribe?.();
    this.controls?.abort();
    for (const p of this.panes ?? []) p.stage.destroy();
  }

  makePane(path, i) {
    const pane = document.createElement('section');
    pane.className = 'pane';
    const head = document.createElement('div');
    head.className = 'pane-head';
    const stageEl = document.createElement('div');
    const why = Object.assign(document.createElement('div'), { className: 'pane-why advice', hidden: true });
    pane.append(head, stageEl, why);
    this.box.append(pane);
    const p = this.st.byPath.get(path);
    const stage = new Stage(stageEl, { onUserView: (before, after) => this.sync(i, before, after) });
    stage.shootId = this.st.id;
    stage.setPhoto(p);
    relabelOnZoom(stage, () => drawLayers(stage.svg, entry.details, this.visibleLayers(), this.st.grade(entry.path)));
    pane.addEventListener('pointerdown', () => this.activate(i));
    const entry = { path, pane, head, stage, why, details: null };
    pane.addEventListener('dblclick', (e) => { if (!e.target.closest('button')) go(routes.photo(this.st.id, entry.path)); });
    head.addEventListener('click', (e) => {
      const action = e.target.closest('[data-action]')?.dataset.action;
      if (action === 'pin') {
        this.pinned = this.pinned === i ? null : i;
        if (this.pinned === this.active) this.activate((i + 1) % this.panes.length);
        this.refresh();
      } else if (action === 'pick' || action === 'reject') {
        const p = this.st.byPath.get(entry.path);
        this.st.decide([entry.path], { type: 'flag', flag: p.flag === action ? 'none' : action }).catch(reportError);
      }
    });
    return entry;
  }

  buildToolbar() {
    const tb = document.querySelector('#toolbar');
    const back = Object.assign(document.createElement('a'), { className: 'btn', href: routes.shoot(this.st.id), textContent: `▦ ${t('Сетка')}` });
    back.style.textDecoration = 'none';
    const eyes = Object.assign(document.createElement('button'), { type: 'button', className: 'btn primary', textContent: t('К глазам · 100 %'), title: t('Каждую панель — к её главной цели, 100 % (Z)') });
    eyes.onclick = () => this.zoomAll();
    const fit = Object.assign(document.createElement('button'), { type: 'button', className: 'btn', textContent: t('Вписать') });
    fit.onclick = () => this.panes.forEach((p) => p.stage.fit());
    this.layers = layerChips((key) => {
      toggleLayer(key);
      this.layers.sync();
      this.refresh();
    });
    back.innerHTML = `${icon('grid')}${t('Сетка')}`;
    const candidates = Object.assign(document.createElement('div'), { className: 'candidate-controls' });
    candidates.innerHTML = `<button class="icon-btn" type="button" data-step="-1" title="${t('Предыдущий кандидат')}" aria-label="${t('Предыдущий кандидат')}">${icon('left')}</button>
      <span>${t('Кандидат')}</span><button class="icon-btn" type="button" data-step="1" title="${t('Следующий кандидат')}" aria-label="${t('Следующий кандидат')}">${icon('right')}</button>`;
    candidates.onclick = (e) => { const b = e.target.closest('[data-step]'); if (b) this.stepCandidate(Number(b.dataset.step)); };
    tb.append(back, eyes, fit, this.layers.el, candidates);
  }

  stepCandidate(delta) {
    const slot = this.active === this.pinned ? (this.active + 1) % this.panes.length : this.active;
    const entry = this.panes[slot], order = this.st.order();
    let i = order.findIndex((p) => p.path === entry.path);
    for (i += delta; i >= 0 && i < order.length; i += delta) {
      if (this.paths.includes(order[i].path)) continue;
      entry.path = this.paths[slot] = order[i].path;
      entry.details = null; entry.detailsVersion = undefined;
      entry.stage.setPhoto(order[i], { keepView: true });
      history.replaceState(null, '', routes.compare(this.st.id, this.paths));
      this.activate(slot); this.refresh();
      return;
    }
    toast(delta > 0 ? t('Это последний доступный кандидат') : t('Это первый доступный кандидат'), 'info', 1800);
  }

  activate(i) {
    this.active = i;
    this.panes.forEach((p, k) => p.pane.classList.toggle('active', k === i));
  }

  sync(from, before, after) {
    if (this.syncing) return;
    this.syncing = true;
    const src = this.panes[from].stage;
    for (const [k, p] of this.panes.entries()) {
      if (k === from || !p.stage.view) continue;
      p.stage.setView(relativeSync(p.stage.view, p.stage.dims, before, after, src.dims));
    }
    this.syncing = false;
  }

  zoomAll() {
    const anyZoomed = this.panes.some((p) => p.stage.zoomed);
    for (const p of this.panes) {
      if (anyZoomed) { p.stage.fit(); continue; }
      const r = p.details?.main?.region;
      const d = p.stage.dims;
      if (r?.type === 'disk') p.stage.zoomToPoint(r.x, r.y, false);
      else if (r?.box) p.stage.zoomToPoint((r.box[0] + r.box[2]) / 2, (r.box[1] + r.box[3]) / 2, false);
      else p.stage.toggleZoom(d.W / 2, d.H / 2, false);
    }
  }

  /** Опорный кадр для «почему ниже»: закреплённый, иначе лучший по месту в серии. */
  reference() {
    if (this.pinned !== null) return this.panes[this.pinned];
    const ranked = this.panes.filter((e) => e.details?.verdict?.analyzed);
    return ranked.sort((a, b) => (a.details.verdict.rejected - b.details.verdict.rejected) || (a.details.verdict.rank - b.details.verdict.rank))[0] ?? null;
  }

  /** Подпись внизу панели: чем кадр отличается от опорного (вклады признаков); у кадров
   *  разных серий места не сравниваются. */
  explain() {
    const ref = this.reference();
    const refP = ref && this.st.byPath.get(ref.path);
    for (const entry of this.panes) {
      const p = this.st.byPath.get(entry.path);
      let text = '';
      let numbers = '';
      if (ref && entry === ref) text = this.pinned !== null ? t('опорный кадр') : t('лучший из сравниваемых');
      else if (ref && p && refP && p.series !== null && p.series !== undefined && p.series === refP.series) {
        const cmp = compareVerdicts(entry.details?.verdict, ref.details?.verdict);
        text = compareText(cmp, this.pinned !== null ? 'pinned' : 'best');
        numbers = compareNumbers(cmp);
      } else if (ref && p && refP) text = t('другая серия — места не сравниваются');
      entry.why.textContent = text;
      entry.why.title = numbers ? t('вклады в балл: {list}', { list: numbers }) : '';
      entry.why.hidden = !text;
    }
  }

  refresh() {
    if (this.destroyed) return;
    this.explain();
    const layers = this.visibleLayers();
    for (const [k, entry] of this.panes.entries()) {
      const p = this.st.byPath.get(entry.path);
      if (!p) { go(routes.shoot(this.st.id), true); return; }
      if (entry.detailsVersion !== this.st.detailsVersion) {
        const version = entry.detailsVersion = this.st.detailsVersion;
        const path = entry.path;
        this.st.details(path).then((d) => {
          if (this.destroyed || entry.path !== path || entry.detailsVersion !== version) return;
          entry.details = d;
          this.refresh();
        }).catch((e) => { if (!this.destroyed) reportError(e); });
      }
      if (entry.stage.photo.id !== p.id) entry.stage.setPhoto(p, { keepView: true });

      const grade = this.st.grade(p.path);
      const sharp = sharpnessShort(grade);
      const sigma = p.main && sharp ? `<span title="${levelName(p.main.level)}: ${sharpnessText(grade)}">${levelName(p.main.level)} ${sharp}</span>` : '';
      const eyes = p.faces ? (p.closed ? `<span class="warn">${t('глаза закрыты у {n}', { n: p.closed })}</span>` : `<span class="muted">${t('глаза открыты')}</span>`) : '';
      entry.head.innerHTML = `<span class="flag-mark ${p.flag}">${flagMark(p.flag) || '○'}</span><span class="name" title="${escapeHtml(p.path)}">${escapeHtml(p.path.split('/').at(-1))}</span>
        ${starsHtml(p.rating)}<span class="spacer"></span><span class="compare-metric advice">${eyes}<span>${sigma}</span>${grade ? `<span class="dot ${grade.grade}"></span>` : ''}</span>
        <button type="button" class="icon-btn" data-action="pick" aria-label="${t('Оставить кадр')}" aria-pressed="${p.flag === 'pick'}">${icon('check')}</button>
        <button type="button" class="icon-btn" data-action="reject" aria-label="${t('Отклонить кадр')}" aria-pressed="${p.flag === 'reject'}">${icon('close')}</button>
        <button type="button" class="icon-btn pin-button" data-action="pin" aria-label="${k === this.pinned ? t('Открепить опорный кадр') : t('Закрепить опорный кадр')}" aria-pressed="${k === this.pinned}" title="${k === this.pinned ? t('Опорный кадр') : t('Закрепить для сравнения')}">${icon('pin')}</button>`;
      drawLayers(entry.stage.svg, entry.details, layers, grade);
      entry.pane.classList.toggle('active', k === this.active);
      entry.pane.classList.toggle('pinned', k === this.pinned);
    }
  }

  async onKey(e) {
    const a = keyAction(e);
    if (!a) return;
    e.preventDefault();
    const entry = this.panes[this.active];
    switch (a.type) {
      case 'move':
        if (a.key === 'ArrowLeft' || a.key === 'ArrowUp') this.activate((this.active + this.panes.length - 1) % this.panes.length);
        else this.activate((this.active + 1) % this.panes.length);
        return;
      case 'flag':
      case 'rate':
        await this.st.decide([entry.path], a);
        return;
      case 'undo': return this.st.undo();
      case 'redo': return this.st.redo();
      case 'zoom': return this.zoomAll();
      case 'layer':
        toggleLayer(a.layer);
        this.layers.sync();
        return this.refresh();
      case 'open': return go(routes.photo(this.st.id, entry.path));
      case 'grid':
      case 'back':
        // открыт из Атласа — обратно на место полёта
        if (atlasReturn.hash) return go(atlasReturn.hash);
        return go(routes.shoot(this.st.id));
      default:
    }
  }
}
