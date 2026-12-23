// Граф Атласа (docs/ATLAS.md, раздел 5): плоская карта на WebGL — узлы-группы дисками кадров,
// связи узлов, подписи над дисками. Масштаб — как у карты: к курсору, умножением, без
// замедления у цели. Резкость — по масштабу: издалека кадр — чёткая точка цвета признака,
// ближе — миниатюра страницы атласа (64 px), ещё ближе — превью своего размера (tiles.js):
// картинка не растягивается больше чем в 1,25 раза. Плотность пикселей не снижается никогда.
import * as THREE from 'three';
import { EDGE_COLORS, EDGE_KINDS, fitCell } from './model.js';
import { TileStore } from './tiles.js';
import { translateHub, updateBounds } from './manual-layout.js';

const BG = '#111519';
const DOT_PX = 9; // клетка меньше — кадр точкой (миниатюра в 9 px не читается, а шумит)
const TILE_FROM = 1.1; // превью — когда клетка на экране больше миниатюры атласа в столько раз
const MAX_SCALE = 1600; // px на клетку: кадр во весь экран
const HUB_COLORS = {
  visual: [0.42, 0.62, 0.95], event: [0.95, 0.72, 0.3], person: [0.55, 0.85, 0.6], place: [0.85, 0.55, 0.85],
  decision: [0.7, 0.72, 0.78], orphans: [0.45, 0.47, 0.52], animal: [0.6, 0.8, 0.9],
};
const RING_DECISION = 1.25; // px: в режиме «снимок» рамка решения — тонкая (снимок важнее)
const RING_COLOR = 3; // px: в режиме признака рамка — заметная (иначе цвет «ничего не меняет»)

// кадр в выборке для экспорта (exportset.js): голубая рамка и значок с галочкой, на общем
// плане — голубая точка крупнее остальных. aState.z = выделен + 2 × в выборке.
const EXPORT_GLSL = 'vec3(0.33, 0.64, 1.0)';

const COMMON = /* glsl */ `
  uniform vec3 uView; uniform vec2 uViewport; uniform float uMorph;
  vec4 toClip(vec2 w) {
    vec2 p = (w - uView.xy) * uView.z;
    return vec4(p.x / (uViewport.x * 0.5), -p.y / (uViewport.y * 0.5), 0.0, 1.0);
  }`;

const PHOTO_VERTEX = /* glsl */ `
  ${COMMON}
  attribute vec2 aFrom; attribute vec2 aTo; attribute vec4 aUv; attribute vec2 aFit; attribute vec3 aColor;
  attribute vec3 aRing; attribute vec4 aState; attribute float aDim;
  varying vec2 vLocal; varying vec4 vUv; varying vec2 vFit; varying vec3 vColor; varying vec3 vRing;
  varying float vAlpha; varying float vSel; varying float vHi; varying float vCellPx; varying float vDim;
  void main() {
    float t = uMorph; t = t * t * (3.0 - 2.0 * t);
    vec2 c = mix(aFrom, aTo, t);
    float size = aState.w;
    gl_Position = toClip(c + position.xy * vec2(1.0, -1.0) * size);
    vLocal = position.xy * vec2(1.0, -1.0); // −0.5…0.5, y вниз (как на экране)
    vUv = aUv; vFit = aFit; vColor = aColor; vRing = aRing;
    vAlpha = aState.x; vHi = aState.y; vSel = aState.z; vDim = aDim;
    vCellPx = uView.z * size;
    if (aState.x < 0.01) gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
  }`;

const PHOTO_FRAGMENT = /* glsl */ `
  uniform sampler2D uMap; uniform float uDot; uniform float uDpr; uniform float uHasHi; uniform float uRingPx;
  uniform float uCellTexels; uniform float uFlip; uniform float uHasMap;
  varying vec2 vLocal; varying vec4 vUv; varying vec2 vFit; varying vec3 vColor; varying vec3 vRing;
  varying float vAlpha; varying float vSel; varying float vHi; varying float vCellPx; varying float vDim;
  float seg(vec2 p, vec2 a, vec2 b) {
    vec2 pa = p - a, ba = b - a;
    return length(pa - ba * clamp(dot(pa, ba) / dot(ba, ba), 0.0, 1.0));
  }
  void main() {
    float px = max(vCellPx, 1e-3);
    float aa = 0.75 / px; // сглаживание края — полтора экранных пикселя на всю ширину
    float sel = mod(vSel, 2.0) > 0.5 ? 1.0 : 0.0;
    float inExp = vSel > 1.5 ? 1.0 : 0.0;
    vec3 expCol = ${EXPORT_GLSL};
    // точка: круг цвета признака (снимка — средний цвет миниатюры); в выборке — голубая и крупнее
    float dDot = length(vLocal) - (inExp > 0.5 ? 0.5 : 0.4);
    vec4 dotCol = vec4(inExp > 0.5 ? expCol : vColor, 1.0 - smoothstep(-aa, aa, dDot));
    // На общем плане текстуры и геометрия рамок не нужны: сразу рисуем точку.
    if (px <= uDot) {
      if (dotCol.a < 0.01) discard;
      float dim = (uHasHi > 0.5 ? mix(0.16, 1.0, vHi) : 1.0) * vDim;
      gl_FragColor = vec4(dotCol.rgb * dim, dotCol.a * vAlpha);
      #include <colorspace_fragment>
      return;
    }
    // снимок: прямоугольник по пропорциям кадра со скруглёнными углами и рамкой
    vec2 hs = 0.5 * vFit * 0.92;
    float rad = min(hs.x, hs.y) * 0.08;
    vec2 q = abs(vLocal) - (hs - rad);
    float dRect = length(max(q, 0.0)) + min(max(q.x, q.y), 0.0) - rad;
    float ring = (sel > 0.5 ? max(uRingPx, 3.5) : inExp > 0.5 ? max(uRingPx, 3.0) : uRingPx) / px;
    vec2 qq = (vLocal + hs) / (2.0 * hs); // 0…1 внутри снимка, начало — левый верх
    // полтекселя (на уровне мип-карты) от края клетки: соседняя клетка страницы не подмешивается
    vec2 texels = uCellTexels * vFit;
    vec2 inset = 0.5 * max(1.0, uCellTexels / (px * uDpr)) / texels;
    qq = clamp(qq, inset, 1.0 - inset);
    vec2 uv = vec2(mix(vUv.x, vUv.z, qq.x), mix(vUv.y, vUv.w, qq.y));
    if (uFlip > 0.5) uv.y = 1.0 - uv.y;
    vec3 img = uHasMap > 0.5 ? texture2D(uMap, uv).rgb : vColor;
    vec3 ringCol = sel > 0.5 ? vec3(1.0) : inExp > 0.5 ? expCol : vRing;
    float inside = 1.0 - smoothstep(-aa, aa, dRect);
    float inRing = 1.0 - smoothstep(-aa, aa, dRect - ring);
    vec4 imgCol = vec4(mix(ringCol, img, inside), inRing);
    if (inExp > 0.5 && px * min(hs.x, hs.y) > 14.0) {
      // значок в правом верхнем углу: голубой круг с белой галочкой и тенью
      float br = clamp(px * min(hs.x, hs.y) * 0.24, 6.0, 12.0) / px;
      vec2 bc = vec2(hs.x - br - 4.0 / px, -hs.y + br + 4.0 / px);
      float dB = length(vLocal - bc) - br;
      float dC = min(seg(vLocal, bc + vec2(-0.42, 0.02) * br, bc + vec2(-0.1, 0.32) * br),
                     seg(vLocal, bc + vec2(-0.1, 0.32) * br, bc + vec2(0.42, -0.3) * br)) - 0.13 * br;
      float inB = 1.0 - smoothstep(-aa, aa, dB);
      float shade = (1.0 - smoothstep(-aa, aa, dB - 1.5 / px)) * (1.0 - inB);
      imgCol.rgb = mix(imgCol.rgb, vec3(0.04, 0.06, 0.1), shade * 0.7);
      imgCol.rgb = mix(imgCol.rgb, mix(expCol, vec3(1.0), 1.0 - smoothstep(-aa, aa, dC)), inB);
    }
    vec4 o = mix(dotCol, imgCol, smoothstep(uDot, uDot * 1.7, px));
    if (o.a < 0.01) discard;
    float dim = (uHasHi > 0.5 ? mix(0.16, 1.0, vHi) : 1.0) * vDim;
    gl_FragColor = vec4(o.rgb * dim, o.a * vAlpha);
    #include <colorspace_fragment>
  }`;

// Общий план: одна вершина на фотографию вместо четырёх вершин прямоугольника.
const DOT_VERTEX = /* glsl */ `
  ${COMMON}
  uniform float uDpr; uniform float uHasHi;
  attribute vec2 aFrom; attribute vec2 aTo; attribute vec3 aColor; attribute vec4 aState; attribute float aDim;
  varying vec3 vColor; varying float vAlpha; varying float vPx; varying float vExp;
  void main() {
    float t = uMorph * uMorph * (3.0 - 2.0 * uMorph);
    gl_Position = toClip(mix(aFrom, aTo, t));
    vPx = max(uView.z * aState.w, 0.001);
    // Минимальный gl_PointSize равен одному физическому пикселю; координаты фрагмента
    // ниже переводятся обратно в размер клетки, поэтому мелкие точки не раздуваются.
    gl_PointSize = max(vPx * uDpr, 1.0);
    vExp = aState.z > 1.5 ? 1.0 : 0.0;
    vColor = (vExp > 0.5 ? ${EXPORT_GLSL} : aColor) * aDim * (uHasHi > 0.5 ? mix(0.16, 1.0, aState.y) : 1.0);
    vAlpha = aState.x;
    if (vAlpha < 0.01) gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
  }`;
const DOT_FRAGMENT = /* glsl */ `
  uniform float uDpr;
  varying vec3 vColor; varying float vAlpha; varying float vPx; varying float vExp;
  void main() {
    vec2 local = (gl_PointCoord - 0.5) * max(1.0, 1.0 / (vPx * uDpr));
    float aa = 0.75 / vPx;
    float alpha = 1.0 - smoothstep(-aa, aa, length(local) - (vExp > 0.5 ? 0.5 : 0.4));
    if (alpha < 0.01) discard;
    gl_FragColor = vec4(vColor, alpha * vAlpha);
    #include <colorspace_fragment>
  }`;

const HUB_VERTEX = /* glsl */ `
  ${COMMON}
  attribute vec2 aFrom; attribute vec2 aTo; attribute vec4 aShape; attribute vec3 aColor; attribute float aDim;
  varying vec2 vLocal; varying vec4 vShape; varying vec3 vColor; varying float vDim;
  void main() {
    float t = uMorph; t = t * t * (3.0 - 2.0 * t);
    vec2 c = mix(aFrom, aTo, t);
    // aShape: x — радиус диска (или полуширина блока), y — полувысота блока (0 — диск), z — радиус ядра
    vec2 hext = aShape.y > 0.0 ? aShape.xy : vec2(aShape.x);
    vec2 ext = hext + 1.2;
    vLocal = position.xy * vec2(1.0, -1.0) * ext * 2.0;
    gl_Position = toClip(c + vLocal);
    vShape = aShape; vColor = aColor; vDim = aDim;
  }`;

const HUB_FRAGMENT = /* glsl */ `
  uniform vec3 uView;
  varying vec2 vLocal; varying vec4 vShape; varying vec3 vColor; varying float vDim;
  void main() {
    float px = 1.0 / uView.z;
    float d;
    if (vShape.y > 0.0) {
      vec2 q = abs(vLocal) - (vShape.xy + 0.35 - 0.6);
      d = length(max(q, 0.0)) + min(max(q.x, q.y), 0.0) - 0.6;
    } else {
      d = length(vLocal) - (vShape.x + 0.35);
    }
    float fill = (1.0 - smoothstep(-px, px, d)) * 0.046;
    float line = (1.0 - smoothstep(0.0, 1.5 * px, abs(d))) * 0.245;
    float core = 0.0;
    if (vShape.y == 0.0 && vShape.z > 0.0 && vShape.z < vShape.x - 0.5) {
      // граница ядра сгустка: снаружи — соседи по смыслу
      float dc = abs(length(vLocal) - vShape.z - 0.35);
      core = (1.0 - smoothstep(0.0, 1.2 * px, dc)) * 0.32;
    }
    float a = max(fill, max(line, core)) * vDim;
    if (a < 0.004) discard;
    gl_FragColor = vec4(vColor, a);
    #include <colorspace_fragment>
  }`;

const LINK_VERTEX = /* glsl */ `
  ${COMMON}
  uniform float uWidth; uniform float uCurve;
  attribute vec2 aFromA; attribute vec2 aToA; attribute vec2 aFromB; attribute vec2 aToB;
  attribute vec3 aColor; attribute float aAlpha; attribute float aKind; attribute float aLen;
  varying vec3 vColor; varying float vAlpha; varying float vAcross; varying float vAlong; varying float vKind; varying float vLen;
  void main() {
    float t = uMorph; t = t * t * (3.0 - 2.0 * t);
    vec2 a = mix(aFromA, aToA, t);
    vec2 b = mix(aFromB, aToB, t);
    vec2 sa = (a - uView.xy) * uView.z;
    vec2 sb = (b - uView.xy) * uView.z;
    vec2 dir = sb - sa;
    dir = length(dir) > 1e-4 ? normalize(dir) : vec2(1.0, 0.0);
    vec2 nrm = vec2(-dir.y, dir.x);
    float bend = min(length(sb - sa) * 0.14, 65.0) * uCurve;
    float along = position.x;
    vec2 tangent = dir * max(length(sb - sa), 0.001) + nrm * (4.0 * bend * (1.0 - 2.0 * along));
    vec2 normal = normalize(vec2(-tangent.y, tangent.x));
    vec2 s = mix(sa, sb, along) + nrm * (4.0 * bend * along * (1.0 - along)) + normal * position.y * uWidth * 0.5;
    gl_Position = vec4(s.x / (uViewport.x * 0.5), -s.y / (uViewport.y * 0.5), 0.0, 1.0);
    vColor = aColor; vAlpha = aAlpha; vAcross = position.y; vAlong = position.x; vKind = aKind; vLen = aLen;
  }`;

const LINK_FRAGMENT = /* glsl */ `
  uniform float uTime;
  varying vec3 vColor; varying float vAlpha; varying float vAcross; varying float vAlong; varying float vKind; varying float vLen;
  void main() {
    if (vKind > 1.5 && fract(vAlong * vLen / 1.6 - uTime * 1.2) > 0.6) discard; // время — пунктир в будущее
    float edge = 1.0 - smoothstep(0.55, 1.0, abs(vAcross));
    gl_FragColor = vec4(vColor, vAlpha * edge);
    #include <colorspace_fragment>
  }`;

/** sRGB → линейный (цвета модели — в sRGB, шейдер считает в линейном). */
function toLinear(c) {
  const out = new Float32Array(c.length);
  for (let k = 0; k < c.length; k++) {
    const v = c[k];
    out[k] = v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4;
  }
  return out;
}

export class Graph2D {
  constructor(container, model, { reduceMotion = false } = {}) {
    this.kind = 'graph';
    this.container = container;
    this.model = model;
    this.reduceMotion = reduceMotion;
    this.canvas = document.createElement('canvas');
    this.canvas.className = 'atlas-canvas';
    this.renderer = new THREE.WebGLRenderer({ canvas: this.canvas, antialias: true, alpha: false, powerPreference: 'high-performance' });
    this.renderer.setClearColor(BG);
    this.dpr = Math.min(window.devicePixelRatio || 1, 3);
    const gl = this.renderer.getContext();
    this.maxPointSize = gl.getParameter(gl.ALIASED_POINT_SIZE_RANGE)[1];
    this.renderer.setPixelRatio(this.dpr);
    this.scene = new THREE.Scene();
    this.camera = new THREE.OrthographicCamera(-1, 1, 1, -1, -1, 1); // шейдеры считают сами
    this.view = { x: 0, y: 0, scale: 4 };
    this.goal = null; // плавный масштаб и перелёт: куда стремится вид
    this.morph = { value: 1 };
    this.common = {
      uView: { value: new THREE.Vector3(0, 0, 4) },
      uViewport: { value: new THREE.Vector2(1, 1) },
      uMorph: this.morph,
    };
    this.listeners = new Set();
    this.animations = new Set();
    this.cards = [];
    this.dots = [];
    this.layout = null;
    this.dirty = true;
    this.hoverHub = -1;
    this.draggingHub = -1;
    this.layoutVersion = 0;
    this.linkMode = 'all';
    this.override = null; // башня (tower.js): пока открыта — рисует и слушает указатель она
    this.tiles = new TileStore(this);
    this.resize();
    this.resizeObserver = new ResizeObserver(() => this.resize());
    this.resizeObserver.observe(container);
    this.bindPointer();
    this.loop = this.loop.bind(this);
    this.frameReady = true;
    this.raf = requestAnimationFrame(this.loop);
  }

  onChange(fn) { this.listeners.add(fn); return () => this.listeners.delete(fn); }

  invalidate() {
    this.dirty = true;
    // Подписи и миникарта получают одно уведомление после кадра, а не после каждого
    // изменения атрибута перед тем же кадром.
    if (this.frameReady && !this.raf && !this.destroyed) this.raf = requestAnimationFrame(this.loop);
  }

  resize() {
    const r = this.container.getBoundingClientRect();
    this.width = Math.max(1, r.width);
    this.height = Math.max(1, r.height);
    this.renderer.setSize(this.width, this.height, false);
    this.canvas.style.width = `${this.width}px`;
    this.canvas.style.height = `${this.height}px`;
    this.common.uViewport.value.set(this.width, this.height);
    this.override?.resize();
    this.invalidate();
  }

  // ---- данные ----
  /** Страницы миниатюр (Map страница → текстура) и раскладка (graphlayout.js). */
  build(pages) {
    this.pages = pages;
    if (this.layout) this.rebuildMeshes();
  }

  /** Новая раскладка; animate — перетекание из нынешних мест. */
  setLayout(L, animate = true) {
    const prev = this.layout ? this.currentFlat() : null;
    this.layout = L;
    this.hoverHub = -1;
    this.draggingHub = -1;
    this.layoutVersion++;
    this.adjacency = L.hubs.map((_, k) => new Set([k]));
    for (const e of L.edges) { this.adjacency[e.a].add(e.b); this.adjacency[e.b].add(e.a); }
    this.rebuildMeshes(animate && !this.reduceMotion ? prev : null);
    this.buildPickIndex();
    this.invalidate();
  }

  /** Новые данные модели на месте (снимок пополнился): то же, что новая раскладка. */
  update(pages, L) {
    this.pages = pages;
    this.setLayout(L, true);
  }

  setPage(page, texture) {
    this.pages?.set(page, texture);
    for (const mesh of this.cards) if (mesh.userData.page === page) mesh.material.uniforms.uMap.value = texture;
    this.invalidate();
  }

  /** Сетки: кадры по страницам атласа (и без миниатюры — отдельно), узлы, связи узлов. */
  rebuildMeshes(prevFlat = null) {
    for (const obj of [...this.cards, ...this.dots, this.hubMesh, this.linkMesh]) {
      if (!obj) continue;
      this.scene.remove(obj);
      obj.geometry.dispose();
      obj.material.dispose();
    }
    this.cards = [];
    this.dots = [];
    const m = this.model;
    const L = this.layout;
    const n = m.n;
    this.from = new Float32Array(n * 2);
    this.to = new Float32Array(n * 2);
    for (let i = 0; i < n; i++) {
      const tx = L.pos[i * 2];
      const ty = L.pos[i * 2 + 1];
      const has = !Number.isNaN(tx);
      const fx = prevFlat && !Number.isNaN(prevFlat[i * 2]) ? prevFlat[i * 2] : tx;
      const fy = prevFlat && !Number.isNaN(prevFlat[i * 2]) ? prevFlat[i * 2 + 1] : ty;
      this.to[i * 2] = has ? tx : fx;
      this.to[i * 2 + 1] = has ? ty : fy;
      this.from[i * 2] = Number.isNaN(fx) ? this.to[i * 2] : fx;
      this.from[i * 2 + 1] = Number.isNaN(fy) ? this.to[i * 2 + 1] : fy;
    }
    // кадры: по странице атласа (одна текстура — один вызов отрисовки)
    const perPage = m.texture.per_row ** 2;
    const byPage = new Map();
    for (let i = 0; i < n; i++) {
      if (Number.isNaN(this.to[i * 2])) continue;
      const c = m.cell[i];
      const p = c >= 0 && this.pages?.has(Math.floor(c / perPage)) ? Math.floor(c / perPage) : -1;
      if (!byPage.has(p)) byPage.set(p, []);
      byPage.get(p).push(i);
    }
    this.meshOf = new Int16Array(n).fill(-1);
    this.slotOf = new Int32Array(n).fill(-1);
    for (const [p, members] of byPage) this.cards.push(this.photoMesh(members, p));
    this.buildHubs();
    this.buildLinks();
    this.refreshColors();
    this.refreshState();
    this.refreshEdges();
    const morphRun = this.morphRun = (this.morphRun ?? 0) + 1;
    if (prevFlat) {
      this.morph.value = 0;
      this.animate(600, (t) => { if (this.morphRun === morphRun) { this.morph.value = t; if (t === 1) this.tiles.invalidate(); } });
    } else {
      this.morph.value = 1;
    }
    this.tiles.invalidate();
  }

  photoMesh(members, page) {
    const m = this.model;
    const k = members.length;
    const g = new THREE.InstancedBufferGeometry();
    const plane = new THREE.PlaneGeometry(1, 1);
    g.index = plane.index;
    g.setAttribute('position', plane.getAttribute('position'));
    g.instanceCount = k;
    const uv = new Float32Array(k * 4);
    const fit = new Float32Array(k * 2);
    const perPage = m.texture.per_row ** 2;
    const cellUv = m.texture.cell / m.texture.page;
    members.forEach((i, j) => {
      const [fw, fh] = fitCell(m.w[i], m.h[i], m.texture.cell);
      fit.set(fw >= fh ? [1, fh / fw] : [fw / fh, 1], j * 2);
      if (page >= 0) {
        const local = m.cell[i] - page * perPage;
        const cx = local % m.texture.per_row;
        const cy = Math.floor(local / m.texture.per_row);
        uv.set([cx * cellUv, cy * cellUv, cx * cellUv + (fw / m.texture.cell) * cellUv, cy * cellUv + (fh / m.texture.cell) * cellUv], j * 4);
      }
      this.meshOf[i] = this.cards.length;
      this.slotOf[i] = j;
    });
    const mk = (size) => new THREE.InstancedBufferAttribute(new Float32Array(k * size), size);
    g.setAttribute('aUv', new THREE.InstancedBufferAttribute(uv, 4));
    g.setAttribute('aFit', new THREE.InstancedBufferAttribute(fit, 2));
    g.setAttribute('aFrom', mk(2));
    g.setAttribute('aTo', mk(2));
    g.setAttribute('aColor', mk(3));
    g.setAttribute('aRing', mk(3));
    g.setAttribute('aState', mk(4));
    g.setAttribute('aDim', mk(1));
    const fill = (name, src, size) => {
      const arr = g.attributes[name].array;
      members.forEach((i, j) => { for (let d = 0; d < size; d++) arr[j * size + d] = src[i * size + d]; });
    };
    fill('aFrom', this.from, 2);
    fill('aTo', this.to, 2);
    const mat = this.photoMaterial(page >= 0 ? this.pages.get(page) : null, true);
    const mesh = new THREE.Mesh(g, mat);
    mesh.frustumCulled = false;
    mesh.renderOrder = 2;
    mesh.userData = { members, page };
    this.scene.add(mesh);
    this.dots.push(this.dotMesh(mesh));
    return mesh;
  }

  dotMesh(card) {
    const g = new THREE.BufferGeometry();
    const versions = {};
    for (const name of ['aFrom', 'aTo', 'aColor', 'aState', 'aDim']) {
      const a = card.geometry.attributes[name];
      g.setAttribute(name, new THREE.BufferAttribute(a.array, a.itemSize));
      versions[name] = a.version;
    }
    // Three использует position для числа вершин. Шейдер читает aFrom/aTo.
    g.setAttribute('position', g.attributes.aTo);
    // Геометрию проецирует шейдер; CPU-граница нужна Three только для сортировки.
    g.boundingSphere = new THREE.Sphere(new THREE.Vector3(), 1);
    const mat = new THREE.ShaderMaterial({
      uniforms: { ...this.common, uDpr: { value: this.dpr }, uHasHi: card.material.uniforms.uHasHi },
      vertexShader: DOT_VERTEX, fragmentShader: DOT_FRAGMENT,
      transparent: true, depthTest: false, depthWrite: false,
    });
    const dots = new THREE.Points(g, mat);
    dots.frustumCulled = false; dots.renderOrder = 2;
    dots.userData = { card, versions }; this.scene.add(dots);
    return dots;
  }

  updateLod() {
    const points = this.view.scale <= DOT_PX && this.view.scale * this.dpr <= this.maxPointSize;
    for (const dots of this.dots) {
      const { card, versions } = dots.userData;
      dots.visible = points; card.visible = !points;
      if (!points) continue;
      for (const name of Object.keys(versions)) {
        const a = card.geometry.attributes[name];
        if (a.version !== versions[name]) { dots.geometry.attributes[name].needsUpdate = true; versions[name] = a.version; }
      }
    }
  }

  photoMaterial(map, flip) {
    return new THREE.ShaderMaterial({
      uniforms: {
        ...this.common,
        uMap: { value: map },
        uHasMap: { value: map ? 1 : 0 },
        uFlip: { value: flip ? 1 : 0 },
        uDot: { value: DOT_PX },
        uDpr: { value: this.dpr },
        uHasHi: { value: 0 },
        uRingPx: { value: RING_DECISION },
        uCellTexels: { value: this.model.texture.cell },
      },
      vertexShader: PHOTO_VERTEX,
      fragmentShader: PHOTO_FRAGMENT,
      transparent: true,
      depthTest: false,
      depthWrite: false,
    });
  }

  buildHubs() {
    const hubs = this.layout.hubs;
    const k = hubs.length;
    if (!k) { this.hubMesh = null; return; }
    const g = new THREE.InstancedBufferGeometry();
    const plane = new THREE.PlaneGeometry(1, 1);
    g.index = plane.index;
    g.setAttribute('position', plane.getAttribute('position'));
    g.instanceCount = k;
    const from = new Float32Array(k * 2);
    const to = new Float32Array(k * 2);
    const shape = new Float32Array(k * 4);
    const color = new Float32Array(k * 3);
    const prev = this.prevHubs ?? new Map();
    hubs.forEach((h, j) => {
      to.set([h.x, h.y], j * 2);
      const p = prev.get(h.key);
      from.set(p ?? [h.x, h.y], j * 2);
      shape.set(h.shape === 'disc' ? [h.r, 0, h.coreR ?? h.r, 0] : [h.w / 2, h.h / 2, 0, 0], j * 4);
      color.set(toLinear(HUB_COLORS[h.kind] ?? HUB_COLORS.orphans), j * 3);
    });
    this.prevHubs = new Map(hubs.map((h) => [h.key, [h.x, h.y]]));
    g.setAttribute('aFrom', new THREE.InstancedBufferAttribute(from, 2));
    g.setAttribute('aTo', new THREE.InstancedBufferAttribute(to, 2));
    g.setAttribute('aShape', new THREE.InstancedBufferAttribute(shape, 4));
    g.setAttribute('aColor', new THREE.InstancedBufferAttribute(color, 3));
    g.setAttribute('aDim', new THREE.InstancedBufferAttribute(new Float32Array(k).fill(1), 1));
    const mat = new THREE.ShaderMaterial({
      uniforms: { ...this.common }, vertexShader: HUB_VERTEX, fragmentShader: HUB_FRAGMENT,
      transparent: true, depthTest: false, depthWrite: false,
    });
    this.hubMesh = new THREE.Mesh(g, mat);
    this.hubMesh.frustumCulled = false;
    this.hubMesh.renderOrder = 0;
    this.scene.add(this.hubMesh);
  }

  /** Связи узлов — от края диска до края диска (под узлами не тянутся). */
  buildLinks() {
    const L = this.layout;
    const edges = L.edges;
    if (!edges.length) { this.linkMesh = null; return; }
    const k = edges.length;
    const g = new THREE.InstancedBufferGeometry();
    // Полоса из 16 сегментов: мягкая дуга, стабильная при перемещении камеры.
    const points = [], indices = [];
    for (let i = 0; i <= 16; i++) {
      points.push(i / 16, -1, 0, i / 16, 1, 0);
      if (i < 16) { const k = i * 2; indices.push(k, k + 2, k + 1, k + 1, k + 2, k + 3); }
    }
    g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(points), 3));
    g.setIndex(indices);
    g.instanceCount = k;
    const a = new Float32Array(k * 2);
    const b = new Float32Array(k * 2);
    const color = new Float32Array(k * 3);
    const alpha = new Float32Array(k);
    const base = toLinear([0.62, 0.7, 0.86]);
    edges.forEach((e, j) => {
      const ha = L.hubs[e.a];
      const hb = L.hubs[e.b];
      const dx = hb.x - ha.x;
      const dy = hb.y - ha.y;
      const d = Math.hypot(dx, dy) || 1;
      a.set([ha.x + (dx / d) * (ha.r + 0.6), ha.y + (dy / d) * (ha.r + 0.6)], j * 2);
      b.set([hb.x - (dx / d) * (hb.r + 0.6), hb.y - (dy / d) * (hb.r + 0.6)], j * 2);
      color.set(base, j * 3);
      alpha[j] = 0.09 + 0.21 * Math.max(0, Math.min(1, e.w ?? 0.5));
    });
    this.linkAlpha = alpha.slice();
    g.setAttribute('aFromA', new THREE.InstancedBufferAttribute(a, 2));
    g.setAttribute('aToA', new THREE.InstancedBufferAttribute(a.slice(), 2));
    g.setAttribute('aFromB', new THREE.InstancedBufferAttribute(b, 2));
    g.setAttribute('aToB', new THREE.InstancedBufferAttribute(b.slice(), 2));
    g.setAttribute('aColor', new THREE.InstancedBufferAttribute(color, 3));
    g.setAttribute('aAlpha', new THREE.InstancedBufferAttribute(alpha, 1));
    g.setAttribute('aKind', new THREE.InstancedBufferAttribute(new Float32Array(k), 1));
    g.setAttribute('aLen', new THREE.InstancedBufferAttribute(new Float32Array(k), 1));
    const mat = new THREE.ShaderMaterial({
      uniforms: { ...this.common, uWidth: { value: 1.35 }, uCurve: { value: 1 }, uTime: { value: 0 } },
      vertexShader: LINK_VERTEX, fragmentShader: LINK_FRAGMENT,
      // полоса строится в экранных координатах (y вниз): обход треугольников зависит от
      // направления связи — без двусторонности половина связей отсекалась бы как изнанка
      transparent: true, depthTest: false, depthWrite: false, side: THREE.DoubleSide,
    });
    this.linkMesh = new THREE.Mesh(g, mat);
    this.linkMesh.frustumCulled = false;
    this.linkMesh.renderOrder = 1;
    this.scene.add(this.linkMesh);
  }

  /** Рёбра кадров (выделенного и под курсором): похожие, дубликаты, время — поверх кадров. */
  refreshEdges() {
    if (this.edgeMesh) {
      this.scene.remove(this.edgeMesh);
      this.edgeMesh.geometry.dispose();
      this.edgeMesh.material.dispose();
      this.edgeMesh = null;
    }
    if (this.edgeAnim) { this.animations.delete(this.edgeAnim); this.edgeAnim = null; }
    const m = this.model;
    if (!this.to) return;
    const list = (m.edges ?? []).filter((e) => m.visible[e.a] && m.visible[e.b] && !Number.isNaN(this.layout.pos[e.a * 2]) && !Number.isNaN(this.layout.pos[e.b * 2]));
    if (!list.length) { this.invalidate(); return; }
    const k = list.length;
    const g = new THREE.InstancedBufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(new Float32Array([0, -1, 0, 1, -1, 0, 0, 1, 0, 1, 1, 0]), 3));
    g.setIndex([0, 1, 2, 2, 1, 3]);
    g.instanceCount = k;
    const a = new Float32Array(k * 2);
    const b = new Float32Array(k * 2);
    const color = new Float32Array(k * 3);
    const kind = new Float32Array(k);
    const len = new Float32Array(k);
    list.forEach((e, j) => {
      a.set([this.to[e.a * 2], this.to[e.a * 2 + 1]], j * 2);
      b.set([this.to[e.b * 2], this.to[e.b * 2 + 1]], j * 2);
      color.set(toLinear(EDGE_COLORS[e.kind]), j * 3);
      kind[j] = EDGE_KINDS.indexOf(e.kind);
      len[j] = Math.hypot(a[j * 2] - b[j * 2], a[j * 2 + 1] - b[j * 2 + 1]);
    });
    g.setAttribute('aFromA', new THREE.InstancedBufferAttribute(a, 2));
    g.setAttribute('aToA', new THREE.InstancedBufferAttribute(a, 2));
    g.setAttribute('aFromB', new THREE.InstancedBufferAttribute(b, 2));
    g.setAttribute('aToB', new THREE.InstancedBufferAttribute(b, 2));
    g.setAttribute('aColor', new THREE.InstancedBufferAttribute(color, 3));
    g.setAttribute('aAlpha', new THREE.InstancedBufferAttribute(new Float32Array(k).fill(0.95), 1));
    g.setAttribute('aKind', new THREE.InstancedBufferAttribute(kind, 1));
    g.setAttribute('aLen', new THREE.InstancedBufferAttribute(len, 1));
    const mat = new THREE.ShaderMaterial({
      uniforms: { ...this.common, uWidth: { value: 2.5 }, uCurve: { value: 0 }, uTime: { value: 0 } },
      vertexShader: LINK_VERTEX, fragmentShader: LINK_FRAGMENT,
      // полоса строится в экранных координатах (y вниз): обход треугольников зависит от
      // направления связи — без двусторонности половина связей отсекалась бы как изнанка
      transparent: true, depthTest: false, depthWrite: false, side: THREE.DoubleSide,
    });
    this.edgeMesh = new THREE.Mesh(g, mat);
    this.edgeMesh.frustumCulled = false;
    this.edgeMesh.renderOrder = 5;
    this.scene.add(this.edgeMesh);
    if (!this.reduceMotion && list.some((e) => e.kind === 'time')) {
      this.edgeAnim = (now) => { mat.uniforms.uTime.value = now / 1000; };
      this.animations.add(this.edgeAnim);
    }
    this.invalidate();
  }

  /** Цвет точки и рамки: в режиме «снимок» точка — средний цвет миниатюры, рамка — решение;
   * в режиме признака и точка, и рамка — цвет признака (рамка шире — цвет виден и на снимке). */
  refreshColors() {
    const m = this.model;
    const dots = toLinear(m.colors);
    const ring = toLinear(m.colorBy === 'photo' ? m.frames : m.colors);
    for (const mesh of this.cards) {
      const { members } = mesh.userData;
      const col = mesh.geometry.attributes.aColor.array;
      const rg = mesh.geometry.attributes.aRing.array;
      members.forEach((i, j) => {
        for (let d = 0; d < 3; d++) { col[j * 3 + d] = dots[i * 3 + d]; rg[j * 3 + d] = ring[i * 3 + d]; }
      });
      mesh.geometry.attributes.aColor.needsUpdate = true;
      mesh.geometry.attributes.aRing.needsUpdate = true;
      mesh.material.uniforms.uRingPx.value = m.colorBy === 'photo' ? RING_DECISION : RING_COLOR;
    }
    this.tiles.refresh();
    this.refreshState();
  }

  /** Видимость, подсветка поиска, выделение, размер, приглушение при наведении на узел. */
  refreshState() {
    const m = this.model;
    const size = sizeFactors(m);
    this.activeHub = this.hoverHub;
    if (this.activeHub < 0 && m.selectedCount === 1 && this.layout && this.layout.mode !== 'focus') {
      this.activeHub = this.layout.hubOf[m.selected.indexOf(1)] ?? -1;
    }
    const dim = this.dimOf();
    for (const mesh of this.cards) {
      const { members } = mesh.userData;
      const st = mesh.geometry.attributes.aState.array;
      const dm = mesh.geometry.attributes.aDim.array;
      members.forEach((i, j) => {
        st[j * 4] = m.visible[i] && !Number.isNaN(this.layout.pos[i * 2]) ? 1 : 0;
        st[j * 4 + 1] = m.highlight ? m.highlight[i] : 1;
        st[j * 4 + 2] = m.selected[i] + (m.exported?.[i] ? 2 : 0);
        st[j * 4 + 3] = size[i];
        dm[j] = dim ? dim[i] : 1;
      });
      mesh.geometry.attributes.aState.needsUpdate = true;
      mesh.geometry.attributes.aDim.needsUpdate = true;
      mesh.material.uniforms.uHasHi.value = m.highlight ? 1 : 0;
    }
    if (this.hubMesh) {
      const hd = this.hubMesh.geometry.attributes.aDim.array;
      const near = this.activeHub >= 0 ? this.neighbours(this.activeHub) : null;
      for (let k = 0; k < hd.length; k++) hd[k] = near && !near.has(k) ? 0.35 : 1;
      this.hubMesh.geometry.attributes.aDim.needsUpdate = true;
    }
    if (this.linkMesh) {
      this.linkMesh.visible = this.linkMode !== 'none';
      const al = this.linkMesh.geometry.attributes.aAlpha.array;
      this.layout.edges.forEach((e, j) => {
        const on = e.a === this.activeHub || e.b === this.activeHub;
        if (this.activeHub < 0) al[j] = this.linkMode === 'context' ? 0 : this.linkAlpha[j];
        else al[j] = on ? 0.75 : this.linkMode === 'context' ? 0 : 0.035;
      });
      this.linkMesh.geometry.attributes.aAlpha.needsUpdate = true;
    }
    this.tiles.refresh();
    this.invalidate();
  }

  /** Наведение на узел (как в Obsidian): он и его соседи — ярко, остальное приглушено. */
  setHoverHub(k) {
    if (k === this.hoverHub) return;
    this.hoverHub = k;
    this.refreshState();
  }

  neighbours(k) {
    return this.adjacency?.[k] ?? new Set([k]);
  }

  beginHubDrag(k) {
    this.draggingHub = k;
    this.flight = (this.flight ?? 0) + 1;
    this.goal = null;
    this.morphRun++;
    this.morph.value = 1;
    this.setHoverHub(k);
  }

  /** Перемещаем только буферы выбранной группы; текстуры и сетки остаются прежними. */
  translateHub(k, dx, dy) {
    if (!dx && !dy) return;
    const h = this.layout.hubs[k];
    translateHub(this.layout, k, dx, dy);
    const touched = new Map();
    for (const i of h.members) {
      const mesh = this.cards[this.meshOf[i]], j = this.slotOf[i];
      if (!mesh) continue;
      this.from[i * 2] = this.to[i * 2] = this.layout.pos[i * 2];
      this.from[i * 2 + 1] = this.to[i * 2 + 1] = this.layout.pos[i * 2 + 1];
      for (const name of ['aFrom', 'aTo']) mesh.geometry.attributes[name].array.set(this.to.subarray(i * 2, i * 2 + 2), j * 2);
      const range = touched.get(mesh) ?? [j * 2, j * 2 + 2];
      range[0] = Math.min(range[0], j * 2); range[1] = Math.max(range[1], j * 2 + 2); touched.set(mesh, range);
    }
    for (const [mesh, [start, end]] of touched) for (const name of ['aFrom', 'aTo']) {
      const a = mesh.geometry.attributes[name]; a.addUpdateRange(start, end - start); a.needsUpdate = true;
    }
    for (const name of ['aFrom', 'aTo']) {
      const a = this.hubMesh.geometry.attributes[name]; a.array.set([h.x, h.y], k * 2); a.addUpdateRange(k * 2, 2); a.needsUpdate = true;
    }
    this.prevHubs.set(h.key, [h.x, h.y]);
    if (this.linkMesh) this.layout.edges.forEach((e, j) => {
      if (e.a !== k && e.b !== k) return;
      const a = this.layout.hubs[e.a], b = this.layout.hubs[e.b];
      const dx = b.x - a.x, dy = b.y - a.y, d = Math.hypot(dx, dy) || 1;
      for (const [side, point] of [['A', [a.x + dx / d * (a.r + .6), a.y + dy / d * (a.r + .6)]], ['B', [b.x - dx / d * (b.r + .6), b.y - dy / d * (b.r + .6)]]]) {
        for (const prefix of ['aFrom', 'aTo']) {
          const attr = this.linkMesh.geometry.attributes[prefix + side]; attr.array.set(point, j * 2); attr.addUpdateRange(j * 2, 2); attr.needsUpdate = true;
        }
      }
    });
    if (this.edgeMesh) this.edgeMesh.visible = false;
    for (const mesh of this.tiles.pool) if (mesh.visible && this.layout.hubOf[mesh.userData.photo] === k) this.tiles.fill(mesh, mesh.userData.photo);
    this.layoutVersion++;
    this.invalidate();
  }

  endHubDrag() {
    this.draggingHub = -1;
    updateBounds(this.layout);
    this.buildPickIndex();
    this.refreshEdges();
    this.tiles.viewChanged();
    this.invalidate();
  }

  dimOf() {
    if (!(this.activeHub >= 0)) return null;
    const near = this.neighbours(this.activeHub);
    const out = new Float32Array(this.model.n).fill(0.3);
    const hubOf = this.layout.hubOf;
    for (let i = 0; i < out.length; i++) if (near.has(hubOf[i])) out[i] = 1;
    return out;
  }

  // ---- вид ----
  currentFlat() {
    const t = this.morph.value >= 1 ? 1 : easeSmooth(this.morph.value);
    if (t >= 1) return this.to;
    const out = new Float32Array(this.to.length);
    for (let k = 0; k < out.length; k++) out[k] = this.from[k] + (this.to[k] - this.from[k]) * t;
    return out;
  }

  get positions() { return this.to; }

  sizeFactors() { return sizeFactors(this.model); }

  toScreen(x, y) {
    return [(x - this.view.x) * this.view.scale + this.width / 2, (y - this.view.y) * this.view.scale + this.height / 2];
  }

  unproject(px, py) {
    return [this.view.x + (px - this.width / 2) / this.view.scale, this.view.y + (py - this.height / 2) / this.view.scale];
  }

  projectPoint(p) {
    const [x, y] = this.toScreen(p[0], p[1]);
    return [x, y, x > -60 && y > -60 && x < this.width + 60 && y < this.height + 60];
  }

  depthOf() { return 1; }

  projectAll() {
    const f = this.currentFlat();
    const n = this.model.n;
    const out = new Float32Array(n * 3);
    for (let i = 0; i < n; i++) {
      const x = f[i * 2];
      if (Number.isNaN(this.layout.pos[i * 2]) || !this.model.visible[i]) continue;
      const [sx, sy] = this.toScreen(x, f[i * 2 + 1]);
      out[i * 3] = sx;
      out[i * 3 + 1] = sy;
      out[i * 3 + 2] = sx > -20 && sy > -20 && sx < this.width + 20 && sy < this.height + 20 ? 1 : 0;
    }
    return out;
  }

  /** Сетка кадров для выбора под курсором: кадры лежат в клетках, хватает соседних клеток. */
  buildPickIndex() {
    this.pickGrid = new Map();
    const pos = this.layout.pos;
    for (let i = 0; i < this.model.n; i++) {
      if (Number.isNaN(pos[i * 2])) continue;
      const key = `${Math.floor(pos[i * 2] + 0.5)},${Math.floor(pos[i * 2 + 1] + 0.5)}`;
      if (!this.pickGrid.has(key)) this.pickGrid.set(key, []);
      this.pickGrid.get(key).push(i);
    }
  }

  pick(px, py) {
    if (!this.pickGrid) return -1;
    const [wx, wy] = this.unproject(px, py);
    const size = sizeFactors(this.model);
    const f = this.currentFlat();
    let best = -1;
    let bd = Infinity;
    const cx = Math.floor(wx + 0.5);
    const cy = Math.floor(wy + 0.5);
    for (let dy = -1; dy <= 1; dy++) {
      for (let dx = -1; dx <= 1; dx++) {
        for (const i of this.pickGrid.get(`${cx + dx},${cy + dy}`) ?? []) {
          if (!this.model.visible[i]) continue;
          const ex = Math.abs(f[i * 2] - wx);
          const ey = Math.abs(f[i * 2 + 1] - wy);
          const half = 0.5 * Math.max(size[i], 0.5);
          if (ex > half || ey > half) continue;
          const d = ex * ex + ey * ey;
          if (d < bd) { bd = d; best = i; }
        }
      }
    }
    return best;
  }

  /** Узел под курсором (по диску или блоку). */
  pickHub(px, py) {
    if (!this.layout) return -1;
    const [wx, wy] = this.unproject(px, py);
    let best = -1;
    this.layout.hubs.forEach((h, k) => {
      const inside = h.shape === 'disc'
        ? Math.hypot(wx - h.x, wy - h.y) <= h.r + 0.5
        : Math.abs(wx - h.x) <= h.w / 2 + 0.5 && Math.abs(wy - h.y) <= h.h / 2 + 0.5;
      if (inside) best = k;
    });
    return best;
  }

  bounds(indices) {
    const pos = this.layout?.pos;
    if (!pos) return null;
    let x0 = Infinity; let y0 = Infinity; let x1 = -Infinity; let y1 = -Infinity;
    for (const i of indices) {
      const x = pos[i * 2];
      if (Number.isNaN(x)) continue;
      const y = pos[i * 2 + 1];
      if (x < x0) x0 = x; if (x > x1) x1 = x;
      if (y < y0) y0 = y; if (y > y1) y1 = y;
    }
    if (!Number.isFinite(x0)) return null;
    return { centre: [(x0 + x1) / 2, (y0 + y1) / 2, 0], radius: Math.max(1.2, Math.hypot(x1 - x0, y1 - y0) / 2 + 1) };
  }

  /** Перелёт: центр — в середину экрана, круг радиуса radius — во весь экран. */
  frameAll(ms = 600) {
    const b = this.layout?.bounds;
    if (!b) return Promise.resolve();
    // Вписываем прямоугольник всей карты с местом для подписей и управления.
    const clean = document.body.classList.contains('immersive');
    const scale = Math.min(Math.max(100, this.width - (clean ? 48 : 120)) / Math.max(1, b.x1 - b.x0),
      Math.max(100, this.height - (clean ? 48 : 180)) / Math.max(1, b.y1 - b.y0));
    return this.flyTo([(b.x0 + b.x1) / 2, (b.y0 + b.y1) / 2, 0], Math.min(this.width, this.height) / (2 * scale * 1.08), ms);
  }

  flyTo(centre, radius, ms = 600) {
    const flight = this.flight = (this.flight ?? 0) + 1;
    const scale = clamp(Math.min(this.width, this.height) / (2 * radius * 1.08), this.minScale(), MAX_SCALE);
    const target = { x: centre[0], y: centre[1], scale };
    if (this.reduceMotion || ms <= 0) {
      Object.assign(this.view, target);
      this.goal = null;
      this.viewChanged();
      return Promise.resolve();
    }
    const start = { ...this.view };
    this.goal = null;
    return this.animate(ms, (t) => {
      if (flight !== this.flight) return;
      const e = easeSmooth(t);
      // масштаб — по логарифму (перелёт без рывка при большой разнице масштабов)
      const ls = Math.log(start.scale) + (Math.log(target.scale) - Math.log(start.scale)) * e;
      this.view.scale = Math.exp(ls);
      this.view.x = start.x + (target.x - start.x) * e;
      this.view.y = start.y + (target.y - start.y) * e;
      this.viewChanged();
    });
  }

  minScale() {
    const b = this.layout?.bounds;
    if (!b) return 0.05;
    return Math.min(this.width / (b.x1 - b.x0 + 1), this.height / (b.y1 - b.y0 + 1)) * 0.3;
  }

  cameraState() {
    const r = (v, k) => Math.round(v * k) / k;
    return [r(this.view.x, 10), r(this.view.y, 10), r(this.view.scale, 100), 0, 0, 0];
  }

  setCameraState(s) {
    if (!s || s.length < 3 || !(s[2] > 0)) return;
    this.flight = (this.flight ?? 0) + 1;
    this.view.x = s[0];
    this.view.y = s[1];
    this.view.scale = clamp(s[2], 0.01, MAX_SCALE);
    this.goal = null;
    this.viewChanged();
  }

  /** Клавиши полёта: A/D, W/S — сдвиг, Q/E — масштаб. */
  move(dx, dy, dz) {
    this.flight = (this.flight ?? 0) + 1;
    const step = 9 / this.view.scale;
    this.view.x += dx * step;
    this.view.y -= dz * step;
    if (dy) this.zoomAt(this.width / 2, this.height / 2, Math.exp(dy * 0.03));
    this.viewChanged();
  }

  zoomAt(px, py, factor) {
    this.flight = (this.flight ?? 0) + 1;
    const g = this.goal ?? { ...this.view };
    const [wx, wy] = [g.x + (px - this.width / 2) / g.scale, g.y + (py - this.height / 2) / g.scale];
    const scale = clamp(g.scale * factor, this.minScale(), MAX_SCALE);
    // точка под курсором остаётся под курсором
    if (!this.goal) this.lastZoom = performance.now();
    this.goal = { scale, x: wx - (px - this.width / 2) / scale, y: wy - (py - this.height / 2) / scale };
    this.invalidate();
  }

  viewChanged() {
    this.common.uView.value.set(this.view.x, this.view.y, this.view.scale);
    this.tiles.viewChanged();
    this.invalidate();
  }

  bindPointer() {
    this.pointerEvents = new AbortController();
    const pointers = new Map();
    let drag = null;
    let pinch = null;
    this.canvas.addEventListener('pointerdown', (e) => {
      if (e.shiftKey || this.override) return; // Shift — выделение рамкой и лассо (select.js)
      this.flight = (this.flight ?? 0) + 1;
      pointers.set(e.pointerId, [e.clientX, e.clientY]);
      this.canvas.setPointerCapture(e.pointerId);
      if (pointers.size === 1) drag = { x: e.clientX, y: e.clientY, vx: this.view.x, vy: this.view.y };
      if (pointers.size === 2) {
        const [a, b] = [...pointers.values()];
        pinch = { d: Math.hypot(a[0] - b[0], a[1] - b[1]), scale: this.view.scale };
        drag = null;
      }
    });
    this.canvas.addEventListener('pointermove', (e) => {
      if (!pointers.has(e.pointerId) || this.override) return;
      pointers.set(e.pointerId, [e.clientX, e.clientY]);
      if (pinch && pointers.size === 2) {
        const [a, b] = [...pointers.values()];
        const r = this.canvas.getBoundingClientRect();
        const factor = Math.hypot(a[0] - b[0], a[1] - b[1]) / pinch.d;
        this.goal = null;
        const target = clamp(pinch.scale * factor, this.minScale(), MAX_SCALE);
        this.zoomAt((a[0] + b[0]) / 2 - r.left, (a[1] + b[1]) / 2 - r.top, target / this.view.scale);
        return;
      }
      if (!drag) return;
      this.goal = null;
      this.view.x = drag.vx - (e.clientX - drag.x) / this.view.scale;
      this.view.y = drag.vy - (e.clientY - drag.y) / this.view.scale;
      this.viewChanged();
    });
    const up = (e) => {
      pointers.delete(e.pointerId);
      if (pointers.size < 2) pinch = null;
      if (!pointers.size) drag = null;
    };
    this.canvas.addEventListener('pointerup', up);
    this.canvas.addEventListener('pointercancel', up);
    this.container.addEventListener('wheel', (e) => {
      if (this.override) return; // колесо — башне
      if (e.target !== this.canvas && !e.target.closest('.atlas-label')) return;
      e.preventDefault();
      const r = this.canvas.getBoundingClientRect();
      // строки (Firefox) и страницы — к пикселям; шаг колеса — одинаковое умножение масштаба
      const unit = e.deltaMode === 1 ? 33 : e.deltaMode === 2 ? this.height : 1;
      const delta = clamp(e.deltaY * unit, -300, 300);
      this.zoomAt(e.clientX - r.left, e.clientY - r.top, Math.exp(-delta * 0.0022));
    }, { passive: false, signal: this.pointerEvents.signal });
  }

  // ---- кадр ----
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
    this.raf = null;
    if (this.override) {
      // башня: своя сцена тем же WebGL (страницы и превью графа — те же текстуры)
      this.dirty = false;
      this.override.frame(now);
      if (!this.raf) this.raf = requestAnimationFrame(this.loop);
      return;
    }
    const animated = this.animations.size > 0;
    for (const a of [...this.animations]) a(now);
    if (this.goal) {
      // Одинаковое время реакции на 60/120 Гц. Центр интерполируем по обратному
      // масштабу, чтобы точка под курсором не двигалась и в промежуточных кадрах.
      const g = this.goal;
      const elapsed = Math.max(0, now - this.lastZoom);
      this.lastZoom = now;
      const k = this.reduceMotion ? 1 : 1 - Math.exp(-elapsed / 39);
      const start = this.view.scale;
      this.view.scale = start * Math.pow(g.scale / start, k);
      const pan = Math.abs(g.scale - start) < 1e-8 ? k : (1 / this.view.scale - 1 / start) / (1 / g.scale - 1 / start);
      this.view.x += (g.x - this.view.x) * pan;
      this.view.y += (g.y - this.view.y) * pan;
      if (Math.abs(Math.log(g.scale / this.view.scale)) < 0.002 && Math.abs(g.x - this.view.x) * this.view.scale < 0.3 && Math.abs(g.y - this.view.y) * this.view.scale < 0.3) {
        Object.assign(this.view, g);
        this.goal = null;
      }
      this.viewChanged();
    }
    if (!this.dirty && !animated) return;
    this.dirty = false;
    this.common.uView.value.set(this.view.x, this.view.y, this.view.scale);
    this.tiles.frame();
    this.updateLod();
    const t0 = performance.now();
    this.renderer.render(this.scene, this.camera);
    this.onFrame?.(t0);
    for (const fn of this.listeners) fn();
    if ((this.animations.size || this.goal || this.dirty) && !this.raf) this.raf = requestAnimationFrame(this.loop);
  }

  /** Немедленная отрисовка (замер). */
  renderNow() {
    this.common.uView.value.set(this.view.x, this.view.y, this.view.scale);
    this.updateLod();
    this.renderer.render(this.scene, this.camera);
  }

  destroy() {
    this.destroyed = true;
    this.pointerEvents.abort();
    cancelAnimationFrame(this.raf);
    this.resizeObserver.disconnect();
    this.tiles.dispose();
    for (const obj of [...this.cards, ...this.dots, this.hubMesh, this.linkMesh, this.edgeMesh]) {
      if (!obj) continue;
      obj.geometry.dispose();
      obj.material.dispose();
    }
    this.renderer.dispose();
    this.canvas.remove();
  }
}

/** Размер кадра в клетке (0,45…1): «одинаково» — все во всю клетку; по баллу и рейтингу —
 * заметная разница, а не ±10 %. */
export function sizeFactors(m) {
  if (m.graphSizeKey === `${m.sizeBy}:${m.n}:${m.colorsVersion ?? 0}` && m.graphSize) return m.graphSize;
  const out = new Float32Array(m.n).fill(1);
  if (m.sizeBy === 'score') {
    const vals = [];
    for (let i = 0; i < m.n; i++) if (Number.isFinite(m.score[i])) vals.push(m.score[i]);
    vals.sort((a, b) => a - b);
    const q = (v) => {
      let lo = 0; let hi = vals.length;
      while (lo < hi) { const mid = (lo + hi) >> 1; if (vals[mid] < v) lo = mid + 1; else hi = mid; }
      return vals.length > 1 ? lo / (vals.length - 1) : 1;
    };
    for (let i = 0; i < m.n; i++) out[i] = Number.isFinite(m.score[i]) ? 0.45 + 0.55 * q(m.score[i]) : 0.45;
  } else if (m.sizeBy === 'rating') {
    for (let i = 0; i < m.n; i++) out[i] = m.rating[i] > 0 ? 0.55 + 0.09 * m.rating[i] : 0.45;
  }
  m.graphSize = out;
  m.graphSizeKey = `${m.sizeBy}:${m.n}:${m.colorsVersion ?? 0}`;
  return out;
}

function clamp(v, lo, hi) { return Math.max(lo, Math.min(hi, v)); }
function easeSmooth(t) { return t * t * (3 - 2 * t); }

/** Страница миниатюр — текстурой (для PageStore): мип-карты, анизотропия. */
export async function loadPageTexture(url, renderer3d) {
  const tex = await new THREE.TextureLoader().loadAsync(url);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = renderer3d?.capabilities?.getMaxAnisotropy?.() ?? 1;
  return tex;
}

export { DOT_PX, TILE_FROM, MAX_SCALE, toLinear };
