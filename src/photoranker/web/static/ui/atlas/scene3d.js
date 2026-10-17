// Сцена 3D Атласа (docs/ATLAS.md, раздел 4): three.js, карточки кадров — по InstancedMesh на
// страницу миниатюр (5 вызовов на 20 000 кадров), вдали — точки; ореолы групп, звёздная
// пыль, туман. Перетекание раскладок — в шейдере (два буфера и доля); прозрачности нет —
// появление по расстоянию упорядоченным дизерингом, поэтому сортировка не нужна.
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/OrbitControls.js';
import { EDGE_COLORS, EDGE_KINDS, fitCell } from './model.js';

const BG = 0x07090f;
const CARD = 1.6; // сторона карточки, единицы сцены
const NEAR_CARDS = 70; // ближе — карточки, дальше — точки
const FAR_CARDS = 170;

// Порог дизеринга вместо прозрачности (без сортировки 20 000 карточек): градиентный шум
// (interleaved gradient noise, Jimenez 2014) — равномерный, как Байер, но без сетки 4×4,
// которую глаз видит в зоне перехода карточки ↔ точки.
const DITHER = /* glsl */ `
  float bayer(vec2 p) {
    return fract(52.9829189 * fract(dot(floor(p), vec2(0.06711056, 0.00583715))));
  }`;

/** sRGB → линейный (то же, что THREE.Color.convertSRGBToLinear, но для массива). */
export function toLinear(c) {
  const out = new Float32Array(c.length);
  for (let k = 0; k < c.length; k++) {
    const v = c[k];
    out[k] = v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4;
  }
  return out;
}

const FOG = /* glsl */ `
  uniform vec3 uBg; uniform float uFog;
  vec3 fogged(vec3 c, float depth) { return mix(c, uBg, 1.0 - exp(-uFog * uFog * depth * depth)); }`;

// Уровни детализации без растворения: вблизи — миниатюра, к uFar её содержимое плавно
// перетекает в цвет точки (aTone), а за uFar карточку (там она 2–3 пикселя) сменяет точка
// того же цвета. Дизеринг — только для появления и исчезновения по фильтрам (aState.x).
const CARD_VERTEX = /* glsl */ `
  uniform float uMorph; uniform float uScale; uniform float uNear; uniform float uFar; uniform float uHasHi;
  attribute vec3 aFrom; attribute vec3 aTo; attribute vec4 aUv; attribute vec3 aColor; attribute vec3 aTone; attribute vec4 aState;
  varying vec2 vUv; varying vec2 vLocal; varying vec3 vColor; varying vec3 vTone; varying float vAlpha; varying float vSel;
  varying float vDepth; varying vec2 vAspect; varying float vFar; varying float vDim;
  void main() {
    float t = uMorph; t = t * t * (3.0 - 2.0 * t);
    vec3 centre = mix(aFrom, aTo, t);
    vec4 mv = modelViewMatrix * vec4(centre, 1.0);
    float dist = -mv.z;
    vec2 span = aUv.zw - aUv.xy;
    vec2 aspect = span.x >= span.y ? vec2(1.0, span.y / max(span.x, 1e-6)) : vec2(span.x / max(span.y, 1e-6), 1.0);
    float s = uScale * aState.w * (1.0 + 0.3 * aState.z);
    mv.xy += position.xy * aspect * s;
    gl_Position = projectionMatrix * mv;
    vDim = uHasHi > 0.5 ? mix(0.15, 1.0, aState.y) : 1.0;
    vAlpha = aState.x;
    vFar = smoothstep(uNear, uFar, dist);
    if (vAlpha < 0.02 || dist > uFar) gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    // точка внутри карточки 0…1 (плоскость — CARD × CARD единиц сцены)
    vec2 q = position.xy / ${CARD.toFixed(4)} + 0.5;
    vUv = mix(aUv.xy, aUv.zw, vec2(q.x, 1.0 - q.y));
    vUv.y = 1.0 - vUv.y;
    vLocal = q; vColor = aColor; vTone = aTone; vSel = aState.z; vDepth = dist; vAspect = aspect;
  }`;

const CARD_FRAGMENT = /* glsl */ `
  uniform sampler2D uMap;
  varying vec2 vUv; varying vec2 vLocal; varying vec3 vColor; varying vec3 vTone; varying float vAlpha; varying float vSel;
  varying float vDepth; varying vec2 vAspect; varying float vFar; varying float vDim;
  ${DITHER}
  ${FOG}
  void main() {
    if (vAlpha < 1.0 && vAlpha < bayer(gl_FragCoord.xy)) discard;
    vec3 c = texture2D(uMap, vUv).rgb;
    // тонкая рамка цвета решения: снимок важнее рамки; у выделенного — широкая и светлая
    vec2 edge = min(vLocal, 1.0 - vLocal) * vAspect;
    float w = vSel > 0.5 ? 0.08 : 0.028;
    float frame = 1.0 - step(w, min(edge.x, edge.y));
    vec3 border = vSel > 0.5 ? mix(vColor, vec3(1.0), 0.6) : vColor;
    c = mix(c, border, frame * (vSel > 0.5 ? 1.0 : 0.75));
    // вдали — цвет точки (у выделенного — светлее, как у точки)
    vec3 tone = vSel > 0.5 ? mix(vTone, vec3(1.0), 0.5) : vTone;
    c = mix(c, tone, vFar);
    gl_FragColor = vec4(fogged(c * vDim, vDepth), 1.0);
    #include <colorspace_fragment>
  }`;

// Локальные рёбра — полосы постоянной ширины в пикселях (линии WebGL — в 1 пиксель и на
// пёстрых снимках не видны) с тёмной окантовкой, поверх всего (ребро к соседу за карточкой
// видно); концы перетекают вместе с кадрами; часть за камерой отсекается до проекции. У рёбер
// времени пунктир бежит к более позднему кадру.
const EDGE_VERTEX = /* glsl */ `
  uniform float uMorph; uniform vec2 uViewport; uniform float uWidth; uniform float uClip;
  attribute vec3 aFromA; attribute vec3 aToA; attribute vec3 aFromB; attribute vec3 aToB;
  attribute vec3 aColor; attribute float aKind; attribute float aLen;
  varying vec3 vColor; varying float vKind; varying float vAlong; varying float vAcross; varying float vLen; varying float vDepth;
  void main() {
    float t = uMorph; t = t * t * (3.0 - 2.0 * t);
    vec4 va = modelViewMatrix * vec4(mix(aFromA, aToA, t), 1.0);
    vec4 vb = modelViewMatrix * vec4(mix(aFromB, aToB, t), 1.0);
    float zn = -uClip;
    float u0 = 0.0; float u1 = 1.0;
    if (va.z > zn && vb.z > zn) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); return; }
    if (va.z > zn) { float k = (zn - va.z) / (vb.z - va.z); va = mix(va, vb, k); u0 = k; }
    if (vb.z > zn) { float k = (zn - vb.z) / (va.z - vb.z); vb = mix(vb, va, k); u1 = 1.0 - k; }
    vec4 ca = projectionMatrix * va;
    vec4 cb = projectionMatrix * vb;
    vec2 sa = ca.xy / ca.w * uViewport;
    vec2 sb = cb.xy / cb.w * uViewport;
    vec2 dir = sb - sa;
    dir = length(dir) > 1e-4 ? normalize(dir) : vec2(1.0, 0.0);
    vec2 nrm = vec2(-dir.y, dir.x);
    vec4 c = mix(ca, cb, position.x);
    c.xy += nrm * position.y * uWidth / uViewport * c.w;
    gl_Position = c;
    vColor = aColor; vKind = aKind; vAlong = mix(u0, u1, position.x); vAcross = position.y; vLen = aLen;
    vDepth = -mix(va.z, vb.z, position.x);
  }`;

const EDGE_FRAGMENT = /* glsl */ `
  uniform float uTime;
  varying vec3 vColor; varying float vKind; varying float vAlong; varying float vAcross; varying float vLen; varying float vDepth;
  ${FOG}
  void main() {
    if (vKind > 1.5 && fract(vAlong * vLen / 1.6 - uTime * 1.2) > 0.6) discard;
    bool rim = abs(vAcross) > 0.5;
    vec3 c = rim ? vec3(0.01, 0.012, 0.025) : vColor;
    gl_FragColor = vec4(fogged(c, vDepth), rim ? 0.75 : 1.0);
    #include <colorspace_fragment>
  }`;

const EDGE_PX = 4; // полная ширина ребра в пикселях CSS: 2 — цвет, по 1 — окантовка

const POINT_VERTEX = /* glsl */ `
  uniform float uMorph; uniform float uNear; uniform float uFar; uniform float uPx; uniform float uHasHi;
  attribute vec3 aFrom; attribute vec3 aTo; attribute vec3 aColor; attribute vec4 aState; attribute float aCard;
  varying vec3 vColor; varying float vAlpha; varying float vDepth; varying float vSel;
  void main() {
    float t = uMorph; t = t * t * (3.0 - 2.0 * t);
    vec4 mv = modelViewMatrix * vec4(mix(aFrom, aTo, t), 1.0);
    float dist = -mv.z;
    gl_Position = projectionMatrix * mv;
    float far = aCard > 0.5 ? step(uFar, dist) : 1.0; // у кадра с карточкой — только за uFar
    float dim = uHasHi > 0.5 ? mix(0.15, 1.0, aState.y) : 1.0;
    vAlpha = aState.x * far;
    gl_PointSize = clamp(uPx * aState.w * (1.0 + aState.z) / max(dist, 1.0), 1.5, 9.0);
    if (vAlpha < 0.02) gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    vColor = aColor * dim; vDepth = dist; vSel = aState.z;
  }`;

const POINT_FRAGMENT = /* glsl */ `
  varying vec3 vColor; varying float vAlpha; varying float vDepth; varying float vSel;
  ${DITHER}
  ${FOG}
  void main() {
    vec2 d = gl_PointCoord - 0.5;
    if (dot(d, d) > 0.25) discard;
    if (vAlpha < bayer(gl_FragCoord.xy)) discard;
    vec3 c = vSel > 0.5 ? mix(vColor, vec3(1.0), 0.5) : vColor;
    gl_FragColor = vec4(fogged(c, vDepth), 1.0);
    #include <colorspace_fragment>
  }`;

const HALO_VERTEX = /* glsl */ `
  uniform float uPx;
  attribute vec4 aCentre; attribute vec3 aColor; attribute float aStrength;
  varying vec3 vColor; varying float vStrength;
  void main() {
    vec4 mv = modelViewMatrix * vec4(aCentre.xyz, 1.0);
    gl_Position = projectionMatrix * mv;
    gl_PointSize = clamp(uPx * aCentre.w * 2.6 / max(-mv.z, 1.0), 0.0, 360.0); // крупнее — белая пелена
    vColor = aColor; vStrength = aStrength;
  }`;

const HALO_FRAGMENT = /* glsl */ `
  varying vec3 vColor; varying float vStrength;
  void main() {
    float r = length(gl_PointCoord - 0.5) * 2.0;
    float a = exp(-r * r * 3.5) * vStrength;
    if (a < 0.003) discard;
    gl_FragColor = vec4(vColor * a, a);
  }`;

function easeInOut(t) {
  return t < 0.5 ? 4 * t * t * t : 1 - (-2 * t + 2) ** 3 / 2;
}

export class Scene3D {
  constructor(container, model, opts = {}) {
    this.kind = '3d';
    this.model = model;
    this.container = container;
    this.reduceMotion = opts.reduceMotion ?? false;
    this.listeners = new Set();
    this.renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance', preserveDrawingBuffer: false });
    this.pixelRatio = Math.min(window.devicePixelRatio || 1, 2);
    this.renderer.setPixelRatio(this.pixelRatio);
    this.renderer.setClearColor(BG);
    container.append(this.renderer.domElement);
    this.canvas = this.renderer.domElement;
    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(50, 1, 0.1, 4000);
    this.camera.position.set(0, 40, 170);
    this.controls = new OrbitControls(this.camera, this.canvas);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.12;
    this.controls.zoomToCursor = true;
    this.controls.screenSpacePanning = true;
    this.controls.maxDistance = 900;
    this.controls.addEventListener('change', () => this.invalidate());
    // у точки вращения шаги колеса OrbitControls бесконечно мельчают — приближение «вязнет»;
    // ближе 6 единиц колесо ведёт вперёд и камеру, и точку вращения — по лучу под курсором
    this.canvas.addEventListener('wheel', (e) => {
      if (e.deltaY >= 0) return;
      const dist = this.camera.position.distanceTo(this.controls.target);
      if (dist > 6) return;
      e.preventDefault();
      e.stopImmediatePropagation();
      const r = this.canvas.getBoundingClientRect();
      const ndc = new THREE.Vector2(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1);
      const ray = new THREE.Raycaster();
      ray.setFromCamera(ndc, this.camera);
      const unit = e.deltaMode === 1 ? 33 : 1;
      const step = Math.max(0.5, dist * 0.3) * Math.min(3, (-e.deltaY * unit) / 100);
      const d = ray.ray.direction.clone().multiplyScalar(step);
      this.camera.position.add(d);
      this.controls.target.add(d);
      this.controls.update();
      this.invalidate();
    }, { capture: true, passive: false });
    this.morph = { value: 1 };
    this.common = {
      uMorph: this.morph,
      uNear: { value: NEAR_CARDS },
      uFar: { value: FAR_CARDS },
      uBg: { value: new THREE.Color(BG) },
      uFog: { value: 0.0042 },
      uHasHi: { value: 0 },
    };
    this.cards = [];
    this.dirty = true;
    this.animations = new Set();
    this.frameTimes = [];
    this.onFrame = null;
    this.buildStars();
    this.resize();
    this.resizeObserver = new ResizeObserver(() => this.resize());
    this.resizeObserver.observe(container);
    this.loop = this.loop.bind(this);
    this.raf = requestAnimationFrame(this.loop);
  }

  onChange(fn) { this.listeners.add(fn); return () => this.listeners.delete(fn); }

  invalidate() {
    this.dirty = true;
    for (const fn of this.listeners) fn();
  }

  resize() {
    const r = this.container.getBoundingClientRect();
    const w = Math.max(1, r.width);
    const h = Math.max(1, r.height);
    this.renderer.setSize(w, h, false);
    this.canvas.style.width = `${w}px`;
    this.canvas.style.height = `${h}px`;
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.width = w;
    this.height = h;
    if (this.edgeLines) this.refreshEdges();
    this.invalidate();
  }

  setPixelRatio(ratio) {
    this.pixelRatio = ratio;
    this.renderer.setPixelRatio(ratio);
    this.resize();
  }

  buildStars() {
    const n = 2500;
    const pos = new Float32Array(n * 3);
    let seed = 1234567;
    const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
    for (let i = 0; i < n; i++) {
      const r = 600 + rnd() * 1400;
      const th = rnd() * Math.PI * 2;
      const ph = Math.acos(2 * rnd() - 1);
      pos.set([r * Math.sin(ph) * Math.cos(th), r * Math.cos(ph), r * Math.sin(ph) * Math.sin(th)], i * 3);
    }
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
    this.stars = new THREE.Points(geo, new THREE.PointsMaterial({ color: 0x8090b0, size: 1.2, sizeAttenuation: false, transparent: true, opacity: 0.35, depthWrite: false }));
    this.scene.add(this.stars);
  }

  // ---- данные ----
  /** Построить сцену заново под данные модели (после загрузки или смены области). */
  build(textures) {
    for (const m of this.cards) { this.scene.remove(m); m.geometry.dispose(); m.material.dispose(); }
    this.cards = [];
    if (this.points) { this.scene.remove(this.points); this.points.geometry.dispose(); this.points.material.dispose(); }
    if (this.halos) { this.scene.remove(this.halos); this.halos.geometry.dispose(); this.halos.material.dispose(); }
    const m = this.model;
    const n = m.n;
    this.from = new Float32Array(n * 3);
    this.to = new Float32Array(n * 3);
    this.state = new Float32Array(n * 4); // видимость, подсветка, выделение, размер
    // точки — все кадры
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(this.to, 3)); // для frustum-отсечения не нужна, но обязательна
    geo.setAttribute('aFrom', new THREE.BufferAttribute(this.from, 3));
    geo.setAttribute('aTo', new THREE.BufferAttribute(this.to, 3));
    geo.setAttribute('aColor', new THREE.BufferAttribute(new Float32Array(m.n * 3), 3));
    geo.setAttribute('aState', new THREE.BufferAttribute(this.state, 4));
    const hasCard = new Float32Array(n);
    for (let i = 0; i < n; i++) hasCard[i] = m.cell[i] >= 0 && textures.has(Math.floor(m.cell[i] / (m.texture.per_row ** 2))) ? 1 : 0;
    geo.setAttribute('aCard', new THREE.BufferAttribute(hasCard, 1));
    this.points = new THREE.Points(geo, new THREE.ShaderMaterial({
      uniforms: { ...this.common, uPx: { value: 300 } }, vertexShader: POINT_VERTEX, fragmentShader: POINT_FRAGMENT,
    }));
    this.points.frustumCulled = false;
    this.scene.add(this.points);
    // карточки — по странице миниатюр
    const perPage = m.texture.per_row ** 2;
    const cellUv = m.texture.cell / m.texture.page;
    const byPage = new Map();
    for (let i = 0; i < n; i++) {
      const c = m.cell[i];
      if (c < 0) continue;
      const p = Math.floor(c / perPage);
      if (!textures.has(p)) continue;
      if (!byPage.has(p)) byPage.set(p, []);
      byPage.get(p).push(i);
    }
    this.instanceOf = new Int32Array(n).fill(-1); // кадр → номер карточки в своей странице
    this.meshOf = new Int16Array(n).fill(-1);
    for (const [p, members] of byPage) {
      const k = members.length;
      const g = new THREE.InstancedBufferGeometry();
      const plane = new THREE.PlaneGeometry(CARD, CARD);
      g.index = plane.index;
      g.setAttribute('position', plane.getAttribute('position'));
      g.instanceCount = k;
      const uv = new Float32Array(k * 4);
      members.forEach((i, j) => {
        const local = m.cell[i] - p * perPage;
        const cx = local % m.texture.per_row;
        const cy = Math.floor(local / m.texture.per_row);
        const [fw, fh] = fitCell(m.w[i], m.h[i], m.texture.cell);
        uv.set([cx * cellUv, cy * cellUv, cx * cellUv + (fw / m.texture.cell) * cellUv, cy * cellUv + (fh / m.texture.cell) * cellUv], j * 4);
        this.instanceOf[i] = j;
        this.meshOf[i] = this.cards.length;
      });
      const mk = (size) => new THREE.InstancedBufferAttribute(new Float32Array(k * size), size);
      g.setAttribute('aUv', new THREE.InstancedBufferAttribute(uv, 4));
      g.setAttribute('aFrom', mk(3));
      g.setAttribute('aTo', mk(3));
      g.setAttribute('aColor', mk(3));
      g.setAttribute('aTone', mk(3));
      g.setAttribute('aState', mk(4));
      const mat = new THREE.ShaderMaterial({
        uniforms: { ...this.common, uMap: { value: textures.get(p) }, uScale: { value: 1.0 } },
        vertexShader: CARD_VERTEX, fragmentShader: CARD_FRAGMENT,
      });
      const mesh = new THREE.Mesh(g, mat);
      mesh.frustumCulled = false;
      mesh.userData.members = members;
      mesh.userData.page = p;
      this.cards.push(mesh);
      this.scene.add(mesh);
    }
    // ореолы групп
    const hg = new THREE.BufferGeometry();
    const G = m.groups.length;
    hg.setAttribute('position', new THREE.BufferAttribute(new Float32Array(G * 3), 3));
    hg.setAttribute('aCentre', new THREE.BufferAttribute(new Float32Array(G * 4), 4));
    hg.setAttribute('aColor', new THREE.BufferAttribute(new Float32Array(G * 3), 3));
    hg.setAttribute('aStrength', new THREE.BufferAttribute(new Float32Array(G), 1));
    this.halos = new THREE.Points(hg, new THREE.ShaderMaterial({
      uniforms: { uPx: { value: 300 } }, vertexShader: HALO_VERTEX, fragmentShader: HALO_FRAGMENT,
      transparent: true, depthWrite: false, blending: THREE.AdditiveBlending,
    }));
    this.halos.frustumCulled = false;
    this.scene.add(this.halos);
    this.refreshColors();
    this.refreshState();
    this.invalidate();
  }

  /** Локальные рёбра модели — полосами (экземпляр на ребро); концы — те же буферы
   * «откуда/куда», что у карточек, поэтому рёбра перетекают вместе с раскладкой. */
  refreshEdges() {
    if (this.edgeLines) {
      this.scene.remove(this.edgeLines);
      this.edgeLines.geometry.dispose();
      this.edgeLines.material.dispose();
      this.edgeLines = null;
    }
    if (this.edgeAnim) { this.animations.delete(this.edgeAnim); this.edgeAnim = null; }
    const m = this.model;
    const list = (m.edges ?? []).filter((e) => m.visible[e.a] && m.visible[e.b]);
    if (!list.length || !this.current) { this.invalidate(); return; }
    const k = list.length;
    const at = (buf, i) => buf.subarray(i * 3, i * 3 + 3);
    const attrs = { aFromA: 3, aToA: 3, aFromB: 3, aToB: 3, aColor: 3, aKind: 1, aLen: 1 };
    const arr = Object.fromEntries(Object.entries(attrs).map(([name, size]) => [name, new Float32Array(k * size)]));
    list.forEach((e, j) => {
      arr.aFromA.set(at(this.from, e.a), j * 3);
      arr.aToA.set(at(this.to, e.a), j * 3);
      arr.aFromB.set(at(this.from, e.b), j * 3);
      arr.aToB.set(at(this.to, e.b), j * 3);
      arr.aColor.set(toLinear(EDGE_COLORS[e.kind]), j * 3);
      arr.aKind[j] = EDGE_KINDS.indexOf(e.kind);
      const [ax, ay, az] = at(this.to, e.a);
      const [bx, by, bz] = at(this.to, e.b);
      arr.aLen[j] = Math.hypot(bx - ax, by - ay, bz - az);
    });
    const g = new THREE.InstancedBufferGeometry();
    // полоса: x — вдоль ребра 0…1, y — поперёк −1…1
    g.setAttribute('position', new THREE.BufferAttribute(new Float32Array([0, -1, 0, 1, -1, 0, 0, 1, 0, 1, 1, 0]), 3));
    g.setIndex([0, 1, 2, 2, 1, 3]);
    for (const [name, size] of Object.entries(attrs)) g.setAttribute(name, new THREE.InstancedBufferAttribute(arr[name], size));
    g.instanceCount = k;
    const size = this.renderer.getDrawingBufferSize(new THREE.Vector2());
    const ratio = this.renderer.getPixelRatio();
    const mat = new THREE.ShaderMaterial({
      uniforms: {
        uMorph: this.morph, uBg: this.common.uBg, uFog: this.common.uFog, uTime: { value: 0 },
        uViewport: { value: new THREE.Vector2(size.x / 2, size.y / 2) }, uWidth: { value: (EDGE_PX * ratio) / 2 },
        uClip: { value: this.camera.near * 1.01 },
      },
      vertexShader: EDGE_VERTEX, fragmentShader: EDGE_FRAGMENT,
      transparent: true, depthTest: false, depthWrite: false,
    });
    this.edgeLines = new THREE.Mesh(g, mat);
    this.edgeLines.frustumCulled = false;
    this.edgeLines.renderOrder = 10;
    this.scene.add(this.edgeLines);
    if (!this.reduceMotion && list.some((e) => e.kind === 'time')) {
      this.edgeAnim = (now) => { mat.uniforms.uTime.value = now / 1000; };
      this.animations.add(this.edgeAnim);
    }
    this.invalidate();
  }

  /** Новые данные модели на месте (снимок с сервера пополнился): прежние кадры перетекают из
   * текущих позиций, новые встают на свои; камера, выделение и фокус — те же. */
  update(textures, pos) {
    const prev = this.current ? this.currentPositions().slice() : null;
    this.build(textures);
    const from = new Float32Array(pos.length);
    from.set(pos);
    if (prev) from.set(prev.subarray(0, Math.min(prev.length, pos.length)));
    this.setPositions(pos, true, from);
  }

  /** Полная страница пришла на место уменьшенной — та же сетка клеток, другая текстура. */
  setPage(page, texture) {
    for (const mesh of this.cards) {
      if (mesh.userData.page === page) mesh.material.uniforms.uMap.value = texture;
    }
    this.invalidate();
  }

  /** Новые позиции; animate — перетекание из нынешних (или из `from`). */
  setPositions(pos, animate = true, from = null) {
    const n = this.model.n;
    if (animate && !this.reduceMotion && from) {
      this.from.set(from);
    } else if (animate && !this.reduceMotion && this.current) {
      this.from.set(this.currentPositions());
    } else {
      this.from.set(pos);
    }
    this.to.set(pos);
    this.current = pos;
    this.copyInstances('aFrom', this.from, 3);
    this.copyInstances('aTo', this.to, 3);
    this.points.geometry.attributes.aFrom.needsUpdate = true;
    this.points.geometry.attributes.aTo.needsUpdate = true;
    this.points.geometry.attributes.position.needsUpdate = true;
    this.centres = this.model.centers(pos);
    this.refreshHalos();
    this.refreshEdges();
    if (animate && !this.reduceMotion) {
      this.morph.value = 0;
      this.animate(650, (t) => { this.morph.value = t; });
    } else {
      this.morph.value = 1;
    }
    this.positions = pos;
    void n;
    this.invalidate();
  }

  /** Позиции сейчас (посреди перетекания — промежуточные). */
  currentPositions() {
    const t = easeSmooth(this.morph.value);
    if (t >= 1) return this.to;
    const out = new Float32Array(this.to.length);
    for (let k = 0; k < out.length; k++) out[k] = this.from[k] + (this.to[k] - this.from[k]) * t;
    return out;
  }

  copyInstances(name, src, size) {
    for (const mesh of this.cards) {
      const attr = mesh.geometry.attributes[name];
      const arr = attr.array;
      mesh.userData.members.forEach((i, j) => {
        for (let d = 0; d < size; d++) arr[j * size + d] = src[i * size + d];
      });
      attr.needsUpdate = true;
    }
  }

  /** Цвета модели — в sRGB (как в CSS и на плоском холсте); шейдер считает в линейном
   * пространстве и сам переводит результат в sRGB — без перевода цвета на экране блёклые. */
  refreshColors() {
    const m = this.model;
    // точки (вдали) — цвет признака; рамка карточки (вблизи) — свой цвет (в режиме «снимок» — решение)
    const tone = toLinear(m.colors);
    this.points.geometry.attributes.aColor.array.set(tone);
    this.points.geometry.attributes.aColor.needsUpdate = true;
    this.copyInstances('aColor', toLinear(m.frames), 3);
    this.copyInstances('aTone', tone, 3);
    this.refreshState();
  }

  /** Видимость, подсветка поиска, выделение, размер → атрибуты. */
  refreshState() {
    const m = this.model;
    const s = this.state;
    for (let i = 0; i < m.n; i++) {
      s[i * 4] = m.visible[i];
      s[i * 4 + 1] = m.highlight ? m.highlight[i] : 1;
      s[i * 4 + 2] = m.selected[i];
      s[i * 4 + 3] = m.sizes[i];
    }
    this.common.uHasHi.value = m.highlight ? 1 : 0;
    this.points.geometry.attributes.aState.needsUpdate = true;
    this.copyInstances('aState', s, 4);
    this.refreshHalos();
    this.invalidate();
  }

  refreshHalos() {
    if (!this.halos || !this.centres) return;
    const m = this.model;
    const g = this.halos.geometry;
    const centre = g.attributes.aCentre.array;
    const color = g.attributes.aColor.array;
    const strength = g.attributes.aStrength.array;
    const focus = m.focusGroup;
    const showKinds = focus ? new Set(['series', 'person', 'place', 'visual']) : new Set(['event', 'visual']);
    const best = m.decisionNames.indexOf('best');
    for (const grp of m.groups) {
      const k = grp.index;
      centre.set(this.centres.subarray(k * 4, k * 4 + 4), k * 4);
      g.attributes.position.array.set(this.centres.subarray(k * 4, k * 4 + 3), k * 3);
      let visible = 0;
      let bestShare = 0;
      for (const i of grp.members) { if (m.visible[i]) visible++; if (m.decision[i] === best) bestShare++; }
      const on = showKinds.has(grp.kind) && visible > 0 && (!focus || grp.members.some((i) => m.visible[i]));
      // группа на пол-библиотеки (событие дня) — не ореол, а засветка всего пространства
      const huge = grp.members.length > 0.3 * m.n;
      strength[k] = on && !huge ? 0.025 + 0.05 * (bestShare / Math.max(1, grp.members.length)) : 0;
      color.set(toLinear(PALETTE_GROUP(k)), k * 3);
    }
    for (const name of ['aCentre', 'aColor', 'aStrength', 'position']) g.attributes[name].needsUpdate = true;
    this.invalidate();
  }

  // ---- камера ----
  cameraState() {
    const p = this.camera.position;
    const t = this.controls.target;
    return [p.x, p.y, p.z, t.x, t.y, t.z].map((x) => Math.round(x * 10) / 10);
  }

  setCameraState(s) {
    if (!s || s.length !== 6) return;
    this.camera.position.set(s[0], s[1], s[2]);
    this.controls.target.set(s[3], s[4], s[5]);
    this.controls.update();
    this.invalidate();
  }

  /** Перелёт к сфере (центр, радиус): 400–700 мс по кубической; «уменьшить движение» — сразу. */
  flyTo(centre, radius, ms = 600) {
    const target = new THREE.Vector3(...centre);
    const dir = this.camera.position.clone().sub(this.controls.target);
    if (dir.lengthSq() < 1e-6) dir.set(0, 0, 1);
    dir.normalize();
    const fov = (this.camera.fov * Math.PI) / 180;
    const dist = Math.max(8, (Math.max(radius, 2) / Math.sin(fov / 2)) * 1.15);
    const endPos = target.clone().add(dir.multiplyScalar(dist));
    const startPos = this.camera.position.clone();
    const startTarget = this.controls.target.clone();
    if (this.reduceMotion || ms <= 0) {
      this.camera.position.copy(endPos);
      this.controls.target.copy(target);
      this.controls.update();
      this.invalidate();
      return Promise.resolve();
    }
    return this.animate(ms, (k) => {
      const e = easeInOut(k);
      this.camera.position.lerpVectors(startPos, endPos, e);
      this.controls.target.lerpVectors(startTarget, target, e);
      this.controls.update();
    });
  }

  /** Сфера, охватывающая кадры (по нынешним позициям). */
  bounds(indices) {
    const pos = this.positions;
    if (!pos || !indices.length) return null;
    let x = 0; let y = 0; let z = 0;
    for (const i of indices) { x += pos[i * 3]; y += pos[i * 3 + 1]; z += pos[i * 3 + 2]; }
    x /= indices.length; y /= indices.length; z /= indices.length;
    let r = 0;
    for (const i of indices) r = Math.max(r, Math.hypot(pos[i * 3] - x, pos[i * 3 + 1] - y, pos[i * 3 + 2] - z));
    return { centre: [x, y, z], radius: r + CARD };
  }

  /** Полёт клавишами: WASD — вперёд, влево…, QE — вниз и вверх. */
  move(dx, dy, dz) {
    const forward = new THREE.Vector3();
    this.camera.getWorldDirection(forward);
    const right = new THREE.Vector3().crossVectors(forward, this.camera.up).normalize();
    const up = this.camera.up.clone();
    const dist = this.camera.position.distanceTo(this.controls.target);
    const step = Math.max(0.5, dist * 0.04);
    const delta = forward.multiplyScalar(dz * step).add(right.multiplyScalar(dx * step)).add(up.multiplyScalar(dy * step));
    this.camera.position.add(delta);
    this.controls.target.add(delta);
    this.controls.update();
    this.invalidate();
  }

  // ---- проекция и выбор ----
  /** Экранные координаты всех кадров: Float32Array(N*3) — x, y, видимость (за камерой — 0). */
  projectAll() {
    const pos = this.currentPositions();
    const n = this.model.n;
    const out = new Float32Array(n * 3);
    const m = new THREE.Matrix4().multiplyMatrices(this.camera.projectionMatrix, this.camera.matrixWorldInverse);
    const e = m.elements;
    const w = this.width;
    const h = this.height;
    for (let i = 0; i < n; i++) {
      const x = pos[i * 3]; const y = pos[i * 3 + 1]; const z = pos[i * 3 + 2];
      const cw = e[3] * x + e[7] * y + e[11] * z + e[15];
      if (cw <= 0.1 || !this.model.visible[i]) { out[i * 3 + 2] = 0; continue; }
      const cx = (e[0] * x + e[4] * y + e[8] * z + e[12]) / cw;
      const cy = (e[1] * x + e[5] * y + e[9] * z + e[13]) / cw;
      out[i * 3] = (cx * 0.5 + 0.5) * w;
      out[i * 3 + 1] = (0.5 - cy * 0.5) * h;
      out[i * 3 + 2] = Math.abs(cx) <= 1.1 && Math.abs(cy) <= 1.1 ? cw : 0;
    }
    return out;
  }

  /** Кадр под точкой экрана (ближайший к камере из попавших в радиус) или −1. */
  pick(px, py, proj = this.projectAll()) {
    let best = -1;
    let bestScore = Infinity;
    const n = this.model.n;
    for (let i = 0; i < n; i++) {
      const depth = proj[i * 3 + 2];
      if (!depth) continue;
      // радиус попадания — размер карточки на экране, не меньше 6 px
      const r = Math.max(6, ((CARD * 0.55) / depth) * this.height * 1.1 * this.model.sizes[i]);
      const dx = proj[i * 3] - px;
      const dy = proj[i * 3 + 1] - py;
      const d2 = dx * dx + dy * dy;
      if (d2 <= r * r) {
        const score = depth + Math.sqrt(d2) * 0.01;
        if (score < bestScore) { bestScore = score; best = i; }
      }
    }
    return best;
  }

  projectPoint(p) {
    const v = new THREE.Vector3(...p).project(this.camera);
    const behind = new THREE.Vector3(...p).applyMatrix4(this.camera.matrixWorldInverse).z > 0;
    return [(v.x * 0.5 + 0.5) * this.width, (0.5 - v.y * 0.5) * this.height, !behind && Math.abs(v.x) < 1.2 && Math.abs(v.y) < 1.2];
  }

  depthOf(p) {
    return new THREE.Vector3(...p).applyMatrix4(this.camera.matrixWorldInverse).z * -1;
  }

  // ---- анимации и кадр ----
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
    this.raf = requestAnimationFrame(this.loop);
    for (const a of [...this.animations]) a(now);
    const moving = this.controls.update();
    if (!this.dirty && !moving && !this.animations.size) return;
    this.dirty = false;
    const t0 = performance.now();
    this.renderer.render(this.scene, this.camera);
    this.onFrame?.(t0);
    for (const fn of this.listeners) fn();
  }

  destroy() {
    cancelAnimationFrame(this.raf);
    this.resizeObserver.disconnect();
    this.controls.dispose();
    this.renderer.dispose();
    this.canvas.remove();
  }
}

export { fitCell };

function easeSmooth(t) { return t * t * (3 - 2 * t); }

const GROUP_PALETTE = [
  [0.9, 0.62, 0.0], [0.34, 0.71, 0.91], [0.0, 0.62, 0.45], [0.94, 0.89, 0.26], [0.0, 0.45, 0.7],
  [0.84, 0.37, 0.0], [0.8, 0.47, 0.65], [0.55, 0.34, 0.65], [0.36, 0.78, 0.66],
];
function PALETTE_GROUP(k) { return GROUP_PALETTE[k % GROUP_PALETTE.length]; }

/** Страница миниатюр — текстурой (для PageStore). */
export async function loadTexture(url, renderer3d) {
  const tex = await new THREE.TextureLoader().loadAsync(url);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = renderer3d?.capabilities?.getMaxAnisotropy?.() ?? 1;
  return tex;
}
