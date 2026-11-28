// «Башня» (docs/ATLAS.md, раздел 5.4): кадры одной группы — на стене цилиндра по спирали в
// порядке вида группы (брак сверху, по качеству, по сходству, по времени…). Начало порядка —
// наверху; раздел начинается с нового витка под кольцом с подписью. Камера облетает башню
// снаружи и смотрит на ось: колесо и ↑ ↓ ведут вниз и вверх по порядку (башня поворачивается,
// очередной кадр — перед глазами), перетаскивание — по витку и между этажами, Ctrl + колесо и
// щипок — ближе и дальше; «▶ проезд» — сама, с остановкой у каждого раздела. Крупные кадры —
// превью своего размера (как в графе: картинка не растягивается), остальные — миниатюры
// страниц атласа. Рисуется тем же WebGL, что и граф, своей сценой: страницы и готовые превью
// графа не грузятся заново.
import * as THREE from 'three';
import { PITCH, RISE, TOWER_GAP, towerAt, towerLayout } from './graphlayout.js';
import { fitCell } from './model.js';
import { locale, t } from '../i18n.js';

const FOV = 50;
const NEAR = 0.85; // ближе к стене — кадр во весь экран
const TIERS = [256, 640, 1280, 1920];
const PARALLEL = 6;
const BUDGET = 256 * 2 ** 20; // байт текстур превью (с мип-картами)
const MAX_HI = 64; // превью разом на экране
const AUTO_SPEED = 1.6; // кадров в секунду в проезде при ×1
export const AUTO_SPEEDS = [0.25, 0.5, 1, 2, 4, 8]; // множители скорости проезда
const MOVING_TIER = 640; // пока башня движется — превью не крупнее (крупные — когда встанет)
const SETTLE_MS = 260; // столько без движения — «встала»
const AUTO_PAUSE = 1400; // мс у начала раздела

const CARD_VERTEX = /* glsl */ `
  attribute vec3 aCentre; attribute float aTheta; attribute vec4 aUv; attribute vec2 aFit;
  attribute vec3 aRing; attribute vec4 aState;
  uniform vec3 uCam;
  varying vec2 vLocal; varying vec4 vUv; varying vec2 vFit; varying vec3 vRing; varying vec4 vState;
  varying float vFacing; varying float vDepth;
  void main() {
    vec2 local = position.xy * aFit;
    float c = cos(aTheta); float s = sin(aTheta);
    vec3 w = aCentre + vec3(local.x * c, local.y, -local.x * s);
    vec4 mv = modelViewMatrix * vec4(w, 1.0);
    gl_Position = projectionMatrix * mv;
    vLocal = position.xy; vUv = aUv; vFit = aFit; vRing = aRing; vState = aState;
    vec3 nrm = vec3(s, 0.0, c);
    vFacing = max(0.0, dot(nrm, normalize(uCam - aCentre)));
    vDepth = -mv.z;
    if (aState.x < 0.01) gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
  }`;

const CARD_FRAGMENT = /* glsl */ `
  uniform sampler2D uMap; uniform float uHasMap; uniform float uFlip; uniform vec3 uBg; uniform float uFog;
  uniform float uHasHi;
  varying vec2 vLocal; varying vec4 vUv; varying vec2 vFit; varying vec3 vRing; varying vec4 vState;
  varying float vFacing; varying float vDepth;
  void main() {
    // рамка решения и выделения — по краю снимка; углы скруглены
    vec2 p = vLocal * vFit;
    vec2 hs = 0.5 * vFit;
    float rad = min(hs.x, hs.y) * 0.06;
    vec2 q = abs(p) - (hs - rad);
    float d = length(max(q, 0.0)) + min(max(q.x, q.y), 0.0) - rad;
    float px = fwidth(d); // единиц сцены на пиксель экрана
    float aa = px * 0.75;
    // рамка — в пикселях экрана (как в графе): вблизи не толстеет, вдали не пропадает
    // vState.z = выделен + 2 × в выборке для экспорта (голубая рамка)
    float sel = mod(vState.z, 2.0) > 0.5 ? 1.0 : 0.0;
    float inExp = vState.z > 1.5 ? 1.0 : 0.0;
    float ring = (sel > 0.5 ? 4.0 : inExp > 0.5 ? 4.0 : (vState.w > 0.5 ? 3.0 : 2.0)) * px;
    if (d > aa) discard;
    vec2 qq = vLocal + 0.5;
    vec2 uv = vec2(mix(vUv.x, vUv.z, qq.x), mix(vUv.y, vUv.w, 1.0 - qq.y));
    if (uFlip > 0.5) uv.y = 1.0 - uv.y;
    vec3 img = uHasMap > 0.5 ? texture2D(uMap, uv).rgb : vRing * 0.35;
    vec3 ringCol = sel > 0.5 ? vec3(1.0) : inExp > 0.5 ? vec3(0.33, 0.64, 1.0) : (vState.w > 0.5 ? mix(vRing, vec3(1.0), 0.5) : vRing);
    float inRing = smoothstep(-ring - aa, -ring + aa, d);
    vec3 col = mix(img, ringCol, inRing);
    // бок башни — темнее, вдали — в фон; подсветка поиска приглушает остальное
    col *= mix(0.32, 1.0, pow(vFacing, 0.8));
    if (uHasHi > 0.5) col *= mix(0.18, 1.0, vState.y);
    col = mix(col, uBg, 1.0 - exp(-uFog * uFog * vDepth * vDepth));
    gl_FragColor = vec4(col, 1.0);
    #include <colorspace_fragment>
  }`;

/** sRGB → линейный (цвета модели — в sRGB). */
function toLinear(v) {
  return v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4;
}

export class Tower {
  /**
   * host — рисовальщик графа (Graph2D): его WebGL, страницы и превью.
   * opts: { onSelect(i), onPick(i) → обработан ли щелчок, onOpen(i), onClose(), reduceMotion }
   */
  constructor(host, overlay, opts = {}) {
    this.host = host;
    this.model = host.model;
    this.overlay = overlay;
    this.opts = opts;
    this.reduceMotion = Boolean(opts.reduceMotion);
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color('#0b0d12');
    this.camera = new THREE.PerspectiveCamera(FOV, 1, 0.05, 400);
    this.cards = [];
    this.hi = new Map(); // `${кадр}:${размер}` → { tex, bytes, used }
    this.loading = new Map();
    this.queue = [];
    this.pool = [];
    this.bytes = 0;
    this.frameNo = 0;
    this.s = 0; // место взгляда (дробное, 0 — начало порядка)
    this.goal = 0;
    this.dist = 4.6; // от стены до камеры
    this.distGoal = 4.6;
    this.auto = null;
    this.speed = AUTO_SPEEDS.includes(opts.speed) ? opts.speed : 1;
    this.lastMove = 0; // когда башня последний раз двигалась (превью крупнее — после остановки)
    this.hover = -1;
    this.dirty = true;
    this.listeners = [];
    this.common = { uCam: { value: new THREE.Vector3() }, uBg: { value: new THREE.Color('#0b0d12') }, uFog: { value: 0.02 } };
    this.buildOverlay();
    this.bindPointer();
  }

  // ---- данные ----

  /** Порядок группы: seq — номера кадров модели, sections — разделы (graphlayout.focusSequence). */
  open(seq, sections, { title = '', order = '', at = 0 } = {}) {
    const first = !this.seq; // пересборка (порядок, решения, новые кадры) — приближение то же
    this.seq = seq;
    this.index = new Map(seq.map((i, k) => [i, k]));
    this.T = towerLayout(seq.length, sections);
    this.title = title;
    this.orderName = order;
    this.rebuild();
    this.s = this.goal = Math.max(0, Math.min(seq.length - 1, at));
    if (first) this.dist = this.distGoal = Math.min(4.6 + this.T.R * 0.25, 8);
    this.renderFloors();
    this.planSoon();
    this.invalidate();
  }

  rebuild() {
    for (const mesh of this.cards) {
      this.scene.remove(mesh);
      mesh.geometry.dispose();
      mesh.material.dispose();
    }
    for (const r of this.rings ?? []) { this.scene.remove(r); r.geometry.dispose(); r.material.dispose(); }
    this.cards = [];
    this.rings = [];
    // превью стояли на местах прежнего порядка — заполнить заново
    for (const mesh of this.pool) { mesh.userData.k = -1; mesh.visible = false; }
    this.wanted = new Map();
    this.dirtyHi = true;
    const m = this.model;
    const T = this.T;
    const perPage = m.texture.per_row ** 2;
    const pages = this.host.pages ?? new Map();
    const byPage = new Map();
    this.seq.forEach((i, k) => {
      const c = m.cell[i];
      const p = c >= 0 && pages.has(Math.floor(c / perPage)) ? Math.floor(c / perPage) : -1;
      if (!byPage.has(p)) byPage.set(p, []);
      byPage.get(p).push(k);
    });
    this.meshOf = new Int32Array(this.seq.length);
    this.slotOf = new Int32Array(this.seq.length);
    const cellUv = m.texture.cell / m.texture.page;
    for (const [page, ks] of byPage) {
      const g = this.cardGeometry(ks.length);
      const a = g.attributes;
      ks.forEach((k, j) => {
        const i = this.seq[k];
        const [fw, fh] = fitCell(m.w[i], m.h[i], m.texture.cell);
        const fit = fw >= fh ? [1, fh / fw] : [fw / fh, 1];
        a.aFit.array.set(fit, j * 2);
        a.aCentre.array.set([T.R * Math.sin(T.theta[k]), T.y[k], T.R * Math.cos(T.theta[k])], j * 3);
        a.aTheta.array[j] = T.theta[k];
        if (page >= 0) {
          const local = m.cell[i] - page * perPage;
          const cx = local % m.texture.per_row;
          const cy = Math.floor(local / m.texture.per_row);
          a.aUv.array.set([cx * cellUv, cy * cellUv, cx * cellUv + (fw / m.texture.cell) * cellUv, cy * cellUv + (fh / m.texture.cell) * cellUv], j * 4);
        }
        this.meshOf[k] = this.cards.length;
        this.slotOf[k] = j;
      });
      const mesh = new THREE.Mesh(g, this.cardMaterial(page >= 0 ? pages.get(page) : null, true));
      mesh.frustumCulled = false;
      mesh.userData = { ks, page };
      this.scene.add(mesh);
      this.cards.push(mesh);
    }
    // кольца разделов: тонкая светлая полоса по стене над первым витком раздела
    for (const sec of T.sections) {
      if (!sec.title) continue;
      const ring = new THREE.Mesh(
        new THREE.CylinderGeometry(T.R + 0.01, T.R + 0.01, 0.03, Math.max(48, T.P * 6), 1, true),
        new THREE.MeshBasicMaterial({ color: new THREE.Color('#5aa9ff'), transparent: true, opacity: 0.55, side: THREE.FrontSide, depthWrite: false }),
      );
      ring.position.y = sec.y;
      this.scene.add(ring);
      this.rings.push(ring);
    }
    this.refreshColors();
  }

  cardGeometry(count) {
    const g = new THREE.InstancedBufferGeometry();
    const plane = new THREE.PlaneGeometry(1, 1);
    g.index = plane.index;
    g.setAttribute('position', plane.getAttribute('position'));
    g.instanceCount = count;
    const attr = (size, fill = 0) => new THREE.InstancedBufferAttribute(new Float32Array(count * size).fill(fill), size);
    g.setAttribute('aCentre', attr(3));
    g.setAttribute('aTheta', attr(1));
    g.setAttribute('aUv', attr(4));
    g.setAttribute('aFit', attr(2, 1));
    g.setAttribute('aRing', attr(3));
    g.setAttribute('aState', attr(4, 1));
    return g;
  }

  cardMaterial(map, flip) {
    const mat = new THREE.ShaderMaterial({
      uniforms: {
        ...this.common,
        uMap: { value: map },
        uHasMap: { value: map ? 1 : 0 },
        uFlip: { value: flip ? 1 : 0 },
        uHasHi: { value: 0 },
      },
      vertexShader: CARD_VERTEX,
      fragmentShader: CARD_FRAGMENT,
      side: THREE.FrontSide, // задняя стена смотрит от камеры — не рисуется
    });
    mat.extensions = { derivatives: true };
    return mat;
  }

  /** Страница атласа пришла полной — подменить (как в графе). */
  setPage(page, texture) {
    for (const mesh of this.cards) if (mesh.userData.page === page) mesh.material.uniforms.uMap.value = texture;
    this.invalidate();
  }

  refreshColors() {
    const m = this.model;
    const src = m.colorBy === 'photo' ? m.frames : m.colors;
    for (const mesh of this.cards) {
      const arr = mesh.geometry.attributes.aRing.array;
      mesh.userData.ks.forEach((k, j) => {
        const i = this.seq[k];
        for (let d = 0; d < 3; d++) arr[j * 3 + d] = toLinear(src[i * 3 + d]);
      });
      mesh.geometry.attributes.aRing.needsUpdate = true;
    }
    this.refreshState();
  }

  /** Выделение, подсветка поиска, наведение. */
  refreshState() {
    const m = this.model;
    for (const mesh of this.cards) {
      const st = mesh.geometry.attributes.aState.array;
      mesh.userData.ks.forEach((k, j) => {
        const i = this.seq[k];
        st[j * 4] = 1;
        st[j * 4 + 1] = m.highlight ? m.highlight[i] : 1;
        st[j * 4 + 2] = m.selected[i] + (m.exported?.[i] ? 2 : 0);
        st[j * 4 + 3] = k === this.hover ? 1 : 0;
      });
      mesh.geometry.attributes.aState.needsUpdate = true;
      mesh.material.uniforms.uHasHi.value = m.highlight ? 1 : 0;
    }
    for (const mesh of this.pool) if (mesh.visible) this.fillHi(mesh, mesh.userData.k);
    this.invalidate();
  }

  // ---- превью своего размера ----

  /** План превью — не чаще раза в 100 мс (и во время проезда: движение не кончается). */
  /** Башня в движении: проезд, плавный переход или шаг меньше SETTLE_MS назад. */
  isMoving() {
    return Boolean(this.auto && !this.auto.pause) || Math.abs(this.goal - this.s) > 0.02 || performance.now() - this.lastMove < SETTLE_MS;
  }

  planSoon() {
    if (this.planTimer) return;
    this.planTimer = setTimeout(() => { this.planTimer = null; if (!this.closed) this.plan(); }, 100);
  }

  /** Какие кадры на экране крупнее миниатюры и какой размер им нужен. */
  plan() {
    if (!this.seq?.length) return;
    const m = this.model;
    const T = this.T;
    this.updateCamera();
    const near = [];
    const span = T.P * 4;
    const k0 = Math.max(0, Math.floor(this.s - span));
    const k1 = Math.min(this.seq.length - 1, Math.ceil(this.s + span));
    const v = new THREE.Vector3();
    const camPos = this.camera.position;
    const pxPerUnit = this.host.height / (2 * Math.tan((FOV * Math.PI) / 360));
    // движется (проезд, листание) — превью не крупнее MOVING_TIER и только у середины экрана:
    // за каждым шагом не тянутся 1920-пиксельные снимки, которые через миг уже не нужны
    const moving = this.isMoving();
    for (let k = k0; k <= k1; k++) {
      const th = T.theta[k];
      v.set(T.R * Math.sin(th), T.y[k], T.R * Math.cos(th));
      const facing = Math.sin(th) * (camPos.x - v.x) + Math.cos(th) * (camPos.z - v.z);
      if (facing <= 0) continue;
      const depth = v.distanceTo(camPos);
      v.project(this.camera);
      if (Math.abs(v.x) > 1.15 || Math.abs(v.y) > 1.15 || v.z > 1) continue;
      const need = (pxPerUnit / depth) * this.host.dpr; // длинная сторона снимка, пиксели
      if (need < m.texture.cell * 1.1) continue;
      const d = Math.hypot(v.x, v.y);
      if (moving && d > 0.45) continue;
      let tier = TIERS.find((t) => t >= need) ?? TIERS[TIERS.length - 1];
      if (moving) tier = Math.min(tier, MOVING_TIER);
      near.push({ k, tier, need, d });
    }
    near.sort((a, b) => b.need - a.need || a.d - b.d);
    this.wanted = new Map(near.slice(0, MAX_HI).map((it) => [it.k, it.tier]));
    const keep = new Set();
    this.queue = [];
    for (const it of near.slice(0, MAX_HI)) {
      const key = `${this.seq[it.k]}:${it.tier}`;
      keep.add(key);
      if (!this.hi.has(key) && !this.loading.has(key) && !this.borrow(this.seq[it.k], it.tier)) this.queue.push(it);
    }
    for (const [key, ctl] of this.loading) if (!keep.has(key)) { ctl.abort(); this.loading.delete(key); }
    this.pump();
    this.dirtyHi = true;
    this.invalidate();
  }

  /** Готовое превью графа того же размера или крупнее (тот же WebGL — та же текстура). */
  borrow(i, tier) {
    const e = this.host.tiles?.best(i, tier);
    return e && e.tier >= tier ? e : null;
  }

  pump() {
    while (this.loading.size < PARALLEL && this.queue.length) {
      const it = this.queue.shift();
      const i = this.seq[it.k];
      const key = `${i}:${it.tier}`;
      if (this.hi.has(key) || this.loading.has(key)) continue;
      const ctl = new AbortController();
      this.loading.set(key, ctl);
      fetch(`/api/v1/photos/${encodeURIComponent(this.model.ids[i])}/preview?max=${it.tier}`, { signal: ctl.signal })
        .then((r) => (r.ok ? r.blob() : Promise.reject(new Error(String(r.status)))))
        .then((blob) => createImageBitmap(blob))
        .then((bitmap) => {
          if (ctl.signal.aborted || this.closed) { bitmap.close?.(); return; }
          const tex = new THREE.Texture(bitmap);
          tex.colorSpace = THREE.SRGBColorSpace;
          tex.flipY = false;
          tex.generateMipmaps = true;
          tex.minFilter = THREE.LinearMipmapLinearFilter;
          tex.magFilter = THREE.LinearFilter;
          tex.anisotropy = this.host.renderer.capabilities.getMaxAnisotropy();
          tex.needsUpdate = true;
          const bytes = Math.round(bitmap.width * bitmap.height * 4 * 1.34);
          this.hi.set(key, { tex, bytes, used: this.frameNo, tier: it.tier });
          this.bytes += bytes;
          this.evict();
          this.dirtyHi = true;
          this.invalidate();
        })
        .catch(() => { /* нет превью или отменено — остаётся миниатюра */ })
        .finally(() => {
          if (this.loading.get(key) === ctl) this.loading.delete(key);
          this.pump();
        });
    }
  }

  bestHi(i, tier) {
    let above = null;
    let below = null;
    for (const t of TIERS) {
      const e = this.hi.get(`${i}:${t}`);
      if (!e) continue;
      if (t >= tier && !above) above = e;
      if (t < tier) below = e;
    }
    const own = above ?? below;
    const lent = this.borrow(i, tier);
    if (lent && (!own || own.tier < tier)) return lent;
    return own ?? this.host.tiles?.best(i, tier) ?? null;
  }

  evict() {
    if (this.bytes <= BUDGET) return;
    const shown = new Set(this.pool.filter((x) => x.visible).map((x) => x.userData.tex));
    const items = [...this.hi.entries()].filter(([, e]) => !shown.has(e.tex)).sort((a, b) => a[1].used - b[1].used);
    for (const [key, e] of items) {
      if (this.bytes <= BUDGET * 0.85) break;
      e.tex.dispose();
      e.tex.image?.close?.();
      this.hi.delete(key);
      this.bytes -= e.bytes;
    }
  }

  /** Сетки превью для нужных кадров (поверх миниатюр, на том же месте). */
  syncHi() {
    if (!this.dirtyHi) return;
    this.dirtyHi = false;
    const shown = [];
    for (const [k, tier] of this.wanted ?? []) {
      const e = this.bestHi(this.seq[k], tier);
      if (e) { e.used = this.frameNo; shown.push([k, e]); }
    }
    while (this.pool.length < shown.length) {
      const mesh = new THREE.Mesh(this.cardGeometry(1), this.cardMaterial(null, false));
      mesh.material.uniforms.uHasMap.value = 1;
      mesh.frustumCulled = false;
      mesh.renderOrder = 2;
      mesh.material.polygonOffset = true;
      mesh.material.polygonOffsetFactor = -1;
      mesh.material.polygonOffsetUnits = -4;
      this.scene.add(mesh);
      this.pool.push(mesh);
    }
    this.pool.forEach((mesh, j) => {
      const it = shown[j];
      mesh.visible = Boolean(it);
      if (!it) return;
      const [k, e] = it;
      if (mesh.userData.k === k && mesh.userData.tex === e.tex) return;
      mesh.userData.k = k;
      mesh.userData.tex = e.tex;
      mesh.material.uniforms.uMap.value = e.tex;
      this.fillHi(mesh, k);
    });
  }

  fillHi(mesh, k) {
    const src = this.cards[this.meshOf[k]]?.geometry.attributes;
    if (!src) return;
    const j = this.slotOf[k];
    const a = mesh.geometry.attributes;
    for (const name of ['aCentre', 'aTheta', 'aFit', 'aRing', 'aState']) {
      const size = a[name].itemSize;
      for (let d = 0; d < size; d++) a[name].array[d] = src[name].array[j * size + d];
      a[name].needsUpdate = true;
    }
    a.aUv.array.set([0, 0, 1, 1]);
    a.aUv.needsUpdate = true;
    mesh.material.uniforms.uHasHi.value = this.model.highlight ? 1 : 0;
  }

  // ---- взгляд ----

  /** Камера: снаружи башни против места s, на расстоянии dist от стены, смотрит на ось. */
  updateCamera() {
    const T = this.T;
    const [th, y] = towerAt(T, this.s);
    const r = T.R + this.dist;
    // наверху и внизу не уходить в пустоту: край башни — у края экрана
    const half = Math.tan((FOV * Math.PI) / 360) * this.dist;
    const top = 0.5 + (T.sections[0]?.title ? TOWER_GAP : 0.2);
    const bottom = -T.height;
    let yc = y;
    if (T.height + top < 2 * half * 0.9) yc = (top + bottom) / 2;
    else yc = Math.max(bottom + half * 0.85, Math.min(top - half * 0.85, y));
    this.camera.position.set(r * Math.sin(th), yc + this.dist * 0.08, r * Math.cos(th));
    this.camera.lookAt(0, yc, 0);
    this.camera.aspect = this.host.width / this.host.height;
    this.camera.updateProjectionMatrix();
    this.common.uCam.value.copy(this.camera.position);
    this.common.uFog.value = 0.9 / (T.R * 2 + this.dist * 2.2);
  }

  /** Плавно к месту k (кадр перед глазами). */
  go(k, { instant = false } = {}) {
    this.goal = Math.max(0, Math.min(this.seq.length - 1, k));
    if (instant || this.reduceMotion) this.s = this.goal;
    this.moved();
    this.invalidate();
  }

  /** Сдвинулись: план превью сейчас (мелкие) и после остановки (своего размера). */
  moved() {
    this.lastMove = performance.now();
    this.planSoon();
    this.settleSoon();
  }

  /** Через SETTLE_MS без движения — план своего размера и onSettle; ещё движется — цикл кадров
   * вызовет снова, когда встанет. */
  settleSoon() {
    clearTimeout(this.settleTimer);
    this.settleTimer = setTimeout(() => {
      if (this.closed || this.isMoving()) return;
      this.plan();
      this.opts.onSettle?.();
    }, SETTLE_MS + 40);
  }

  /** Кадр модели — перед глазами (выбран в другом месте: поиск, панель). */
  focusOn(i) {
    const k = this.index?.get(i);
    if (k !== undefined) this.go(k);
  }

  step(delta) {
    const sel = this.model.selectedIndices();
    const at = sel.length === 1 ? this.index.get(sel[0]) : undefined;
    const k = Math.max(0, Math.min(this.seq.length - 1, at === undefined ? Math.round(this.goal) : at + delta));
    this.opts.onSelect?.(this.seq[k]);
    this.go(k);
  }

  zoom(factor) {
    this.distGoal = Math.max(NEAR, Math.min(this.T.R * 2.5 + 10, this.distGoal * factor));
    if (this.reduceMotion) this.dist = this.distGoal;
    this.planSoon();
    this.invalidate();
  }

  toggleAuto() {
    if (this.auto) { this.auto = null; this.renderFloors(); this.moved(); return; }
    this.auto = { last: performance.now(), pause: 0 };
    this.renderFloors();
    this.invalidate();
  }

  /** Скорость проезда: шаг по AUTO_SPEEDS (+1 — быстрее, −1 — медленнее). */
  setSpeed(step) {
    const k = AUTO_SPEEDS.indexOf(this.speed);
    this.speed = AUTO_SPEEDS[Math.max(0, Math.min(AUTO_SPEEDS.length - 1, (k < 0 ? 2 : k) + step))];
    this.opts.onSpeed?.(this.speed);
    this.renderFloors();
  }

  // ---- ввод ----

  bindPointer() {
    const canvas = this.host.canvas;
    const pointers = new Map();
    let drag = null;
    let pinch = null;
    const on = (type, fn, opts) => { canvas.addEventListener(type, fn, opts); this.listeners.push(() => canvas.removeEventListener(type, fn, opts)); };
    on('pointerdown', (e) => {
      if (!this.active) return;
      pointers.set(e.pointerId, [e.clientX, e.clientY]);
      canvas.setPointerCapture(e.pointerId);
      if (pointers.size === 1) drag = { x: e.clientX, y: e.clientY, s: this.goal, moved: 0 };
      if (pointers.size === 2) {
        const [a, b] = [...pointers.values()];
        pinch = { d: Math.hypot(a[0] - b[0], a[1] - b[1]), dist: this.distGoal };
        drag = null;
      }
    });
    on('pointermove', (e) => {
      if (!this.active) return;
      if (!pointers.has(e.pointerId)) { this.hoverAt(e); return; }
      pointers.set(e.pointerId, [e.clientX, e.clientY]);
      if (pinch && pointers.size === 2) {
        const [a, b] = [...pointers.values()];
        this.distGoal = pinch.dist;
        this.zoom(pinch.d / Math.max(1, Math.hypot(a[0] - b[0], a[1] - b[1])));
        return;
      }
      if (!drag) return;
      const dx = e.clientX - drag.x;
      const dy = e.clientY - drag.y;
      drag.moved = Math.max(drag.moved, Math.hypot(dx, dy));
      // по витку — шаг карточки на экране; между этажами — виток (P кадров) на высоту этажа
      const unit = this.host.height / (2 * Math.tan((FOV * Math.PI) / 360) * this.dist);
      const along = -dx / (unit * PITCH);
      const floors = dy / (unit * RISE);
      this.auto = null;
      this.go(drag.s + along + floors * this.T.P, { instant: true });
    });
    const up = (e) => {
      if (!this.active) return;
      const was = drag;
      pointers.delete(e.pointerId);
      if (pointers.size < 2) pinch = null;
      if (!pointers.size) drag = null;
      if (was && was.moved < 5 && e.type === 'pointerup') {
        const k = this.pick(e);
        if (k >= 0) {
          // щелчок: onPick (отбор в выборку) — или выбор кадра
          if (!this.opts.onPick?.(this.seq[k])) this.opts.onSelect?.(this.seq[k]);
          this.go(k);
        }
      }
    };
    on('pointerup', up);
    on('pointercancel', up);
    on('dblclick', (e) => {
      if (!this.active) return;
      const k = this.pick(e);
      if (k >= 0) this.opts.onOpen?.(this.seq[k]);
    });
    on('wheel', (e) => {
      if (!this.active) return;
      e.preventDefault();
      const unit = e.deltaMode === 1 ? 33 : e.deltaMode === 2 ? this.host.height : 1;
      const delta = Math.max(-300, Math.min(300, e.deltaY * unit));
      if (e.ctrlKey || e.metaKey) { this.zoom(Math.exp(delta * 0.002)); return; }
      this.auto = null;
      // шаг колеса — кадр вблизи, больше — издалека (видно больше кадров)
      const per = Math.max(0.6, this.dist / 2.2);
      this.go(this.goal + (delta / 100) * per);
    }, { passive: false });
    on('pointerleave', () => { if (this.active && this.hover >= 0) { this.hover = -1; this.refreshState(); } });
  }

  hoverAt(e) {
    const k = this.pick(e);
    this.host.canvas.style.cursor = k >= 0 ? 'pointer' : 'grab';
    if (k !== this.hover) { this.hover = k; this.refreshState(); }
  }

  /** Середина карточки k на экране (координаты окна) — для проверок и подсказок. */
  screenOf(k) {
    const T = this.T;
    this.updateCamera();
    const v = new THREE.Vector3(T.R * Math.sin(T.theta[k]), T.y[k], T.R * Math.cos(T.theta[k])).project(this.camera);
    const rect = this.host.canvas.getBoundingClientRect();
    return [rect.left + ((v.x + 1) / 2) * rect.width, rect.top + ((1 - v.y) / 2) * rect.height];
  }

  /** Кадр под точкой экрана: луч камеры и плоскости ближних карточек, ближайшее попадание. */
  pick(e) {
    if (!this.seq?.length) return -1;
    const rect = this.host.canvas.getBoundingClientRect();
    const ndc = new THREE.Vector2(((e.clientX - rect.left) / rect.width) * 2 - 1, -((e.clientY - rect.top) / rect.height) * 2 + 1);
    this.updateCamera();
    const ray = new THREE.Raycaster();
    ray.setFromCamera(ndc, this.camera);
    const o = ray.ray.origin;
    const d = ray.ray.direction;
    const T = this.T;
    const m = this.model;
    let best = -1;
    let bt = Infinity;
    const span = T.P * 4;
    for (let k = Math.max(0, Math.floor(this.s - span)); k <= Math.min(this.seq.length - 1, Math.ceil(this.s + span)); k++) {
      const th = T.theta[k];
      const n = [Math.sin(th), 0, Math.cos(th)];
      const c = [T.R * n[0], T.y[k], T.R * n[2]];
      const den = d.x * n[0] + d.z * n[2];
      if (den >= -1e-6) continue; // карточка смотрит от луча
      const t = ((c[0] - o.x) * n[0] + (c[2] - o.z) * n[2]) / den;
      if (t <= 0 || t >= bt) continue;
      const px = o.x + d.x * t - c[0];
      const py = o.y + d.y * t - c[1];
      const pz = o.z + d.z * t - c[2];
      const x = px * Math.cos(th) - pz * Math.sin(th);
      const i = this.seq[k];
      const [fw, fh] = fitCell(m.w[i], m.h[i], m.texture.cell);
      const fit = fw >= fh ? [1, fh / fw] : [fw / fh, 1];
      if (Math.abs(x) <= fit[0] / 2 && Math.abs(py) <= fit[1] / 2) { best = k; bt = t; }
    }
    return best;
  }

  // ---- поверх: подписи разделов, этажи, кнопки ----

  buildOverlay() {
    this.overlay.innerHTML = `
      <div class="tower-head"><b class="tower-title"></b><span class="muted tower-pos"></span>
        <button type="button" class="btn" data-tower="auto" title="${t('Проезд по порядку (пробел)')}">▶ ${t('проезд')}</button>
        <span class="tower-speed" role="group" aria-label="${t('Скорость проезда')}">
          <button type="button" class="btn" data-tower="slower" title="${t('Медленнее ([)')}">−</button><output class="tower-speed-value" title="${t('Скорость проезда: кадров в секунду')}"></output><button type="button" class="btn" data-tower="faster" title="${t('Быстрее (])')}">+</button>
        </span>
        <button type="button" class="btn" data-tower="close" title="${t('Выйти из башни (Esc)')}">✕</button></div>
      <div class="tower-labels"></div>
      <nav class="tower-floors" aria-label="${t('Разделы башни: щелчок — перейти')}">
        <div class="tower-track" role="slider" tabindex="-1" aria-label="${t('Место в башне: тянуть или щёлкнуть')}" aria-valuemin="1"><span class="tower-ticks"></span><i></i><b class="tower-tip" hidden></b></div><ol></ol></nav>
      <p class="tower-hint muted">${t('колесо, ↑ ↓ — по порядку · перетаскивание — по витку и этажам · Ctrl + колесо — ближе · ← → — соседний кадр · двойной щелчок — открыть')}</p>`;
    this.overlay.querySelector('[data-tower=close]').addEventListener('click', () => this.opts.onClose?.());
    this.overlay.querySelector('[data-tower=auto]').addEventListener('click', () => this.toggleAuto());
    this.overlay.querySelector('[data-tower=slower]').addEventListener('click', () => this.setSpeed(-1));
    this.overlay.querySelector('[data-tower=faster]').addEventListener('click', () => this.setSpeed(1));
    this.bindTrack(this.overlay.querySelector('.tower-track'));
    this.overlay.querySelector('.tower-floors ol').addEventListener('click', (e) => {
      const li = e.target.closest('[data-start]');
      if (!li) return;
      this.auto = null;
      this.go(Number(li.dataset.start));
    });
  }

  /** Ползунок места: щелчок — туда, перетаскивание — следом (кадр и раздел — в подсказке),
   * колесо над ним — по кадру. */
  bindTrack(track) {
    const tip = track.querySelector('.tower-tip');
    const at = (e) => {
      const r = track.getBoundingClientRect();
      const f = Math.max(0, Math.min(1, (e.clientY - r.top) / Math.max(1, r.height)));
      return Math.round(f * Math.max(0, this.seq.length - 1));
    };
    const show = (k, e) => {
      const sec = this.T.sections.find((x) => k >= x.start && k < x.end);
      tip.hidden = false;
      tip.textContent = `${t('{n} из {total}', { n: k + 1, total: this.seq.length })}${sec?.title ? ` · ${sec.title}` : ''}`;
      tip.style.top = `${e.clientY - track.getBoundingClientRect().top}px`;
    };
    let dragging = false;
    track.addEventListener('pointerdown', (e) => {
      if (!this.seq?.length || e.button !== 0) return;
      e.preventDefault();
      e.stopPropagation();
      dragging = true;
      try { track.setPointerCapture(e.pointerId); } catch { /* указатель уже отпущен */ }
      track.classList.add('dragging');
      this.auto = null;
      const k = at(e);
      show(k, e);
      this.go(k, { instant: true });
      this.renderFloors();
    });
    track.addEventListener('pointermove', (e) => {
      if (!this.seq?.length) return;
      const k = at(e);
      if (dragging) this.go(k, { instant: true });
      show(k, e);
    });
    const end = (e) => {
      if (dragging) {
        dragging = false;
        track.classList.remove('dragging');
        try { track.releasePointerCapture(e.pointerId); } catch { /* уже отпущен */ }
        this.opts.onScrub?.(this.seq[Math.round(this.goal)]);
      }
    };
    track.addEventListener('pointerup', end);
    track.addEventListener('pointercancel', end);
    track.addEventListener('pointerleave', () => { if (!dragging) tip.hidden = true; });
    track.addEventListener('wheel', (e) => {
      e.preventDefault();
      e.stopPropagation();
      this.go(this.goal + Math.sign(e.deltaY));
    }, { passive: false });
  }

  renderFloors() {
    if (!this.T) return;
    const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[c]);
    this.overlay.querySelector('.tower-title').textContent = this.title;
    const list = this.overlay.querySelector('.tower-floors ol');
    list.innerHTML = this.T.sections.map((s) => `<li data-start="${s.start}"><span>${esc(s.title || t('все кадры'))}</span> <span class="muted">${s.end - s.start}</span></li>`).join('');
    this.overlay.querySelector('[data-tower=auto]').textContent = this.auto ? `❚❚ ${t('пауза')}` : `▶ ${t('проезд')}`;
    const speed = this.overlay.querySelector('.tower-speed-value');
    speed.textContent = `×${this.speed.toLocaleString(locale)}`;
    speed.title = t('Скорость проезда: {n} кадра в секунду', { n: (+(AUTO_SPEED * this.speed).toFixed(2)).toLocaleString(locale) });
    this.overlay.querySelector('[data-tower=slower]').disabled = this.speed <= AUTO_SPEEDS[0];
    this.overlay.querySelector('[data-tower=faster]').disabled = this.speed >= AUTO_SPEEDS[AUTO_SPEEDS.length - 1];
    // отметки разделов на ползунке
    const n = Math.max(1, this.seq.length - 1);
    const track = this.overlay.querySelector('.tower-track');
    track.setAttribute('aria-valuemax', String(this.seq.length));
    this.overlay.querySelector('.tower-ticks').innerHTML = this.T.sections.slice(1).map((sec) => `<s style="top:${(100 * sec.start) / n}%"></s>`).join('');
    this.overlay.querySelector('[data-tower=auto]').setAttribute('aria-pressed', this.auto ? 'true' : 'false');
    // подписи колец — по одной на раздел (место — каждый кадр, см. labels())
    this.overlay.querySelector('.tower-labels').innerHTML = this.T.sections.map((s, k) => (s.title ? `<div class="tower-label" data-sec="${k}" hidden>${esc(s.title)} <span class="muted">${s.end - s.start}</span></div>` : '')).join('');
  }

  /** Подписи колец — у их ближней к камере точки; ход по башне — на этажах. */
  labels() {
    const T = this.T;
    const cam = this.camera.position;
    const th = Math.atan2(cam.x, cam.z);
    const v = new THREE.Vector3();
    for (const el of this.overlay.querySelectorAll('.tower-label')) {
      const sec = T.sections[Number(el.dataset.sec)];
      v.set((T.R + 0.05) * Math.sin(th), sec.y + 0.04, (T.R + 0.05) * Math.cos(th)).project(this.camera);
      const on = v.z < 1 && Math.abs(v.x) < 1 && v.y > -1 && v.y < 1.05;
      el.hidden = !on;
      if (on) el.style.transform = `translate(${Math.round(((v.x + 1) / 2) * this.host.width)}px, ${Math.round(((1 - v.y) / 2) * this.host.height)}px) translate(-50%, -100%)`;
    }
    const n = this.seq.length;
    const k = Math.round(this.s);
    const sec = T.sections.findIndex((x) => k >= x.start && k < x.end);
    this.overlay.querySelector('.tower-pos').textContent = n ? ` · ${t('{n} из {total}', { n: k + 1, total: n })}${this.orderName ? ` · ${this.orderName}` : ''}` : '';
    this.overlay.querySelector('.tower-track i').style.top = `${n > 1 ? (100 * k) / (n - 1) : 0}%`;
    this.overlay.querySelector('.tower-track').setAttribute('aria-valuenow', String(k + 1));
    this.overlay.querySelectorAll('.tower-floors li').forEach((li, j) => li.classList.toggle('here', j === sec));
  }

  // ---- кадр ----

  get active() { return Boolean(this.seq) && !this.closed; }

  invalidate() {
    this.dirty = true;
    this.host.invalidate();
  }

  resize() { this.planSoon(); this.invalidate(); }

  /** Кадр отрисовки — вызывает цикл графа, пока башня открыта. */
  frame(now) {
    if (!this.seq) return;
    this.frameNo++;
    let moving = false;
    if (this.auto) {
      const dt = Math.min(0.1, (now - this.auto.last) / 1000);
      this.auto.last = now;
      if (this.auto.pause > 0) this.auto.pause -= dt * 1000;
      else {
        const before = Math.floor(this.goal);
        this.goal = Math.min(this.seq.length - 1, this.goal + (this.reduceMotion ? 0 : AUTO_SPEED * this.speed * dt));
        if (this.reduceMotion && now - (this.auto.stepAt ?? 0) > 2200 / this.speed) { this.goal = Math.min(this.seq.length - 1, Math.floor(this.goal) + 1); this.auto.stepAt = now; }
        const k = Math.floor(this.goal);
        if (k !== before && this.T.sections.some((x) => x.start === k && k > 0)) this.auto.pause = AUTO_PAUSE;
        if (this.goal >= this.seq.length - 1) { this.auto = null; this.renderFloors(); }
        moving = true; // пауза у раздела — стоит: превью своего размера успевают прийти
      }
    }
    const ds = this.goal - this.s;
    if (Math.abs(ds) > 1e-3) { this.s += this.reduceMotion ? ds : ds * 0.18; moving = true; } else this.s = this.goal;
    const dd = this.distGoal - this.dist;
    if (Math.abs(dd) > 1e-3) { this.dist += this.reduceMotion ? dd : dd * 0.25; moving = true; } else this.dist = this.distGoal;
    if (moving) {
      this.lastMove = performance.now();
      this.planSoon();
      this.wasMoving = true;
    } else if (this.wasMoving) {
      this.wasMoving = false;
      this.settleSoon(); // встала — превью своего размера и чёткий снимок в панели
    }
    if (!this.dirty && !moving) return;
    this.dirty = moving;
    this.updateCamera();
    this.syncHi();
    this.host.renderer.render(this.scene, this.camera);
    this.labels();
  }

  close() {
    this.closed = true;
    clearTimeout(this.planTimer);
    clearTimeout(this.settleTimer);
    for (const off of this.listeners) off();
    for (const [, ctl] of this.loading) ctl.abort();
    this.loading.clear();
    for (const e of this.hi.values()) { e.tex.dispose(); e.tex.image?.close?.(); }
    this.hi.clear();
    for (const mesh of [...this.cards, ...this.pool, ...(this.rings ?? [])]) {
      mesh.geometry.dispose();
      mesh.material.dispose();
    }
    this.host.canvas.style.cursor = '';
    this.overlay.replaceChildren();
  }
}
