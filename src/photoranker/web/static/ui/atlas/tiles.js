// Превью кадров для графа Атласа (docs/ATLAS.md, раздел 5): кадр, который на экране крупнее
// своей миниатюры в странице атласа (64 px), рисуется превью своего размера — 128, 256, 640
// или 1280 px по длинной стороне, — а не растянутой миниатюрой. Очередь — крупные и ближние к
// середине экрана первыми, не больше 6 запросов разом; ушедшие с экрана отменяются; память
// видеокарты — с пределом, давние вытесняются. Пока превью в пути — видна миниатюра атласа.
import * as THREE from 'three';

const TIERS = [128, 256, 640, 1280];
const PARALLEL = 6;
const BUDGET = 320 * 2 ** 20; // байт текстур (с мип-картами)
const MAX_SHOWN = 420; // больше крупных кадров на экране не бывает (клетка ≥ 70 px)

export class TileStore {
  constructor(renderer) {
    this.r = renderer;
    this.cache = new Map(); // `${photo}:${tier}` → { tex, bytes, used }
    this.loading = new Map(); // ключ → AbortController
    this.queue = [];
    this.wanted = new Map(); // кадр → нужный размер
    this.shown = [];
    this.pool = [];
    this.bytes = 0;
    this.frameNo = 0;
    this.timer = null;
    this.maxAniso = renderer.renderer.capabilities.getMaxAnisotropy();
  }

  /** Раскладка пересобрана: места кадров другие — сетки превью заполнить заново. */
  invalidate() {
    for (const mesh of this.pool) mesh.userData.photo = -1;
    this.dirtyMeshes = true;
    this.viewChanged();
  }

  /** Вид сдвинулся: план — после короткой паузы (во время быстрого масштаба не дёргать сеть). */
  viewChanged() {
    clearTimeout(this.timer);
    this.timer = setTimeout(() => this.plan(), 90);
  }

  /** Какие кадры видны крупнее миниатюры и какой размер им нужен. */
  plan() {
    const r = this.r;
    const m = r.model;
    if (!r.layout) return;
    const cellPx = r.view.scale;
    const atlas = m.texture.cell;
    this.wanted.clear();
    if (cellPx * r.dpr < atlas * 1.1 * 0.5) { this.retire(); this.dirtyMeshes = true; r.invalidate(); return; }
    const size = r.sizeFactors();
    const pos = r.to;
    const [x0, y0] = r.unproject(-cellPx, -cellPx);
    const [x1, y1] = r.unproject(r.width + cellPx, r.height + cellPx);
    const list = [];
    for (let i = 0; i < m.n; i++) {
      const x = pos[i * 2];
      if (Number.isNaN(r.layout.pos[i * 2]) || !m.visible[i]) continue;
      const y = pos[i * 2 + 1];
      if (x < x0 || x > x1 || y < y0 || y > y1) continue;
      const need = cellPx * size[i] * 0.92 * r.dpr; // длинная сторона снимка, пиксели экрана
      if (need < atlas * 1.1) continue;
      const tier = TIERS.find((t) => t >= need) ?? TIERS[TIERS.length - 1];
      const [sx, sy] = r.toScreen(x, y);
      list.push({ i, tier, need, d: Math.hypot(sx - r.width / 2, sy - r.height / 2) });
    }
    list.sort((a, b) => b.need - a.need || a.d - b.d);
    for (const it of list.slice(0, MAX_SHOWN)) this.wanted.set(it.i, it.tier);
    // запросы: нужные по порядку; ненужные — отменить
    const keep = new Set();
    this.queue = [];
    for (const it of list.slice(0, MAX_SHOWN)) {
      const key = `${it.i}:${it.tier}`;
      keep.add(key);
      if (!this.cache.has(key) && !this.loading.has(key)) this.queue.push(it);
    }
    for (const [key, ctl] of this.loading) if (!keep.has(key)) { ctl.abort(); this.loading.delete(key); }
    this.pump();
    this.dirtyMeshes = true;
    r.invalidate();
  }

  pump() {
    while (this.loading.size < PARALLEL && this.queue.length) {
      const it = this.queue.shift();
      const key = `${it.i}:${it.tier}`;
      if (this.cache.has(key) || this.loading.has(key)) continue;
      const ctl = new AbortController();
      this.loading.set(key, ctl);
      const id = this.r.model.ids[it.i];
      fetch(`/api/v1/photos/${encodeURIComponent(id)}/preview?max=${it.tier}`, { signal: ctl.signal })
        .then((res) => (res.ok ? res.blob() : Promise.reject(new Error(String(res.status)))))
        .then((blob) => createImageBitmap(blob))
        .then((bitmap) => {
          if (ctl.signal.aborted) { bitmap.close?.(); return; }
          const tex = new THREE.Texture(bitmap);
          tex.colorSpace = THREE.SRGBColorSpace;
          tex.flipY = false; // ImageBitmap не переворачивается при загрузке — шейдер берёт как есть
          tex.generateMipmaps = true;
          tex.minFilter = THREE.LinearMipmapLinearFilter;
          tex.magFilter = THREE.LinearFilter;
          tex.anisotropy = this.maxAniso;
          tex.needsUpdate = true;
          const bytes = Math.round(bitmap.width * bitmap.height * 4 * 1.34);
          this.cache.set(key, { tex, bytes, used: this.frameNo, photo: it.i, tier: it.tier });
          this.bytes += bytes;
          this.evict();
          this.dirtyMeshes = true;
          this.r.invalidate();
        })
        .catch(() => { /* нет превью или отменено — остаётся миниатюра атласа */ })
        .finally(() => {
          if (this.loading.get(key) === ctl) this.loading.delete(key);
          this.pump();
        });
    }
  }

  /** Лучшее готовое превью кадра: наименьшее не меньше нужного, иначе наибольшее из готовых. */
  best(i, tier) {
    let above = null;
    let below = null;
    for (const t of TIERS) {
      const e = this.cache.get(`${i}:${t}`);
      if (!e) continue;
      if (t >= tier && !above) above = e;
      if (t < tier) below = e;
    }
    return above ?? below;
  }

  evict() {
    if (this.bytes <= BUDGET) return;
    const shown = new Set(this.shown.map((e) => e));
    const items = [...this.cache.entries()].filter(([, e]) => !shown.has(e)).sort((a, b) => a[1].used - b[1].used);
    for (const [key, e] of items) {
      if (this.bytes <= BUDGET * 0.85) break;
      e.tex.dispose();
      e.tex.image?.close?.();
      this.cache.delete(key);
      this.bytes -= e.bytes;
    }
  }

  retire() {
    for (const [, ctl] of this.loading) ctl.abort();
    this.loading.clear();
    this.queue = [];
  }

  /** Перед кадром: сетки превью для видимых крупных кадров (пока раскладка не перетекает). */
  frame() {
    this.frameNo++;
    if (!this.dirtyMeshes) return;
    this.dirtyMeshes = false;
    const r = this.r;
    const shown = [];
    if (r.morph.value >= 1) {
      for (const [i, tier] of this.wanted) {
        const e = this.best(i, tier);
        if (e) { e.used = this.frameNo; shown.push([i, e]); }
      }
    }
    while (this.pool.length < shown.length) this.pool.push(this.makeMesh());
    this.shown = shown.map(([, e]) => e);
    this.pool.forEach((mesh, k) => {
      const it = shown[k];
      mesh.visible = Boolean(it);
      if (!it) { mesh.userData.photo = -1; return; }
      const [i, e] = it;
      // атрибуты — только когда сменился кадр (вид двигается — двигается лишь uView)
      if (mesh.userData.photo === i && mesh.userData.tex === e.tex) return;
      mesh.userData.photo = i;
      mesh.userData.tex = e.tex;
      mesh.material.uniforms.uMap.value = e.tex;
      this.fill(mesh, i);
    });
  }

  /** Цвет, рамка, выделение изменились — те же превью, новые свойства. */
  refresh() {
    for (const mesh of this.pool) if (mesh.visible) this.fill(mesh, mesh.userData.photo);
    for (const mesh of this.pool) mesh.material.uniforms.uRingPx.value = this.r.model.colorBy === 'photo' ? 1.25 : 3;
  }

  makeMesh() {
    const g = new THREE.InstancedBufferGeometry();
    const plane = new THREE.PlaneGeometry(1, 1);
    g.index = plane.index;
    g.setAttribute('position', plane.getAttribute('position'));
    g.instanceCount = 1;
    const one = (size, v) => new THREE.InstancedBufferAttribute(new Float32Array(v ?? new Array(size).fill(0)), size);
    g.setAttribute('aUv', one(4, [0, 0, 1, 1]));
    g.setAttribute('aFit', one(2, [1, 1]));
    g.setAttribute('aFrom', one(2));
    g.setAttribute('aTo', one(2));
    g.setAttribute('aColor', one(3));
    g.setAttribute('aRing', one(3));
    g.setAttribute('aState', one(4, [1, 1, 0, 1]));
    g.setAttribute('aDim', one(1, [1]));
    const mat = this.r.photoMaterial(null, false);
    mat.uniforms.uHasMap.value = 1;
    mat.uniforms.uDot.value = 0; // превью — только когда кадр крупный: точкой не рисуется
    const mesh = new THREE.Mesh(g, mat);
    mesh.frustumCulled = false;
    mesh.renderOrder = 3;
    this.r.scene.add(mesh);
    return mesh;
  }

  fill(mesh, i) {
    const r = this.r;
    const m = r.model;
    const a = mesh.geometry.attributes;
    const card = r.cards[r.meshOf[i]];
    if (!card) { mesh.visible = false; return; }
    const j = r.slotOf[i];
    const src = card.geometry.attributes;
    for (const name of ['aFit', 'aColor', 'aRing', 'aState', 'aDim']) {
      const size = a[name].itemSize;
      for (let d = 0; d < size; d++) a[name].array[d] = src[name].array[j * size + d];
      a[name].needsUpdate = true;
    }
    a.aFrom.array[0] = a.aTo.array[0] = r.to[i * 2];
    a.aFrom.array[1] = a.aTo.array[1] = r.to[i * 2 + 1];
    a.aFrom.needsUpdate = true;
    a.aTo.needsUpdate = true;
    mesh.material.uniforms.uHasHi.value = m.highlight ? 1 : 0;
  }

  dispose() {
    clearTimeout(this.timer);
    this.retire();
    for (const e of this.cache.values()) { e.tex.dispose(); e.tex.image?.close?.(); }
    this.cache.clear();
    for (const mesh of this.pool) { mesh.geometry.dispose(); mesh.material.dispose(); }
  }
}

export { TIERS };
