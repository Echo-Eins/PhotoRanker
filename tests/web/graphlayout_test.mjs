// Раскладка графа Атласа (src/photoranker/web/static/ui/atlas/graphlayout.js): наложений нет,
// раскладка детерминирована, каждый видимый кадр на месте, кадры без сгустка — у ближайшего
// по смыслу, подпись узла — над его кадрами; вид группы — порядки и разделы, цепочка сходства
// по сетке равна перебору. Запуск: node --test (tests/test_atlas_graph.py).
import assert from 'node:assert/strict';
import { test } from 'node:test';

import { blockShape, discCells, discRadius, focusLayout, focusSequence, GAP, graphLayout, overlaps, PITCH, RISE, similarityChain, towerAt, towerLayout } from '../../src/photoranker/web/static/ui/atlas/graphlayout.js';

/** Модель как у AtlasModel: n кадров, сгустки по 3D-положению, два события, решения. */
function model({ n = 3000, clusters = 12, clustered = 0.4, seed = 7 } = {}) {
  let s = seed;
  const rnd = () => ((s = (s * 16807) % 2147483647) / 2147483647);
  const centres = Array.from({ length: clusters }, () => [rnd() * 40 - 20, rnd() * 40 - 20, rnd() * 40 - 20]);
  const groups = [];
  const photoGroups = Array.from({ length: n }, () => []);
  const sim = new Float32Array(n * 3);
  const label = new Int32Array(n);
  for (let i = 0; i < n; i++) {
    const c = Math.floor(rnd() * clusters);
    label[i] = c;
    for (let d = 0; d < 3; d++) sim[i * 3 + d] = centres[c][d] + (rnd() - 0.5) * 3;
  }
  for (let c = 0; c < clusters; c++) groups.push({ index: groups.length, kind: 'visual', name: `Сгусток ${c}`, members: [] });
  const ev = [groups.length, groups.length + 1];
  groups.push({ index: ev[0], kind: 'event', name: 'Утро', members: [] }, { index: ev[1], kind: 'event', name: 'Вечер', members: [] });
  const t = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    if (rnd() < clustered) { photoGroups[i].push(label[i]); groups[label[i]].members.push(i); }
    const e = i < n * 0.7 ? ev[0] : ev[1];
    photoGroups[i].push(e);
    groups[e].members.push(i);
    t[i] = (e === ev[0] ? 1000 : 90000) + i;
  }
  const decisionNames = ['best', 'keep', 'review', 'reject', 'duplicate'];
  return {
    n,
    visible: new Uint8Array(n).fill(1),
    groups,
    photoGroups,
    decision: Uint8Array.from({ length: n }, () => Math.floor(rnd() * 5)),
    decisionNames,
    score: Float32Array.from({ length: n }, () => rnd()),
    t,
    sim,
    gps: null,
    hubEdges: Array.from({ length: clusters - 1 }, (_, c) => ({ a: c, b: c + 1, w: 0.6, kind: 'group_similar' })),
    label,
  };
}

test('решётка диска: клетки разные, кольцами, радиус покрывает', () => {
  const cells = discCells(500);
  const seen = new Set();
  let last = 0;
  for (let k = 0; k < 500; k++) {
    const key = `${cells[k * 2]},${cells[k * 2 + 1]}`;
    assert.ok(!seen.has(key));
    seen.add(key);
    const d = Math.hypot(cells[k * 2], cells[k * 2 + 1]);
    assert.ok(d >= last - 1e-9);
    last = d;
  }
  assert.ok(discRadius(500) >= last + 0.7);
  assert.deepEqual(blockShape(1), [1, 1]);
  assert.deepEqual(blockShape(150), [15, 10]);
});

for (const mode of ['similarity', 'time', 'quality', 'custom']) {
  test(`${mode}: без наложений, все видимые на месте, детерминированно`, () => {
    const m = model();
    m.customAxes = [Array.from(m.score), Array.from(m.t, (x) => x / 100000)];
    const a = graphLayout(m, mode);
    const b = graphLayout(m, mode);
    assert.deepEqual(Array.from(a.pos), Array.from(b.pos));
    for (let i = 0; i < m.n; i++) assert.ok(Number.isFinite(a.pos[i * 2]) && Number.isFinite(a.pos[i * 2 + 1]), `кадр ${i}`);
    assert.equal(overlaps(a.pos), false);
    // узлы не пересекаются
    for (let p = 0; p < a.hubs.length; p++) {
      for (let q = p + 1; q < a.hubs.length; q++) {
        const h = a.hubs[p];
        const g = a.hubs[q];
        if (h.shape === 'disc') {
          assert.ok(Math.hypot(h.x - g.x, h.y - g.y) >= h.r + g.r + GAP - 1e-6, `${h.name} и ${g.name}`);
        } else {
          const apart = Math.abs(h.x - g.x) >= (h.w + g.w) / 2 || Math.abs(h.y - g.y) >= (h.h + g.h) / 2;
          assert.ok(apart, `${h.name} и ${g.name}`);
        }
      }
    }
  });
}

test('сходство: кадры без сгустка — у ближайшего по смыслу, ядро — в середине', () => {
  const m = model();
  const L = graphLayout(m, 'similarity');
  let right = 0;
  let softCount = 0;
  for (let i = 0; i < m.n; i++) {
    if (!L.soft[i]) continue;
    softCount++;
    const h = L.hubs[L.hubOf[i]];
    if (h.group === m.label[i]) right++;
  }
  assert.ok(softCount > m.n * 0.4, `мягких ${softCount}`);
  assert.ok(right / softCount > 0.95, `у своего сгустка ${right} из ${softCount}`);
  for (const h of L.hubs) {
    // ядро ближе к середине, чем соседи по смыслу
    const coreMax = Math.max(...h.members.slice(0, h.core).map((i) => Math.hypot(L.pos[i * 2] - h.x, L.pos[i * 2 + 1] - h.y)));
    const softMin = Math.min(...h.members.slice(h.core).map((i) => Math.hypot(L.pos[i * 2] - h.x, L.pos[i * 2 + 1] - h.y)));
    if (h.core < h.members.length) assert.ok(coreMax <= softMin + 1e-6, h.name);
  }
  // связи узлов — по связям групп
  assert.ok(L.edges.length > 0 && L.edges.every((e) => e.a !== e.b));
});

test('подпись — над своими кадрами', () => {
  const m = model();
  for (const mode of ['similarity', 'time', 'quality']) {
    const L = graphLayout(m, mode);
    for (const h of L.hubs) {
      const ys = h.members.map((i) => L.pos[i * 2 + 1]);
      const xs = h.members.map((i) => L.pos[i * 2]);
      assert.ok(h.labelY < Math.min(...ys), `${mode}: ${h.name} над кадрами`);
      assert.ok(h.labelY > Math.min(...ys) - 1, `${mode}: ${h.name} вплотную`);
      assert.ok(h.labelX >= Math.min(...xs) - 1 && h.labelX <= Math.max(...xs) + 1, `${mode}: ${h.name} по ширине`);
    }
  }
});

test('скрытые кадры не раскладываются; время — по порядку внутри события', () => {
  const m = model();
  for (let i = 0; i < m.n; i += 3) m.visible[i] = 0;
  const L = graphLayout(m, 'time');
  for (let i = 0; i < m.n; i++) assert.equal(Number.isNaN(L.pos[i * 2]), !m.visible[i]);
  for (const h of L.hubs) {
    for (let k = 1; k < h.members.length; k++) assert.ok(m.t[h.members[k]] >= m.t[h.members[k - 1]]);
  }
  // события слева направо по времени
  const [a, b] = L.hubs.filter((h) => h.kind === 'event').sort((x, y) => x.t0 - y.t0);
  assert.ok(a.y < b.y || a.x < b.x);
});

// ---- вид группы ----

/** Жадная цепочка перебором (n²) — эталон для сетки. */
function chainBrute(sim, members, score) {
  const n = members.length;
  if (n < 3) return [...members];
  let start = 0;
  for (let k = 1; k < n; k++) if (score(members[k]) > score(members[start]) || (score(members[k]) === score(members[start]) && members[k] < members[start])) start = k;
  const left = new Uint8Array(n).fill(1);
  const d3 = (a, b) => Math.hypot(sim[a * 3] - sim[b * 3], sim[a * 3 + 1] - sim[b * 3 + 1], sim[a * 3 + 2] - sim[b * 3 + 2]);
  const out = [members[start]];
  left[start] = 0;
  let cur = start;
  for (let step = 1; step < n; step++) {
    let best = -1;
    let bd = Infinity;
    for (let k = 0; k < n; k++) {
      if (!left[k]) continue;
      const d = d3(members[cur], members[k]);
      if (d < bd || (d === bd && members[k] < members[best])) { bd = d; best = k; }
    }
    left[best] = 0;
    out.push(members[best]);
    cur = best;
  }
  return out;
}

test('цепочка сходства по сетке — та же, что перебором', () => {
  for (const [n, clusters, seed] of [[400, 3, 1], [2500, 12, 7], [3000, 1, 11], [1800, 40, 5]]) {
    const m = model({ n, clusters, seed });
    const members = [];
    for (let i = 0; i < n; i += 1 + (i % 3 === 0 ? 1 : 0)) members.push(i); // не все кадры подряд
    const score = (i) => m.score[i];
    const grid = similarityChain(m.sim, members, score);
    assert.deepEqual(grid, chainBrute(m.sim, members, score), `n=${n}, сгустков ${clusters}`);
  }
});

test('цепочка сходства: 15 000 кадров — быстро, каждый ровно раз, похожие подряд', () => {
  const m = model({ n: 15000, clusters: 30, seed: 3 });
  const members = Array.from({ length: m.n }, (_, i) => i);
  const t0 = performance.now();
  const chain = similarityChain(m.sim, members, (i) => m.score[i]);
  const ms = performance.now() - t0;
  assert.ok(ms < 2500, `цепочка 15 000 — ${ms.toFixed(0)} мс`);
  assert.equal(new Set(chain).size, m.n);
  // соседи по цепочке — почти всегда из одного сгустка (смена сгустка — редкий скачок)
  let changes = 0;
  for (let k = 1; k < chain.length; k++) if (m.label[chain[k]] !== m.label[chain[k - 1]]) changes++;
  assert.ok(changes < 30 * 6, `смен сгустка ${changes}`);
});

/** Модель группы: решения, баллы, время, резкость и экспозиция с пропусками. */
function groupModel(n = 600, seed = 9) {
  const m = model({ n, clusters: 5, seed });
  let s = seed;
  const rnd = () => ((s = (s * 16807) % 2147483647) / 2147483647);
  m.blur = Float32Array.from({ length: n }, () => (rnd() < 0.1 ? NaN : rnd() * 4));
  m.exposure = Float32Array.from({ length: n }, () => (rnd() < 0.1 ? NaN : rnd()));
  m.score[5] = NaN;
  // два дня: разделы «по времени»
  for (let i = 0; i < n; i++) m.t[i] = 1_700_000_000 + (i < n / 2 ? 0 : 86400) + i * 7;
  m.t[3] = NaN;
  return m;
}

test('брак сверху: брак от худших, затем проверить, дубликаты, остальные от лучших', () => {
  const m = groupModel();
  const members = Array.from({ length: m.n }, (_, i) => i).filter((i) => i % 4 !== 1);
  const { seq, sections } = focusSequence(m, members, 'defects');
  assert.deepEqual([...seq].sort((a, b) => a - b), [...members].sort((a, b) => a - b), 'каждый ровно раз');
  assert.deepEqual(sections.map((x) => x.title), ['Брак', 'Проверить', 'Дубликаты', 'Остальные — по качеству']);
  const dec = (i) => m.decisionNames[m.decision[i]];
  const sc = (i) => (Number.isFinite(m.score[i]) ? m.score[i] : -Infinity);
  const part = (k) => seq.slice(sections[k].start, sections[k].end);
  assert.ok(part(0).every((i) => dec(i) === 'reject'));
  assert.ok(part(1).every((i) => dec(i) === 'review'));
  assert.ok(part(2).every((i) => dec(i) === 'duplicate'));
  assert.ok(part(3).every((i) => dec(i) === 'best' || dec(i) === 'keep'));
  for (let k = 1; k < part(0).length; k++) assert.ok(sc(part(0)[k]) >= sc(part(0)[k - 1]), 'брак — от худших');
  for (const j of [1, 2, 3]) for (let k = 1; k < part(j).length; k++) assert.ok(sc(part(j)[k]) <= sc(part(j)[k - 1]), 'от лучших');
  assert.equal(sections[0].start, 0);
  for (let k = 1; k < sections.length; k++) assert.equal(sections[k].start, sections[k - 1].end);
  assert.equal(sections.at(-1).end, seq.length);
});

test('по времени — по дням; по резкости — мягкие сверху; по экспозиции — крайние сверху', () => {
  const m = groupModel();
  const members = Array.from({ length: m.n }, (_, i) => i);
  const time = focusSequence(m, members, 'time');
  assert.equal(time.sections.length, 3, 'два дня и «без времени»');
  assert.equal(time.sections.at(-1).title, 'Без времени');
  const known = time.seq.filter((i) => Number.isFinite(m.t[i]));
  for (let k = 1; k < known.length; k++) assert.ok(m.t[known[k]] >= m.t[known[k - 1]]);
  const blur = focusSequence(m, members, 'blur');
  const b = blur.seq.slice(0, blur.sections[0].end);
  assert.ok(b.every((i) => Number.isFinite(m.blur[i])));
  for (let k = 1; k < b.length; k++) assert.ok(m.blur[b[k]] <= m.blur[b[k - 1]], 'шире размытие — выше');
  assert.equal(blur.seq.length, m.n);
  const ex = focusSequence(m, members, 'exposure');
  const e = ex.seq.slice(0, ex.sections[0].end);
  for (let k = 1; k < e.length; k++) assert.ok(Math.abs(m.exposure[e[k]] - 0.5) <= Math.abs(m.exposure[e[k - 1]] - 0.5));
  const sim = focusSequence(m, members, 'similar');
  assert.equal(new Set(sim.seq).size, m.n);
  assert.ok(sim.sections.length >= 1 && sim.sections.every((x) => x.end > x.start));
});

test('раскладка группы: разделы сверху вниз, кадры не накладываются, порядок — построчно', () => {
  for (const order of ['defects', 'quality', 'similar', 'time', 'blur', 'exposure']) {
    const m = groupModel(700, 13);
    for (let i = 0; i < m.n; i += 5) m.visible[i] = 0;
    const L = focusLayout(m, order, 1.6);
    assert.equal(L.mode, 'focus');
    const cells = new Set();
    for (let i = 0; i < m.n; i++) {
      if (!m.visible[i]) { assert.ok(Number.isNaN(L.pos[i * 2]), `${order}: скрытый`); continue; }
      const key = `${L.pos[i * 2]},${L.pos[i * 2 + 1]}`;
      assert.ok(!cells.has(key), `${order}: наложение в ${key}`);
      cells.add(key);
    }
    assert.equal(cells.size, L.sequence.length);
    // разделы не пересекаются по высоте, подпись — над своим разделом
    for (let k = 0; k < L.hubs.length; k++) {
      const h = L.hubs[k];
      const ys = h.members.map((i) => L.pos[i * 2 + 1]);
      assert.ok(h.labelY < Math.min(...ys) - 0.5, `${order}: подпись ${h.name} над кадрами`);
      if (k) assert.ok(Math.min(...ys) > Math.max(...L.hubs[k - 1].members.map((i) => L.pos[i * 2 + 1])) + 1, `${order}: зазор между разделами`);
    }
    // последовательность читается построчно: слева направо, сверху вниз
    for (let k = 1; k < L.sequence.length; k++) {
      const [a, b] = [L.sequence[k - 1], L.sequence[k]];
      const ay = L.pos[a * 2 + 1]; const by = L.pos[b * 2 + 1];
      assert.ok(by > ay || (by === ay && L.pos[b * 2] > L.pos[a * 2]), `${order}: шаг ${k}`);
    }
  }
});

// ---- башня ----

test('башня: разделы с нового витка, вниз по порядку, кадры не налезают', () => {
  for (const [count, cuts] of [[5, [5]], [37, [3, 20, 37]], [700, [10, 11, 400, 700]], [15000, [200, 15000]]]) {
    const sections = cuts.map((end, k) => ({ title: `Р${k}`, start: k ? cuts[k - 1] : 0, end }));
    const T = towerLayout(count, sections);
    const TWO_PI = 2 * Math.PI;
    // окружность — P карточек с зазором
    assert.ok(Math.abs(2 * Math.PI * T.R - T.P * PITCH) < 1e-6);
    for (const sec of T.sections) {
      const a = T.theta[sec.start] / TWO_PI;
      assert.ok(Math.abs(a - Math.round(a)) < 1e-6, `раздел ${sec.title} — с начала витка`);
      assert.ok(sec.y > T.y[sec.start] + 0.5, 'кольцо — над первым витком раздела');
    }
    for (let k = 1; k < count; k++) {
      assert.ok(T.y[k] < T.y[k - 1], `вниз по порядку: ${k}`);
      assert.ok(T.theta[k] > T.theta[k - 1], 'по витку вперёд');
    }
    // один столбец (тот же угол по модулю 2π) — по высоте не ближе карточки
    for (let k = 0; k < Math.min(count, 3000); k++) {
      for (let j = k + 1; j < Math.min(count, k + 3 * T.P); j++) {
        const d = ((T.theta[j] - T.theta[k]) % TWO_PI + TWO_PI) % TWO_PI;
        const near = Math.min(d, TWO_PI - d) * T.R < PITCH * 0.98;
        if (near) assert.ok(T.y[k] - T.y[j] >= 1 - 1e-6, `${count}: ${k} и ${j} налезают`);
      }
    }
    assert.ok(Math.abs(T.y[T.P] - (T.y[0] - RISE)) < 1e-6 || sections[0].end <= T.P, 'виток — подъём RISE');
    // взгляд: в целых местах — карточка, между — между соседями
    const [th, y] = towerAt(T, 2.5);
    assert.ok(th > T.theta[2] && th < T.theta[3] && y < T.y[2] && y > T.y[3]);
    assert.deepEqual(towerAt(T, 0), [T.theta[0], T.y[0]]);
    assert.deepEqual(towerAt(T, count + 5), [T.theta[count - 1], T.y[count - 1]]);
  }
});
