// Раскладка графа Атласа (src/photoranker/web/static/ui/atlas/graphlayout.js): наложений нет,
// раскладка детерминирована, каждый видимый кадр на месте, кадры без сгустка — у ближайшего
// по смыслу, подпись узла — над его кадрами. Запуск: node --test (tests/test_atlas_graph.py).
import assert from 'node:assert/strict';
import { test } from 'node:test';

import { blockShape, discCells, discRadius, GAP, graphLayout, overlaps } from '../../src/photoranker/web/static/ui/atlas/graphlayout.js';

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
