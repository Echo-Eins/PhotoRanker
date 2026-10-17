// node --test tests/web/ui-core.test.mjs — чистая логика интерфейса отбора.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import {
  History, arrange, centerOn, relativeSync, viewCenter, clampView, decide, fitView, formatNumber, gradeSharpness,
  featureText, findingText, gridLayout, groupBursts, groupPhotos, hasFinding, keyAction, matches, moveFocus, pickCandidates, plural,
  rangeSelect, sortPhotos, syncView,
  visibleRows, zoomAround,
} from '../../src/photoranker/web/static/ui/core.js';

const photo = (path, ts, extra = {}) => ({ path, ts, flag: 'none', rating: 0, analysis: 'done', closed: 0, main: null, ...extra });
const eye = (sigma) => ({ level: 'eye', sigma });

test('серии — по паузам; без времени — в конце; gap 0 — одна группа', () => {
  const ps = [photo('a', 0), photo('b', 1), photo('c', 1.5), photo('d', 10), photo('e', null)];
  const g = groupBursts(ps, 3);
  assert.deepEqual(g.map((x) => x.photos.map((p) => p.path)), [['a', 'b', 'c'], ['d'], ['e']]);
  assert.equal(g[2].key, 'untimed');
  assert.deepEqual(groupBursts(ps, 0).map((x) => x.photos.length), [5]);
  assert.deepEqual(groupBursts([], 3), []);
});

test('резкость — относительно лучшего кадра серии и только с целью того же уровня', () => {
  const ps = [
    photo('a', 0, { main: eye(1.0) }), photo('b', 1, { main: eye(1.1) }),
    photo('c', 2, { main: eye(1.3) }), photo('d', 3, { main: eye(2.0) }),
    photo('e', 4, { main: { level: 'body', sigma: 0.5 } }), // тело — не сравнивается с глазами
    photo('f', 60, { main: eye(3.0) }), // одна в серии — не с чем сравнить
  ];
  const grades = gradeSharpness(groupBursts(ps, 5));
  assert.equal(grades.get('a').grade, 'sharp');
  assert.equal(grades.get('b').grade, 'sharp');
  assert.equal(grades.get('c').grade, 'ok');
  assert.equal(grades.get('d').grade, 'soft');
  assert.equal(grades.get('d').ratio, 2);
  assert.ok(!grades.has('e') && !grades.has('f'));
});

test('сортировка по резкости: оценённые по отношению, затем с σ, затем без анализа', () => {
  const ps = [photo('x', 0), photo('a', 1, { main: eye(2.0) }), photo('b', 2, { main: eye(1.0) }), photo('lonely', 3, { main: { level: 'face', sigma: 0.9 } })];
  const grades = gradeSharpness(groupBursts(ps, 10));
  assert.deepEqual(sortPhotos(ps, 'sharpness', grades).map((p) => p.path), ['b', 'a', 'lonely', 'x']);
  assert.deepEqual(sortPhotos(ps, 'time', grades).map((p) => p.path), ['x', 'a', 'b', 'lonely']);
});

test('фильтры и пустые группы', () => {
  const ps = [
    photo('a', 0, { flag: 'pick' }), photo('b', 1, { flag: 'reject' }), photo('c', 2, { closed: 1 }),
    photo('d', 100, { flag: 'reject' }),
  ];
  const view = (filter) => arrange(ps, { gap: 5, sort: 'time', filter }).groups.map((g) => g.photos.map((p) => p.path));
  assert.deepEqual(view({ flag: 'all' }), [['a', 'b', 'c'], ['d']]);
  assert.deepEqual(view({ flag: 'kept' }), [['a', 'c']]);
  assert.deepEqual(view({ flag: 'rejects' }), [['b'], ['d']]);
  assert.deepEqual(view({ flag: 'all', closedEyes: true }), [['c']]);
  assert.equal(arrange(ps, { gap: 5, sort: 'time', filter: { flag: 'kept' } }).groups[0].total, 3);
});

test('проверка выбора использует спорность рекомендации независимо от личного флага', () => {
  const ps = [
    photo('disputed', 0, { flag: 'pick', verdict: { disputed: true } }),
    photo('least-bad', 1, { flag: 'reject', verdict: { leastBad: true } }),
    photo('ordinary', 2, { verdict: { best: true } }),
    photo('unprocessed', 3),
  ];
  const filtered = (filter) => arrange(ps, { gap: 5, sort: 'time', filter }).groups.flatMap((g) => g.photos.map((p) => p.path));
  assert.deepEqual(filtered({ flag: 'all', disputed: true }), ['disputed', 'least-bad']);
  assert.deepEqual(filtered({ flag: 'picks', disputed: true }), ['disputed']);
  assert.equal(ps[1].flag, 'reject');
});

test('раскладка сетки, видимые строки, движение фокуса через разрыв групп', () => {
  const ps = [...'abcde'].map((c, i) => photo(c, i)).concat([...'xy'].map((c, i) => photo(c, 100 + i)));
  const { groups } = arrange(ps, { gap: 5, sort: 'time', filter: { flag: 'all' } });
  const L = gridLayout(groups, { width: 340, cell: 100, gap: 10, header: 30, showHeaders: true });
  assert.equal(L.columns, 3);
  assert.deepEqual(L.rows.map((r) => r.kind), ['header', 'cells', 'cells', 'header', 'cells']);
  assert.deepEqual(L.rows.filter((r) => r.kind === 'cells').map((r) => r.items.map((p) => p.path).join('')), ['abc', 'de', 'xy']);
  assert.equal(L.flat.map((p) => p.path).join(''), 'abcdexy');
  // c (столбец 2) вниз → e (во второй строке только 2 ячейки), вниз ещё → y
  const c = 2;
  assert.equal(L.flat[moveFocus(L, c, 'ArrowDown')].path, 'e');
  assert.equal(L.flat[moveFocus(L, 4, 'ArrowDown')].path, 'y');
  assert.equal(L.flat[moveFocus(L, 5, 'ArrowUp')].path, 'd');
  assert.equal(moveFocus(L, 6, 'ArrowRight'), 6);
  assert.equal(moveFocus(L, 3, 'Home'), 0);
  assert.equal(moveFocus(L, 0, 'End'), 6);
  assert.deepEqual(rangeSelect(L, 5, 2), ['c', 'd', 'e', 'x']);
  const visible = visibleRows(L, 0, 50, 0);
  assert.deepEqual(visible.map((r) => r.kind), ['header', 'cells']);
});

test('раскладка: короткие серии в строку подряд, у каждой свой заголовок; длинная — с новой строки', () => {
  const g = (key, paths) => ({ key, title: null, photos: [...paths].map((c, i) => photo(c, i)), total: paths.length });
  const groups = [g('s0', 'a'), g('s1', 'b'), g('s2', 'cd'), g('s3', 'e'), g('s4', 'fghij'), g('s5', 'k')];
  const L = gridLayout(groups, { width: 340, cell: 100, gap: 10, header: 30, showHeaders: true });
  assert.equal(L.columns, 3);
  const cells = L.rows.filter((r) => r.kind === 'cells').map((r) => r.items.map((p) => p.path).join(''));
  // a и b — в одну строку; cd не влезает в остаток (1) — новая строка, e — за ней;
  // fghij длиннее строки: целые строки, k — с новой строки, хотя после ij есть место
  assert.deepEqual(cells, ['ab', 'cde', 'fgh', 'ij', 'k']);
  const heads = L.rows.filter((r) => r.kind === 'header').map((r) => r.heads.map((h) => `${h.group.key}@${h.col}×${h.count}`).join(' '));
  assert.deepEqual(heads, ['s0@0×1 s1@1×1', 's2@0×2 s3@2×1', 's4@0×3', 's5@0×1']);
  assert.deepEqual(L.rows.map((r) => r.kind), ['header', 'cells', 'header', 'cells', 'header', 'cells', 'cells', 'header', 'cells']);
  // стрелка вниз — тот же столбец следующей строки: b (столбец 1) → d
  assert.equal(L.flat[moveFocus(L, 1, 'ArrowDown')].path, 'd');
  assert.equal(L.flat[moveFocus(L, L.flat.findIndex((p) => p.path === 'h'), 'ArrowDown')].path, 'j');
  assert.equal(L.height, 10 + 4 * 30 + 5 * 110);
  // без заголовков (одна группа «все кадры») — только строки ячеек
  const plain = gridLayout([g('all', 'abcd')], { width: 340, cell: 100, gap: 10, header: 30, showHeaders: false });
  assert.deepEqual(plain.rows.map((r) => r.kind), ['cells', 'cells']);
});

test('клавиши — по физической клавише, в любой раскладке', () => {
  const k = (code, extra = {}) => keyAction({ code, key: '', ...extra });
  assert.deepEqual(k('KeyP'), { type: 'flag', flag: 'pick' });
  assert.deepEqual(k('KeyX', { key: 'ч' }), { type: 'flag', flag: 'reject' });
  assert.deepEqual(k('Digit3'), { type: 'rate', rating: 3 });
  assert.deepEqual(k('Numpad0'), { type: 'rate', rating: 0 });
  assert.equal(k('Digit7'), null);
  assert.deepEqual(k('KeyZ', { ctrlKey: true }), { type: 'undo' });
  assert.deepEqual(k('KeyZ', { ctrlKey: true, shiftKey: true }), { type: 'redo' });
  assert.deepEqual(k('KeyZ'), { type: 'zoom' });
  assert.deepEqual(k('Slash', { shiftKey: true }), { type: 'help' });
  assert.deepEqual(k('ArrowDown', { shiftKey: true }), { type: 'move', key: 'ArrowDown', extend: true });
  assert.equal(k('KeyP', { altKey: true }), null);
  assert.equal(k('KeyQ', { ctrlKey: true }), null);
});

test('история: пустые изменения не пишутся, отмена и повтор', () => {
  const h = new History();
  const ps = [photo('a', 0), photo('b', 1, { flag: 'pick' })];
  assert.equal(h.push(decide([ps[1]], { type: 'flag', flag: 'pick' })), null);
  const step = h.push(decide(ps, { type: 'flag', flag: 'reject' }));
  assert.equal(step.length, 2);
  assert.deepEqual(h.undo(), [{ path: 'a', flag: 'none', rating: 0 }, { path: 'b', flag: 'pick', rating: 0 }]);
  assert.deepEqual(h.redo(), [{ path: 'a', flag: 'reject', rating: 0 }, { path: 'b', flag: 'reject', rating: 0 }]);
  assert.equal(h.redo(), null);
  h.undo();
  h.push(decide([ps[0]], { type: 'rate', rating: 5 }));
  assert.equal(h.redo(), null); // новое решение стирает ветку повтора
});

test('масштаб: вписать, приблизить вокруг точки, удержать в сцене, перенести между панелями', () => {
  const v = fitView(4000, 3000, 800, 800);
  assert.equal(v.s, 0.2);
  assert.deepEqual([v.x, v.y], [0, 100]);
  const z = zoomAround(v, 1, 400, 400); // точка кадра под (400, 400) остаётся под ней
  assert.deepEqual([(400 - z.x) / z.s, (400 - z.y) / z.s], [(400 - v.x) / v.s, (400 - v.y) / v.s]);
  const c = centerOn(100, 100, 1, 800, 800);
  assert.deepEqual(clampView(c, 4000, 3000, 800, 800), { s: 1, x: 0, y: 0 }); // угол не уходит внутрь
  assert.deepEqual(clampView(v, 4000, 3000, 800, 800), v); // вписанный — по центру
  // та же доля кадра в панели с кадром вдвое меньше
  const from = { w: 4000, h: 3000, W: 800, H: 800 };
  const to = { w: 2000, h: 1500, W: 800, H: 800 };
  const t = syncView(z, from, to);
  const center = (view, f) => [(f.W / 2 - view.x) / (view.s * f.w), (f.H / 2 - view.y) / (view.s * f.h)];
  assert.deepEqual(center(t, to).map((x) => x.toFixed(6)), center(z, from).map((x) => x.toFixed(6)));
  assert.equal(t.s * to.w, z.s * from.w);
});

test('подписи', () => {
  assert.equal(formatNumber(1.234), '1,23');
  assert.equal(formatNumber(null), '—');
  assert.equal(plural(1, 'кадр', 'кадра', 'кадров'), '1 кадр');
  assert.equal(plural(3, 'кадр', 'кадра', 'кадров'), '3 кадра');
  assert.equal(plural(11, 'кадр', 'кадра', 'кадров'), '11 кадров');
  assert.equal(plural(22, 'кадр', 'кадра', 'кадров'), '22 кадра');
});

test('сравнение: движение повторяется относительно, а не в ту же точку', () => {
  const dims = { w: 4000, h: 3000, W: 800, H: 600 };
  const a0 = centerOn(1000, 1000, 1, 800, 600); // панель A стоит на глазу (1000, 1000)
  const b0 = centerOn(3000, 2000, 1, 800, 600); // панель B — на своём глазу (3000, 2000)
  const a1 = centerOn(1100, 1050, 2, 800, 600); // A сдвинули на (+100, +50) и приблизили ×2
  const b1 = relativeSync(b0, dims, a0, a1, dims);
  assert.equal(b1.s, 2);
  const [cx, cy] = viewCenter(b1, dims);
  assert.ok(Math.abs(cx * 4000 - 3100) < 1e-6 && Math.abs(cy * 3000 - 2050) < 1e-6);
});

test('серии по сходству: группы по номеру серии, кадры вне серий — в конце', () => {
  const ps = [
    { path: 'a', ts: 0, series: 0 }, { path: 'x', ts: 0.5, series: 1 }, { path: 'b', ts: 1, series: 0 },
    { path: 'n', ts: 2, series: null }, { path: 'y', ts: 3, series: 1 },
  ];
  const r = groupPhotos(ps, { grouping: 'similar', gap: 3 });
  assert.equal(r.kind, 'similar');
  assert.deepEqual(r.groups.map((g) => g.photos.map((p) => p.path)), [['a', 'b'], ['x', 'y'], ['n']]);
  assert.equal(r.groups[2].key, 'outside');
});

test('группировка: без посчитанных серий «по сходству» — это паузы; «нет» — одна группа', () => {
  const ps = [{ path: 'a', ts: 0 }, { path: 'b', ts: 1 }, { path: 'c', ts: 30 }];
  const sim = groupPhotos(ps, { grouping: 'similar', gap: 3 });
  assert.equal(sim.kind, 'gap');
  assert.deepEqual(sim.groups.map((g) => g.photos.length), [2, 1]);
  assert.equal(groupPhotos(ps, { grouping: 'none', gap: 3 }).kind, 'none');
  assert.equal(groupPhotos(ps, { grouping: 'gap', gap: 0 }).groups.length, 1);
  const withSeries = ps.map((p, i) => ({ ...p, series: i === 2 ? 0 : 1 }));
  assert.deepEqual(arrange(withSeries, { grouping: 'similar', gap: 3, sort: 'time', filter: { flag: 'all' } })
    .groups.map((g) => g.photos.map((p) => p.path)), [['a', 'b'], ['c']]);
});

test('оценки ранжирования: фильтры по находкам, лучшие и брак, порядок по месту', () => {
  const v = (rank, extra = {}) => ({ rank, of: 3, best: rank === 1, rejected: false, findings: [], ...extra });
  const ps = [
    photo('a', 0, { verdict: v(2, { findings: [['focus.missed', 0.5]] }) }),
    photo('b', 1, { verdict: v(1) }),
    photo('c', 2, { verdict: v(3, { rejected: true, findings: [['eyes.closed', 1]] }), closed: 0 }),
    photo('u', 3, {}),  // без оценки — предварительные пометки
  ];
  const keep = (filter) => ps.filter((p) => matches(p, { flag: 'all', ...filter }, new Map())).map((p) => p.path);
  assert.deepEqual(keep({ best: true }), ['b']);
  assert.deepEqual(keep({ rejected: true }), ['c']);
  assert.deepEqual(keep({ closedEyes: true }), ['c']);  // по находке, хотя closed = 0
  assert.deepEqual(keep({ soft: true }), ['a']);
  assert.equal(hasFinding(ps[0], 'focus.'), true);
  assert.deepEqual(sortPhotos(ps, 'rank', new Map()).map((p) => p.path), ['b', 'a', 'c', 'u']);
  assert.equal(findingText('blur.camera_shake'), 'шевелёнка');
  assert.equal(featureText('focus.target_rel'), 'резкость главного (от лучшего в серии)');
  assert.equal(findingText('new.code'), 'new.code');
});

test('отбор лучших: лучшие серий и одиночные без брака, лучший из брака — отдельно, решения не трогаются', () => {
  const v = (extra) => ({ rank: 1, of: 2, best: false, leastBad: false, rejected: false, findings: [], ...extra });
  const ps = [
    photo('series', 0, { verdict: v({ best: true }) }),
    photo('single', 1, { verdict: v({ of: 1, best: true }) }),
    photo('blinks', 2, { verdict: v({ rejected: true, leastBad: true }) }),
    photo('decided', 3, { verdict: v({ best: true }), flag: 'reject' }),
    photo('plain', 4, {}),
  ];
  const { best, least } = pickCandidates(ps);
  assert.deepEqual(best.map((p) => p.path), ['series', 'single']);
  assert.deepEqual(least.map((p) => p.path), ['blinks']);
});
