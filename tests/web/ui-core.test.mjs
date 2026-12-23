// node --test tests/web/ui-core.test.mjs — чистая логика интерфейса отбора.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { phraseSearch } from '../../src/photoranker/web/static/ui/atlas/search.js';
import {
  History, arrange, assessmentNote, boundaryText, cellAspect, disagreementOptions, feedbackText, centerOn, compareNumbers, compareText, compareVerdicts, relativeSync, viewCenter, clampView, decide, doubtfulGroups, fitView, formatNumber, gradeSharpness,
  featureText, findingText, gridLayout, groupBursts, groupPhotos, hasFinding, keyAction, matches, moveFocus, pickCandidates, plural,
  nextSeriesTarget, rangeSelect, seriesAcceptPlan, seriesTail, shiftText, sharpnessPercent, sharpnessShort, sharpnessText, sortPhotos, syncView,
  visibleRows, zoomAround,
} from '../../src/photoranker/web/static/ui/core.js';

const photo = (path, ts, extra = {}) => ({ path, ts, flag: 'none', rating: 0, analysis: 'done', closed: 0, main: null, ...extra });
const eye = (sigma) => ({ level: 'eye', sigma });

test('поиск по фразе учитывает видимую область, данные глаз, резкость и все условия', () => {
  const model = {
    n: 4, visible: [1, 1, 1, 0], sharpness: [0.98, 1, 0.4, 1], rating: [4, 3, 5, 5],
    t: [18, 19, 9, 20].map(hour => hour * 3600),
    raw: { photos: { people: [[1, 1, 0, 0], [1, 0, 1, 0], [null, null, null, null], [1, 1, 0, 1]] } },
    groups: [{ name: 'Портреты' }, { name: 'Парк' }], photoGroups: [[0, 1], [0], [1], [0]],
    findings: [[], ['eyes.closed'], ['focus.missed'], []],
  };
  assert.deepEqual(phraseSearch(model, 'Покажи вечерние фотографии на улице, где есть люди, с открытыми глазами и хорошей резкостью'), [0]);
  assert.deepEqual(phraseSearch(model, 'резкие портреты вечером'), [0, 1]);
  assert.deepEqual(phraseSearch(model, 'лица с открытыми глазами и несуществующим условием'), []);
  assert.deepEqual(phraseSearch(model, 'от 4 звёзд'), [0, 2]);
  assert.deepEqual(phraseSearch(model, 'people with closed eyes'), [1]);
  assert.deepEqual(phraseSearch(model, 'without people'), []);
  assert.equal(phraseSearch(model, 'Парк'), null);
});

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
  const cells = L.rows.filter((r) => r.kind === 'cells').map((r) => r.items.map((p) => p.path).join(''));
  // a и b — в одну строку; cd не влезает в остаток (1) — новая строка, e — за ней;
  // fghij длиннее строки: целые строки, k — с новой строки, хотя после ij есть место
  assert.deepEqual(cells, ['ab', 'cde', 'fgh', 'ij', 'k']);
  const heads = L.rows.filter((r) => r.kind === 'header').map((r) => r.heads.map((h) => `${h.group.key}@${h.col}×${h.count}`).join(' '));
  assert.deepEqual(heads, ['s0@0×1 s1@1×1', 's2@0×2 s3@2×1', 's4@0×3', 's5@0×1']);
  assert.deepEqual(L.rows.map((r) => r.kind), ['header', 'cells', 'header', 'cells', 'header', 'cells', 'cells', 'header', 'cells']);
  // стрелка вниз — ближайшая по середине ячейка следующего ряда: b → d
  assert.equal(L.flat[moveFocus(L, 1, 'ArrowDown')].path, 'd');
  assert.equal(L.flat[moveFocus(L, L.flat.findIndex((p) => p.path === 'h'), 'ArrowDown')].path, 'j');
  // полный ряд fgh растянут до ширины (320 / 3), остальные — высоты cell
  assert.ok(Math.abs(L.height - (10 + 4 * 30 + 4 * 110 + 320 / 3 + 10)) < 1e-9, L.height);
  // без заголовков (одна группа «все кадры») — только строки ячеек
  const plain = gridLayout([g('all', 'abcd')], { width: 340, cell: 100, gap: 10, header: 30, showHeaders: false });
  assert.deepEqual(plain.rows.map((r) => r.kind), ['cells', 'cells']);
});

test('ряды по пропорциям: узкие портретные ячейки, полный ряд — во всю ширину, панорама — в пределах', () => {
  const p = (path, w, h) => ({ ...photo(path, 0), w, h });
  const g = (key, photos) => ({ key, title: null, photos, total: photos.length });
  const portrait = [...'abcdef'].map((c) => p(c, 3000, 4000));
  const L = gridLayout([g('s', portrait)], { width: 400, cell: 100, gap: 10, header: 30, showHeaders: false });
  const rows = L.rows.filter((r) => r.kind === 'cells');
  // 75 px на портретный кадр: 4 входят (330), с пятым — 415: ужать ряд до 96 px ближе к 100,
  // чем растянуть четыре до 123 — в ряду пять
  assert.deepEqual(rows.map((r) => r.items.length), [5, 1]);
  const [full, tail] = rows;
  assert.ok(Math.abs(full.xs.at(-1) + full.ws.at(-1) - 400) < 1e-9);
  assert.ok(Math.abs(full.ws[0] / full.h - 0.75) < 1e-9 && Math.abs(full.h - 96) < 1e-9);
  assert.equal(tail.h, 100); // последний ряд группы не растягивается
  assert.deepEqual(tail.ws, [75]);
  // телефон: два портретных кадра в ряд, а не один на весь экран
  const phone = gridLayout([g('s', portrait.slice(0, 2))], { width: 342, cell: 258, gap: 14, header: 30, showHeaders: false });
  assert.deepEqual(phone.rows.map((r) => r.items.length), [2]);
  // панорама 6:1 — как 2,4:1; шире окна — ужата до ширины
  const pano = gridLayout([g('p', [p('x', 6000, 1000)])], { width: 200, cell: 100, gap: 10, header: 30, showHeaders: false });
  const [r] = pano.rows;
  assert.ok(Math.abs(r.ws[0] - 200) < 1e-9 && Math.abs(r.h - 200 / 2.4) < 1e-9);
  // кадр без размеров — квадрат
  assert.equal(cellAspect({}), 1);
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
  assert.deepEqual(k('KeyS', { key: 'ы' }), { type: 'split' });
  assert.deepEqual(k('KeyM', { key: 'ь' }), { type: 'merge' });
  assert.deepEqual(k('KeyA', { key: 'ф' }), { type: 'accept' });
  assert.deepEqual(k('KeyA', { ctrlKey: true }), { type: 'selectAll' });
  assert.deepEqual(k('KeyN'), { type: 'nextSeries', back: false });
  assert.deepEqual(k('KeyN', { shiftKey: true }), { type: 'nextSeries', back: true });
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
  // порядок серий — их номер: стадия серий нумерует их по поправленному времени (часы камер)
  const withSeries = ps.map((p, i) => ({ ...p, series: i === 2 ? 0 : 1 }));
  assert.deepEqual(arrange(withSeries, { grouping: 'similar', gap: 3, sort: 'time', filter: { flag: 'all' } })
    .groups.map((g) => g.photos.map((p) => p.path)), [['c'], ['a', 'b']]);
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
  assert.equal(featureText('focus.visible'), 'мягче на экране (от лучшего в серии)');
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

test('исправление серий: описание серии в группе, сомнительные границы, причина словами, хвост серии', () => {
  const ps = [
    { path: 'a', ts: 0, series: 0, id: 'A' }, { path: 'b', ts: 1, series: 0, id: 'B' },
    { path: 'c', ts: 2, series: 1, id: 'C' }, { path: 'd', ts: 3, series: 2, id: 'D' },
    { path: 'e', ts: 4, series: 2, id: 'E' }, { path: 'f', ts: 5, series: 3, id: 'F' },
  ].map((p) => ({ flag: 'none', analysis: 'done', ...p }));
  const info = new Map([
    [1, { index: 1, cut: 'similarity', similarity: 0.73, joinDoubt: true, splitDoubt: false }],
    [2, { index: 2, cut: 'scale', scale: 1.5, joinDoubt: false, splitDoubt: true }],
    [3, { index: 3, cut: 'orientation', similarity: 0.9, joinDoubt: false, splitDoubt: false }],
  ]);
  const { groups } = groupPhotos(ps, { grouping: 'similar', gap: 3, series: info });
  assert.deepEqual(groups.map((g) => [g.index, g.info?.cut ?? null]), [[0, null], [1, 'similarity'], [2, 'scale'], [3, 'orientation']]);
  // сомнительная граница — эта серия и предыдущая (сравнить); две в одной — только эта
  assert.deepEqual([...doubtfulGroups(groups)].sort(), [0, 1, 2]);
  const filtered = arrange(ps, { grouping: 'similar', gap: 3, sort: 'time', filter: { flag: 'all', boundaries: true }, series: info });
  assert.deepEqual(filtered.groups.map((g) => g.index), [0, 1, 2]);
  assert.equal(boundaryText(info.get(1)), 'другой сюжет, план или место (сходство 0,73)');
  assert.equal(boundaryText(info.get(2)), 'люди крупнее в 1,5 раза');
  assert.equal(boundaryText({ cut: 'scale', scale: 0.5 }), 'люди мельче в 2,0 раза');
  assert.equal(boundaryText({ cut: 'edit' }), 'так разделили вы');
  assert.equal(boundaryText(null), '');
  assert.deepEqual(seriesTail(ps, 'e'), ['E']);
  assert.deepEqual(seriesTail(ps, 'b'), ['B']);
  assert.equal(seriesTail(ps, 'a'), null); // первый в серии — делить нечего
  assert.equal(seriesTail([{ path: 'z', series: null }], 'z'), null);
});

test('резкость — словами фотографа: проценты от лучшего кадра серии, а не σ в пикселях', () => {
  assert.equal(sharpnessPercent(1.3), 77);
  assert.equal(sharpnessPercent(2), 50);
  assert.equal(sharpnessText({ ratio: 1 }), 'резче всех в серии');
  assert.equal(sharpnessText({ ratio: 1.3 }), 'резкость 77 % от лучшего в серии');
  assert.equal(sharpnessText(null), 'в серии не с чем сравнить');
  assert.equal(sharpnessShort({ ratio: 1 }), 'лучший');
  assert.equal(sharpnessShort({ ratio: 1.03 }), '97 %');
  assert.equal(sharpnessShort(null), '');
});

test('отбор по сериям: лучший — кадр в фокусе, нерешённые — в брак, решённые не трогаются; дальше — предложение следующей', () => {
  const ph = (path, extra = {}) => ({ path, id: path.toUpperCase(), flag: 'none', choice: null, verdict: null, ...extra });
  const g1 = [ph('a'), ph('b', { flag: 'pick', choice: 'keep' }), ph('c'), ph('d', { flag: 'reject', choice: 'reject' })];
  assert.deepEqual(seriesAcceptPlan(g1, 'c'), { best: 'C', reject: ['A'] });
  // уже лучший — лучшим не переписывается, остальные нерешённые — всё равно в брак
  assert.deepEqual(seriesAcceptPlan([ph('x', { flag: 'pick', choice: 'best' }), ph('y')], 'x'), { best: null, reject: ['Y'] });
  const groups = [
    { photos: g1 },
    { photos: [ph('solo')] }, // одиночка — пропускается
    { photos: [ph('e', { flag: 'pick', choice: 'keep' }), ph('f', { flag: 'reject', choice: 'reject' })] }, // решена
    { photos: [ph('g'), ph('h', { verdict: { best: true } })] },
    { photos: [ph('i'), ph('j')] },
  ];
  assert.equal(nextSeriesTarget(groups, 'c'), 'h'); // предложение системы
  assert.equal(nextSeriesTarget(groups, 'h'), 'i'); // без предложения — первый нерешённый
  assert.equal(nextSeriesTarget(groups, 'j'), null);
  assert.equal(nextSeriesTarget(groups, 'i', true), 'h');
  assert.equal(nextSeriesTarget(groups, 'a', true), null);
});

test('сравнение: почему кадр ниже опорного — брак, место и самые разные вклады признаков', () => {
  const v = (rank, contributions, rejected = false) => ({ analyzed: true, rank, rejected,
    contributions: contributions.map(([feature, amount, weight]) => ({ feature, amount, weight })) });
  // достоинство (вес > 0) — обращённость к камере, как если бы калибровка дала ей вес
  const best = v(1, [['face.facing', 0.5, 0.5], ['focus.visible', 0, -1.5], ['exposure.subject_over', -0.3, -0.6]]);
  const blink = v(2, [['face.facing', 0.45, 0.5], ['focus.visible', 0, -1.5], ['eyes.closed', -0.8, -0.8]], true);
  const cmp = compareVerdicts(blink, best);
  assert.equal(cmp.order, -1);
  // равные вклады не в счёт; самые разные — первыми
  assert.deepEqual(cmp.reasons.map((r) => r.feature), ['eyes.closed', 'exposure.subject_over', 'face.facing']);
  // дефект — у того, у кого он; достоинство — выше или ниже
  assert.equal(compareText(cmp), 'ниже опорного: закрыты глаза, обращённость к камере ниже; зато у опорного — пересвет');
  assert.equal(compareText(compareVerdicts(best, blink), 'best'), 'выше лучшего: пересвет; зато у лучшего — закрыты глаза, обращённость к камере выше');
  assert.ok(compareNumbers(cmp).startsWith('закрыты глаза −0,80'));
  assert.equal(compareText(compareVerdicts(best, best), 'best'), 'наравне с лучшим');
  assert.equal(compareVerdicts(best, { analyzed: false }), null);
  assert.equal(compareText(null), '');
});

test('часы камер: серии — по номеру (поправленному порядку), а не по времени камеры; сдвиг словами', () => {
  // кадры второй камеры с отстающими часами приходят раньше, но их серия — вторая
  const ps = [{ path: 'b', ts: 0, series: 1 }, { path: 'a', ts: 3600, series: 0 }, { path: 'c', ts: 3700, series: 2 }];
  const { groups } = groupPhotos(ps, { grouping: 'similar', gap: 3 });
  assert.deepEqual(groups.map((g) => g.index), [0, 1, 2]);
  assert.equal(shiftText(3595), '+59 мин 55 с');
  assert.equal(shiftText(-3720), '−1 ч 2 мин');
  assert.equal(shiftText(7200), '+2 ч');
});

test('устаревшая оценка: что пишет карточка съёмки', () => {
  assert.equal(assessmentNote('stale'), 'оценка устарела — пересчитывается');
  assert.equal(assessmentNote('analysis'), 'оценка устарела — нужен анализ кадров');
  assert.equal(assessmentNote('ok'), '');
  assert.equal(assessmentNote(undefined), '');
});

test('несогласие с оценкой: «этот лучше лучшего» — в своей серии, «не брак» — у отбракованного', () => {
  const v = (extra) => ({ analyzed: true, best: false, rejected: false, ...extra });
  const best = { id: 'b', path: 'b.jpg', series: 1, verdict: v({ best: true }) };
  const other = { id: 'o', path: 'o.jpg', series: 2, verdict: v({ best: true }) };
  const bad = { id: 'x', path: 'x.jpg', series: 1, verdict: v({ rejected: true }) };
  const photos = [best, other, bad];
  assert.deepEqual(disagreementOptions(bad, photos).map((o) => [o.kind, o.other?.id ?? null]), [['prefer', 'b'], ['not_reject', null]]);
  assert.deepEqual(disagreementOptions(best, photos), []); // лучший: спорить не с чем
  // записанное не предлагается снова
  const recorded = [{ photo_id: 'x', kind: 'prefer', other_id: 'b' }];
  assert.deepEqual(disagreementOptions(bad, photos, recorded).map((o) => o.kind), ['not_reject']);
  assert.deepEqual(disagreementOptions({ ...bad, verdict: { analyzed: false } }, photos), []);
  const byId = new Map(photos.map((p) => [p.id, p]));
  assert.equal(feedbackText({ kind: 'prefer', other_id: 'b' }, byId), 'вы отметили: лучше, чем b.jpg');
  assert.equal(feedbackText({ kind: 'not_reject', other_id: null }, byId), 'вы отметили: не брак');
});
