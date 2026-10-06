// Логика страницы разметки. Запуск: node --test tests/web/ (pytest запускает его сам).
import assert from 'node:assert/strict';
import { test } from 'node:test';

import {
  History,
  canonicalSeries,
  cycleLevel,
  decisionsFromSeries,
  formatDelta,
  nextUndecided,
  parseTime,
  previewSize,
  samePartition,
  seriesFromDecisions,
  seriesMembers,
} from '../../src/photoranker/web/static/core.js';

test('серии из решений: «новая» открывает, «та же» продолжает, пустые не нумеруются', () => {
  assert.deepEqual(seriesFromDecisions(['new', 'same', 'same', 'new', 'same', 'new']), [1, 1, 1, 2, 2, 3]);
  assert.deepEqual(seriesFromDecisions(['same', 'same']), [1, 1]);
  assert.deepEqual(seriesFromDecisions(['new', null, 'same', null]), [1, null, 1, null]);
  assert.deepEqual(seriesFromDecisions([]), []);
});

test('решения и серии переводятся туда и обратно без потерь (для непрерывных серий)', () => {
  const cases = [
    [1, 1, 2, 2, 2, 3],
    [1, null, 1, 2, null],
    [5, 5, 9],
    [null, null],
  ];
  for (const series of cases) {
    const back = seriesFromDecisions(decisionsFromSeries(series));
    assert.ok(samePartition(series, back), JSON.stringify({ series, back }));
  }
  // Разорванная серия (1, 2, 1) по правилам невозможна: становится тремя сериями.
  const torn = [1, 2, 1];
  assert.deepEqual(seriesFromDecisions(decisionsFromSeries(torn)), [1, 2, 3]);
  assert.equal(samePartition(torn, [1, 2, 3]), false);
});

test('изменение решения в середине перенумеровывает последующие серии', () => {
  const decisions = ['new', 'same', 'same', 'new', 'same'];
  decisions[2] = 'new';
  assert.deepEqual(seriesFromDecisions(decisions), [1, 1, 2, 3, 3]);
});

test('канонические номера и члены серий', () => {
  assert.deepEqual(canonicalSeries([7, 7, 3, null, 3, 9]), [1, 1, 2, null, 2, 3]);
  assert.deepEqual([...seriesMembers([1, 1, null, 2]).entries()], [[1, [0, 1]], [2, [3]]]);
});

test('уровни дефекта по кругу, следующий неразмеченный кадр', () => {
  assert.deepEqual([0, 1, 2, undefined].map(cycleLevel), [1, 2, 0, 1]);
  assert.equal(nextUndecided(['new', null, 'same', null], 2), 3);
  assert.equal(nextUndecided(['new', null, 'same'], 2), 1);
  assert.equal(nextUndecided(['new', 'same'], 0), -1);
});

test('время и подписи разницы', () => {
  const a = parseTime('2026-09-14 15:02:11.40');
  const b = parseTime('2026-09-14 15:02:11.80');
  assert.equal(b - a, 400);
  assert.equal(parseTime(''), null);
  assert.equal(parseTime('14.09.2026'), null);
  assert.equal(formatDelta(400), '+0,4 с');
  assert.equal(formatDelta(42_000), '+42 с');
  assert.equal(formatDelta(180_000), '+3 мин');
  assert.equal(formatDelta(-1500), '−1,5 с');
  assert.equal(formatDelta(null), '');
});

test('размер превью округляется вверх до кэшируемого', () => {
  assert.equal(previewSize(100), 320);
  assert.equal(previewSize(1500), 1920);
  assert.equal(previewSize(9999), 3840);
});

test('отмена и повтор не делят состояние с текущим', () => {
  const h = new History(2);
  let s = { v: [1] };
  h.record(s);
  s = { v: [1, 2] };
  h.record(s);
  s = { v: [1, 2, 3] };
  s = h.undo(s);
  assert.deepEqual(s, { v: [1, 2] });
  s.v.push(99); // правка восстановленного снимка не портит историю
  s = h.redo(s);
  assert.deepEqual(s, { v: [1, 2, 3] });
  h.record({ v: [0] });
  assert.equal(h.past.length, 2); // предел
  assert.equal(h.future.length, 0); // новая правка обнуляет повтор
});
