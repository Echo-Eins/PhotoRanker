import { test } from 'node:test';
import assert from 'node:assert/strict';
import { applyOffsets, translateHub, updateBounds } from '../../src/photoranker/web/static/ui/atlas/manual-layout.js';

const layout = () => ({ mode: 'time', pos: new Float32Array([0, 0, 2, 0, 20, 20]), hubs: [
  { group: 1, key: 'group:1', members: [0, 1], x: 1, y: 0, labelX: 1, labelY: -3 },
  { group: 0, key: 'group:0', members: [2], x: 20, y: 20, labelX: 20, labelY: 17 },
], edges: [{ a: 0, b: 1 }] });

test('перемещение сохраняет состав и внутреннюю геометрию группы, сосед не движется', () => {
  const l = layout();
  translateHub(l, 0, 8, -4); updateBounds(l);
  assert.deepEqual([...l.pos], [8, -4, 10, -4, 20, 20]);
  assert.deepEqual(l.hubs[0].members, [0, 1]);
  assert.equal(l.hubs[0].labelY, -7);
  assert.ok(l.bounds.y0 < -7);
  assert.deepEqual(l.edges, [{ a: 0, b: 1 }]);
});

test('сохранённые позиции привязаны к id группы, а не к индексу в новом ответе сервера', () => {
  const l = layout();
  applyOffsets(l, { 'group:event-a': [3, 7] }, [{ id: 'event-b' }, { id: 'event-a' }]);
  assert.deepEqual([...l.pos], [3, 7, 5, 7, 20, 20]);
});

test('вид внутри группы и неверные сохранённые смещения не изменяют координаты', () => {
  const l = layout(); l.mode = 'focus';
  applyOffsets(l, { 'group:event-a': [3, 7] }, [{ id: 'event-b' }, { id: 'event-a' }]);
  l.mode = 'time';
  applyOffsets(l, { 'group:event-a': [NaN, 7], 'group:event-b': ['1', 2] }, [{ id: 'event-b' }, { id: 'event-a' }]);
  assert.deepEqual([...l.pos], [0, 0, 2, 0, 20, 20]);
});
