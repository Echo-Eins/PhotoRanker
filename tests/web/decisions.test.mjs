import { test } from 'node:test';
import assert from 'node:assert/strict';
import { DecisionJournal } from '../../src/photoranker/web/static/ui/decisions.js';

function fixture(initial = { choice: 'best', rating: 3, color: 'red' }) {
  let shown = { ...initial };
  let saved = { ...initial };
  const calls = [];
  let fail = false;
  const journal = new DecisionJournal({
    read: () => shown,
    paint: (items) => { for (const { value } of items) Object.assign(shown, value); },
    write: async (items) => {
      calls.push(items);
      if (fail) { fail = false; throw new Error('offline'); }
      for (const { key, expected, ...patch } of items) {
        for (const [f, v] of Object.entries(expected)) if (saved[f] !== v) throw new Error('conflict');
        Object.assign(saved, patch);
      }
      return [{ key: 'a', value: { ...saved } }];
    },
    refresh: async () => { shown = { ...saved }; },
  });
  return { journal, calls, shown: () => shown, saved: () => saved, fail: () => { fail = true; }, remote: (p) => Object.assign(saved, p) };
}

test('flag command preserves a remote rating; undo restores best and never sends unrelated fields', async () => {
  const f = fixture();
  f.remote({ rating: 5 });
  await f.journal.execute(['a'], { choice: 'reject' });
  assert.deepEqual(f.calls[0], [{ key: 'a', choice: 'reject', expected: { choice: 'best' } }]);
  assert.equal(f.shown().rating, 5);
  await f.journal.undo();
  assert.deepEqual(f.saved(), { choice: 'best', rating: 5, color: 'red' });
  await f.journal.redo();
  assert.equal(f.saved().choice, 'reject');
});

test('a failed undo or redo preserves the displayed state and history', async () => {
  const f = fixture();
  await f.journal.execute(['a'], { rating: 4 });
  f.fail();
  await assert.rejects(f.journal.undo(), /offline/);
  assert.equal(f.shown().rating, 4);
  assert.equal(f.journal.done.length, 1);
  assert.equal(f.journal.undone.length, 0);
  await f.journal.undo();
  f.fail();
  await assert.rejects(f.journal.redo(), /offline/);
  assert.equal(f.shown().rating, 3);
  assert.equal(f.journal.done.length, 0);
  assert.equal(f.journal.undone.length, 1);
});

test('failure of an older command cannot revert a newer successful command', async () => {
  const f = fixture();
  f.fail();
  const first = f.journal.execute(['a'], { choice: 'reject' });
  const second = f.journal.execute(['a'], { rating: 5 });
  await assert.rejects(first, /offline/);
  await second;
  assert.deepEqual(f.shown(), { choice: 'best', rating: 5, color: 'red' });
  assert.equal(f.journal.done.length, 1);
  await f.journal.idle;
  assert.equal(f.journal.pending, 0);
});

test('undo refuses to overwrite the same field changed by another client', async () => {
  const f = fixture();
  await f.journal.execute(['a'], { rating: 4 });
  f.remote({ rating: 5 });
  await assert.rejects(f.journal.undo(), /conflict/);
  assert.equal(f.shown().rating, 5);
  assert.equal(f.journal.done.length, 1);
});

test('empty or unchanged commands do not erase redo history', async () => {
  const f = fixture();
  await f.journal.execute(['a'], { rating: 4 });
  await f.journal.undo();
  assert.equal(await f.journal.execute([], { choice: null }), false);
  assert.equal(await f.journal.execute(['a', 'a'], { rating: 3 }), false);
  assert.equal(f.journal.undone.length, 1);
});
