import test from 'node:test';
import assert from 'node:assert/strict';
import { analysisNotice, jobProgress } from '../../src/photoranker/web/static/ui/job-status.js';

const analysis = { id: 10, kind: 'analyze', state: 'done', title: 'Анализ «Съёмка»',
  result: { computed: 12, cached: 3, failed: 0, warnings: [], followup_job_id: 11 } };
const groups = { id: 11, kind: 'groups', title: 'Пересчёт групп', state: 'queued' };
const atlas = { id: 12, kind: 'atlas', title: 'Атлас', state: 'queued' };
const readyGroups = { ...groups, state: 'done', result: { followup_job_id: 12 } };

test('успех анализа кадров не объявляет готовыми ожидающие группы и Атлас', () => {
  for (const jobs of [[], [groups], [readyGroups, atlas]]) {
    const notice = analysisNotice(analysis, jobs);
    assert.equal(notice.kind, 'info');
    assert.equal(notice.pending, true);
    assert.doesNotMatch(notice.text, /Обработка завершена/);
  }
});

test('ошибка следующего задания видна даже при нуле ошибок анализа и быстром завершении', () => {
  for (const jobs of [[{ ...groups, state: 'failed', error: 'unable to open database file' }],
    [readyGroups, { ...atlas, state: 'failed', error: 'unable to open database file' }]]) {
    const notice = analysisNotice(analysis, jobs);
    assert.equal(notice.kind, 'error');
    assert.equal(notice.pending, false);
    assert.match(notice.text, /Обработка не завершена/);
    assert.match(notice.text, /unable to open database file/);
  }
});

test('успех — после всей цепочки; предупреждения и отмена не становятся зелёными', () => {
  const allDone = [readyGroups, { ...atlas, state: 'done' }];
  assert.equal(analysisNotice(analysis, allDone).kind, 'ok');
  assert.equal(analysisNotice(analysis, allDone).pending, false);
  for (const result of [{ warnings: ['не прочитан файл'] }, { failed: 1 }, { deferred: 1 }]) {
    assert.equal(analysisNotice({ ...analysis, result: { ...analysis.result, ...result } }, allDone).kind, 'warn');
  }
  assert.equal(analysisNotice(analysis, [{ ...groups, state: 'cancelled' }]).kind, 'warn');
});

test('старый сервер, чужие задания и цикл связей не дают ложного успеха', () => {
  assert.equal(analysisNotice({ ...analysis, result: { computed: 1 } }, []).kind, 'info');
  assert.equal(analysisNotice(analysis, [{ ...groups, state: 'done' }]).kind, 'info');
  assert.equal(analysisNotice(analysis, [{ ...groups, id: 99, state: 'done' }]).kind, 'info');
  assert.equal(analysisNotice(analysis, [{ ...groups, state: 'done', result: { followup_job_id: 11 } }]).kind, 'warn');
});

test('строка задания короткая: этап и проценты, перечень моделей — только в подробностях', () => {
  const analyze = { title: 'анализ «Фото для проекта»', state: 'running', done: 31, total: 100,
    message: 'этап 1 из 2: карта резкости, лица, глаза, люди и объекты, позы, сходство кадров, смысл кадров' };
  const p = jobProgress(analyze);
  assert.equal(p.short, 'этап 1 из 2 · 31 %');
  assert.equal(p.pct, 31);
  assert.match(p.detail, /карта резкости, лица, глаза/);
  assert.match(p.detail, /31 из 100/);
  // без числа кадров — этап без процентов; повтор заголовка («анализ») не нужен
  assert.equal(jobProgress({ ...analyze, total: 0, done: 0 }).short, 'этап 1 из 2');
  assert.equal(jobProgress({ ...analyze, message: 'анализ' }).short, '31 %');
  assert.equal(jobProgress({ ...analyze, message: '', total: 0 }).short, 'выполняется');
  const queued = jobProgress({ title: 'Атлас: раскладка и миниатюры', state: 'queued', done: 0, total: 0, message: '' });
  assert.deepEqual([queued.short, queued.pct], ['в очереди', null]);
});
