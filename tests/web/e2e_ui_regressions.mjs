import assert from 'node:assert/strict';
const [port, url, shoot] = process.argv.slice(2);
const version = await (await fetch(`http://127.0.0.1:${port}/json/version`)).json();
const ws = new WebSocket(version.webSocketDebuggerUrl);
await new Promise((r) => ws.addEventListener('open', r));
let seq = 0;
const pending = new Map(), errors = [];
ws.addEventListener('message', ({ data }) => {
  const m = JSON.parse(data);
  if (m.id) {
    const p = pending.get(m.id); pending.delete(m.id);
    if (m.error) p.reject(m.error); else p.resolve(m.result);
  } else if (m.method === 'Runtime.exceptionThrown') errors.push(m.params.exceptionDetails.exception?.description ?? m.params.exceptionDetails.text);
});
const send = (method, params = {}, sessionId) => new Promise((resolve, reject) => {
  pending.set(++seq, { resolve, reject }); ws.send(JSON.stringify({ id: seq, method, params, sessionId }));
});
const { targetId } = await send('Target.createTarget', { url: 'about:blank' });
const { sessionId } = await send('Target.attachToTarget', { targetId, flatten: true });
// окно — не меньше страницы: колесо за краем настоящего окна браузер без окна теряет
const { windowId } = await send('Browser.getWindowForTarget', { targetId });
await send('Browser.setWindowBounds', { windowId, bounds: { width: 1440, height: 1000 } });
const page = (m, p) => send(m, p, sessionId);
const ev = async (expression) => {
  const r = await page('Runtime.evaluate', { expression, returnByValue: true, awaitPromise: true });
  if (r.exceptionDetails) throw new Error(JSON.stringify(r.exceptionDetails));
  return r.result.value;
};
const wait = async (q) => {
  for (let i = 0; i < 150; i++) {
    if (await ev(q)) return;
    await new Promise((r) => setTimeout(r, 100));
  }
  throw new Error(`timeout: ${q}`);
};
const key = async (code, key) => {
  await page('Input.dispatchKeyEvent', { type: 'keyDown', code, key });
  await page('Input.dispatchKeyEvent', { type: 'keyUp', code, key });
};
try {
  await page('Runtime.enable');
  await page('Emulation.setDeviceMetricsOverride', { width: 1440, height: 900, deviceScaleFactor: 1, mobile: false });
  await page('Page.navigate', { url: `${url}#/s/${shoot}` });
  await wait("document.querySelector('.cell')");
  await ev(`(async () => {
    window.api = (await import('/static/ui/api.js')).api;
    (await import('/static/ui/shell.js')).prefs.set('advance', false);
    window.st = await (await import('/static/ui/shoot.js')).loadShoot('${shoot}');
    window.small = st.photos.find(p => p.path === 'small.jpg');
    location.hash = '#/s/${shoot}/p/small.jpg';
  })()`);
  await wait("document.querySelector('.panel')");
  await ev(`api.decide('${shoot}', [{photo_id:small.id, rating:5}])`);
  await wait("st.byPath.get('small.jpg').rating === 5 && document.querySelectorAll('.star-btns .on').length === 5");
  await ev("st.decide(['small.jpg'], {type:'flag', flag:'pick'})");
  assert.equal(await ev(`api.photos('${shoot}').then(d => d.photos.find(p=>p.id===small.id).rating)`), 5);

  // A 128px image may fit at >100%; the exact zoom must still become 100%.
  await key('KeyZ', 'z');
  assert.equal(await ev("document.querySelector('.zoom-badge').textContent"), '100 %');

  // A late library response must not seize keyboard ownership from the grid.
  await ev(`(() => { const original = api.shoots; api.shoots = () => new Promise(resolve => {
    window.releaseLibrary = async () => { api.shoots = original; resolve(await original()); };
  }); location.hash='#/'; })()`);
  await wait("typeof releaseLibrary === 'function'");
  await ev(`location.hash='#/s/${shoot}'`);
  await wait("document.querySelector('.grid')");
  await ev('releaseLibrary()');
  await key('Home', 'Home');
  await key('KeyX', 'x');
  await wait("st.byPath.get(st.focus)?.choice === 'reject' && st.history.pending === 0");

  // A fetch begun before a successful local write cannot revert its acknowledgement.
  assert.equal(await ev(`(async () => {
    await st.reload();
    const previous = await api.photos('${shoot}');
    const fetchPhotos = api.photos;
    api.photos = () => { api.photos = fetchPhotos; return new Promise(r => window.releasePhotos = () => r(previous)); };
    const loading = st.reload();
    await st.decide(['small.jpg'], {type:'rate', rating:4});
    releasePhotos(); await loading;
    return st.byPath.get('small.jpg').rating;
  })()`), 4);

  // Failed undo keeps both the acknowledged state and the available undo entry.
  const undo = await ev(`(async () => {
    const before = st.history.done.length;
    const save = api.decide;
    api.decide = async () => { throw new Error('controlled offline'); };
    let failure = null;
    try { await st.undo(); } catch (e) { failure = e.message; } finally { api.decide = save; }
    return {before, after:st.history.done.length, rating:st.byPath.get('small.jpg').rating, failure};
  })()`);
  assert.equal(undo.before, undo.after); assert.equal(undo.rating, 4); assert.equal(undo.failure, 'controlled offline');

  // Compare subscribes to the same revisions as the viewer.
  await ev(`location.hash='#/s/${shoot}/c/small.jpg/portrait.jpg'`);
  await wait("document.querySelectorAll('.pane').length === 2");
  await ev(`api.decide('${shoot}', [{photo_id:small.id, rating:2}])`);
  await wait("st.byPath.get('small.jpg').rating === 2 && document.querySelector('.pane .stars')?.getAttribute('aria-label') === '2 из 5'");

  // A portrait needs the original by its long side; failure remains explicit and retryable.
  await ev(`window.originalUrl = api.originalUrl; api.originalUrl = () => '/missing-original'; location.hash='#/s/${shoot}/p/portrait.jpg'`);
  await wait("document.querySelector('.panel')?.textContent.includes('portrait')");
  await key('KeyZ', 'z');
  await wait("document.querySelector('.stage .loading')?.textContent.includes('не загрузился')");
  assert.match(await ev("document.querySelector('.zoom-badge').textContent"), /превью/);
  await ev("api.originalUrl=originalUrl; document.querySelector('.stage .loading').click()");
  await wait("document.querySelector('.hi.ready')");
  assert.equal(await ev("document.querySelector('.zoom-badge').textContent"), '100 %');
  // Atlas uses the same command engine and an atomic operation across shoots.
  assert.deepEqual(await ev(`(async () => {
    const {AtlasModel} = await import('/static/ui/atlas/model.js');
    const shots = (await api.shoots()).shoots;
    const other = shots.find(s => s.id !== '${shoot}');
    const p = (await api.photos(other.id)).photos[0];
    const model = new AtlasModel('library');
    model.ids = [small.id, p.id]; model.shoots = [{id:'${shoot}'}, other]; model.shoot = [0,1];
    const keys = [{shoot_id:'${shoot}',photo_id:small.id},{shoot_id:other.id,photo_id:p.id}];
    const before = (await api.readDecisions(keys)).items;
    await model.decide([0,1], {choice:'reject'});
    const changed = (await api.readDecisions(keys)).items.every(p => p.choice === 'reject');
    await model.undo();
    const undone = JSON.stringify((await api.readDecisions(keys)).items) === JSON.stringify(before);
    await model.redo();
    return [changed, undone, (await api.readDecisions(keys)).items.every(p => p.choice === 'reject')];
  })()`), [true, true, true]);

  // Frame analysis succeeds, but processing stays pending until groups and Atlas finish.
  await ev(`(async () => {
    window.jobUI = (await import('/static/ui/shell.js')).jobs;
    await jobUI.poll();
    api.jobs = async () => ({jobs: window.testJobs});
    window.testAnalysis = {id:9001, kind:'analyze', title:'Анализ «Проверка»', state:'running', result:null};
    window.testJobs = [testAnalysis];
    await jobUI.poll();
    document.querySelector('#toasts').replaceChildren();
    testAnalysis.state='done';
    testAnalysis.result={computed:1,cached:0,failed:0,followup_job_id:9002};
    await jobUI.poll();
  })()`);
  assert.equal(await ev("document.querySelectorAll('.toast.ok').length"), 0);
  assert.match(await ev("document.querySelector('#toasts').textContent"), /уточняется состояние/);
  // The failing job can start and finish between polls; the linked notice still updates.
  await ev(`testJobs.push({id:9002,kind:'groups',title:'Пересчёт групп',state:'failed',error:'unable to open database file'}); jobUI.poll()`);
  assert.equal(await ev("document.querySelectorAll('.toast.ok').length"), 0);
  assert.match(await ev("document.querySelector('.toast.error').textContent"), /Обработка не завершена.*Пересчёт групп[\s\S]*unable to open database file/);

  // A successful retry turns green only after its own Atlas finishes.
  await ev(`(async () => {
    window.retryAnalysis = {...testAnalysis,id:9003,state:'running',result:null};
    testJobs.push(retryAnalysis); await jobUI.poll();
    retryAnalysis.state='done'; retryAnalysis.result={computed:0,cached:1,failed:0,followup_job_id:9004};
    testJobs.push({id:9004,kind:'groups',title:'Пересчёт групп',state:'done',result:{followup_job_id:9005}},
      {id:9005,kind:'atlas',title:'Атлас',state:'running'});
    await jobUI.poll();
  })()`);
  assert.equal(await ev("document.querySelectorAll('.toast.ok').length"), 0);
  await ev("testJobs.find(j=>j.id===9005).state='done'; jobUI.poll()");
  assert.match(await ev("document.querySelector('.toast.ok').textContent"), /кадры, группы и Атлас готовы/);

  // Задания в шапке: длинный перечень этапа не переносится и не вылезает из шапки — строка хода
  // короткая, всё остальное — в подсказке и в списке по нажатию.
  await ev(`(() => {
    window.testJobs = [
      {id:9101, kind:'analyze', title:'анализ «Фото для проекта с очень длинным названием съёмки»', state:'running', done:31, total:100, cancellable:true,
       message:'этап 1 из 2: карта резкости, лица, глаза, люди и объекты, позы, сходство кадров, смысл кадров'},
      {id:9102, kind:'atlas', title:'Атлас: раскладка и миниатюры', state:'queued', done:0, total:0, message:''},
      {id:9103, kind:'groups', title:'пересчёт групп', state:'queued', done:0, total:0, message:''}];
    return jobUI.poll();
  })()`);
  const chips = await ev(`(() => {
    const bar = document.querySelector('.appbar').getBoundingClientRect();
    return [...document.querySelectorAll('#jobs .job')].map((j) => {
      const r = j.getBoundingClientRect(); const t = j.querySelector('.job-title'); const st = j.querySelector('.job-status');
      return { inside: r.top >= bar.top && r.bottom <= bar.bottom && r.right <= bar.right, status: st.textContent,
        oneLine: t.getClientRects().length === 1 && st.getClientRects().length === 1 && st.scrollHeight <= st.clientHeight + 1,
        titleWidth: Math.round(t.getBoundingClientRect().width), tip: j.querySelector('.job-open').title };
    });
  })()`);
  assert.equal(chips.length, 2);
  assert.deepEqual(chips.map((c) => [c.inside, c.oneLine, c.status]), [[true, true, 'этап 1 из 2 · 31 %'], [true, true, 'в очереди']]);
  assert.ok(chips.every((c) => c.titleWidth >= 150), JSON.stringify(chips));
  assert.match(chips[0].tip, /карта резкости, лица, глаза, люди и объекты, позы, сходство кадров, смысл кадров/);
  assert.equal(await ev("document.querySelector('#jobs .job-more')?.textContent"), '+1');
  await ev("document.querySelector('#jobs .job-open').click()");
  assert.equal(await ev("document.querySelectorAll('.jobs-pop .jobs-pop-item').length"), 3);
  assert.match(await ev("document.querySelector('.jobs-pop').textContent"), /сходство кадров, смысл кадров[\s\S]*31 из 100/);
  await key('Escape', 'Escape');
  assert.equal(await ev("Boolean(document.querySelector('.jobs-pop'))"), false);
  await ev("testJobs = []; jobUI.poll()");

  // Ошибка висит, пока её не закроют, с кнопкой «Скопировать текст»; повтор не плодит копий;
  // остальное уходит само.
  const notices = await ev(`(async () => {
    const shell = await import('/static/ui/shell.js');
    document.querySelector('#toasts').replaceChildren();
    const a = shell.toast('Анализ: ошибка\\nмодели: нет памяти', 'error', 3000);
    const b = shell.toast('Анализ: ошибка\\nмодели: нет памяти', 'error');
    const info = shell.toast('готово', 'info', 50);
    await new Promise((r) => setTimeout(r, 300));
    return { same: a === b, errors: document.querySelectorAll('#toasts .toast.error').length, timer: a.closeTimer ?? null,
      actions: [...a.querySelectorAll('.toast-actions button')].map((x) => x.textContent), infoGone: !info.isConnected };
  })()`);
  assert.deepEqual(notices, { same: true, errors: 1, timer: null, actions: ['Скопировать текст'], infoGone: true });
  // «Скопировать текст»: в буфер, а без доступа к нему — выделить текст для Ctrl+C
  const copied = await ev(`(async () => {
    const t = document.querySelector('#toasts .toast.error');
    t.querySelector('[data-copy]').click();
    await new Promise((r) => setTimeout(r, 200));
    return { label: t.querySelector('[data-copy]').textContent, selected: getSelection().toString(), text: t.querySelector('.text').textContent };
  })()`);
  assert.ok(copied.label === 'Скопировано' || (copied.label === 'Текст выделен — Ctrl+C' && copied.selected === copied.text), JSON.stringify(copied));
  await ev("document.querySelector('#toasts .toast.error .toast-close').click()");
  assert.equal(await ev("document.querySelectorAll('#toasts .toast.error').length"), 0);

  // Вписанный кадр — над панелью снизу; колесо отдаляет дальше «вписать», проходя его с остановкой.
  await ev("document.querySelector('.photo-dock [data-action=fit]').click()");
  const stageInfo = `(() => { const c = document.querySelector('.loupe .canvas').getBoundingClientRect(); const d = document.querySelector('.photo-dock').getBoundingClientRect();
    const s = document.querySelector('.loupe .stage'); const r = s.getBoundingClientRect();
    return { above: c.bottom <= d.top, badge: document.querySelector('.zoom-badge').textContent, out: s.classList.contains('zoomed-out'), x: r.left + r.width / 2, y: r.top + r.height / 3 }; })()`;
  const fit = await ev(stageInfo);
  assert.ok(fit.above, JSON.stringify(fit));
  const pct = (b) => Number(b.split(' ')[0]);
  const wheel = async (deltaY) => { await page('Input.dispatchMouseEvent', { type: 'mouseWheel', x: fit.x, y: fit.y, deltaX: 0, deltaY }); await new Promise((r) => setTimeout(r, 150)); };
  await wheel(400);
  const out = await ev(stageInfo);
  assert.ok(out.out && pct(out.badge) < pct(fit.badge), JSON.stringify([fit, out]));
  await wheel(-3000);
  const back = await ev(stageInfo);
  assert.deepEqual([back.badge, back.out, back.above], [fit.badge, false, true]);
  await wheel(-400);
  assert.ok(pct((await ev(stageInfo)).badge) > pct(fit.badge));

  assert.deepEqual(errors, []);
  console.log(JSON.stringify({ ok: true, scenarios: 13, errors }));
} finally {
  await send('Target.closeTarget', { targetId }); ws.close();
}
