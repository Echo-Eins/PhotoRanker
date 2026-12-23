// Сквозной сценарий интерфейса отбора в Chrome без окна (DevTools Protocol, без puppeteer).
// Запускает tests/test_ui_e2e.py: node e2e_ui.mjs <порт DevTools> <адрес> <папка для импорта> <папка экспорта>.
// Печатает JSON: ошибки консоли и наблюдения; что записалось в каталог и на диск — проверяет pytest.
const [debugPort, url, importFolder, exportFolder] = process.argv.slice(2);
const version = await (await fetch(`http://127.0.0.1:${debugPort}/json/version`)).json();
const ws = new WebSocket(version.webSocketDebuggerUrl);
await new Promise((ok) => ws.addEventListener('open', ok));

let nextId = 1;
const pending = new Map();
const errors = [];
const requests = new Map();
ws.addEventListener('message', (event) => {
  const msg = JSON.parse(event.data);
  if (msg.id && pending.has(msg.id)) {
    const { ok, fail } = pending.get(msg.id);
    pending.delete(msg.id);
    if (msg.error) fail(new Error(JSON.stringify(msg.error)));
    else ok(msg.result);
  }
  if (msg.method === 'Network.requestWillBeSent') requests.set(msg.params.requestId, msg.params.request.url);
  if (msg.method === 'Network.loadingFailed' && !msg.params.canceled) errors.push(`${msg.params.errorText}: ${requests.get(msg.params.requestId)}`);
  if (msg.method === 'Runtime.exceptionThrown') {
    errors.push(msg.params.exceptionDetails.exception?.description ?? msg.params.exceptionDetails.text);
  }
  if (msg.method === 'Log.entryAdded' && msg.params.entry.level === 'error') errors.push(`${msg.params.entry.text} ${msg.params.entry.url ?? ''}`);
  if (msg.method === 'Runtime.consoleAPICalled' && ['error', 'warning'].includes(msg.params.type)) {
    errors.push(msg.params.args.map((a) => a.value ?? a.description).join(' '));
  }
});
const send = (method, params = {}, sessionId) => new Promise((ok, fail) => {
  const id = nextId++;
  pending.set(id, { ok, fail });
  ws.send(JSON.stringify({ id, method, params, sessionId }));
});
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

const { targetId } = await send('Target.createTarget', { url: 'about:blank' });
const { sessionId } = await send('Target.attachToTarget', { targetId, flatten: true });
const page = (method, params) => send(method, params, sessionId);
await page('Runtime.enable');
await page('Log.enable');
await page('Network.enable');
await page('Emulation.setDeviceMetricsOverride', { width: 1440, height: 900, deviceScaleFactor: 1, mobile: false });
const evaluate = async (expression) =>
  (await page('Runtime.evaluate', { expression, returnByValue: true, awaitPromise: true })).result.value;
const waitFor = async (expression, timeoutMs = 20000) => {
  const until = Date.now() + timeoutMs;
  while (Date.now() < until) {
    if (await evaluate(expression)) return true;
    await sleep(100);
  }
  throw new Error(`не дождались: ${expression}`);
};
const key = async (code, k = '', mods = {}) => {
  const modifiers = (mods.ctrl ? 2 : 0) | (mods.shift ? 8 : 0);
  await page('Input.dispatchKeyEvent', { type: 'keyDown', code, key: k, modifiers });
  await page('Input.dispatchKeyEvent', { type: 'keyUp', code, key: k, modifiers });
  await sleep(120);
};
const type = async (selector, text) => {
  await evaluate(`document.querySelector(${JSON.stringify(selector)}).focus()`);
  await page('Input.insertText', { text });
};
const click = (selector) => evaluate(`document.querySelector(${JSON.stringify(selector)}).click()`);
const decisions = () => evaluate(`fetch('/api/v1/shoots/' + location.hash.split('/')[2] + '/photos').then(r => r.json()).then(d => Object.fromEntries(d.photos.map(p => [p.path, [p.flag, p.rating]])))`);
const badges = () => evaluate(`[...document.querySelectorAll('.zoom-badge')].map(b => b.textContent)`);

const out = {};
try {
  await page('Page.navigate', { url });
  await waitFor(`document.querySelector('.shoot-card')`);
  out.cardsBefore = await evaluate(`document.querySelectorAll('.shoot-card').length`);

  // импорт второй папки через диалог
  await click('#toolbar .btn.primary');
  await waitFor(`document.querySelector('dialog[open] input[name=folder]')`);
  await type('dialog[open] input[name=folder]', importFolder);
  await click('dialog[open] button[value=ok]');
  await waitFor(`document.querySelectorAll('.shoot-card').length === ${out.cardsBefore + 1}`, 30000);
  out.cardsAfter = await evaluate(`document.querySelectorAll('.shoot-card').length`);

  // первая съёмка (старая — внизу списка): сетка
  await evaluate(`[...document.querySelectorAll('.shoot-card')].at(-1).querySelector('a.btn').click()`);
  await waitFor(`document.querySelectorAll('.cell').length > 0`);
  out.cells = await evaluate(`document.querySelectorAll('.cell').length`);
  out.groups = await evaluate(`document.querySelectorAll('.group-head').length`);

  // оценки: значки, чипы «Лучшие» и «Брак», «Отобрать лучшие» с подтверждением и отменой
  const shown = () => evaluate(`[...document.querySelectorAll('.cell')].map(c => c.dataset.path)`);
  const chipClick = (text) => evaluate(`[...document.querySelectorAll('#toolbar .chip')].find(b => b.textContent === ${JSON.stringify(text)}).click()`);
  out.verdictBadges = await evaluate(`Object.fromEntries([...document.querySelectorAll('.cell')].map(c => [c.dataset.path, c.querySelector('.verdict')?.textContent ?? null]))`);
  await chipClick('Лучшие');
  await sleep(200);
  out.bestShown = await shown();
  await chipClick('Лучшие');
  await chipClick('Брак');
  await sleep(200);
  out.rejectedShown = await shown();
  await chipClick('Брак');
  await sleep(200);
  await evaluate(`[...document.querySelectorAll('#toolbar .btn')].find(b => b.textContent === 'Отобрать лучшие').click()`);
  await waitFor(`document.querySelector('dialog[open] button[value=ok]')`);
  out.pickBestDialog = await evaluate(`document.querySelector('dialog[open] p').textContent`);
  await click('dialog[open] button[value=ok]');
  await waitFor(`[...document.querySelectorAll('.toast')].some(t => t.textContent.startsWith('Отобрано'))`);
  out.afterPickBest = await decisions();
  await key('KeyZ', 'z', { ctrl: true });
  await sleep(300);
  out.afterPickBestUndo = await decisions();
  await key('Home', 'Home');
  await key('KeyP', 'p'); // оставить первый; фокус уходит на второй
  await key('KeyX', 'x'); // отклонить второй
  await key('Digit3', '3'); // три звезды третьему
  await key('KeyZ', 'z', { ctrl: true }); // отменить звёзды
  await key('ArrowRight', 'ArrowRight');
  await key('ArrowRight', 'ArrowRight', { shift: true });
  await key('Digit2', '2'); // две звезды двум выделенным
  out.afterKeys = await decisions();
  out.status = await evaluate(`document.querySelector('.status-line').innerText`);

  // фильтр «Оставленные»
  await evaluate(`[...document.querySelectorAll('.seg button')].find(b => b.dataset.key === 'picks').click()`);
  await sleep(200);
  out.picksShown = await evaluate(`[...document.querySelectorAll('.cell')].map(c => c.dataset.path)`);
  await evaluate(`[...document.querySelectorAll('.seg button')].find(b => b.dataset.key === 'all').click()`);
  await sleep(200);

  // просмотр кадра со слоями и 100 %
  await key('Home', 'Home');
  await key('Enter', 'Enter');
  await waitFor(`document.querySelector('.panel .big-metric')`);
  out.verdictSection = await evaluate(`[...document.querySelectorAll('.panel section')].find(s => s.querySelector('h3')?.textContent === 'Оценка в серии')?.innerText ?? null`);
  await click('.measurements > summary');
  await waitFor(`document.querySelector('.measurements').open`);
  out.mainMetric = await evaluate(`[...document.querySelectorAll('.panel section')].find(s => s.querySelector('h3')?.textContent === 'Резкость главной цели')?.querySelector('.big-metric').innerText ?? null`);
  await key('KeyT', 't');
  out.layersTargets = await evaluate(`document.querySelectorAll('svg .ov-target').length`);
  await key('KeyF', 'f');
  out.layersEyes = await evaluate(`document.querySelectorAll('svg .ov-eye').length`);
  await key('KeyZ', 'z');
  await waitFor(`document.querySelector('.canvas img.hi.ready')`, 30000);
  out.zoomed = await badges();
  await key('ArrowRight', 'ArrowRight');
  await sleep(600);
  out.zoomedNext = await badges();
  out.position = await evaluate(`document.querySelector('#toolbar .muted').textContent`);
  await key('KeyZ', 'z');
  out.fitBack = await badges();

  // сравнение серии и «к глазам»
  await key('KeyC', 'c');
  await waitFor(`document.querySelectorAll('.pane').length >= 2`);
  await sleep(800);
  out.panes = await evaluate(`document.querySelectorAll('.pane').length`);
  await key('KeyZ', 'z');
  await sleep(300);
  out.compareZoom = await badges();

  // четыре кадра: первая панель сначала занимает весь экран, потом сетка 2×2 её сжимает —
  // «вписан» должен остаться «вписан», и «к глазам» — приблизить, а не вернуть
  await key('Escape', 'Escape');
  await waitFor(`document.querySelector('.cell')`);
  await key('KeyA', 'a', { ctrl: true });
  await key('KeyC', 'c');
  await waitFor(`document.querySelectorAll('.pane').length === 4`);
  await sleep(800);
  // вписан = касается краёв панели по одной стороне и нигде за них не выходит
  out.compare4Fitted = await evaluate(`[...document.querySelectorAll('.pane .stage')].map((st) => {
    const c = st.querySelector('.canvas');
    const [cw, ch, sw, sh] = [c.offsetWidth, c.offsetHeight, st.clientWidth, st.clientHeight];
    return cw <= sw + 1 && ch <= sh + 1 && (Math.abs(cw - sw) <= 1 || Math.abs(ch - sh) <= 1);
  })`);
  await key('KeyZ', 'z');
  await sleep(300);
  out.compare4Zoom = await badges();

  // справка
  await key('Escape', 'Escape');
  await waitFor(`document.querySelector('.cell')`);
  await key('Slash', '?', { shift: true });
  out.help = await evaluate(`document.querySelector('dialog[open] h2')?.textContent`);
  await click('dialog[open] button[value=cancel]');
  await sleep(150);

  // экспорт оставленных копиями: кнопка «Экспорт» съёмки — её карта в Атласе в режиме отбора;
  // «Оставленные (P)» — в выборку (снимок Атласа догоняет решения за секунды), затем окно
  await evaluate(`[...document.querySelectorAll('#toolbar .btn')].find(b => b.textContent === 'Экспорт').click()`);
  await waitFor(`document.querySelector('[data-source=atlas]')`);
  await click('[data-source=atlas]');
  await waitFor(`window.__atlas && window.__atlas.layout() && document.querySelector('.export-panel')`, 90000);
  await waitFor(`document.querySelector('.export-quick [data-add=picks]:not([disabled])')`, 30000);
  await click('.export-quick [data-add=picks]');
  await waitFor(`document.querySelectorAll('.export-thumb').length === 1`);
  await click('[data-export-go]');
  await waitFor(`document.querySelector('dialog[open] input[name=folder]')`);
  // место по умолчанию (папка снимков пользователя/PhotoRanker/<съёмка>) — заменить своим
  await waitFor(`document.querySelector('dialog[open] input[name=folder]').value !== ''`, 5000).catch(() => {});
  out.exportDefault = await evaluate(`document.querySelector('dialog[open] input[name=folder]').value`);
  await evaluate(`(() => { const i = document.querySelector('dialog[open] input[name=folder]'); i.focus(); i.value = ''; })()`);
  await type('dialog[open] input[name=folder]', exportFolder);
  await click('dialog[open] button[value=copy]');
  await waitFor(`[...document.querySelectorAll('.toast')].some(t => t.textContent.includes('Экспорт в'))`, 30000);
  out.exportToast = await evaluate(`[...document.querySelectorAll('.toast')].map(t => t.textContent).find(t => t.includes('Экспорт в'))`);
} catch (e) {
  errors.push(`сценарий: ${e.message}`);
}
console.log(JSON.stringify({ errors, ...out }));
process.exit(0);
