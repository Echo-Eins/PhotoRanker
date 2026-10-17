// Сквозной сценарий Атласа в Chrome без окна (docs/ATLAS.md, раздел 8) — один и тот же в
// 3D и в плоском режиме: «плоский режим умеет всё то же».
//   node e2e_atlas.mjs <порт DevTools> <адрес сервера> <режим 3d|2d> <имя события для поиска>
// Печатает JSON наблюдений; проверяет tests/test_atlas_e2e.py.
const [debugPort, base, mode, eventName] = process.argv.slice(2);
const version = await (await fetch(`http://127.0.0.1:${debugPort}/json/version`)).json();
const ws = new WebSocket(version.webSocketDebuggerUrl);
await new Promise((ok) => ws.addEventListener('open', ok));
let nextId = 1;
const pending = new Map();
const errors = [];
const networkErrors = [], requests = new Map();
ws.addEventListener('message', (event) => {
  const msg = JSON.parse(event.data);
  if (msg.id && pending.has(msg.id)) {
    const { ok, fail } = pending.get(msg.id);
    pending.delete(msg.id);
    if (msg.error) fail(new Error(JSON.stringify(msg.error)));
    else ok(msg.result);
  }
  if (msg.method === 'Runtime.exceptionThrown') errors.push(msg.params.exceptionDetails.exception?.description ?? msg.params.exceptionDetails.text);
  if (msg.method === 'Runtime.consoleAPICalled' && msg.params.type === 'error') errors.push(msg.params.args.map((a) => a.value ?? a.description).join(' '));
  if (msg.method === 'Network.requestWillBeSent') requests.set(msg.params.requestId, new URL(msg.params.request.url).pathname);
  if (msg.method === 'Network.loadingFailed') networkErrors.push({path:requests.get(msg.params.requestId),error:msg.params.errorText,canceled:msg.params.canceled});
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
// Указатель проходит через compositor: физическое окно вмещает viewport CDP.
const { windowId } = await send('Browser.getWindowForTarget', { targetId });
await send('Browser.setWindowBounds', { windowId, bounds: { width: 1440, height: 1000 } });
await page('Page.bringToFront');
await page('Runtime.enable');
await page('Network.enable');
await page('Emulation.setDeviceMetricsOverride', { width: 1440, height: 900, deviceScaleFactor: 1, mobile: false });
const evaluate = async (expression) => {
  const r = await page('Runtime.evaluate', { expression, returnByValue: true, awaitPromise: true });
  if (r.exceptionDetails) throw new Error(JSON.stringify(r.exceptionDetails));
  return r.result.value;
};
const waitFor = async (expression, timeoutMs = 20000) => {
  const until = Date.now() + timeoutMs;
  while (Date.now() < until) {
    if (await evaluate(expression)) return true;
    await sleep(100);
  }
  throw new Error(`не дождались: ${expression}`);
};
const key = async (code, k = '', mods = {}) => {
  const modifiers = (mods.alt ? 1 : 0) | (mods.ctrl ? 2 : 0) | (mods.shift ? 8 : 0);
  const vk = k === 'Enter' ? 13 : k === 'Escape' ? 27 : /^Digit\d$/.test(code) ? 48 + Number(code[5]) : 0;
  await page('Input.dispatchKeyEvent', { type: 'keyDown', code, key: k, modifiers, windowsVirtualKeyCode: vk });
  await page('Input.dispatchKeyEvent', { type: 'keyUp', code, key: k, modifiers });
  await sleep(150);
};
const mouse = async (type, x, y, mods = {}, buttons = 1) => {
  const modifiers = (mods.alt ? 1 : 0) | (mods.shift ? 8 : 0);
  await page('Input.dispatchMouseEvent', { type, x, y, button: 'left', buttons, modifiers, clickCount: 1 });
};
const stageBox = () => evaluate(`(() => { const r = document.querySelector('.atlas-stage').getBoundingClientRect(); return [r.left, r.top, r.width, r.height]; })()`);
const dist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);

const out = { mode };
try {
  await page('Page.navigate', { url: `${base}/#/atlas?mode=${mode}` });
  await waitFor(`window.__atlas && window.__atlas.mode() === '${mode}'`, 30000);
  out.n = await evaluate('window.__atlas.model.n');

  // Вход в группу одновременно с обновлением фильтров не теряет ожидающий Promise.
  if (mode === 'graph') {
    const completed = await evaluate(`(async () => {
      const a = window.__atlas;
      const g = a.model.groups.find(g => g.name === ${JSON.stringify(eventName)});
      const entering = a.enter(g.index);
      a.model.refilter();
      return Promise.race([entering.then(() => true), new Promise(r => setTimeout(() => r(false), 3000))]);
    })()`);
    if (!completed) throw new Error('вход в группу завис после обновления фильтров');
    await key('Backspace', 'Backspace');
  }

  // поиск: имя события → Enter → перелёт и фокус, крошки
  await evaluate(`document.querySelector('.atlas-search').focus()`);
  await page('Input.insertText', { text: eventName });
  await key('Enter', 'Enter');
  await sleep(600);
  // перелёт закончен: камера стоит (под нагрузкой перелёт дольше, чем пауза)
  let still = null;
  for (let k = 0; k < 60; k++) {
    const cam = await evaluate('JSON.stringify(window.__atlas.renderer().cameraState())');
    if (cam === still) break;
    still = cam;
    await sleep(250);
  }
  out.focus = await evaluate('window.__atlas.model.focusGroup?.name ?? null');
  out.crumbs = await evaluate(`[...document.querySelectorAll('#crumbs a, #crumbs .here')].map((e) => e.textContent)`);
  const centre = await evaluate(`(() => { const a = window.__atlas; const g = a.model.focusGroup; const b = a.renderer().bounds(g.members); return [b.centre, b.radius]; })()`);
  out.flyDistance = dist(await evaluate('window.__atlas.target()'), centre[0]);
  out.groupRadius = centre[1];
  out.visibleInFocus = await evaluate('window.__atlas.model.visible.reduce((a, b) => a + b, 0)');
  if (!(await evaluate('document.querySelector(".atlas-results").hidden'))) throw new Error('результаты поиска перекрыли карту после входа в группу');

  // выделение рамкой по всей сцене и решение P
  const [l, t, w, h] = await stageBox();
  out.selectionStart = await evaluate(`document.elementFromPoint(${l + 20}, ${t + 20})?.outerHTML.slice(0, 250)`);
  await mouse('mousePressed', l + 20, t + 20, { shift: true });
  await mouse('mouseMoved', l + w / 2, t + h / 2, { shift: true });
  // Последний pointermove может быть объединён браузером: решает точка отпускания.
  await mouse('mouseReleased', l + w - 20, t + h - 20, { shift: true }, 0);
  await sleep(300);
  out.selected = await evaluate('window.__atlas.model.selectedCount');
  await key('KeyP', 'p');
  await sleep(800);
  out.selectedIds = await evaluate('window.__atlas.model.selectedIndices().map((i) => window.__atlas.model.ids[i])');
  // рейтинг: Shift + цифра (цифры без Shift — раскладки); раскладка при этом не меняется
  await key('Digit4', '$', { shift: true });
  await waitFor('window.__atlas.model.selectedCount === 9 && window.__atlas.model.selectedIndices().every(i => window.__atlas.model.rating[i] === 4)');
  out.layoutAfterRating = await evaluate('window.__atlas.model.layout');
  out.ratingsInModel = await evaluate('window.__atlas.model.selectedIndices().map((i) => window.__atlas.model.rating[i])');

  // граф выбранного: один кадр
  await evaluate('window.__atlas.model.select([window.__atlas.model.focusGroup.members[0]])');
  // рёбра в пространстве у выделенного: соседи по времени в событии (пунктир — к позднему)
  await waitFor('window.__atlas.model.edges.length > 0', 10000);
  out.edges = await evaluate(`(() => { const m = window.__atlas.model; return m.edges.map((e) => [e.kind, m.t[e.a] <= m.t[e.b]]); })()`);
  out.edgesDrawn = await evaluate(`(() => { const r = window.__atlas.renderer(); return r.kind === '3d' ? !!r.edgeLines : true; })()`);
  await key('KeyG', 'g');
  await waitFor(`document.querySelectorAll('.atlas-rel .rel-node').length > 1`, 15000);
  out.graphNodes = await evaluate(`document.querySelectorAll('.atlas-rel .rel-node').length`);

  // экскурсия по событию: показывает кадр, Esc — стоп
  await evaluate('window.__atlas.model.select([])');
  await key('KeyT', 't');
  await waitFor(`!document.querySelector('.atlas-tour').hidden && document.querySelector('.atlas-tour img')`, 15000);
  out.tourCaption = await evaluate(`document.querySelector('.atlas-tour figcaption')?.textContent ?? ''`);
  await key('Escape', 'Escape');
  await sleep(300);
  out.tourStopped = await evaluate(`document.querySelector('.atlas-tour').hidden && !window.__atlas.tour.running`);

  // уровень вверх, лента времени: выделение — фильтр
  await key('Backspace', 'Backspace');
  await sleep(700);
  out.focusAfterUp = await evaluate('window.__atlas.model.focusGroup?.name ?? null');
  const tl = await evaluate(`(() => { const r = document.querySelector('.atlas-timeline').getBoundingClientRect(); return [r.left, r.top, r.width, r.height]; })()`);
  await mouse('mousePressed', tl[0] + 2, tl[1] + tl[3] / 2);
  await mouse('mouseMoved', tl[0] + tl[2] * 0.3, tl[1] + tl[3] / 2);
  await mouse('mouseReleased', tl[0] + tl[2] * 0.3, tl[1] + tl[3] / 2, {}, 0);
  await sleep(300);
  out.timeRange = await evaluate('window.__atlas.model.timeRange');
  out.visibleAfterTime = await evaluate('window.__atlas.model.visible.reduce((a, b) => a + b, 0)');
  await page('Input.dispatchMouseEvent', { type: 'mousePressed', x: tl[0] + 10, y: tl[1] + 10, button: 'left', buttons: 1, clickCount: 2 });
  await page('Input.dispatchMouseEvent', { type: 'mouseReleased', x: tl[0] + 10, y: tl[1] + 10, button: 'left', buttons: 0, clickCount: 2 });
  await evaluate(`document.querySelector('.atlas-timeline').dispatchEvent(new MouseEvent('dblclick', { bubbles: true }))`);
  await sleep(200);
  out.timeCleared = await evaluate('window.__atlas.model.timeRange === null');

  // мини-карта: щелчок — перелёт
  const before = await evaluate('window.__atlas.target()');
  const mm = await evaluate(`(() => { const r = document.querySelector('.atlas-minimap').getBoundingClientRect(); return [r.left, r.top, r.width, r.height]; })()`);
  await mouse('mousePressed', mm[0] + mm[2] * 0.2, mm[1] + mm[3] * 0.25);
  await mouse('mouseReleased', mm[0] + mm[2] * 0.2, mm[1] + mm[3] * 0.25, {}, 0);
  await evaluate(`document.querySelector('.atlas-minimap').dispatchEvent(new MouseEvent('click', { bubbles: true, clientX: ${mm[0] + mm[2] * 0.2}, clientY: ${mm[1] + mm[3] * 0.25} }))`);
  await sleep(900);
  out.minimapMoved = dist(before, await evaluate('window.__atlas.target()')) > 0.5;

  // раскладка «Время» клавишей 2, перетекание
  await key('Digit2', '2');
  await sleep(1000);
  out.layout = await evaluate('window.__atlas.model.layout');
  out.layoutButton = await evaluate(`document.querySelector('[data-layout].on')?.dataset.layout`);

  // адрес вида: перезагрузка — тот же вид
  await sleep(500);
  const hash = await evaluate('location.hash');
  out.hashHasLayout = hash.includes('layout=time');
  const cam = await evaluate('window.__atlas.renderer().cameraState()');
  await page('Page.reload');
  await waitFor(`window.__atlas && window.__atlas.model.layout === 'time'`, 30000);
  await sleep(500);
  const cam2 = await evaluate('window.__atlas.renderer().cameraState()');
  out.camRestored = cam.every((x, k) => Math.abs(x - cam2[k]) < 1.5);

  // сохранённый вид — на сервере
  await evaluate(`document.querySelector('[data-act=views]').click()`);
  await waitFor(`document.querySelector('dialog[open] input[name=name]')`);
  await evaluate(`document.querySelector('dialog[open] input[name=name]').value = 'Проверка ${mode}'`);
  await evaluate(`document.querySelector('dialog[open] button[value=save]').click()`);
  await sleep(600);
  out.views = await evaluate(`fetch('/api/v1/atlas/views').then((r) => r.json()).then((d) => d.views.map((v) => v.name))`);
} catch (e) {
  out.failure = String(e.stack ?? e);
  out.networkErrors = networkErrors;
  // что делала страница: статус, метки загрузки, ответы сервера (долгие — видно)
  out.page = await evaluate(`({
    status: document.querySelector('.atlas-status')?.textContent ?? null,
    atlas: Boolean(window.__atlas), mode: window.__atlas?.mode?.() ?? null,
    marks: performance.getEntriesByType('mark').map((m) => [m.name, Math.round(m.startTime)]),
    api: performance.getEntriesByType('resource').filter((r) => r.name.includes('/api/')).map((r) => [r.name.replace(location.origin, '').slice(0, 70), Math.round(r.startTime), Math.round(r.duration)]),
    view: document.querySelector('#view')?.innerText.slice(0, 160) ?? null,
  })`).catch((x) => String(x));
}
out.errors = errors;
console.log(JSON.stringify(out));
ws.close();
