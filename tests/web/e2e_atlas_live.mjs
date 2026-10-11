// Атлас пополняется на глазах (docs/ATLAS.md, раздел 2): страница открыта, сервер добавляет
// кадры — событие `atlas`, разница, новые кадры в сцене; выделение и камера — те же.
//   node e2e_atlas_live.mjs <порт DevTools> <адрес сервера> <режим 3d|2d>
// Печатает «ready», когда страница готова (pytest тогда добавляет кадры), затем JSON.
const [debugPort, base, mode] = process.argv.slice(2);
const version = await (await fetch(`http://127.0.0.1:${debugPort}/json/version`)).json();
const ws = new WebSocket(version.webSocketDebuggerUrl);
await new Promise((ok) => ws.addEventListener('open', ok));
let nextId = 1;
const pending = new Map();
const errors = [];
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
await page('Emulation.setDeviceMetricsOverride', { width: 1440, height: 900, deviceScaleFactor: 1, mobile: false });
const evaluate = async (expression) => (await page('Runtime.evaluate', { expression, returnByValue: true, awaitPromise: true })).result.value;
const waitFor = async (expression, timeoutMs) => {
  const until = Date.now() + timeoutMs;
  while (Date.now() < until) {
    if (await evaluate(expression)) return true;
    await sleep(200);
  }
  throw new Error(`не дождались: ${expression}`);
};

const out = { mode };
try {
  await page('Page.navigate', { url: `${base}/#/atlas?mode=${mode}` });
  await waitFor(`window.__atlas && window.__atlas.mode() === '${mode}'`, 30000);
  await sleep(800);
  out.n0 = await evaluate('window.__atlas.model.n');
  await evaluate('window.__atlas.model.select([0, 1, 2])');
  out.selected0 = await evaluate('window.__atlas.model.selectedIndices().map((i) => window.__atlas.model.ids[i])');
  out.cam0 = await evaluate('window.__atlas.renderer().cameraState()');
  console.log('ready');
  await waitFor(`window.__atlas.model.n > ${out.n0}`, 150000);
  await sleep(1500); // перетекание и подмена страниц
  out.n1 = await evaluate('window.__atlas.model.n');
  out.selected1 = await evaluate('window.__atlas.model.selectedIndices().map((i) => window.__atlas.model.ids[i])');
  out.cam1 = await evaluate('window.__atlas.renderer().cameraState()');
  out.drawn = await evaluate(`(() => {
    const r = window.__atlas.renderer();
    if (r.kind === '3d') return r.points.geometry.attributes.aFrom.count;
    return r.currentFlat().length / 2;
  })()`);
  out.cards = await evaluate(`(() => {
    const r = window.__atlas.renderer(); const m = window.__atlas.model;
    return r.kind === '3d' ? r.cards.reduce((a, c) => a + c.geometry.instanceCount, 0) : m.cell.filter((c) => c >= 0).length;
  })()`);
  out.cells = await evaluate('Array.from(window.__atlas.model.cell).filter((c) => c >= 0).length');
  out.status = await evaluate(`document.querySelector('.atlas-status').textContent`);
  out.visible = await evaluate('window.__atlas.model.visible.reduce((a, b) => a + b, 0)');
} catch (e) {
  out.failure = String(e.stack ?? e);
}
out.errors = errors;
console.log(JSON.stringify(out));
ws.close();
