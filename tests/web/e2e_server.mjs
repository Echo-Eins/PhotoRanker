// Страница «Сервер» в Chrome без окна: состояние, новый код сопряжения с QR, сопряжение
// устройства, его отзыв через диалог. Запускает tests/test_ui_e2e.py:
// node e2e_server.mjs <порт DevTools> <адрес> [снимок.png]. Печатает JSON наблюдений.
const [debugPort, url, shot, pairShot] = process.argv.slice(2);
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

const click = (selector) => evaluate(`document.querySelector(${JSON.stringify(selector)}).click()`);

await page('Page.enable');
await page('Page.navigate', { url: `${url}#/server` });
await waitFor(`document.querySelector('#srv-status dl.facts') !== null`);
await waitFor(`document.querySelector('#srv-new-code') !== null`);
const statusText = await evaluate(`document.querySelector('#srv-status').innerText`);
await click('#srv-new-code');
await waitFor(`document.querySelector('.pairing .code') !== null`);
const code = (await evaluate(`document.querySelector('.pairing .code').textContent`)).replace(/\s/g, '');
const qr = await evaluate(`document.querySelector('.pairing .qr svg') !== null`);
const left = await evaluate(`document.querySelector('#srv-left').textContent`);
if (pairShot) {
  const { data } = await page('Page.captureScreenshot', { format: 'png' });
  (await import('node:fs')).writeFileSync(pairShot, Buffer.from(data, 'base64'));
}
// устройство входит этим кодом (как приложение)
const paired = await (await fetch(`${url}api/v1/pair`, {
  method: 'POST', headers: { 'Content-Type': 'application/json', 'X-PhotoRanker': '1' },
  body: JSON.stringify({ code, name: 'Ноутбук Ани', kind: 'app' }),
})).json();
// список устройств — после обновления страницы
await page('Page.reload');
await waitFor(`document.querySelector('[data-revoke]') !== null`);
const listed = await evaluate(`[...document.querySelectorAll('table.devices tbody tr td:first-child')].map((td) => td.textContent)`);
if (shot) {
  const { data } = await page('Page.captureScreenshot', { format: 'png' });
  (await import('node:fs')).writeFileSync(shot, Buffer.from(data, 'base64'));
}
await click('[data-revoke]');
await waitFor(`document.querySelector('dialog[open] .btn.danger') !== null`);
await click('dialog[open] .btn.danger');
await waitFor(`document.querySelector('tr.revoked') !== null`);
const tokenNow = await fetch(`${url}api/v1/shoots`, { headers: { Authorization: `Bearer ${paired.token}` } });
console.log(JSON.stringify({
  errors, statusHasDisk: statusText.includes('Диск'), code, qr, left, listed,
  deviceName: paired.device?.name, revokedStatus: tokenNow.status,
}));
ws.close();
