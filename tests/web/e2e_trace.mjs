// Журнал решений в режиме разработчика, в Chrome без окна (DevTools Protocol): Shift+J
// включает режим, J в сетке — журнал съёмки со сводкой цикла (видят → решает → сомневается →
// спрашивает → человек), новый анализ дописывается без перезагрузки; из журнала — в кадр, там
// панель «Как решала система» с исполнителем каждого шага; кадр серии — щелчком; J прячет,
// Shift+J выключает. Запускает tests/test_trace_e2e.py:
// node e2e_trace.mjs <порт DevTools> <адрес съёмки> <папка снимков экрана> <адрес запуска анализа>.
import { mkdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const [debugPort, url, shots, analyzeUrl] = process.argv.slice(2);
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
await page('Emulation.setDeviceMetricsOverride', { width: 1440, height: 900, deviceScaleFactor: 1, mobile: false });
const evaluate = async (expression) =>
  (await page('Runtime.evaluate', { expression, returnByValue: true, awaitPromise: true })).result.value;
const waitFor = async (expression, timeoutMs = 30000) => {
  const until = Date.now() + timeoutMs;
  while (Date.now() < until) {
    if (await evaluate(expression)) return true;
    await sleep(100);
  }
  throw new Error(`не дождались: ${expression}`);
};
const key = async (code, k = '', mods = {}) => {
  const modifiers = (mods.shift ? 8 : 0);
  await page('Input.dispatchKeyEvent', { type: 'keyDown', code, key: k, modifiers });
  await page('Input.dispatchKeyEvent', { type: 'keyUp', code, key: k, modifiers });
  await sleep(120);
};
const shot = async (name) => {
  if (!shots) return;
  mkdirSync(shots, { recursive: true });
  const { data } = await page('Page.captureScreenshot', { format: 'png' });
  writeFileSync(join(shots, `${name}.png`), Buffer.from(data, 'base64'));
};
const visible = (sel) => `(() => { const e = document.querySelector('${sel}'); return Boolean(e && !e.hidden && e.offsetParent !== null); })()`;

const out = {};
try {
  await page('Page.navigate', { url });
  await waitFor(`document.querySelectorAll('.cell').length === 3`);
  out.devButtonBefore = await evaluate(visible('#toolbar .dev-only'));
  await key('KeyJ', 'J', { shift: true });
  out.devMode = await evaluate(`document.body.classList.contains('dev-mode')`);
  out.devButton = await evaluate(visible('#toolbar .dev-only'));

  // журнал съёмки
  await key('KeyJ', 'j');
  await waitFor(`document.querySelectorAll('.journal-row').length > 0`);
  out.cards = await evaluate(`[...document.querySelectorAll('.journal-card')].map(c => c.innerText.replace(/\\s+/g, ' ').trim())`);
  out.actors = await evaluate(`[...new Set([...document.querySelectorAll('.journal-actor')].map(a => a.textContent.trim()))]`);
  out.doubt = await evaluate(`[...document.querySelectorAll('.journal-row.level-doubt .journal-text')].map(t => t.textContent.trim().slice(0, 120))`);
  out.gridGivesWay = await evaluate(`document.querySelector('.journal-open > .scroll') !== null`);
  await shot('trace-journal');

  // новый анализ — журнал дописывается по событиям, без перезагрузки страницы
  const rows = await evaluate(`document.querySelectorAll('.journal-row:not(.live)').length`);
  await evaluate(`fetch(${JSON.stringify(analyzeUrl)}, { method: 'POST', headers: { 'X-PhotoRanker': '1', 'Content-Type': 'application/json' }, body: JSON.stringify({ force: true }) }).then(r => r.status)`);
  await waitFor(`document.querySelectorAll('.journal-row:not(.live)').length > ${rows}`, 30000);
  out.liveAppended = true;

  // из журнала — в спорный кадр
  await evaluate(`document.querySelector('.journal-row.level-doubt [data-open]').click()`);
  await waitFor(`document.querySelector('.loupe') !== null`);
  await waitFor(`document.querySelectorAll('.trace-step').length > 5`);
  out.panelVisible = await evaluate(visible('.trace-panel'));
  out.groups = await evaluate(`[...document.querySelectorAll('.trace-group h4')].map(h => h.firstChild.textContent)`);
  out.steps = await evaluate(`[...document.querySelectorAll('.trace-step')].map(s => ({ actor: s.querySelector('.trace-head b').textContent, status: [...s.classList].find(c => ['ok','error','pending','blocked','skipped','waiting','running'].includes(c)), summary: s.querySelector('.trace-summary').textContent.slice(0, 120) }))`);
  out.cycle = await evaluate(`[...document.querySelectorAll('.trace-node')].map(n => n.textContent.trim() + ':' + n.className.replace('trace-node', '').trim())`);
  out.members = await evaluate(`document.querySelectorAll('.trace-series button').length`);
  // вписанный кадр не уходит под панель
  out.photoClear = await evaluate(`(() => { const p = document.querySelector('.trace-panel').getBoundingClientRect(); const c = document.querySelector('.canvas img').getBoundingClientRect(); return c.left >= p.right - 1; })()`);
  await shot('trace-photo');

  // другой кадр серии — щелчком по миниатюре
  const before = await evaluate(`document.querySelector('.trace-name').textContent`);
  await evaluate(`document.querySelector('.trace-series button:not(.self)').click()`);
  await waitFor(`document.querySelector('.trace-name')?.textContent && document.querySelector('.trace-name').textContent !== ${JSON.stringify(before)}`);
  out.switched = true;

  await key('KeyJ', 'j');
  out.hiddenByJ = !(await evaluate(visible('.trace-panel')));
  await key('KeyJ', 'j');
  await waitFor(visible('.trace-panel'));
  await key('KeyJ', 'J', { shift: true });
  out.devOff = !(await evaluate(`document.body.classList.contains('dev-mode')`)) && !(await evaluate(visible('.trace-panel')));
} catch (e) {
  errors.push(String(e?.stack ?? e));
}
out.errors = errors;
console.log(JSON.stringify(out));
ws.close();
process.exit(0);
