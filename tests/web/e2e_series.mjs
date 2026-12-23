// Исправление серий в сетке, в Chrome без окна (DevTools Protocol): сомнительная граница,
// фильтр «Границы серий», S — новая серия с кадра, «Отменить» в уведомлении, M — объединить,
// «Отдельной серией» для выделенных. Запускает tests/test_series_edit_e2e.py:
// node e2e_series.mjs <порт DevTools> <адрес съёмки> [папка снимков экрана]. Печатает JSON.
import { mkdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const [debugPort, url, shots] = process.argv.slice(2);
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
const count = () => evaluate(`document.querySelectorAll('.group-head').length`);
const heads = () => evaluate(`[...document.querySelectorAll('.group-head')].map(h => ({
  text: h.innerText.replace(/\\s+/g, ' ').trim(), title: h.title,
  doubt: h.querySelector('.series-doubt')?.textContent ?? null,
}))`);
const clickCell = (path, shift = false) => evaluate(`(() => {
  const el = document.querySelector('.cell[data-path=${JSON.stringify(path)}]');
  el.dispatchEvent(new MouseEvent('click', { bubbles: true, shiftKey: ${shift} }));
})()`);
const toastAction = (label) => evaluate(`(() => {
  const b = [...document.querySelectorAll('.toast .toast-actions button')].find(x => x.textContent === ${JSON.stringify(label)});
  if (b) b.click();
  return Boolean(b);
})()`);
const shot = async (name) => {
  if (!shots) return;
  mkdirSync(shots, { recursive: true });
  const { data } = await page('Page.captureScreenshot', { format: 'png' });
  writeFileSync(join(shots, `${name}.png`), Buffer.from(data, 'base64'));
};
const lastToast = () => evaluate(`[...document.querySelectorAll('.toast .text')].map(t => t.textContent).at(-1) ?? null`);

const out = {};
try {
  await page('Page.navigate', { url });
  await waitFor(`document.querySelectorAll('.cell').length === 8`);
  // серии по сходству
  await evaluate(`(() => { const s = document.querySelector('select[aria-label="Серии"]'); s.value = 'similar'; s.dispatchEvent(new Event('change')); })()`);
  await waitFor(`document.querySelectorAll('.group-head').length === 2`);
  out.initial = await heads();
  await shot('series-initial');

  // фильтр «Границы серий» — только серия, где «две?»
  const chip = `[...document.querySelectorAll('#toolbar .chip')].find(b => b.textContent === 'Границы серий')`;
  await evaluate(`${chip}.click()`);
  await sleep(200);
  out.boundariesFilter = await count();
  await evaluate(`${chip}.click()`);
  await waitFor(`document.querySelectorAll('.group-head').length === 2`);

  // S на первом кадре второй сцены — она становится серией
  await clickCell('04.jpg');
  await key('KeyS', 's');
  await waitFor(`[...document.querySelectorAll('.toast .text')].some(t => t.textContent.startsWith('С этого кадра'))`);
  out.splitToast = await lastToast();
  await waitFor(`document.querySelectorAll('.group-head').length === 3`);
  out.afterSplit = await heads();
  await shot('series-split');

  // «Отменить» в уведомлении — как было
  out.undoClicked = await toastAction('Отменить');
  await waitFor(`document.querySelectorAll('.group-head').length === 2`);

  // M на первом кадре третьей сцены — объединить с предыдущей
  await clickCell('07.jpg');
  await key('KeyM', 'm');
  await waitFor(`document.querySelectorAll('.group-head').length === 1`);
  out.afterMerge = await heads();
  await toastAction('Отменить');
  await waitFor(`document.querySelectorAll('.group-head').length === 2`);

  // выделенные кадры — отдельной серией
  await clickCell('05.jpg');
  await clickCell('06.jpg', true);
  await evaluate(`document.querySelector('.selection-bar [data-action=series]').click()`);
  await waitFor(`document.querySelectorAll('.group-head').length === 3`);
  out.afterSelection = await heads();

  // S на первом кадре серии — делить нечего: подсказка, без правки
  await clickCell('01.jpg');
  await key('KeyS', 's');
  await waitFor(`[...document.querySelectorAll('.toast .text')].some(t => t.textContent.startsWith('Кадр первый'))`);
  out.firstFrameToast = await lastToast();

  // отбор по сериям: 02 — запасной (P), A на 03 — лучший, нерешённые 01 и 04 — в брак;
  // фокус — на предложение следующей серии без решения; Ctrl+Z — одним шагом; N — дальше
  const decisions = () => evaluate(`fetch('/api/v1/shoots/' + location.hash.split('/')[2] + '/photos').then(r => r.json()).then(d => Object.fromEntries(d.photos.map(p => [p.path, p.choice ?? null])))`);
  const focused = () => evaluate(`document.querySelector('.cell.focused')?.dataset.path ?? null`);
  await clickCell('02.jpg');
  await key('KeyP', 'p');
  await clickCell('03.jpg');
  await key('KeyA', 'a');
  await waitFor("document.querySelector('dialog[open] [value=accept]')");
  await evaluate("document.querySelector('dialog [value=accept]').click()");
  await waitFor(`[...document.querySelectorAll('.toast .text')].some(t => t.textContent.startsWith('Лучший в серии'))`);
  out.acceptToast = await lastToast();
  out.afterAccept = await decisions();
  out.focusAfterAccept = await focused();
  await page('Input.dispatchKeyEvent', { type: 'keyDown', code: 'KeyZ', key: 'z', modifiers: 2 });
  await page('Input.dispatchKeyEvent', { type: 'keyUp', code: 'KeyZ', key: 'z', modifiers: 2 });
  await sleep(400);
  out.afterAcceptUndo = await decisions();
  await key('KeyN', 'n');
  out.focusAfterNext = await focused();

  // сравнение серии 07–08: у каждого кадра — чем он отличается от лучшего из сравниваемых
  await key('KeyC', 'c');
  await waitFor(`[...document.querySelectorAll('.pane-why')].filter(e => !e.hidden && e.textContent).length === 2`);
  out.compareWhy = await evaluate(`[...document.querySelectorAll('.pane')].map(p => [p.querySelector('.pane-head .name')?.textContent, p.querySelector('.pane-why').textContent])`);
  await shot('series-compare');

  // слепой отбор: «Подсказки системы» выключены — лучший, брак, находки, резкость скрыты
  await key('KeyG', 'g');
  await waitFor(`document.querySelectorAll('.cell').length === 8`);
  const visible = (sel) => `[...document.querySelectorAll(${JSON.stringify(sel)})].filter(e => e.offsetParent !== null).length`;
  await evaluate("if (!document.querySelector('.filters-open')) document.querySelector('.filters-toggle').click()");
  out.adviceBefore = await evaluate(visible('.cell .verdict'));
  await evaluate(`(() => { const box = [...document.querySelectorAll('.view-options input[type=checkbox]')].find(i => i.parentElement.textContent.includes('Подсказки системы')); box.click(); })()`);
  await sleep(300);
  out.adviceOff = {
    verdicts: await evaluate(visible('.cell .verdict')),
    dots: await evaluate(visible('.cell .dot')),
    pickBest: await evaluate(visible('#toolbar .advice')),
    boundaries: await evaluate(`[...document.querySelectorAll('#toolbar .chip')].filter(e => e.offsetParent !== null).map(e => e.textContent)`),
    body: await evaluate(`document.body.dataset.advice`),
  };
  await shot('series-blind');
  await evaluate(`[...document.querySelectorAll('.view-options input[type=checkbox]')].find(i => i.parentElement.textContent.includes('Подсказки системы')).click()`);
  await sleep(300);
  out.adviceBack = await evaluate(visible('.cell .verdict'));
} catch (e) {
  errors.push(String(e?.stack ?? e));
}
out.errors = errors;
console.log(JSON.stringify(out));
ws.close();
process.exit(0);
