// Сквозной сценарий страницы разметки в Chrome без окна (DevTools Protocol, без puppeteer).
// Запускает tests/test_web_e2e.py: node e2e_labeling.mjs <порт DevTools> <адрес страницы>.
// Печатает JSON с ошибками консоли и замерами; разметку на диске проверяет pytest.
const [debugPort, url] = process.argv.slice(2);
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
  if (msg.method === 'Log.entryAdded' && msg.params.entry.level === 'error') errors.push(msg.params.entry.text);
  if (msg.method === 'Runtime.consoleAPICalled' && msg.params.type === 'error') {
    errors.push(msg.params.args.map((a) => a.value ?? a.description).join(' '));
  }
});
const send = (method, params = {}, sessionId) =>
  new Promise((ok, fail) => {
    const id = nextId++;
    pending.set(id, { ok, fail });
    ws.send(JSON.stringify({ id, method, params, sessionId }));
  });
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

const { targetId } = await send('Target.createTarget', { url: 'about:blank' });
const { sessionId } = await send('Target.attachToTarget', { targetId, flatten: true });
const page = (method, params) => send(method, params, sessionId);
const evaluate = async (expression) =>
  (await page('Runtime.evaluate', { expression, returnByValue: true, awaitPromise: true })).result.value;
const waitFor = async (expression, timeoutMs = 10000) => {
  const until = Date.now() + timeoutMs;
  while (Date.now() < until) {
    if (await evaluate(expression)) return true;
    await sleep(100);
  }
  throw new Error(`не дождались: ${expression}`);
};

const KEYS = {
  Space: [' ', 32, ' '], Enter: ['Enter', 13, '\r'], Tab: ['Tab', 9], Escape: ['Escape', 27],
  BracketRight: [']', 221, ']'],
};
for (const d of '1234') KEYS[`Digit${d}`] = [d, 48 + Number(d), d];
for (const c of 'CDEZ') KEYS[`Key${c}`] = [c.toLowerCase(), c.charCodeAt(0), c.toLowerCase()];
const press = async (code, modifiers = 0) => {
  const [key, keyCode, text] = KEYS[code];
  const typed = text && modifiers === 0;
  await page('Input.dispatchKeyEvent', {
    type: typed ? 'keyDown' : 'rawKeyDown', key, code, windowsVirtualKeyCode: keyCode, text: typed ? text : undefined, modifiers,
  });
  await page('Input.dispatchKeyEvent', { type: 'keyUp', key, code, windowsVirtualKeyCode: keyCode, modifiers });
  await sleep(60);
};

await page('Runtime.enable');
await page('Log.enable');
await page('Emulation.setDeviceMetricsOverride', { width: 1280, height: 800, deviceScaleFactor: 1, mobile: false });
await page('Page.navigate', { url });
await waitFor("document.querySelectorAll('#filmstrip .thumb').length > 0");

// Проход «Серии»: astronaut ×2 | coffee ×2 | chelsea | camera (вертикальный)
for (const code of ['Enter', 'Space', 'Enter', 'Space', 'Enter', 'Enter']) await press(code);
await waitFor("document.querySelector('#progress').textContent.startsWith('серии 6/6')");

// Проход «Оценки»: Tab открывает первый неоценённый кадр съёмки
await press('Tab');
await waitFor("!document.querySelector('#grade-view').hidden");
const startTitle = await evaluate("document.querySelector('#series-title').textContent");
await press('Digit4');
await press('KeyE'); await press('Digit3');
await press('BracketRight');
await press('Digit4');
await press('KeyD'); await press('KeyD'); await press('Digit1');
await press('BracketRight');
await press('Digit4');
await press('BracketRight');
await press('KeyC'); await press('Digit4');

// 100 %: оригинал с ориентацией из EXIF должен совпасть с размером канонического кадра
await press('KeyZ');
await waitFor("!document.querySelector('#zoom-img').hidden && document.querySelector('#zoom-img').complete");
const zoom = await evaluate(`(() => { const img = document.querySelector('#zoom-img');
  return { natural: [img.naturalWidth, img.naturalHeight], css: [img.clientWidth, img.clientHeight] }; })()`);
await press('Escape');

// Отмена последней правки и возврат
await press('KeyZ', 2);
await waitFor("document.querySelector('#progress').textContent.includes('оценки 5/6')");
await press('KeyZ', 2 | 8);
await waitFor("document.querySelector('#progress').textContent.includes('оценки 6/6')");
await waitFor("document.querySelector('#status').textContent === 'сохранено'");

const layout = await evaluate(`({ scroll: document.documentElement.scrollHeight > innerHeight,
  stage: document.querySelector('#stage').getBoundingClientRect().height })`);
console.log(JSON.stringify({ errors, startTitle, zoom, layout }));
await send('Target.closeTarget', { targetId });
ws.close();
