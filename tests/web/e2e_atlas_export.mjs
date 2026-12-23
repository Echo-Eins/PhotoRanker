// Экспорт из Атласа (docs/ATLAS.md, раздел 7): кнопка «Экспорт» съёмки открывает её карту в
// режиме отбора; щелчок по кадру — в выборку (отметка в шейдере), ещё щелчок — из неё; двойной
// щелчок открывает кадр и выборку не меняет; Shift + рамка — много разом, Ctrl + Shift + рамка —
// убрать; «Без брака» — разом; выборка переживает перезагрузку; без режима щелчок — выбор кадра;
// окно экспорта копирует выборку в папку.
//   node e2e_atlas_export.mjs <порт DevTools> <адрес сервера> <id съёмки> <папка для копий>
// Печатает JSON наблюдений; проверяет tests/test_atlas_e2e.py.
const [debugPort, base, shoot, exportFolder] = process.argv.slice(2);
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
const evaluate = async (expression) => {
  const r = await page('Runtime.evaluate', { expression, returnByValue: true, awaitPromise: true });
  if (r.exceptionDetails) throw new Error(JSON.stringify(r.exceptionDetails).slice(0, 600));
  return r.result.value;
};
const waitFor = async (expression, timeoutMs = 20000) => {
  const until = Date.now() + timeoutMs;
  while (Date.now() < until) {
    if (await evaluate(expression).catch(() => false)) return true;
    await sleep(100);
  }
  throw new Error(`не дождались: ${expression}`);
};
const mouse = (type, x, y, extra = {}) => page('Input.dispatchMouseEvent', { type, x, y, button: 'left', ...extra });
const click = async ({ x, y }, modifiers = 0, clickCount = 1) => {
  await mouse('mouseMoved', x, y, { modifiers });
  await mouse('mousePressed', x, y, { modifiers, clickCount });
  await mouse('mouseReleased', x, y, { modifiers, clickCount });
};
const key = async (code, text) => {
  await page('Input.dispatchKeyEvent', { type: 'keyDown', code, key: text, text, windowsVirtualKeyCode: text.toUpperCase().charCodeAt(0) });
  await page('Input.dispatchKeyEvent', { type: 'keyUp', code, key: text, windowsVirtualKeyCode: text.toUpperCase().charCodeAt(0) });
};
/** Где на экране k-й кадр раскладки группы. */
const at = (k) => evaluate(`(() => {
  const a = window.__atlas, r = a.renderer(), L = a.layout(), i = L.sequence[${k}];
  const [x, y] = r.toScreen(L.pos[i * 2], L.pos[i * 2 + 1]); const b = r.canvas.getBoundingClientRect();
  return { x: b.left + x, y: b.top + y, i };
})()`);
/** Отметка выборки во входе шейдера: aState.z = выделен + 2 × в выборке. */
const state = (i) => `(() => { const r = window.__atlas.renderer(); return r.cards[r.meshOf[${i}]].geometry.attributes.aState.array[r.slotOf[${i}] * 4 + 2]; })()`;
const count = 'window.__atlas.model.exportedCount';

const out = {};
try {
  // съёмка → «Экспорт» → её карта в режиме отбора
  await page('Page.navigate', { url: `${base}/#/s/${encodeURIComponent(shoot)}` });
  await waitFor(`[...document.querySelectorAll('#toolbar .btn')].some((b) => b.textContent === 'Экспорт')`, 30000);
  await evaluate(`localStorage.removeItem('photoranker.export.v1')`);
  await evaluate(`[...document.querySelectorAll('#toolbar .btn')].find((b) => b.textContent === 'Экспорт').click()`);
  await waitFor("document.querySelector('[data-source=atlas]')");
  await evaluate("document.querySelector('[data-source=atlas]').click()");
  await waitFor(`location.hash.includes('export=1') && window.__atlas && window.__atlas.layout() && document.querySelector('.export-panel')`, 90000);
  out.entry = await evaluate(`({
    scope: decodeURIComponent(location.hash).includes('scope=shoot:'),
    pressed: document.querySelector('.atlas-export-btn').getAttribute('aria-pressed'),
    collecting: document.querySelector('.atlas').classList.contains('collecting'),
    hint: getComputedStyle(document.querySelector('.map-hint .hint-export')).display !== 'none',
    count: ${count},
  })`);
  // в группу: кадры крупно, по порядку
  await evaluate('window.__atlas.enter(0)');
  await waitFor(`window.__atlas.layout()?.mode === 'focus' && window.__atlas.layout().sequence.length > 3`);
  await sleep(900);
  out.groupSize = await evaluate(`window.__atlas.layout().sequence.length`);

  const p0 = await at(0);
  await click(p0);
  await waitFor(`${count} === 1`);
  await sleep(200);
  out.clickOne = await evaluate(`({ count: ${count}, shader: ${state(p0.i)}, selected: window.__atlas.model.selectedCount,
    thumbs: document.querySelectorAll('.export-thumb').length, button: document.querySelector('.atlas-export-btn .count')?.textContent })`);
  await sleep(800); // не двойной щелчок
  await click(p0);
  await waitFor(`${count} === 0`);
  out.clickTwice = await evaluate(`({ count: ${count}, shader: ${state(p0.i)}, thumbs: document.querySelectorAll('.export-thumb').length })`);

  // двойной щелчок: кадр открывается, выборка — как была
  await sleep(800);
  const p1 = await at(1);
  await mouse('mouseMoved', p1.x, p1.y);
  await mouse('mousePressed', p1.x, p1.y, { clickCount: 1 });
  await mouse('mouseReleased', p1.x, p1.y, { clickCount: 1 });
  await mouse('mousePressed', p1.x, p1.y, { clickCount: 2 });
  await mouse('mouseReleased', p1.x, p1.y, { clickCount: 2 });
  await waitFor(`location.hash.includes('/p/')`);
  out.dblclick = await evaluate(`JSON.parse(localStorage.getItem('photoranker.export.v1') ?? '[]').length`);
  await evaluate('history.back()');
  await waitFor(`window.__atlas && window.__atlas.layout() && document.querySelector('.export-panel')`, 60000);
  out.back = await evaluate(`({ collecting: window.__atlas.collecting(), count: ${count} })`);
  await evaluate('window.__atlas.enter(0)');
  await waitFor(`window.__atlas.layout()?.mode === 'focus'`);
  await sleep(900);

  // Shift + рамка через всю сцену — все кадры группы; Ctrl + Shift + рамка — убрать
  const box = await evaluate(`(() => { const b = window.__atlas.renderer().canvas.getBoundingClientRect(); return { x0: b.left + 8, y0: b.top + 8, x1: b.right - 8, y1: b.bottom - 8 }; })()`);
  const drag = async (modifiers) => {
    await mouse('mouseMoved', box.x0, box.y0, { modifiers });
    await mouse('mousePressed', box.x0, box.y0, { modifiers, clickCount: 1 });
    for (let k = 1; k <= 6; k++) await mouse('mouseMoved', box.x0 + ((box.x1 - box.x0) * k) / 6, box.y0 + ((box.y1 - box.y0) * k) / 6, { modifiers, buttons: 1 });
    await mouse('mouseReleased', box.x1, box.y1, { modifiers, clickCount: 1 });
  };
  await drag(8);
  await waitFor(`${count} > 0`);
  out.rect = await evaluate(count);
  await sleep(300);
  await drag(8 | 2);
  await waitFor(`${count} === 0`);
  out.rectRemove = await evaluate(count);

  // разом: «Без брака» в группе — столько, сколько обещала кнопка
  out.quickLabel = await evaluate(`document.querySelector('.export-quick [data-add=good]').textContent`);
  await evaluate(`document.querySelector('.export-quick [data-add=good]').click()`);
  await waitFor(`${count} > 0`);
  out.quick = await evaluate(`({ count: ${count}, after: document.querySelector('.export-quick [data-add=good]').disabled })`);

  // перезагрузка: выборка та же (на этом устройстве), режим — из адреса
  const before = await evaluate(count);
  await page('Page.reload');
  await waitFor(`window.__atlas && window.__atlas.layout() && document.querySelector('.export-panel')`, 60000);
  out.reload = await evaluate(`({ count: ${count}, before: ${before}, button: document.querySelector('.atlas-export-btn .count')?.textContent })`);

  // без режима (C): щелчок — выбор кадра, выборка не меняется
  await evaluate(`document.querySelector('.atlas').focus()`);
  await key('KeyC', 'c');
  await waitFor(`!document.querySelector('.atlas').classList.contains('collecting')`);
  await evaluate('window.__atlas.enter(0)');
  await waitFor(`window.__atlas.layout()?.mode === 'focus'`);
  await sleep(900);
  await click(await at(0));
  await sleep(400);
  out.plainClick = await evaluate(`({ count: ${count}, selected: window.__atlas.model.selectedCount, panel: Boolean(document.querySelector('.export-panel')), url: location.hash.includes('export=1') })`);
  await key('KeyC', 'c');
  await waitFor(`document.querySelector('.export-panel')`);

  // окно экспорта: план сервера, копия в одну папку
  await evaluate(`document.querySelector('[data-export-go]').click()`);
  await waitFor(`document.querySelector('dialog[open] [data-names] li')`);
  out.dialog = await evaluate(`({
    total: document.querySelector('dialog[open] .export-summary strong').textContent,
    names: document.querySelectorAll('dialog[open] [data-names] li').length,
    copy: document.querySelector('dialog[open] [value=copy]').textContent,
    wide: document.querySelector('#dialog form').scrollWidth - document.querySelector('#dialog form').clientWidth,
  })`);
  await evaluate(`(() => { const i = document.querySelector('dialog[open] input[name=folder]'); i.value = ${JSON.stringify(exportFolder)}; i.dispatchEvent(new Event('input')); document.querySelector('dialog[open] input[name=flat][value=flat]').click(); })()`);
  await sleep(300);
  await evaluate(`document.querySelector('dialog[open] [value=copy]').click()`);
  await waitFor(`[...document.querySelectorAll('.toast')].some((t) => t.textContent.includes('Экспорт в'))`, 30000);
  out.toast = await evaluate(`[...document.querySelectorAll('.toast')].map((t) => t.textContent).find((t) => t.includes('Экспорт в'))`);
  // Серверная выборка открывается с пустым локальным отбором.
  await evaluate("document.querySelector('[data-sets]').click()");
  await waitFor("document.querySelector('dialog[open] [name=name]')");
  await evaluate("document.querySelector('dialog [name=name]').value = 'QA'; document.querySelector('dialog [value=save]').click()");
  await waitFor("!document.querySelector('dialog[open]')");
  await evaluate("document.querySelector('[data-export-clear]').click(); document.querySelector('[data-sets]').click()");
  await waitFor("document.querySelector('dialog[open] [name=saved] option')");
  await evaluate("document.querySelector('dialog [value=load]').click()");
  await waitFor(`!document.querySelector('dialog[open]') && ${count} > 0`);
  await evaluate("document.querySelector('[data-history]').click()");
  await waitFor("document.querySelector('dialog[open] [data-files] li')");
  await evaluate("document.querySelector('dialog [value=cancel]').click()");
  await evaluate(`location.hash = '#/s/' + JSON.parse(localStorage.getItem('photoranker.export.v1'))[0].s`);
  await waitFor("document.querySelector('.selection-bar')");
  await evaluate("document.querySelector('[aria-selected]').click()");
  await waitFor("document.querySelector('.selection-bar:not([hidden])')");
  await evaluate("document.querySelector('.shoot-actions .primary').click()");
  await waitFor("document.querySelector('[data-source=selection]:enabled')");
  await evaluate("document.querySelector('[data-source=selection]').click()");
  await waitFor("document.querySelector('dialog[open] [data-names] li')");
} catch (e) {
  out.failure = String(e.stack ?? e);
}
out.errors = errors;
console.log(JSON.stringify(out));
ws.close();
process.exit(0);
