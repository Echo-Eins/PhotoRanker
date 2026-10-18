// Исправление резкости в просмотре кадра (docs/RESTORE.md): раздел «Сведений», выбор области
// щелчком по снимку (а не масштаб), размер [ ], Enter — исправить, итог поверх снимка на
// месте области, ползунок «до / после» тащится (слева — до, справа — после, подписи — в своих
// половинах и в видимой части сцены), сила — прозрачность итога, \ — исходник, пока держат,
// «Сохранить копию» — ссылка на файл; переход к другому кадру задачу не отменяет.
//   node e2e_restore.mjs <порт DevTools> <адрес страницы кадра>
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
  if (msg.method === 'Runtime.exceptionThrown') errors.push(msg.params.exceptionDetails.exception?.description ?? msg.params.exceptionDetails.text);
  if (msg.method === 'Runtime.consoleAPICalled' && msg.params.type === 'error') errors.push(msg.params.args.map((a) => a.value ?? a.description).join(' ').slice(0, 600));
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
// окно — не меньше страницы: колесо за краем настоящего окна (по умолчанию 800×600) браузер
// без окна до страницы не доносит, даже если её размер задан эмуляцией
const { windowId } = await send('Browser.getWindowForTarget', { targetId });
await send('Browser.setWindowBounds', { windowId, bounds: { width: 1400, height: 1000 } });
await page('Emulation.setDeviceMetricsOverride', { width: 1400, height: 900, deviceScaleFactor: 1, mobile: false });
const evaluate = async (expression) => {
  const reply = await page('Runtime.evaluate', { expression, returnByValue: true, awaitPromise: true });
  if (reply.exceptionDetails) throw new Error(reply.exceptionDetails.exception?.description ?? reply.exceptionDetails.text);
  return reply.result.value;
};
const waitFor = async (expression, timeoutMs = 20000) => {
  const until = Date.now() + timeoutMs;
  while (Date.now() < until) {
    if (await evaluate(expression)) return true;
    await sleep(100);
  }
  throw new Error(`не дождались: ${expression}`);
};
const key = async (code, k, down = true, up = true) => {
  if (down) await page('Input.dispatchKeyEvent', { type: 'keyDown', code, key: k });
  if (up) await page('Input.dispatchKeyEvent', { type: 'keyUp', code, key: k });
  await sleep(120);
};
const click = async (x, y) => {
  for (const type of ['mousePressed', 'mouseReleased']) await page('Input.dispatchMouseEvent', { type, x, y, button: 'left', clickCount: 1 });
  await sleep(200);
};

const out = {};
try {
  await page('Page.navigate', { url });
  await waitFor(`document.querySelector('.loupe .stage .canvas img')?.complete`, 20000);
  // панель сведений — открыта, раздел исправления — с видами и областями
  await evaluate(`(() => { const p = document.querySelector('.loupe .panel'); if (p.hidden) document.dispatchEvent(new KeyboardEvent('keydown', { code: 'KeyI', key: 'i', bubbles: true })); })()`);
  await waitFor(`document.querySelector('[data-restore] [data-rx=pick]')`, 15000);
  out.section = await evaluate(`(() => {
    const s = document.querySelector('[data-restore]');
    return { modes: [...s.querySelectorAll('[data-rx-mode]')].map((b) => [b.dataset.rxMode, b.getAttribute('aria-pressed'), b.disabled]),
      areas: [...s.querySelectorAll('[data-rx-area]')].map((b) => b.dataset.rxArea), run: s.querySelector('[data-rx=run]')?.disabled ?? null, box: !document.querySelector('.rx-box').hidden };
  })()`);
  // «указать на снимке» и щелчок по снимку — область там, масштаб не меняется
  await evaluate(`document.querySelector('[data-restore] [data-rx=pick]').click()`);
  const stage = await evaluate(`(() => { const b = document.querySelector('.loupe .stage').getBoundingClientRect(); return [b.left + b.width * 0.4, b.top + b.height * 0.45, document.querySelector('.loupe .stage .zoom-badge').textContent]; })()`);
  await click(stage[0], stage[1]);
  out.picked = await evaluate(`(() => {
    const box = document.querySelector('.rx-box'); const r = box.getBoundingClientRect();
    return { shown: !box.hidden, rect: [r.left, r.top, r.right, r.bottom], zoom: document.querySelector('.loupe .stage .zoom-badge').textContent, size: document.querySelector('[data-restore] .rx-size output').textContent };
  })()`);
  out.zoomBefore = stage[2];
  out.clickAt = [stage[0], stage[1]];
  await key('BracketLeft', '[');
  out.smaller = await evaluate(`document.querySelector('[data-restore] .rx-size output').textContent`);
  // вид — смаз; Enter — исправить; итог — на месте области
  await evaluate(`document.querySelector('[data-restore] [data-rx-mode=motion]').click()`);
  await evaluate("document.activeElement?.blur()");
  await key('Enter', 'Enter');
  await waitFor(`document.querySelector('.rx-box.done') && document.querySelector('.rx-after')?.complete && document.querySelector('.rx-after').naturalWidth > 0`, 30000);
  out.done = await evaluate(`(() => {
    const box = document.querySelector('.rx-box').getBoundingClientRect(); const img = document.querySelector('.rx-after');
    const r = img.getBoundingClientRect();
    return { zoom: document.querySelector('.zoom-badge').textContent, same: Math.abs(r.width - box.width) < 2 && Math.abs(r.left - box.left) < 2, clip: img.style.clipPath, natural: [img.naturalWidth, img.naturalHeight] };
  })()`);
  // ползунок «до / после»: тащить вправо — итог (справа) уже
  const handle = await evaluate(`(() => { const r = document.querySelector('.rx-split').getBoundingClientRect(); const b = document.querySelector('.rx-box').getBoundingClientRect(); return [r.left + r.width / 2, r.top + r.height / 2, b.right - 4]; })()`);
  await page('Input.dispatchMouseEvent', { type: 'mousePressed', x: handle[0], y: handle[1], button: 'left', buttons: 1, clickCount: 1 });
  await page('Input.dispatchMouseEvent', { type: 'mouseMoved', x: (handle[0] + handle[2]) / 2, y: handle[1], button: 'left', buttons: 1 });
  await page('Input.dispatchMouseEvent', { type: 'mouseMoved', x: handle[2], y: handle[1], button: 'left', buttons: 1 });
  await page('Input.dispatchMouseEvent', { type: 'mouseReleased', x: handle[2], y: handle[1], button: 'left', buttons: 0, clickCount: 1 });
  await sleep(200);
  out.split = await evaluate(`document.querySelector('.rx-after').style.clipPath`);
  out.zoomAfterDrag = await evaluate(`document.querySelector('.loupe .stage .zoom-badge').textContent`);
  // сила — прозрачность итога
  await evaluate(`(() => { const s = document.querySelector('[data-restore] [data-rx=strength]'); s.value = 40; s.dispatchEvent(new Event('input', { bubbles: true })); })()`);
  out.opacity = await evaluate(`document.querySelector('.rx-after').style.opacity`);
  // \\ — исходник, пока держат
  await key('Backslash', '\\\\', true, false);
  out.peek = await evaluate(`document.querySelector('.rx-after').hidden`);
  await key('Backslash', '\\\\', false, true);
  out.peekReleased = await evaluate(`document.querySelector('.rx-after').hidden`);
  // сохранить копию — ссылка на файл
  await evaluate(`document.querySelector('[data-restore] [data-rx=save]').click()`);
  await waitFor(`document.querySelector('[data-restore] .rx-saved a')`, 15000);
  out.saved = await evaluate(`(() => { const a = document.querySelector('[data-restore] .rx-saved a'); return [a.textContent, a.getAttribute('href')]; })()`);
  // подписи «До» / «После»: область крупнее (колесо над ней), ползунок посередине
  await evaluate(`document.querySelector('[data-restore] [data-rx=split]').click()`);
  const wheel = async (x, y, deltaY) => { await page('Input.dispatchMouseEvent', { type: 'mouseWheel', x, y, deltaX: 0, deltaY }); await sleep(150); };
  // середина области и низ её свободной части (над панелью снизу: колесо над ней не масштабирует)
  const boxAt = () => evaluate(`(() => { const r = document.querySelector('.rx-box').getBoundingClientRect(); const d = document.querySelector('.photo-dock').getBoundingClientRect();
    return [r.left + r.width / 2, r.top + r.height / 2, Math.min(r.bottom, d.top)]; })()`);
  let at = await boxAt();
  await wheel(at[0], at[1], -300);
  await wheel(at[0], at[1], -300);
  const tagsOf = `(() => {
    const box = document.querySelector('.rx-box').getBoundingClientRect(); const stage = document.querySelector('.loupe .stage').getBoundingClientRect();
    const tag = (c) => { const t = document.querySelector(c); if (t.hidden) return null; const r = t.getBoundingClientRect();
      return { text: t.textContent, x: r.left, top: r.top, inBox: r.left >= box.left - 1 && r.right <= box.right + 1 && r.top >= box.top - 1 && r.bottom <= box.bottom + 1,
        inStage: r.left >= stage.left && r.right <= stage.right && r.top >= stage.top && r.bottom <= stage.bottom }; };
    return { before: tag('.rx-tag-before'), after: tag('.rx-tag-after'), boxTop: box.top, stageTop: stage.top };
  })()`;
  const tags = await evaluate(tagsOf);
  out.tags = { before: tags.before, after: tags.after };
  // приблизить у нижнего края области: её верх уходит за край сцены, подписи — нет
  // (колесо, проходящее через «вписать», сначала встаёт на нём — второй шаг идёт дальше)
  const zooms = [];
  for (let i = 0; i < 2; i++) {
    at = await boxAt();
    await wheel(at[0], at[2] - 6, -700);
    zooms.push(await evaluate(`document.querySelector('.loupe .stage .zoom-badge').textContent`));
  }
  const edge = await evaluate(tagsOf);
  out.edgeTags = { boxTop: edge.boxTop, stageTop: edge.stageTop, before: edge.before?.top ?? null, zooms };
  // «Улучшить детали (ИИ)»: масштаб и «сначала убрать», ×4 — итог вчетверо больше области,
  // теги подсказки, сохранение — «область ×4»
  await evaluate(`document.querySelector('[data-restore] [data-rx-mode=enhance]').click()`);
  await waitFor(`document.querySelector('[data-restore] .rx-enhance')`, 5000);
  out.enhanceUi = await evaluate(`(() => { const s = document.querySelector('[data-restore]');
    return { scales: [...s.querySelectorAll('[data-rx-scale]')].map((b) => b.textContent), warn: Boolean(s.querySelector('.rx-generative')),
      chains: [...s.querySelectorAll('[data-rx=chain] option')].map((o) => [o.value, o.disabled]) }; })()`);
  await evaluate(`document.querySelector('[data-restore] [data-rx-scale="4"]').click()`);
  await evaluate(`(() => { const c = document.querySelector('[data-restore] [data-rx=chain]'); c.value = 'motion'; c.dispatchEvent(new Event('input', { bubbles: true })); })()`);
  const boxBefore = await evaluate(`document.querySelector('[data-restore] .rx-size output').textContent`);
  await evaluate(`document.querySelector('[data-restore] [data-rx=run]').click()`);
  await waitFor(`document.querySelector('.rx-box.done') && document.querySelector('.rx-after')?.complete && document.querySelector('.rx-after').naturalWidth > 0 && document.querySelector('[data-restore] .rx-prompt')`, 30000);
  out.enhanced = await evaluate(`(() => { const img = document.querySelector('.rx-after'); const s = document.querySelector('[data-restore]');
    return { natural: [img.naturalWidth, img.naturalHeight], box: ${JSON.stringify(boxBefore)}, prompt: s.querySelector('.rx-prompt').textContent, save: s.querySelector('[data-rx=save]').textContent }; })()`);
  // переход к другому кадру не отменяет задачу: она досчитывается, о готовности — уведомление,
  // по его ссылке — снова тот кадр с итогом
  out.background = {};
  await evaluate(`document.querySelector('[data-restore] [data-rx-mode=motion]').click()`);
  await evaluate(`document.querySelector('[data-restore] [data-rx-area=all]').click()`);
  await evaluate(`document.querySelector('[data-restore] [data-rx=run]').click()`);
  await waitFor(`document.querySelector('.rx-box.busy')`, 10000);
  const startHash = await evaluate('location.hash');
  const photoId = await evaluate(`(async () => { const h = location.hash; const shoot = h.split('/')[2]; const path = decodeURIComponent(h.split('/p/')[1]);
    const d = await (await fetch('/api/v1/shoots/' + shoot + '/photos?warm=false')).json(); return d.photos.find((p) => p.path === path).id; })()`);
  const latest = `fetch('/api/v1/photos/${photoId}/restore').then((r) => r.json()).then((d) => d.tasks[0].state)`;
  await evaluate('document.activeElement?.blur()');
  await key('ArrowRight', 'ArrowRight');
  await waitFor(`location.hash !== ${JSON.stringify(startHash)}`, 5000);
  out.background.switched = true;
  out.background.stateAfterSwitch = await evaluate(latest);
  await waitFor(`${latest}.then((s) => s !== 'queued' && s !== 'running')`, 30000);
  out.background.final = await evaluate(latest);
  const readyToast = `[...document.querySelectorAll('.toast.ok')].find((t) => t.textContent.includes('Исправление готово'))`;
  await waitFor(readyToast, 10000);
  out.background.toast = await evaluate(`${readyToast}.querySelector('.text').textContent`);
  await evaluate(`${readyToast}.querySelector('.toast-actions .btn').click()`);
  await waitFor(`location.hash === ${JSON.stringify(startHash)}`, 5000);
  out.background.back = true;
  await waitFor(`document.querySelector('.rx-box.done') && document.querySelector('.rx-after')?.complete && document.querySelector('.rx-after').naturalWidth > 0`, 10000);
  out.background.shown = true;
} catch (e) {
  out.failure = String(e.stack ?? e);
}
out.errors = errors;
console.log(JSON.stringify(out));
ws.close();
