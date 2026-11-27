// Граф Атласа в браузере (docs/ATLAS.md, раздел 5) — то, на что жаловались в 3D:
// кадры не накладываются, масштаб колесом не вязнет у цели, крупный кадр — превью своего
// размера (не растянутая миниатюра), подпись группы — над её кадрами, цвет и размер меняют вид
// заметно и с легендой, экскурсия показывает снимок; вид группы — её кадры разделами по
// выбранному порядку, ← → — по нему; вход значком — окно выбора области (съёмки, коллекции).
//   node e2e_atlas_graph.mjs <порт DevTools> <адрес сервера> [id коллекции]
// Печатает JSON наблюдений; проверяет tests/test_atlas_e2e.py.
const [debugPort, base, collection] = process.argv.slice(2);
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
// Колесо обрабатывает compositor: физическое окно тоже должно вмещать viewport CDP.
const { windowId } = await send('Browser.getWindowForTarget', { targetId });
await send('Browser.setWindowBounds', { windowId, bounds: { width: 1440, height: 1000 } });
await page('Page.bringToFront');
await page('Runtime.enable');
await page('Emulation.setDeviceMetricsOverride', { width: 1440, height: 900, deviceScaleFactor: 1, mobile: false });
const evaluate = async (expression) => (await page('Runtime.evaluate', { expression, returnByValue: true, awaitPromise: true })).result.value;
const waitFor = async (expression, timeoutMs = 20000) => {
  const until = Date.now() + timeoutMs;
  while (Date.now() < until) {
    if (await evaluate(expression)) return true;
    await sleep(100);
  }
  throw new Error(`не дождались: ${expression}`);
};

/** Наложения на экране: прямоугольники видимых кадров (клетка × размер) не пересекаются. */
const OVERLAPS = `(() => {
  const r = window.__atlas.renderer(); const m = window.__atlas.model;
  const proj = r.projectAll(); const size = r.sizeFactors(); const boxes = [];
  for (let i = 0; i < m.n; i++) {
    if (!proj[i * 3 + 2]) continue;
    const h = 0.5 * r.view.scale * size[i] * 0.92;
    boxes.push([proj[i * 3] - h, proj[i * 3 + 1] - h, proj[i * 3] + h, proj[i * 3 + 1] + h]);
  }
  let hits = 0;
  for (let a = 0; a < boxes.length; a++) for (let b = a + 1; b < boxes.length; b++) {
    const A = boxes[a]; const B = boxes[b];
    if (A[0] < B[2] - 0.01 && B[0] < A[2] - 0.01 && A[1] < B[3] - 0.01 && B[1] < A[3] - 0.01) hits++;
  }
  return { shown: boxes.length, hits, cell: r.view.scale };
})()`;

const out = {};
try {
  await page('Page.navigate', { url: `${base}/#/atlas?mode=graph&layout=time` });
  await waitFor(`window.__atlas && window.__atlas.mode() === 'graph' && window.__atlas.layout()`, 30000);
  await sleep(800);
  out.overview = await evaluate(OVERLAPS);

  // подписи событий — над своими кадрами, по ширине — над ними
  out.labels = await evaluate(`(() => {
    const r = window.__atlas.renderer(); const L = r.layout; const res = [];
    for (const el of document.querySelectorAll('.atlas-label.graph:not([hidden]):not(.pinned)')) {
      const h = L.hubs[Number(el.dataset.hub)]; const box = el.getBoundingClientRect(); const st = document.querySelector('.atlas-stage').getBoundingClientRect();
      let top = Infinity; let x0 = Infinity; let x1 = -Infinity;
      for (const i of h.members) { const [sx, sy] = r.toScreen(L.pos[i * 2], L.pos[i * 2 + 1]); top = Math.min(top, sy - r.view.scale / 2); x0 = Math.min(x0, sx); x1 = Math.max(x1, sx); }
      res.push({ name: h.name, gap: top - (box.bottom - st.top), centre: (box.left + box.right) / 2 - st.left, x0, x1 });
    }
    return res;
  })()`);

  // масштаб колесом к курсору: каждый шаг — то же умножение, до предела, без «вязкости»
  const stage = await evaluate(`(() => { const b = document.querySelector('.atlas-stage').getBoundingClientRect(); return [b.left + b.width / 2, b.top + b.height / 2]; })()`);
  const scales = [];
  out.wheelTarget = await evaluate(`(() => { const b = document.querySelector('.atlas-stage').getBoundingClientRect(); return document.elementsFromPoint(b.left + b.width / 2, b.top + b.height / 2).map(e => [e.tagName, String(e.className)]); })()`);
  for (let k = 0; k < 60; k++) {
    await page('Input.dispatchMouseEvent', { type: 'mouseWheel', x: stage[0], y: stage[1], deltaX: 0, deltaY: -120 });
    await sleep(90);
    scales.push(await evaluate('window.__atlas.renderer().view.scale'));
  }
  out.zoom = { first: scales[0], last: scales[scales.length - 1], max: await evaluate("import('/static/ui/atlas/graph2d.js').then((m) => m.MAX_SCALE)") };
  const ratios = [];
  for (let k = 1; k < 12; k++) ratios.push(scales[k] / scales[k - 1]);
  out.zoom.minRatio = Math.min(...ratios);

  // крупно: под курсором — превью не мельче экранного размера (а не растянутая миниатюра 64 px)
  await evaluate(`(async () => { const r = window.__atlas.renderer(); const i = window.__atlas.layout().hubs[0].members[0]; await r.flyTo([r.layout.pos[i * 2], r.layout.pos[i * 2 + 1], 0], 1.0, 0); })()`);
  await waitFor('window.__atlas.renderer().tiles.shown.length > 0', 20000);
  await sleep(300);
  out.sharp = await evaluate(`(() => {
    const r = window.__atlas.renderer(); const t = r.tiles; const size = r.sizeFactors(); const res = [];
    for (const mesh of t.pool) {
      if (!mesh.visible) continue;
      const i = mesh.userData.photo; const img = mesh.material.uniforms.uMap.value.image;
      res.push({ need: r.view.scale * size[i] * 0.92 * r.dpr, have: Math.max(img.width, img.height), original: Math.max(r.model.w[i], r.model.h[i]) });
    }
    return res;
  })()`);
  out.close = await evaluate(OVERLAPS);

  // раскладка «Сходство» и средний масштаб — без наложений
  await evaluate(`document.querySelector('[data-layout=similarity]').click()`);
  await sleep(1200);
  await evaluate(`(async () => { const r = window.__atlas.renderer(); const h = r.layout.hubs.reduce((a, b) => (b.members.length > a.members.length ? b : a)); await r.flyTo([h.x, h.y, 0], h.r + 2, 0); })()`);
  out.middle = await evaluate(OVERLAPS);

  // цвет: «решение» — легенда из пяти решений, щелчок подсвечивает их; размер «балл» — заметно
  await evaluate(`(() => { const s = document.querySelector('[data-color]'); s.value = 'decision'; s.dispatchEvent(new Event('change')); })()`);
  await sleep(300);
  out.legend = await evaluate(`[...document.querySelectorAll('.atlas-legend li')].map((li) => li.textContent.replace(/\\s+/g, ' ').trim())`);
  await evaluate(`document.querySelector('.atlas-legend button').click()`);
  await sleep(200);
  out.highlighted = await evaluate('window.__atlas.model.highlight ? window.__atlas.model.highlight.reduce((a, b) => a + b, 0) : null');
  await evaluate(`(() => { const s = document.querySelector('[data-size]'); s.value = 'score'; s.dispatchEvent(new Event('change')); })()`);
  await sleep(200);
  out.sizes = await evaluate(`(() => { const s = window.__atlas.renderer().sizeFactors(); return [Math.min(...s), Math.max(...s)]; })()`);
  out.personOption = await evaluate(`(() => { const o = [...document.querySelector('[data-color]').options].find((x) => x.value === 'person'); return [o.disabled, o.textContent]; })()`);

  // наведение на подпись узла — он и соседи ярко, остальное приглушено
  out.hoverDim = await evaluate(`(() => {
    const r = window.__atlas.renderer(); if (r.layout.hubs.length < 2) return 'один узел';
    r.setHoverHub(0); const d = Array.from(r.hubMesh.geometry.attributes.aDim.array); r.setHoverHub(-1);
    return d;
  })()`);

  // экскурсия: снимок на экране, остановок не больше 60
  await evaluate(`(() => { const a = window.__atlas; const ev = a.model.groups.find((g) => g.kind === 'event'); a.tour.start(ev); })()`);
  await waitFor(`document.querySelector('.atlas-tour .tour-frame img') && document.querySelector('.atlas-tour .tour-frame img').naturalWidth > 0`, 20000);
  out.tour = await evaluate(`(() => { const img = document.querySelector('.atlas-tour .tour-frame img'); const b = img.getBoundingClientRect(); return { w: b.width, h: b.height, natural: img.naturalWidth, text: document.querySelector('.atlas-tour figcaption').textContent }; })()`);
  await evaluate('window.__atlas.tour.stop()');

  // вид группы: самое крупное событие — его кадры разделами «брак сверху», без наложений
  out.focus = await evaluate(`(async () => {
    const a = window.__atlas; const m = a.model;
    const g = m.groups.filter((x) => x.kind === 'event').sort((p, q) => q.members.length - p.members.length)[0];
    await a.enter(g.index); await new Promise((r) => setTimeout(r, 900));
    const L = a.layout(); const dec = (i) => m.decisionNames[m.decision[i]];
    return { mode: L.mode, size: g.members.length, laid: L.sequence.length, orderShown: !document.querySelector('.atlas-order').hidden,
      sections: L.hubs.map((h) => [h.name, h.members.map(dec)]), labels: [...document.querySelectorAll('.atlas-label.graph:not([hidden])')].map((el) => el.textContent.trim()) };
  })()`);
  out.focusOverlaps = await evaluate(OVERLAPS);
  // ← → — выбранный кадр — следующий и предыдущий по порядку группы
  const press = async (key, code, vk) => {
    await page('Input.dispatchKeyEvent', { type: 'keyDown', key, code, windowsVirtualKeyCode: vk });
    await page('Input.dispatchKeyEvent', { type: 'keyUp', key, code, windowsVirtualKeyCode: vk });
    await sleep(120);
  };
  await evaluate("document.activeElement?.blur(); document.querySelector('.atlas').focus()");
  const seqAt = `(() => { const L = window.__atlas.layout(); const s = window.__atlas.model.selectedIndices(); return s.length === 1 ? L.sequence.indexOf(s[0]) : -1; })()`;
  out.steps = [];
  for (const [key, vk] of [['ArrowRight', 39], ['ArrowRight', 39], ['ArrowRight', 39], ['ArrowLeft', 37]]) {
    await press(key, key, vk);
    out.steps.push(await evaluate(seqAt));
  }
  // выбор: снимок в панели — сразу (заглушка из того, что уже есть, или готовый); сосед по
  // порядку загружен заранее — чёткий без ожидания
  out.instant = await evaluate(`(async () => {
    const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
    const a = window.__atlas; const m = a.model; const L = a.layout();
    const sharp = () => { const img = document.querySelector('.atlas-card img'); return Boolean(img && img.complete && img.naturalWidth > 0); };
    const pick = async (i) => {
      const t0 = performance.now(); m.select([i]);
      const first = document.querySelector('.atlas-card')?.firstElementChild?.tagName ?? null;
      while (!sharp() && performance.now() - t0 < 8000) await sleep(5);
      return { first, ms: Math.round(performance.now() - t0) };
    };
    const one = await pick(L.sequence[0]);
    await sleep(1500); // соседи — в память страницы
    const next = await pick(L.sequence[1]);
    return { one, next };
  })()`);
  // башня группы: открывается, кадр перед глазами — под щелчком, ← → и колесо ведут по
  // порядку, вблизи — превью своего размера, Esc — обратно в граф
  out.tower = await evaluate(`(async () => {
    const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
    const a = window.__atlas; const L = a.layout();
    a.model.select([]);
    const opened = a.openTower(0);
    await sleep(900);
    const t = a.tower();
    return { opened, override: a.renderer().override === t, frames: t.frameNo, floors: document.querySelectorAll('.atlas-tower .tower-floors li').length,
      sections: L.sections.length, label: document.querySelector('.atlas-tower .tower-label:not([hidden])')?.textContent ?? null,
      seq: t.seq.length === L.sequence.length, url: null };
  })()`);
  out.tower.url = await waitFor(`location.hash.includes('tower=1')`, 5000).catch(() => false);
  // щелчок по кадру перед глазами (начало порядка) — он выбран
  const first = await evaluate('window.__atlas.tower().screenOf(0)');
  for (const type of ['mousePressed', 'mouseReleased']) await page('Input.dispatchMouseEvent', { type, x: first[0], y: first[1], button: 'left', clickCount: 1 });
  const mid = await evaluate(`(() => { const b = document.querySelector('.atlas-stage .atlas-canvas').getBoundingClientRect(); return [b.left + b.width / 2, b.top + b.height / 2]; })()`);
  await sleep(300);
  out.towerClick = await evaluate(`(() => { const s = window.__atlas.model.selectedIndices(); return [s.length, s[0] === window.__atlas.tower().seq[0]]; })()`);
  await evaluate("document.activeElement?.blur(); document.querySelector('.atlas').focus()");
  await press('ArrowRight', 'ArrowRight', 39);
  await press('ArrowRight', 'ArrowRight', 39);
  out.towerSteps = await evaluate(`(() => { const t = window.__atlas.tower(); const s = window.__atlas.model.selectedIndices(); return [t.seq.indexOf(s[0]), t.goal]; })()`);
  await page('Input.dispatchMouseEvent', { type: 'mouseWheel', x: mid[0], y: mid[1], deltaX: 0, deltaY: 300 });
  await sleep(400);
  out.towerWheel = await evaluate('window.__atlas.tower().goal');
  // вблизи (Ctrl + колесо к стене) — превью своего размера поверх миниатюр
  for (let k = 0; k < 6; k++) { await page('Input.dispatchMouseEvent', { type: 'mouseWheel', x: mid[0], y: mid[1], deltaX: 0, deltaY: -240, modifiers: 2 }); await sleep(120); }
  await waitFor(`window.__atlas.tower().pool.some((m) => m.visible)`, 15000).catch(() => null);
  out.towerHi = await evaluate(`(() => { const t = window.__atlas.tower(); return { dist: t.distGoal, shown: t.pool.filter((m) => m.visible).length, wanted: t.wanted?.size ?? 0 }; })()`);
  // ползунок места: нажать посередине и протянуть вниз до конца — башня в конце порядка
  const track = await evaluate(`(() => { const b = document.querySelector('.atlas-tower .tower-track').getBoundingClientRect(); return [b.left + b.width / 2, b.top, b.height]; })()`);
  await page('Input.dispatchMouseEvent', { type: 'mousePressed', x: track[0], y: track[1] + track[2] / 2, button: 'left', buttons: 1, clickCount: 1 });
  await sleep(150);
  out.trackMid = await evaluate('window.__atlas.tower().goal');
  for (const f of [0.7, 0.9, 1.0]) { await page('Input.dispatchMouseEvent', { type: 'mouseMoved', x: track[0], y: track[1] + track[2] * f, button: 'left', buttons: 1 }); await sleep(80); }
  await page('Input.dispatchMouseEvent', { type: 'mouseReleased', x: track[0], y: track[1] + track[2], button: 'left', buttons: 0, clickCount: 1 });
  await sleep(200);
  out.trackEnd = await evaluate('[window.__atlas.tower().goal, window.__atlas.tower().seq.length]');
  // скорость проезда: два шага быстрее — ×4, запоминается
  await evaluate(`(() => { const b = document.querySelector('[data-tower=faster]'); b.click(); b.click(); })()`);
  out.towerSpeed = await evaluate(`[window.__atlas.tower().speed, JSON.parse(localStorage.getItem('photoranker.atlas.v2')).towerSpeed, document.querySelector('.tower-speed-value').textContent]`);
  // листание стрелками: пока листают — в панели то, что уже есть (заглушка), чёткий снимок —
  // когда встали; в движении превью башни не крупнее 640
  await evaluate('window.__atlas.tower().go(0, { instant: true })');
  await sleep(700); // встала: соседи по порядку загружены заранее — их забыть,
  await evaluate("import('/static/ui/atlas/prefetch.js').then((m) => m.forget())"); // чтобы листать «по новым»
  out.flip = { during: [], tiers: [] };
  for (let k = 0; k < 5; k++) {
    await press('ArrowRight', 'ArrowRight', 39);
    out.flip.during.push(await evaluate(`(() => { const f = document.querySelector('.atlas-card'); return f ? [f.firstElementChild?.tagName ?? null, f.dataset.sharp ?? null] : null; })()`));
    out.flip.tiers.push(await evaluate('Math.max(0, ...[...(window.__atlas.tower().wanted?.values() ?? [])])'));
  }
  await waitFor(`document.querySelector('.atlas-card')?.dataset.sharp === '1'`, 8000).catch(() => null);
  out.flip.after = await evaluate(`(() => { const f = document.querySelector('.atlas-card'); const s = window.__atlas.model.selectedIndices(); return [f?.firstElementChild?.tagName ?? null, f?.dataset.sharp ?? null, f?.dataset.photo === String(s[0])]; })()`);
  // цвет внутри группы: легенда событий — только её событие (а не все события библиотеки)
  out.scopedLegend = await evaluate(`(async () => {
    const s = document.querySelector('[data-color]'); s.value = 'event'; s.dispatchEvent(new Event('change'));
    await new Promise((r) => setTimeout(r, 300));
    const m = window.__atlas.model;
    const legend = m.legend.map((x) => [x.label, x.count]);
    s.value = 'photo'; s.dispatchEvent(new Event('change'));
    return { legend, size: m.focusGroup.members.length, events: m.byKind.event.length };
  })()`);
  await press('Escape', 'Escape', 27);
  await sleep(300);
  out.towerClosed = await evaluate(`({ tower: window.__atlas.tower(), override: window.__atlas.renderer().override, hidden: document.querySelector('.atlas-tower').hidden, mode: window.__atlas.layout().mode })`);
  // кнопка башни — в панели группы: видна и при свёрнутом навигаторе; второй щелчок — назад
  out.towerButton = await evaluate(`(async () => {
    const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
    const open = !document.querySelector('.atlas').classList.contains('navigator-closed');
    if (open) document.querySelector('.atlas-nav-toggle').click();
    window.__atlas.model.select([]);
    await sleep(200);
    const button = () => document.querySelector('.atlas-selection [data-open-tower]');
    const visible = Boolean(button()?.offsetParent);
    button()?.click();
    await sleep(700);
    const opened = !document.querySelector('.atlas-tower').hidden;
    const label = button()?.textContent ?? null;
    button()?.click();
    await sleep(400);
    const shut = document.querySelector('.atlas-tower').hidden;
    if (open) document.querySelector('.atlas-nav-toggle').click();
    return { visible, opened, label, shut };
  })()`);

  // связи выбранного: панель над сценой — крупно, миниатюры кадров, фильтр видов связей,
  // размеры, свернуть, щелчок по узлу — выбрать (граф следует, «←» — назад), закрыть
  await evaluate(`(() => { const a = window.__atlas; a.model.select([a.layout().sequence[0]]); })()`);
  await sleep(500);
  await evaluate("document.activeElement?.blur(); document.querySelector('.atlas').focus()");
  await press('g', 'KeyG', 71);
  await waitFor(`document.querySelectorAll('.atlas-rel .rel-node').length > 1`, 15000);
  await sleep(300);
  out.rel = await evaluate(`(() => {
    const el = document.querySelector('.atlas-rel'); const b = el.getBoundingClientRect();
    const photos = [...el.querySelectorAll('.rel-node.photo image')].map((i) => i.getBoundingClientRect());
    return { w: b.width, h: b.height, nodes: el.querySelectorAll('.rel-node').length, edges: el.querySelectorAll('.rel-edge').length,
      minPhoto: photos.length ? Math.min(...photos.map((r) => Math.min(r.width, r.height))) : 0, kinds: [...el.querySelectorAll('.rel-kind')].map((x) => x.dataset.kind) };
  })()`);
  // фильтр: скрыть первый вид связей — его рёбра пропали
  out.relFilter = await evaluate(`(() => {
    const el = document.querySelector('.atlas-rel'); const kind = el.querySelector('.rel-kind').dataset.kind;
    el.querySelector('.rel-kind').click();
    const hidden = [...el.querySelectorAll('.rel-edge.' + kind)].every((x) => x.style.display === 'none');
    el.querySelector('.rel-kind').click();
    const back = [...el.querySelectorAll('.rel-edge.' + kind)].every((x) => x.style.display !== 'none');
    return [hidden, back];
  })()`);
  // размер: крупнее и во весь экран — больше; свернуть — полоска
  out.relSizes = await evaluate(`(async () => {
    const el = document.querySelector('.atlas-rel'); const area = () => { const r = el.getBoundingClientRect(); return Math.round(r.width * r.height); };
    const s0 = area(); el.querySelector('[data-rel=size]').click(); await new Promise((r) => setTimeout(r, 100));
    const s1 = area(); el.querySelector('[data-rel=size]').click(); await new Promise((r) => setTimeout(r, 100));
    const s2 = area(); el.querySelector('[data-rel=size]').click(); await new Promise((r) => setTimeout(r, 100));
    el.querySelector('[data-rel=min]').click(); const h = el.getBoundingClientRect().height; el.querySelector('[data-rel=min]').click();
    return { s0, s1, s2, back: area(), min: h };
  })()`);
  // щелчок по пустому месту панели не трогает выбор в Атласе (события — панели)
  const selBefore = await evaluate('window.__atlas.model.selectedIndices().join()');
  const relBody = await evaluate(`(() => { const b = document.querySelector('.atlas-rel .rel-legend').getBoundingClientRect(); return [b.right - 6, b.top + b.height / 2]; })()`);
  for (const type of ['mousePressed', 'mouseReleased']) await page('Input.dispatchMouseEvent', { type, x: relBody[0], y: relBody[1], button: 'left', clickCount: 1 });
  await sleep(200);
  out.relKeepsSelection = (await evaluate('window.__atlas.model.selectedIndices().join()')) === selBefore;
  // щелчок по кадру-соседу — выбран; граф — вокруг него; «←» — назад к прежнему
  const target = await evaluate(`(() => { const n = [...document.querySelectorAll('.atlas-rel .rel-node.photo:not(.centre)')].find((x) => window.__atlas.model.index.has(x.dataset.id)); if (!n) return null; const r = n.getBoundingClientRect(); return [r.left + r.width / 2, r.top + r.height / 2, n.dataset.id]; })()`);
  if (target) {
    for (const type of ['mousePressed', 'mouseReleased']) await page('Input.dispatchMouseEvent', { type, x: target[0], y: target[1], button: 'left', clickCount: 1 });
    await waitFor(`document.querySelector('.atlas-rel .rel-node.centre')?.dataset.id === ${JSON.stringify(target[2])}`, 8000).catch(() => null);
    out.relPick = await evaluate(`[window.__atlas.model.ids[window.__atlas.model.selectedIndices()[0]] === ${JSON.stringify(target[2])}, document.querySelector('.atlas-rel .rel-node.centre')?.dataset.id === ${JSON.stringify(target[2])}, !document.querySelector('.atlas-rel [data-rel=back]').disabled]`);
    await evaluate("document.querySelector('.atlas-rel [data-rel=back]').click()");
    await sleep(900);
    out.relBack = await evaluate(`document.querySelector('.atlas-rel .rel-node.centre')?.dataset.id !== ${JSON.stringify(target[2])}`);
  }
  await evaluate("document.querySelector('.atlas-rel [data-rel=close]').click()");
  out.relClosed = await evaluate("document.querySelector('.atlas-rel').hidden");

  // порядок «по времени»: последовательность — по времени съёмки, адрес помнит порядок
  out.timeOrder = await evaluate(`(async () => {
    const s = document.querySelector('[data-order]'); s.value = 'time'; s.dispatchEvent(new Event('change'));
    await new Promise((r) => setTimeout(r, 900));
    const L = window.__atlas.layout(); const t = window.__atlas.model.t;
    let sorted = true; for (let k = 1; k < L.sequence.length; k++) if (t[L.sequence[k]] < t[L.sequence[k - 1]]) sorted = false;
    return { order: L.order, sorted, sections: L.hubs.length };
  })()`);
  out.timeOrder.url = await waitFor(`location.hash.includes('order=time')`, 5000).catch(() => false);

  // вход значком (адрес без параметров): без окна — последняя область; кнопка «Съёмки» —
  // список галочек; отмечена только коллекция — Атлас перестраивается сам, список — у новой кнопки
  if (collection) {
    await page('Page.navigate', { url: `${base}/#/` });
    await sleep(600);
    await page('Page.navigate', { url: `${base}/#/atlas` });
    await waitFor(`window.__atlas && window.__atlas.layout() && document.querySelector('.atlas-scope-btn')`, 30000);
    out.scopeEntry = await evaluate(`({ dialog: Boolean(document.querySelector('#dialog')?.open), scope: window.__atlas.model.scope })`);
    await evaluate(`document.querySelector('.atlas-scope-btn').click()`);
    await waitFor(`document.querySelector('.scope-pop .scope-row')`, 10000);
    out.scope = await evaluate(`(() => {
      const f = document.querySelector('.scope-pop');
      const rows = [...f.querySelectorAll('.scope-row input')].map((b) => [b.dataset.kind, b.value, b.checked]);
      return { rows, summary: f.querySelector('.scope-summary').textContent, expanded: document.querySelector('.atlas-scope-btn').getAttribute('aria-expanded') };
    })()`);
    await evaluate(`(() => {
      const f = document.querySelector('.scope-pop');
      for (const b of f.querySelectorAll('.scope-row input')) b.checked = b.dataset.kind === 'group' && b.value === ${JSON.stringify(collection)};
      f.dispatchEvent(new Event('change'));
    })()`);
    await waitFor(`window.__atlas && window.__atlas.model.scope === ${JSON.stringify(`group:${collection}`)} && window.__atlas.layout()`, 30000);
    await sleep(500);
    out.scoped = await evaluate(`({
      n: window.__atlas.model.n, scope: window.__atlas.model.scope, hash: location.hash,
      button: document.querySelector('.atlas-scope-name').textContent,
      popOpen: Boolean(document.querySelector('.scope-pop')),
      expanded: document.querySelector('.atlas-scope-btn').getAttribute('aria-expanded'),
    })`);
    await evaluate(`document.querySelector('.scope-pop .scope-filter').dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', bubbles: true }))`);
    out.scopeClosed = await evaluate(`!document.querySelector('.scope-pop') && document.querySelector('.atlas-scope-btn').getAttribute('aria-expanded') === 'false'`);
  }
} catch (e) {
  out.failure = String(e.stack ?? e);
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
