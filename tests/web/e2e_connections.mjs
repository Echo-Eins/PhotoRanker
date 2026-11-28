// Соединения не утекают (tests/test_ui_layout.py): после многих полных переходов страница
// по-прежнему получает ответы сервера. Поток событий держит соединение, а браузер даёт адресу
// не больше 6: страницы, ушедшие в кэш «назад» с открытым потоком, раньше съедали их все.
//   node e2e_connections.mjs <порт DevTools> <адрес> <id съёмки>
const [port, base, shoot] = process.argv.slice(2);
const version = await (await fetch(`http://127.0.0.1:${port}/json/version`)).json();
const ws = new WebSocket(version.webSocketDebuggerUrl);
await new Promise((r) => ws.addEventListener('open', r));
let seq = 0;
const pending = new Map();
ws.addEventListener('message', ({ data }) => {
  const m = JSON.parse(data);
  if (m.id) { const p = pending.get(m.id); pending.delete(m.id); if (m.error) p.reject(new Error(JSON.stringify(m.error))); else p.resolve(m.result); }
});
const send = (method, params = {}, sessionId) => new Promise((resolve, reject) => { pending.set(++seq, { resolve, reject }); ws.send(JSON.stringify({ id: seq, method, params, sessionId })); });
const { targetId } = await send('Target.createTarget', { url: 'about:blank' });
const { sessionId } = await send('Target.attachToTarget', { targetId, flatten: true });
const page = (m, p) => send(m, p, sessionId);
const ev = async (expression) => (await page('Runtime.evaluate', { expression, returnByValue: true, awaitPromise: true })).result.value;
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const routes = ['#/', `#/s/${shoot}`, '#/server', '#/guide'];
const out = { loads: 0, slow: [] };
for (let k = 0; k < 12; k++) {
  await page('Page.navigate', { url: 'about:blank' });
  await page('Page.navigate', { url: `${base}/${routes[k % routes.length]}` });
  for (let i = 0; i < 100 && !(await ev("document.readyState === 'complete' && Boolean(document.querySelector('#view *'))").catch(() => false)); i++) await sleep(100);
  await sleep(400); // поток событий открыт
  const ms = await ev(`(async () => { const t0 = performance.now(); const r = await Promise.race([fetch('/api/v1/env').then((x) => x.status), new Promise((r) => setTimeout(() => r(0), 3000))]); return r === 200 ? Math.round(performance.now() - t0) : -1; })()`);
  out.loads++;
  if (ms < 0) out.slow.push(k);
}
console.log(JSON.stringify(out));
ws.close();
