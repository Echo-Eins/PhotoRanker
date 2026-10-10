// Ф0 (а): замер страницы Атласа в Chrome без окна через CDP — замер, не продукт.
//
//   node tools/f0/atlas/measure.mjs <адрес> [--shot=файл.png] [флаги Chrome...]
//
// Запускает Chrome с отдельным профилем, открывает адрес, ждёт window.__f0 (страница пишет
// его по окончании замера) и печатает JSON. Без адреса — только строка видеокарты WebGL.

import { spawn } from 'node:child_process';
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

const args = process.argv.slice(2);
const shot = args.find(a => a.startsWith('--shot='))?.slice(7);   // снимок экрана после замера
const [url = 'about:blank', ...flags] = args.filter(a => !a.startsWith('--shot='));
const profile = mkdtempSync(join(tmpdir(), 'f0-chrome-'));
const port = 9333;
const chrome = spawn('google-chrome-stable', [
  '--headless=new', `--remote-debugging-port=${port}`, `--user-data-dir=${profile}`,
  '--no-first-run', '--no-default-browser-check', '--window-size=1920,1080', ...flags, 'about:blank',
], { stdio: 'ignore' });

const sleep = ms => new Promise(r => setTimeout(r, ms));
let target;
for (let i = 0; i < 50 && !target; i++) {
  await sleep(200);
  try {
    const list = await (await fetch(`http://127.0.0.1:${port}/json/list`)).json();
    target = list.find(t => t.type === 'page');
  } catch { /* Chrome ещё запускается */ }
}
const ws = new WebSocket(target.webSocketDebuggerUrl);
await new Promise(r => ws.addEventListener('open', r, { once: true }));
let seq = 0;
const pending = new Map();
const consoleLog = [];
ws.addEventListener('message', e => {
  const m = JSON.parse(e.data);
  if (m.id && pending.has(m.id)) { pending.get(m.id)(m); pending.delete(m.id); }
  if (m.method === 'Runtime.consoleAPICalled' && ['error', 'warning'].includes(m.params.type))
    consoleLog.push(m.params.args.map(a => a.value ?? a.description).join(' ').slice(0, 300));
  if (m.method === 'Runtime.exceptionThrown')
    consoleLog.push(m.params.exceptionDetails.exception?.description?.slice(0, 300) ?? m.params.exceptionDetails.text);
});
const send = (method, params = {}) => new Promise(r => {
  const id = ++seq; pending.set(id, r); ws.send(JSON.stringify({ id, method, params }));
});
const evaluate = async expr => (await send('Runtime.evaluate', { expression: expr, returnByValue: true, awaitPromise: true })).result?.result?.value;

const GPU = `(() => { const gl = document.createElement('canvas').getContext('webgl2');
  if (!gl) return 'нет WebGL2'; const d = gl.getExtension('WEBGL_debug_renderer_info');
  return d ? gl.getParameter(d.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER); })()`;

await send('Runtime.enable');
let out;
if (url === 'about:blank') out = { gpu: await evaluate(GPU) };
else {
  await send('Page.navigate', { url });
  for (let i = 0; i < 600 && !out; i++) { await sleep(500); out = await evaluate('window.__f0'); }
  out ??= { error: 'нет результата за 300 с', hud: await evaluate("document.getElementById('hud')?.textContent") };
}
if (shot) {
  const { data } = (await send('Page.captureScreenshot', { format: 'png' })).result;
  writeFileSync(shot, Buffer.from(data, 'base64'));
}
if (consoleLog.length) out.console = [...new Set(consoleLog)].slice(0, 10);
console.log(JSON.stringify(out));
ws.close();
chrome.kill();
await sleep(300);
rmSync(profile, { recursive: true, force: true });
