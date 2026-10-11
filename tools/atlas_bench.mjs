// Замер Атласа (docs/ATLAS.md, раздел 7): настоящая страница Атласа в Chrome без окна через
// CDP — цена кадра (120 кадров облёта, каждый дожидается видеокарты чтением пикселя; как
// F0, а) и снимок экрана.
//
//   node tools/atlas_bench.mjs <адрес Атласа с bench=1> [--shot=файл.png] [--size=Ш,В]
//        [--before-shot=выражение JS] [флаги Chrome…]
//
//   node tools/atlas_bench.mjs 'http://127.0.0.1:8790/#/atlas?bench=1&mode=3d' --use-angle=vulkan
//   DRI_PRIME=1 node tools/atlas_bench.mjs '…' --use-angle=gl-egl     # встроенная Radeon
//
// Страница кладёт итог в window.__atlasBench; печатается JSON: медиана и 95-й перцентиль
// миллисекунд на кадр, размер холста, число кадров и страниц, видеокарта, ошибки консоли.

import { spawn } from 'node:child_process';
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

const args = process.argv.slice(2);
const shot = args.find((a) => a.startsWith('--shot='))?.slice(7);
const size = args.find((a) => a.startsWith('--size='))?.slice(7) ?? '1920,1080'; // окно: ширина,высота
// выражение JS перед снимком (например, подвести камеру: window.__atlas.renderer().setCameraState([...]))
const before = args.find((a) => a.startsWith('--before-shot='))?.slice(14);
const own = ['--shot=', '--size=', '--before-shot='];
const [url, ...flags] = args.filter((a) => !own.some((o) => a.startsWith(o)));
if (!url) {
  console.error('адрес Атласа: http://127.0.0.1:ПОРТ/#/atlas?bench=1');
  process.exit(2);
}
const profile = mkdtempSync(join(tmpdir(), 'atlas-chrome-'));
const port = 9300 + Math.floor(Math.random() * 600);
const chrome = spawn(process.env.CHROME ?? 'google-chrome-stable', [
  '--headless=new', `--remote-debugging-port=${port}`, `--user-data-dir=${profile}`,
  '--no-first-run', '--no-default-browser-check', `--window-size=${size}`, '--enable-gpu', ...flags, 'about:blank',
], { stdio: 'ignore' });

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
let target;
for (let i = 0; i < 60 && !target; i++) {
  await sleep(200);
  try {
    target = (await (await fetch(`http://127.0.0.1:${port}/json/list`)).json()).find((t) => t.type === 'page');
  } catch { /* Chrome ещё запускается */ }
}
const ws = new WebSocket(target.webSocketDebuggerUrl);
await new Promise((r) => ws.addEventListener('open', r, { once: true }));
let seq = 0;
const pending = new Map();
const problems = [];
ws.addEventListener('message', (e) => {
  const m = JSON.parse(e.data);
  if (m.id && pending.has(m.id)) { pending.get(m.id)(m); pending.delete(m.id); }
  if (m.method === 'Runtime.consoleAPICalled' && ['error', 'warning'].includes(m.params.type)) {
    problems.push(m.params.args.map((a) => a.value ?? a.description).join(' ').slice(0, 300));
  }
  if (m.method === 'Runtime.exceptionThrown') problems.push(m.params.exceptionDetails.exception?.description?.slice(0, 300) ?? m.params.exceptionDetails.text);
});
const send = (method, params = {}) => new Promise((r) => {
  const id = ++seq;
  pending.set(id, r);
  ws.send(JSON.stringify({ id, method, params }));
});
const evaluate = async (expr) => (await send('Runtime.evaluate', { expression: expr, returnByValue: true, awaitPromise: true })).result?.result?.value;

await send('Runtime.enable');
await send('Page.navigate', { url });
let out;
for (let i = 0; i < 360 && !out; i++) { await sleep(500); out = await evaluate('window.__atlasBench'); }
out ??= { error: 'нет результата за 180 с' };
out.gpu = await evaluate(`(() => { const gl = document.createElement('canvas').getContext('webgl2');
  if (!gl) return 'нет WebGL2'; const d = gl.getExtension('WEBGL_debug_renderer_info');
  return d ? gl.getParameter(d.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER); })()`);
if (shot) {
  if (before) {
    out.beforeShot = await evaluate(before);
    await sleep(2000);
  }
  const { data } = (await send('Page.captureScreenshot', { format: 'png' })).result;
  writeFileSync(shot, Buffer.from(data, 'base64'));
}
if (problems.length) out.console = [...new Set(problems)].slice(0, 10);
console.log(JSON.stringify(out));
ws.close();
chrome.kill();
await sleep(300);
rmSync(profile, { recursive: true, force: true });
