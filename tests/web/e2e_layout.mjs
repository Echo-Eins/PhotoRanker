// Наложения и обрезанный текст (tests/test_ui_layout.py): каждый экран — на нескольких ширинах
// окна и на обоих языках. Ищет: горизонтальную прокрутку страницы; видимые кнопки, поля и
// ссылки, которые накрывают друг друга; текст, который не влез в свою рамку и вылез наружу
// или обрезан без многоточия. Снимки — в папку, если она дана.
//   node e2e_layout.mjs <порт DevTools> <адрес> <id съёмки> [папка снимков]
import fs from 'node:fs/promises';

const [port, base, shoot, shots] = process.argv.slice(2);
const version = await (await fetch(`http://127.0.0.1:${port}/json/version`)).json();
const ws = new WebSocket(version.webSocketDebuggerUrl);
await new Promise((r) => ws.addEventListener('open', r));
let seq = 0;
const pending = new Map();
const errors = [];
const inflight = new Map(); // незавершённые запросы страницы (Network)
ws.addEventListener('message', ({ data }) => {
  const m = JSON.parse(data);
  if (m.id) {
    const p = pending.get(m.id); pending.delete(m.id);
    if (m.error) p.reject(new Error(JSON.stringify(m.error))); else p.resolve(m.result);
  } else if (m.method === 'Network.requestWillBeSent') {
    inflight.set(m.params.requestId, `${m.params.request.method} ${m.params.request.url.replace(/^https?:\/\/[^/]+/, '').slice(0, 70)} (${m.params.type ?? ''})`);
  } else if (m.method === 'Network.loadingFinished' || m.method === 'Network.loadingFailed') {
    inflight.delete(m.params.requestId);
  } else if (m.method === 'Runtime.exceptionThrown') {
    errors.push(m.params.exceptionDetails.exception?.description ?? m.params.exceptionDetails.text);
  }
});
const send = (method, params = {}, sessionId) => new Promise((resolve, reject) => {
  pending.set(++seq, { resolve, reject }); ws.send(JSON.stringify({ id: seq, method, params, sessionId }));
});
const { targetId } = await send('Target.createTarget', { url: 'about:blank' });
const { sessionId } = await send('Target.attachToTarget', { targetId, flatten: true });
const page = (m, p) => send(m, p, sessionId);
await page('Runtime.enable');
await page('Network.enable');
const ev = async (expression) => {
  const r = await page('Runtime.evaluate', { expression, returnByValue: true, awaitPromise: true });
  if (r.exceptionDetails) throw new Error(JSON.stringify(r.exceptionDetails).slice(0, 600));
  return r.result.value;
};
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const waitFor = async (q, ms = 20000) => {
  for (let t = 0; t < ms; t += 100) { if (await ev(q).catch(() => false)) return true; await sleep(100); }
  throw new Error(`timeout: ${q}`);
};

// Проверка на странице: что накрывает что и что не влезло.
const PROBE = `(() => {
  const out = [];
  const W = innerWidth, H = innerHeight;
  if (document.documentElement.scrollWidth > W + 1) out.push({ kind: 'hscroll', what: 'страница', w: document.documentElement.scrollWidth, of: W });
  const visible = (el) => {
    let r = el.getBoundingClientRect();
    if (r.width < 2 || r.height < 2 || r.bottom <= 0 || r.right <= 0 || r.top >= H || r.left >= W) return null;
    // свёрнутые <details>, display: none, прозрачные — не видны
    if (el.checkVisibility && !el.checkVisibility({ checkOpacity: true, checkVisibilityCSS: true })) return null;
    for (let e = el; e; e = e.parentElement) {
      const s = getComputedStyle(e);
      if (s.display === 'none' || s.visibility === 'hidden' || Number(s.opacity) === 0) return null;
    }
    // обрезка прокруткой и overflow предков: виден ли он хотя бы наполовину
    const area = r.width * r.height;
    let x0 = Math.max(0, r.left), y0 = Math.max(0, r.top), x1 = Math.min(W, r.right), y1 = Math.min(H, r.bottom);
    for (let e = el.parentElement; e && e !== document.documentElement; e = e.parentElement) {
      const s = getComputedStyle(e);
      if (s.overflowX !== 'visible' || s.overflowY !== 'visible') {
        const c = e.getBoundingClientRect();
        x0 = Math.max(x0, c.left); y0 = Math.max(y0, c.top); x1 = Math.min(x1, c.right); y1 = Math.min(y1, c.bottom);
      }
      if (s.position === 'fixed') break;
    }
    if (x1 - x0 < 2 || y1 - y0 < 2 || (x1 - x0) * (y1 - y0) < area * 0.5) return null;
    r = { left: x0, top: y0, right: x1, bottom: y1, width: x1 - x0, height: y1 - y0 };
    // накрыт ли он чем-то сверху (окно, слой) — тогда не в счёт
    const x = Math.min(W - 1, Math.max(0, r.left + r.width / 2)), y = Math.min(H - 1, Math.max(0, r.top + r.height / 2));
    const top = document.elementFromPoint(x, y);
    if (top && top !== el && !el.contains(top) && !top.contains(el)) {
      const d = top.closest('dialog[open], .welcome, .scope-pop, .atlas-results, .toasts, .atlas-rel, .atlas-tower, .atlas-left');
      if (d && !d.contains(el)) return null;
    }
    return r;
  };
  // слой: ближайший предок с position: fixed или sticky — над прокручиваемым содержимым
  // (панель вкладок телефона, шапка) лежит своим слоем, это не наложение
  const layer = (el) => { for (let e = el; e; e = e.parentElement) { const p = getComputedStyle(e).position; if (p === 'fixed' || p === 'sticky') return e; } return null; };
  const name = (el) => (el.getAttribute('aria-label') || el.textContent || el.getAttribute('title') || el.getAttribute('placeholder') || el.tagName).trim().replace(/\\s+/g, ' ').slice(0, 60);
  const path = (el) => { const p = []; for (let e = el; e && e !== document.body && p.length < 4; e = e.parentElement) p.unshift(e.tagName.toLowerCase() + (e.id ? '#' + e.id : '') + (typeof e.className === 'string' && e.className ? '.' + e.className.trim().split(/\\s+/).slice(0, 2).join('.') : '')); return p.join(' > '); };
  // 1. кнопки, поля, ссылки накрывают друг друга
  const controls = [...document.querySelectorAll('button, a[href], input:not([type=hidden]), select, textarea, [role=tab], summary')]
    .filter((el) => !el.closest('.atlas-labels, .tower-labels, .rel-svg, svg'))
    .map((el) => [el, visible(el)]).filter(([, r]) => r);
  for (let i = 0; i < controls.length; i++) {
    for (let j = i + 1; j < controls.length; j++) {
      const [a, ra] = controls[i], [b, rb] = controls[j];
      if (a.contains(b) || b.contains(a) || layer(a) !== layer(b)) continue;
      const ox = Math.min(ra.right, rb.right) - Math.max(ra.left, rb.left);
      const oy = Math.min(ra.bottom, rb.bottom) - Math.max(ra.top, rb.top);
      if (ox > 3 && oy > 3) out.push({ kind: 'overlap', what: name(a) + ' ↔ ' + name(b), at: path(a) + ' | ' + path(b), px: [Math.round(ox), Math.round(oy)] });
    }
  }
  // 2. текст не влез: вылез за рамку (overflow visible) или обрезан без многоточия
  const texty = [...document.querySelectorAll('button, a, label, h1, h2, h3, h4, p, span, li, summary, th, td, .chip, .pill, b, strong, small, legend, output')]
    .filter((el) => !el.closest('.atlas-labels, .tower-labels, svg, .grid, .export-files, pre, code'))
    .filter((el) => [...el.childNodes].some((n) => n.nodeType === 3 && n.textContent.trim()));
  for (const el of texty) {
    const r = visible(el);
    if (!r) continue;
    const s = getComputedStyle(el);
    const spillX = el.scrollWidth - el.clientWidth, spillY = el.scrollHeight - el.clientHeight;
    if (s.display === 'inline' || el.clientWidth === 0) continue;
    const cut = (s.overflowX === 'hidden' || s.overflow === 'hidden' || s.overflowX === 'clip') && s.textOverflow !== 'ellipsis';
    if (spillX > 2 && (cut || s.overflowX === 'visible')) {
      out.push({ kind: cut ? 'clipped' : 'spill', what: name(el), at: path(el), px: spillX });
    } else if (spillY > 4 && (s.overflowY === 'hidden' || s.overflow === 'hidden') && !(Number(s.webkitLineClamp) > 0) && s.textOverflow !== 'ellipsis' && s.whiteSpace !== 'nowrap') {
      out.push({ kind: 'clipped', what: name(el), at: path(el), px: spillY });
    }
  }
  return out;
})()`;

const SIZES = [[1440, 900], [1100, 800], [760, 900], [390, 844]];
const SCREENS = [
  { name: 'library', go: '#/', ready: "document.querySelector('#view a[href*=\"#/s/\"]')" },
  { name: 'shoot', go: `#/s/${shoot}`, ready: "document.querySelector('#view .grid, #view [data-photo], #view .tile')" },
  { name: 'review', go: `#/s/${shoot}/review/`, ready: "document.querySelector('.review-pane .canvas')" },
  { name: 'summary', go: `#/s/${shoot}`, ready: "document.querySelector('.recap-btn')",
    then: "document.querySelector('.recap-btn').click()", after: "document.querySelector('dialog[open] .summary-stats')" },
  // Выбор источника экспорта, сбор на карте, подтверждение копирования.
  { name: 'export', heavy: true, go: `#/s/${shoot}`, ready: "[...document.querySelectorAll('#toolbar button, #view button')].some((b) => b.querySelector('svg') && /Экспорт|Export/.test(b.textContent))",
    then: "document.querySelector('.shoot-actions .primary').click()",
    after: "document.querySelector('[data-source=atlas]')" },
  { name: 'export-map', heavy: true, go: `#/atlas?scope=shoot%3A${shoot}&export=1`, ready: "document.querySelector('.export-panel')",
    then: "document.querySelector('.export-quick [data-add=all]:not([disabled])')?.click()",
    after: "window.__atlas && window.__atlas.layout() && document.querySelector('.export-panel') && (document.querySelector('.export-thumb') || (document.querySelector('.export-quick [data-add=all]:not([disabled])')?.click(), false))" },
  { name: 'export-dialog', heavy: true, go: '#/atlas?scope=library&export=1', ready: "window.__atlas && window.__atlas.layout() && document.querySelector('.export-thumb')",
    then: "document.querySelector('[data-export-go]').click()",
    after: "document.querySelector('dialog[open] .export-preview') && !document.querySelector('dialog[open] [data-size]').textContent.includes('…')" },
  { name: 'photo', go: `#/s/${shoot}`, ready: "document.querySelector('#view a[href*=\"/p/\"], #view [data-path]')",
    then: "(() => { const a = document.querySelector('#view a[href*=\"/p/\"]'); if (a) location.hash = a.getAttribute('href'); else document.querySelector('#view [data-path]')?.dispatchEvent(new MouseEvent('dblclick', { bubbles: true })); })()",
    after: "location.hash.includes('/p/')" },
  { name: 'atlas', go: '#/atlas?scope=library', ready: 'window.__atlas && window.__atlas.layout()' },
  { name: 'atlas-scope', go: '#/atlas?scope=library', ready: 'window.__atlas && window.__atlas.layout()',
    then: "document.querySelector('.atlas-scope-btn').click()", after: "document.querySelector('.scope-pop .scope-row')" },
  { name: 'server', go: '#/server', ready: "document.querySelector('#view h1, #view h2')" },
  { name: 'guide', go: '#/guide', ready: "document.querySelector('.guide-steps')", optional: true },
  { name: 'welcome', go: '#/', ready: "document.querySelector('#view')",
    then: "import('/static/ui/guide.js').then((m) => m.showWelcome())", after: "document.querySelector('.welcome-slide h2')", optional: true },
  { name: 'help', go: '#/', ready: "document.querySelector('#view')",
    then: "document.querySelector('#help-button').click()", after: "document.querySelector('dialog[open]')" },
];

// для разбора одного случая: PHOTORANKER_LAYOUT_ONLY="export@760,atlas" — экраны и ширины
const only = (process.env.PHOTORANKER_LAYOUT_ONLY ?? '').split(',').filter(Boolean).map((x) => x.split('@'));
const wanted = (screen, w) => !only.length || only.some(([s, ww]) => s === screen && (!ww || Number(ww) === w));
const report = { issues: [], skipped: [], errors };
for (const lang of ['ru', 'en']) {
  await page('Page.navigate', { url: `${base}/#/` });
  await waitFor("document.readyState === 'complete'");
  // язык и «знакомство уже смотрели» (shell.js prefs: photoranker.ui.v1)
  await ev(`(() => {
    localStorage.setItem('photoranker.lang', ${JSON.stringify(lang)});
    const p = JSON.parse(localStorage.getItem('photoranker.ui.v1') ?? '{}'); p.welcomeSeen = true;
    localStorage.setItem('photoranker.ui.v1', JSON.stringify(p));
  })()`);
  for (const [w, h] of SIZES) {
    await page('Emulation.setDeviceMetricsOverride', { width: w, height: h, deviceScaleFactor: 1, mobile: w < 500 });
    for (const s of SCREENS) {
      if (!wanted(s.name, w)) continue;
      const tag = `${s.name}-${lang}-${w}`;
      try {
        // новая загрузка страницы: прежнее окно помечено, ждём окно без пометки
        await ev('window.__layoutOld = true');
        await page('Page.navigate', { url: 'about:blank' });
        await page('Page.navigate', { url: `${base}/${s.go}` });
        // Атлас при первом заходе строит раскладку на сервере — ему дольше
        const heavy = s.heavy || s.name.startsWith('atlas');
        await waitFor(`!window.__layoutOld && document.readyState === 'complete' && (${s.ready})`, heavy ? 90000 : 20000);
        if (s.then) { await ev(s.then); await waitFor(s.after, heavy ? 90000 : 20000); }
        await sleep(heavy ? 1500 : 700);
        const found = await ev(PROBE);
        for (const f of found) report.issues.push({ screen: s.name, lang, width: w, ...f });
        if (shots) {
          const r = await page('Page.captureScreenshot', { format: 'png' });
          await fs.writeFile(`${shots}/${tag}.png`, Buffer.from(r.data, 'base64'));
        }
      } catch (e) {
        const hanging = [...inflight.values()].join('; ');
        const toasts = await ev("[...document.querySelectorAll('.toast')].map((x) => x.textContent).join(' | ')").catch(() => '');
        // запросы к серверу на этой странице: долгий ответ виден по времени
        const api = await ev(`(async () => {
          const done = performance.getEntriesByType('resource').filter((r) => /env|folders|jobs|manifest/.test(r.name)).map((r) => r.name.replace(location.origin, '').slice(0, 40) + ' ' + Math.round(r.duration) + 'мс').join(', ');
          const t0 = performance.now();
          const now = await Promise.race([fetch('/api/v1/env').then((r) => r.status), new Promise((r) => setTimeout(() => r('нет ответа'), 8000))]);
          return 'завершённые: ' + done + ' · env сейчас: ' + now + ' за ' + Math.round(performance.now() - t0) + 'мс';
        })()`).catch((x) => String(x));
        if (s.optional) report.skipped.push({ tag, why: String(e.message).slice(0, 200) });
        else report.issues.push({ screen: s.name, lang, width: w, kind: 'failed', what: `${String(e.message).slice(0, 300)}${toasts ? ` · сообщения: ${toasts.slice(0, 300)}` : ''}${api ? ` · запросы: ${api.slice(0, 600)}` : ''}${hanging ? ` · не завершены: ${hanging.slice(0, 900)}` : ''}` });
      }
    }
  }
}
console.log(JSON.stringify(report));
ws.close();
