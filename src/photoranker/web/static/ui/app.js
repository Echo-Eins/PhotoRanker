// Маршрутизатор интерфейса отбора: какой экран показать по адресу.
import { renderLibrary } from './library.js';
import { escapeHtml, jobs, showHelp } from './shell.js';
import { ShootView, loadShoot } from './shoot.js';
import { CompareView, LoupeView } from './viewer.js';

const $ = (sel) => document.querySelector(sel);

// ---- маршруты ----
// #/                          библиотека
// #/s/<съёмка>                сетка
// #/s/<съёмка>/p/<путь>       кадр
// #/s/<съёмка>/c/<путь>/<путь>…  сравнение
export function parseRoute(hash) {
  const parts = hash.replace(/^#\/?/, '').split('/').filter(Boolean);
  if (parts[0] !== 's' || !parts[1]) return { name: 'library' };
  const shoot = decodeURIComponent(parts[1]);
  if (parts[2] === 'p' && parts[3]) return { name: 'photo', shoot, path: decodeURIComponent(parts[3]) };
  if (parts[2] === 'c' && parts.length > 3) return { name: 'compare', shoot, paths: parts.slice(3).map(decodeURIComponent) };
  return { name: 'shoot', shoot };
}
let active = null; // текущий экран: {destroy(), onKey(e)}
let routing = 0;

async function route() {
  const token = ++routing;
  const r = parseRoute(location.hash);
  active?.destroy?.();
  active = null;
  $('#toolbar').replaceChildren();
  $('#crumbs').replaceChildren();
  const view = $('#view');
  view.replaceChildren();
  try {
    if (r.name === 'library') {
      active = await renderLibrary(view);
    } else {
      const state = await loadShoot(r.shoot);
      if (token !== routing) return;
      if (r.name === 'shoot') active = new ShootView(view, state);
      else if (r.name === 'photo') active = new LoupeView(view, state, r.path);
      else active = new CompareView(view, state, r.paths);
    }
  } catch (e) {
    if (token !== routing) return;
    view.innerHTML = `<div class="empty"><h2>Не открылось</h2><p>${escapeHtml(e.message)}</p><p><a href="#/">К библиотеке</a></p></div>`;
  }
}

window.addEventListener('hashchange', route);
window.addEventListener('keydown', (e) => {
  if (e.target.closest?.('input, select, textarea, dialog[open]')) return;
  if ((e.key === '?' || (e.code === 'Slash' && e.shiftKey)) && !e.ctrlKey) {
    e.preventDefault();
    showHelp();
    return;
  }
  active?.onKey?.(e);
});

$('#help-button').addEventListener('click', showHelp);
jobs.start();
route();
