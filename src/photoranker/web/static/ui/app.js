// Маршрутизатор интерфейса отбора: какой экран показать по адресу.
import { renderAtlas } from './atlas/atlas.js';
import { inApp, installDesktop, renderImport, renderLayout } from './desktop.js';
import { renderLibrary } from './library.js';
import { renderServer } from './server.js';
import { atlasReturn, escapeHtml, events, jobs, showHelp } from './shell.js';
import { ShootView, loadShoot } from './shoot.js';
import { CompareView, LoupeView } from './viewer.js';

const $ = (sel) => document.querySelector(sel);

// ---- маршруты ----
// #/                          библиотека
// #/s/<съёмка>                сетка
// #/server                    сервер: состояние, устройства, сопряжение
// #/atlas?…                   Атлас: пространство групп и кадров (docs/ATLAS.md)
// #/import                    импорт карты или папки (только в окне приложения)
// #/layout/<съёмка>           раскладка на диск (только в окне приложения)
// #/s/<съёмка>/p/<путь|id>    кадр
// #/s/<съёмка>/c/<путь>/<путь>…  сравнение
export function parseRoute(hash) {
  const parts = hash.replace(/^#\/?/, '').split('/').filter(Boolean);
  if (parts[0] === 'server') return { name: 'server' };
  if (parts[0]?.startsWith('atlas')) return { name: 'atlas' };
  if (parts[0]?.startsWith('import')) return { name: 'import', params: new URLSearchParams(hash.split('?')[1] ?? '') };
  if (parts[0] === 'layout' && parts[1]) return { name: 'layout', shoot: decodeURIComponent(parts[1]) };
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
    } else if (r.name === 'server') {
      active = await renderServer(view);
    } else if (r.name === 'atlas') {
      active = await renderAtlas(view, location.hash);
    } else if (r.name === 'import' || r.name === 'layout') {
      if (!inApp) throw new Error('импорт с карты и раскладка на диск — в приложении PhotoRanker на ПК');
      active = r.name === 'import' ? await renderImport(view, r.params) : await renderLayout(view, r.shoot);
    } else {
      const state = await loadShoot(r.shoot);
      if (token !== routing) return;
      // кадр — по пути или по photo_id (ссылки ui_path манифеста)
      if (r.name !== 'photo') atlasReturn.hash = null; // вернуться в Атлас — только из кадра
      if (r.name === 'shoot') {
        active = new ShootView(view, state);
        if (inApp) {
          const b = Object.assign(document.createElement('a'), { className: 'btn', href: `#/layout/${encodeURIComponent(r.shoot)}`, textContent: 'Разложить на диск' });
          $('#toolbar').append(b);
        }
      }
      else if (r.name === 'photo') active = new LoupeView(view, state, state.resolve(r.path));
      else active = new CompareView(view, state, r.paths.map((p) => state.resolve(p)));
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
installDesktop();
jobs.start();
events.start();
route();
