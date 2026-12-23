// Маршрутизатор интерфейса отбора: какой экран показать по адресу.
import { SeriesReview } from './review.js';
import { trackEditing } from './selection.js';
import { connectPhoto, photoOrigin, stopFlight } from './motion.js';
import { renderAtlas } from './atlas/atlas.js';
import { inApp, installDesktop, renderImport, renderLayout } from './desktop.js';
import { ViewLifetime } from './lifetime.js';
import { installWorkbench, rememberView, setScreen } from './workbench.js';
import { t, translateStatic } from './i18n.js';
import { renderLibrary } from './library.js';
import { renderServer } from './server.js';
import { renderGuide } from './guide.js';
import { atlasReturn, escapeHtml, events, jobs, reportError, setCrumbs, showHelp } from './shell.js';
import { ShootView, loadShoot } from './shoot.js';
import { CompareView, LoupeView, Stage } from './viewer.js';

const $ = (sel) => document.querySelector(sel);

// ---- маршруты ----
// #/                          библиотека
// #/s/<съёмка>                сетка
// #/server                    сервер: состояние, устройства, сопряжение
// #/guide                     справка «Как это работает» (guide.js)
// #/atlas?…                   Атлас: пространство групп и кадров (docs/ATLAS.md)
// #/import                    импорт карты или папки (только в окне приложения)
// #/layout/<съёмка>           раскладка на диск (только в окне приложения)
// #/s/<съёмка>/p/<путь|id>    кадр
// #/s/<съёмка>/c/<путь>/<путь>…  сравнение
export function parseRoute(hash) {
  const parts = hash.replace(/^#\/?/, '').split('/').filter(Boolean);
  if (parts[0] === 'server') return { name: 'server' };
  if (parts[0] === 'guide') return { name: 'guide' };
  if (parts[0]?.startsWith('atlas')) return { name: 'atlas' };
  if (parts[0]?.startsWith('import')) return { name: 'import', params: new URLSearchParams(hash.split('?')[1] ?? '') };
  if (parts[0] === 'layout' && parts[1]) return { name: 'layout', shoot: decodeURIComponent(parts[1]) };
  if (parts[0] !== 's' || !parts[1]) return { name: 'library' };
  const shoot = decodeURIComponent(parts[1]);
  if (parts[2] === 'review') return { name: 'review', shoot, path: decodeURIComponent(parts[3] ?? '') };
  if (parts[2] === 'p' && parts[3]) return { name: 'photo', shoot, path: decodeURIComponent(parts[3]) };
  if (parts[2] === 'c' && parts.length > 3) return { name: 'compare', shoot, paths: parts.slice(3).map(decodeURIComponent) };
  return { name: 'shoot', shoot };
}
let active = null; // текущий экран: {destroy(), onKey(e)}
let routing = 0;
let lifetime = null;

async function route() {
  const token = ++routing;
  const source = photoOrigin();
  lifetime?.dispose();
  // окно прежнего экрана (импорт, экспорт…) с переходом не остаётся висеть над новым
  const dialog = $('#dialog');
  if (dialog?.open) dialog.close();
  const scope = lifetime = new ViewLifetime();
  active = null;
  $('#toolbar').replaceChildren();
  $('#crumbs').replaceChildren();
  // Старый незавершённый render держит только свой отсоединённый узел.
  const previous = $('#view');
  const view = previous.cloneNode(false);
  previous.replaceWith(view);
  try {
    const r = parseRoute(location.hash);
    setScreen(r.name);
    view.dataset.screen = r.name;
    let rendered;
    if (r.name === 'library') {
      rendered = await renderLibrary(view, scope);
    } else if (r.name === 'server') {
      rendered = await renderServer(view, scope);
    } else if (r.name === 'guide') {
      setCrumbs([{ text: t('Как это работает') }]);
      renderGuide(view, { onKeys: showHelp });
    } else if (r.name === 'atlas') {
      rendered = await renderAtlas(view, location.hash, scope);
    } else if (r.name === 'import' || r.name === 'layout') {
      if (!inApp) throw new Error(t('импорт с карты и раскладка на диск — в приложении PhotoRanker на ПК'));
      rendered = r.name === 'import' ? await renderImport(view, r.params, scope) : await renderLayout(view, r.shoot, scope);
    } else {
      let opening = null;
      const preview = atlasReturn.preview;
      atlasReturn.preview = null;
      if (r.name === 'photo' && preview?.shoot === r.shoot && preview.id === r.path) {
        const el = Object.assign(document.createElement('div'), { className: 'photo-opening' });
        view.append(el);
        opening = new Stage(el); opening.setPhoto(preview);
        const back = Object.assign(document.createElement('a'), { className: 'btn', href: atlasReturn.hash ?? '#/atlas', textContent: `← ${t('Атлас')}` });
        const status = Object.assign(document.createElement('span'), { className: 'muted', textContent: t('Загружаю сведения…') });
        status.setAttribute('role', 'status'); $('#toolbar').append(back, status);
        const temporary = opening;
        scope.own(() => { if (opening) temporary.destroy(); });
      }
      const state = await loadShoot(r.shoot);
      if (token !== routing) return;
      trackEditing(state.id, scope.signal);
      rememberView(state.shoot, r.name === 'photo' ? state.resolve(r.path) : null);
      // кадр — по пути или по photo_id (ссылки ui_path манифеста)
      if (r.name !== 'photo') atlasReturn.hash = null; // вернуться в Атлас — только из кадра
      if (r.name === 'review') {
        rendered = new SeriesReview(view, state, r.path);
      } else if (r.name === 'shoot') {
        rendered = new ShootView(view, state);
        if (inApp) {
          const b = Object.assign(document.createElement('a'), { className: 'btn', href: `#/layout/${encodeURIComponent(r.shoot)}`, textContent: t('Разложить на диск') });
          $('#toolbar .shoot-tools').append(b);
        }
      }
      else if (r.name === 'photo') {
        if (opening) $('#toolbar').replaceChildren();
        rendered = new LoupeView(view, state, state.resolve(r.path), opening);
        opening = null; // сценой теперь владеет LoupeView
        performance.mark('photo:controls-ready');
      }
      else rendered = new CompareView(view, state, r.paths.map((p) => state.resolve(p)));
    }
    if (r.name === 'photo' || r.name === 'shoot') connectPhoto(source, rendered?.path ?? rendered?.st?.focus);
    scope.own(() => rendered?.destroy?.());
    if (token === routing) active = rendered;
  } catch (e) {
    if (token !== routing) return;
    scope.dispose();
    view.innerHTML = `<div class="empty"><h2>${t('Не открылось')}</h2><p>${escapeHtml(e.message)}</p><p><a href="#/">${t('К библиотеке')}</a></p></div>`;
  }
}

window.addEventListener('hashchange', route);
window.addEventListener('pointerdown', stopFlight, { passive: true });
window.addEventListener('wheel', stopFlight, { passive: true });
window.addEventListener('keydown', (e) => {
  stopFlight();
  if (e.defaultPrevented) return;
  if (e.target.closest?.('input, select, textarea, dialog[open]')) return;
  if (['Enter', ' '].includes(e.key) && e.target.closest?.('button, a, summary')) return;
  if ((e.key === '?' || (e.code === 'Slash' && e.shiftKey)) && !e.ctrlKey) {
    e.preventDefault();
    showHelp();
    return;
  }
  try { Promise.resolve(active?.onKey?.(e)).catch(reportError); } catch (error) { reportError(error); }
});

$('#help-button').addEventListener('click', showHelp);
translateStatic();
installDesktop();
installWorkbench();
jobs.start();
events.start();
route();
