// Экран Атласа (docs/ATLAS.md): пространство групп и кадров. Модель одна (model.js), рисует
// её граф (graph2d.js: узлы-группы дисками кадров, без наложений), без WebGL — плоский
// запасной режим (flat2d.js); панели, клавиши, адрес вида — здесь.
import { ViewLifetime } from '../lifetime.js';
import { findingText, keyAction, plural } from '../core.js';
import { atlasReturn, escapeHtml, events, go, openDialog, reportError, setCrumbs, toast } from '../shell.js';
import { Flat2D } from './flat2d.js';
import { Graph2D, loadPageTexture } from './graph2d.js';
import { focusLayout, graphLayout, HUB_KIND, ORDERS } from './graphlayout.js';
import { existingScope, normalizeScope, scopeButton, scopeOptions, toggleScope } from './scope.js';
import { forget, image, placeholder, prefetch, previewUrl, readyImage, warmServer } from './prefetch.js';
import { Tower } from './tower.js';
import { RelationsPanel } from './relations.js';
import { Labels } from './labels.js';
import { Minimap } from './minimap.js';
import { PageStore, loadImage } from './pages.js';
import { AtlasModel, DECISION_NAMES, FEATURES, KIND_NAMES, LAYOUTS, quantileAxis } from './model.js';
import { softwareRenderer } from './webgl.js';
import { bindSelection } from './select.js';
import { Timeline } from './timeline.js';
import { Tour } from './tour.js';
import { icon } from '../icons.js';
import { locale, num, pluralWord, t } from '../i18n.js';
import { exportSet } from '../exportset.js';
import { exportSelectionDialog, formatBytes, savedSelectionsDialog, exportHistoryDialog } from '../exporting.js';
import { api } from '../api.js';
import { coverPicker } from '../collection.js';
import { collectMotion } from '../motion.js';
import { setPresentation } from '../presentation.js';
import { motionReduced } from '../workbench.js';
import { loadShoot } from '../shoot.js';
import { applyOffsets, bindHubDrag, hubKey } from './manual-layout.js';

const PREFS = 'photoranker.atlas.v2';
const KEY_LAYOUT = { Digit1: 'similarity', Digit2: 'time', Digit3: 'people', Digit4: 'places', Digit5: 'quality', Digit6: 'custom' };
const COLOR_BY = { photo: t('снимок'), decision: t('решение'), event: t('событие'), person: t('человек'), place: t('место'), visual: t('тема'), finding: t('находка'), score: t('балл'), rating: t('рейтинг') };
const SIZE_BY = { none: t('одинаково'), score: t('балл'), rating: t('рейтинг') };

function prefs() {
  try { return JSON.parse(localStorage.getItem(PREFS) ?? '{}') ?? {}; } catch { return {}; }
}
function savePrefs(p) {
  try { localStorage.setItem(PREFS, JSON.stringify({ ...prefs(), ...p })); } catch { /* приватный режим */ }
}

export function parseAtlasParams(hash) {
  const q = new URLSearchParams(hash.split('?')[1] ?? '');
  const nums = (k) => q.get(k)?.split(',').map(Number).filter((x) => Number.isFinite(x));
  return {
    scope: normalizeScope(q.get('scope') || 'library'),
    // вход значком Атласа — адрес без параметров: тогда сначала выбор области
    entry: !hash.includes('?') || !(hash.split('?')[1] ?? '').trim(),
    layout: q.get('layout') || 'similarity',
    cam: nums('cam'),
    focus: q.get('focus')?.split(',').filter(Boolean) ?? [],
    q: q.get('q') ?? '',
    color: q.get('color') || 'photo',
    size: q.get('size') || 'none',
    t: nums('t'),
    mode: q.get('mode') || null,
    axes: q.get('axes')?.split(',') ?? null,
    bench: q.get('bench') === '1',
    sel: q.get('sel') ?? '',
    order: q.get('order') in ORDERS ? q.get('order') : 'defects',
    tower: q.get('tower') === '1',
    export: q.get('export') === '1', // отбор в выборку для экспорта (кнопка «Экспорт», C)
  };
}

/** Область при входе значком — последняя выбранная (кнопкой «Съёмки»), пока её съёмки и
 * альбомы есть; иначе вся библиотека. */
async function entryScope(saved) {
  const opts = await scopeOptions(true).catch(() => null);
  return opts ? existingScope(saved.scope ?? 'library', opts) ?? 'library' : 'library';
}

export async function renderAtlas(view, hash, scope = new ViewLifetime()) {
  const params = parseAtlasParams(hash);
  if (params.entry) {
    const chosen = await entryScope(prefs());
    scope.check();
    params.scope = chosen;
    // адрес — с областью: перезагрузка и «назад» из кадра — с ней же
    history.replaceState(null, '', `#/atlas?scope=${encodeURIComponent(chosen)}`);
  }
  let ownedHash = location.hash;
  // замер: ошибки страницы — в итог (браузерам без протокола отладки их иначе не увидеть)
  const benchErrors = [];
  if (params.bench) {
    window.addEventListener('error', (e) => benchErrors.push(`${e.message} ${e.filename}:${e.lineno}`), { signal: scope.signal });
    window.addEventListener('unhandledrejection', (e) => benchErrors.push(`rejection: ${e.reason?.stack ?? e.reason}`), { signal: scope.signal });
  }
  const saved = prefs();
  const reduceMotion = motionReduced() || Boolean(saved.reduceMotion);
  const soft = softwareRenderer();
  // граф дёшев и для программного WebGL; плоский режим на холсте — когда WebGL нет вовсе
  const noWebgl = Boolean(soft?.none);
  // вид один — граф; плоский — без WebGL или по адресу (mode=2d: проверки «умеет всё то же»)
  let mode = noWebgl || params.mode === '2d' ? '2d' : 'graph';

  view.innerHTML = `
    <div class="atlas" tabindex="-1">
      <aside class="atlas-left">
        <div class="atlas-panel-heading"><span class="eyebrow">${t('Навигатор')}</span><button type="button" class="icon-btn" data-map="sidebar" title="${t('Скрыть навигатор')}" aria-label="${t('Скрыть навигатор')}">${icon('left')}</button></div>
        <div class="atlas-groups"></div>
        <label class="atlas-order" hidden title="${t('Порядок кадров в группе (← → — по нему)')}">${t('Порядок')} <select data-order>${Object.entries(ORDERS).map(([k, v]) => `<option value="${k}">${v}</option>`).join('')}</select></label>
        <button type="button" class="btn atlas-tower-btn" hidden title="${t('Кадры группы по спирали в этом порядке: колесо — вверх и вниз (B)')}">${t('◈ башня')}</button>
        <details class="atlas-settings"><summary>${icon('sliders')}${t('Вид карты')}</summary>
        <label>${t('Связи групп')} <select data-links><option value="all">${t('Все связи')}</option><option value="context">${t('Только при наведении')}</option><option value="none">${t('Скрыть связи')}</option></select></label>
        <label class="check"><input type="checkbox" data-covers> ${t('Обложки над кластерами')}</label>
        <label>${t('Превью при наведении')} <select data-hover><option value="zoom">${t('После приближения')}</option><option value="always">${t('Всегда')}</option><option value="off">${t('Выключено')}</option></select></label>
        <button type="button" class="btn reset-clusters" data-reset-positions>${t('Сбросить позиции групп')}</button>
        <p class="map-settings-hint">${t('Перетаскивайте группы за подписи. Позиции сохраняются отдельно для каждой раскладки на этом устройстве.')}</p>
        <label>${t('Цвет')} <select data-color>${Object.entries(COLOR_BY).map(([k, v]) => `<option value="${k}">${v}</option>`).join('')}</select></label>
        <ul class="atlas-legend" aria-label="${t('Легенда цвета: щелчок — подсветить')}"></ul>
        <label>${t('Размер')} <select data-size>${Object.entries(SIZE_BY).map(([k, v]) => `<option value="${k}">${v}</option>`).join('')}</select></label>
        <label class="check"><input type="checkbox" data-reduce> ${t('уменьшить движение')}</label>
        </details>
      </aside>
      <div class="atlas-stage">
        <div class="map-heading"><span class="eyebrow">${t('АТЛАС')}</span><span class="map-context">${t('Снимки и их связи')}</span></div>
        <div class="atlas-overlay"><div class="atlas-labels"></div></div>
        <canvas class="atlas-minimap" title="${t('Мини-карта: щелчок — перелёт (M — скрыть)')}"></canvas>
        <div class="atlas-hover" hidden></div>
        <div class="atlas-status" aria-live="polite"></div>
        <div class="atlas-tour" hidden></div>
        <div class="atlas-tower" hidden></div>
        <div class="map-controls" role="toolbar" aria-label="${t('Навигация по карте')}">
          <button class="icon-btn" type="button" data-map="in" title="${t('Приблизить')}" aria-label="${t('Приблизить')}">${icon('plus')}</button>
          <button class="icon-btn" type="button" data-map="out" title="${t('Отдалить')}" aria-label="${t('Отдалить')}">−</button>
          <span class="map-control-divider"></span><button class="icon-btn" type="button" data-map="fit" title="${t('Показать все кадры')}" aria-label="${t('Показать все кадры')}">${icon('focus')}</button>
          <button class="icon-btn" type="button" data-map="present" title="${t('Показать без панелей (L)')}" aria-label="${t('Показать без панелей (L)')}">${icon('expand')}</button>
          <button class="icon-btn" type="button" data-map="up" title="${t('На уровень выше')}" aria-label="${t('На уровень выше')}">${icon('left')}</button>
        </div>
        <div class="map-hint"><span class="hint-default">${t('Колесо — масштаб')} <span>·</span> ${t('Shift + движение — выделение')}</span><span class="hint-export">${t('Щелчок — в выборку или из неё')} <span>·</span> ${t('Shift + рамка — сразу много')}</span><b class="hint-tower" hidden> <span>·</span> ${t('B — башня')}</b></div>
      </div>
      <aside class="atlas-right"><div class="atlas-selection"><p class="muted">${t('Щелчок — выбрать кадр, двойной — открыть; Shift + перетаскивание — рамка, Shift + Alt — лассо.')}</p></div></aside>
      <footer class="atlas-bottom">
        <div class="atlas-layouts" role="group" aria-label="${t('Раскладка')}">${LAYOUTS.map(([k, v], i) => `<button type="button" data-layout="${k}" title="${i + 1}">${v}</button>`).join('')}</div>
        <canvas class="atlas-timeline" aria-label="${t('Лента времени: выделение — фильтр, двойной щелчок — снять')}"></canvas>
        <div class="atlas-actions">
          <button type="button" data-act="tour" title="${t('Экскурсия по событию (T)')}">${t('▶ экскурсия')}</button>
          <button type="button" data-act="views" title="${t('Сохранённые виды')}">${t('★ виды')}</button>
        </div>
      </footer>
    </div>`;
  const $ = (s) => view.querySelector(s);
  const stage = $('.atlas-stage');
  const toolbar = document.querySelector('#toolbar');
  const search = Object.assign(document.createElement('input'), { type: 'search', className: 'atlas-search', placeholder: `${t('Найти группу или кадры…')}  /` });
  search.setAttribute('aria-label', t('Поиск по Атласу'));
  search.title = t('Например: резкие портреты вечером, от 4 звёзд или человек:Анна и рейтинг>=4');
  const navigator = Object.assign(document.createElement('button'), { type: 'button', className: 'btn atlas-nav-toggle', title: t('Группы и настройки карты') });
  navigator.innerHTML = `${icon('layers')}<span>${t('Навигатор')}</span>`;
  const toggleNavigator = () => {
    const collapsed = $('.atlas').classList.toggle('navigator-closed');
    navigator.setAttribute('aria-expanded', String(!collapsed)); savePrefs({ navigatorClosed: collapsed });
  };
  $('.atlas').classList.toggle('navigator-closed', saved.navigatorClosed ?? innerWidth < 1100);
  navigator.setAttribute('aria-expanded', String(!$('.atlas').classList.contains('navigator-closed')));
  navigator.onclick = toggleNavigator;
  $('[data-map=sidebar]').onclick = toggleNavigator;
  const results = Object.assign(document.createElement('div'), { className: 'atlas-results' });
  results.hidden = true;
  // что показывать — кнопка на виду (навигатор на узком окне свёрнут)
  const scopeBtn = scopeButton(params.scope, (s) => changeScope(s, params.scope));
  const openScope = () => toggleScope(scopeBtn, params.scope, (s) => changeScope(s, params.scope));
  // отбор в выборку для экспорта: щелчок по кадру — в выборку и обратно (docs/ATLAS.md, раздел 7)
  let collecting = params.export;
  const exportBtn = Object.assign(document.createElement('button'), { type: 'button', className: 'btn atlas-export-btn', title: t('Собрать кадры для экспорта: щелчок по кадру — в выборку (C)') });
  const drawExportButton = () => {
    const n = exportSet.size;
    exportBtn.innerHTML = `${icon('download')}<span class="label">${t('Экспорт')}</span>${n ? `<b class="count">${num(n)}</b>` : ''}`;
    exportBtn.setAttribute('aria-pressed', String(collecting));
    exportBtn.classList.toggle('on', collecting);
  };
  drawExportButton();
  exportBtn.onclick = () => setCollecting(!collecting);
  toolbar.append(scopeBtn, navigator, search, exportBtn, results);
  scope.own(() => { scopeBtn.remove(); navigator.remove(); search.remove(); exportBtn.remove(); results.remove(); });
  $('[data-color]').value = params.color;
  $('[data-size]').value = params.size;
  $('[data-reduce]').checked = reduceMotion;
  $('[data-links]').value = ['all', 'context', 'none'].includes(saved.links) ? saved.links : 'all';
  $('[data-covers]').checked = saved.covers !== false;
  $('[data-hover]').value = ['zoom', 'always', 'off'].includes(saved.hover) ? saved.hover : 'zoom';

  const model = new AtlasModel(params.scope);
  model.exportHas = exportSet.has; // отметки выборки — при каждой загрузке данных
  $('.atlas').classList.toggle('collecting', collecting);
  model.focusOrder = params.order; // порядок кадров внутри группы (вид группы, башня)
  $('[data-order]').value = params.order;
  model.colorBy = params.color;
  model.sizeBy = params.size;
  if (params.axes?.length === 3 && params.axes.every((a) => a in FEATURES)) model.customAxes = params.axes;
  $('.atlas-status').textContent = t('Собираю пространство…');
  await model.load();
  scope.check();
  performance.mark('atlas:data'); // замер загрузки: данные, карточки, полные страницы
  $('.atlas-status').textContent = '';
  if (!model.n) {
    stage.innerHTML = model.scope === 'library'
      ? `<div class="empty"><h2>${t('В Атласе пока пусто')}</h2><p>${t('Импортируйте и разберите съёмку — кадры появятся здесь сами.')}</p></div>`
      : `<div class="empty"><h2>${t('В выбранной области нет кадров')}</h2><p>${t('Альбом пуст или съёмка ещё не разобрана.')}</p><p><button type="button" class="btn" data-rescope>${t('Выбрать другие съёмки')}</button></p></div>`;
    stage.querySelector('[data-rescope]')?.addEventListener('click', openScope);
    exportBtn.disabled = true; // отбирать не из чего (и панель выборки не строится)
    // первые кадры — экран целиком заново (пространство строится с ними)
    const off = events.on('atlas', (d) => {
      if (d?.scope === model.scope) window.dispatchEvent(new HashChangeEvent('hashchange'));
    });
    scope.own(off);
    return { destroy: () => scope.dispose(), onKey() {} };
  }

  let renderer = null;
  let labels = null;
  let unbindDrag = null;
  let store = null; // страницы миниатюр рисовальщика (PageStore)
  let hovered = -1; // кадр под курсором (его рёбра видны)
  let hoverPrefetch = null;
  let tower = null; // башня группы (tower.js), пока открыта
  // связи выбранного — плавающая панель над сценой (G)
  const relations = new RelationsPanel(stage, model, {
    onPick: (id) => pickRelation(id),
    onOpen: (id) => openRelation(id),
    onClose: () => relations.hide(),
    prefs,
    savePrefs,
  });
  let edgesTimer = null;
  // средние цвета миниатюр (режим «снимок») — по страницам; уменьшенных для этого хватает
  const applyTones = () => {
    if (store?.items.size) model.ingestTones(store.images());
  };
  const offs = [];
  const minimap = new Minimap($('.atlas-minimap'), model, () => renderer);
  const tour = new Tour(model, () => renderer, $('.atlas-tour'));
  const timeline = new Timeline($('.atlas-timeline'), model);
  let pickProj = null;
  let held = new Set();

  async function makeRenderer(kind) {
    scope.check();
    closeTower();
    const cam = renderer?.kind === kind ? renderer.cameraState() : null;
    labels?.destroy();
    unbindDrag?.();
    renderer?.destroy();
    store?.close();
    store = null;
    if (kind === 'graph') {
      try {
        renderer = new Graph2D(stage, model, { reduceMotion: $('[data-reduce]').checked });
        renderer.linkMode = $('[data-links]').value;
      } catch (e) {
        toast(t('Граф недоступен ({why}) — плоский режим', { why: e.message }), 'warn');
        return makeRenderer('2d');
      }
      const rg = renderer;
      store = new PageStore(model, {
        load: (url) => loadPageTexture(url, rg.renderer),
        dispose: (t) => t.dispose(),
        onSwap: (page, t) => { rg.setPage(page, t); tower?.setPage(page, t); },
        image: (t) => t.image,
      });
    } else {
      const r2 = renderer = new Flat2D(stage, model, { reduceMotion: $('[data-reduce]').checked });
      store = new PageStore(model, { load: loadImage, onSwap: (page, img) => r2.setPage(page, img) });
    }
    await store.sync();
    scope.check();
    renderer.build(store.map());
    applyTones();
    performance.mark('atlas:cards');
    store.upgrading?.then(() => performance.mark('atlas:full'));
    stage.prepend(renderer.canvas);
    mode = kind;
    labels = new Labels($('.atlas-labels'), model, renderer, (target, enter) => pickLabel(target, enter));
    labels.covers = $('[data-covers]').checked;
    labels.coverIds = prefs().coverIds ?? {};
    unbindDrag = bindHubDrag($('.atlas-labels'), renderer, (k, dx, dy) => {
      const all = { ...(prefs().positions ?? {}) }, key = placementKey();
      const offsets = { ...(all[key] ?? {}) }, id = hubKey(renderer.layout.hubs[k], model.groups);
      const prev = offsets[id] ?? [0, 0]; offsets[id] = [prev[0] + dx, prev[1] + dy];
      delete all[key]; all[key] = offsets;
      savePrefs({ positions: Object.fromEntries(Object.entries(all).slice(-20)) });
      minimap.rebuild();
    });
    renderer.onChange(() => { minimap.draw(); pickProj = null; syncUrlSoon(); if (!hoverAllowed(hovered) || renderer.draggingHub >= 0) clearHover(); });
    $('.atlas').dataset.renderer = kind;
    $('[data-links]').disabled = kind !== 'graph';
    $('[data-covers]').disabled = kind !== 'graph';
    $('[data-reset-positions]').disabled = kind !== 'graph';
    if (kind === 'graph') {
      const layout = await computeGraph();
      scope.check();
      renderer.setLayout(layout, false);
    } else {
      const pos = await model.positions(model.layout);
      scope.check();
      renderer.setPositions(pos, false);
    }
    renderer.refreshEdges();
    if (cam) renderer.setCameraState(cam);
    else frameAll(0);
    minimap.rebuild();
    return renderer;
  }

  /** Раскладка графа по нынешним раскладке, фильтрам и данным (graphlayout.js); внутри
   * группы — её кадры по выбранному порядку, разделами сверху вниз. */
  async function computeGraph() {
    if (model.focusGroup) {
      const sim = model.focusOrder === 'similar' ? await model.positions('similarity').catch(() => null) : null;
      return focusLayout({
        n: model.n, visible: model.visible, decision: model.decision, decisionNames: model.decisionNames,
        score: model.score, t: model.t, blur: model.blur, exposure: model.exposure, sim,
      }, model.focusOrder, renderer ? renderer.width / Math.max(1, renderer.height) : 1.6);
    }
    const sim = model.layout === 'similarity' ? await model.positions('similarity').catch(() => null) : null;
    const hubEdges = ['similarity', 'people'].includes(model.layout) ? await model.groupEdges() : [];
    const axes = model.layout === 'custom'
      ? model.customAxes.slice(0, 2).map((f) => Array.from(quantileAxis(model.feature(f)), (v) => (v + 50) / 100))
      : null;
    const layout = graphLayout({
      n: model.n,
      visible: model.visible,
      groups: model.groups,
      photoGroups: model.photoGroups,
      decision: model.decision,
      decisionNames: model.decisionNames,
      score: model.score,
      t: model.t,
      sim,
      gps: model.raw?.photos?.gps ?? null,
      hubEdges,
      customAxes: axes,
    }, model.layout);
    return applyOffsets(layout, prefs().positions?.[placementKey()], model.groups);
  }

  function placementKey() { return JSON.stringify([model.scope, model.layout]); }

  // фильтры (вход в группу, лента времени) меняют состав графа: раскладка заново, перетеканием
  let relayoutTimer = null;
  let relayoutRun = 0;
  let relayoutDone = Promise.resolve();
  let relayoutResolve = null;
  function relayoutSoon(delay = 120) {
    if (scope.closed || renderer?.kind !== 'graph') return Promise.resolve();
    clearTimeout(relayoutTimer);
    const run = ++relayoutRun;
    // Объединённые запросы ждут одну последнюю раскладку: отмена таймера не
    // оставляет flyToGroup навсегда ждать Promise предыдущего запроса.
    if (!relayoutResolve) relayoutDone = new Promise((resolve) => { relayoutResolve = resolve; });
    relayoutTimer = setTimeout(async () => {
      relayoutTimer = null;
      try {
        const L = await computeGraph();
        if (scope.closed || run !== relayoutRun || renderer?.kind !== 'graph') return;
        renderer.setLayout(L, true);
        minimap.rebuild();
        labels?.schedule();
        // вид группы: сервер готовит превью её кадров по порядку (к щелчку — готовы)
        if (L.mode === 'focus' && L.sequence.length) warmServer(L.sequence.slice(0, 600).map((j) => model.ids[j]));
        syncTower(L);
      } catch (error) {
        if (!scope.closed && run === relayoutRun) reportError(error);
      } finally {
        if (run === relayoutRun) {
          const resolve = relayoutResolve;
          relayoutResolve = null;
          resolve?.();
        }
      }
    }, delay);
    return relayoutDone;
  }

  // Пока раскладка считается, пользователь может уже сдвинуть камеру или выбрать
  // другую цель. Отложенный автоперелёт не должен перехватывать управление.
  let frameRequest = 0;
  async function relayoutAndFrame(frame = frameAll) {
    const r = renderer, flight = r.flight, request = ++frameRequest;
    await relayoutSoon(0);
    if (!scope.closed && renderer === r && r.flight === flight && request === frameRequest) await frame();
  }

  /** Подпись узла: группа — перелёт к ней (двойной щелчок — вход); узел без группы
   * (решение, «без темы») — перелёт к его кадрам. */
  let beforeZoom = null;
  function pickLabel(target, enter) {
    const t = typeof target === 'number' ? { group: target, hub: -1 } : target;
    if (t.group >= 0 && model.groups[t.group]) {
      if (!enter) beforeZoom = { hub: t.hub, time: performance.now(), cam: renderer.cameraState() };
      return flyToGroup(model.groups[t.group], enter, t.hub);
    }
    const hub = renderer.layout?.hubs?.[t.hub];
    if (!hub) return undefined;
    const b = renderer.bounds(hub.members);
    return b ? renderer.flyTo(b.centre, b.radius, 600) : undefined;
  }

  function status(text) {
    $('.atlas-status').textContent = text ?? '';
  }

  /** Вид группы: разделы во всю ширину экрана; не помещаются по высоте — видно начало
   * порядка (верхний раздел с подписью), дальше — прокруткой. */
  function frameTop(ms = 600) {
    if (scope.closed) return Promise.resolve();
    const L = renderer?.layout;
    if (renderer?.kind !== 'graph' || L?.mode !== 'focus' || !L.sequence?.length) return frameAll(ms);
    let x0 = Infinity; let x1 = -Infinity; let y0 = Infinity; let y1 = -Infinity;
    for (const i of L.sequence) {
      const x = L.pos[i * 2]; const y = L.pos[i * 2 + 1];
      if (x < x0) x0 = x; if (x > x1) x1 = x;
      if (y < y0) y0 = y; if (y > y1) y1 = y;
    }
    x0 -= 0.5; x1 += 0.5; y0 -= 0.5; y1 += 0.5;
    const label = 1.6; // место подписи верхнего раздела
    const w = x1 - x0;
    const h = y1 - y0 + label;
    // группа целиком, если кадры при этом не мельче 48 px; иначе — во всю ширину от начала
    const all = Math.min(renderer.width / (w + 1.2), renderer.height / (h + 0.8));
    const scale = all >= 48 ? Math.min(all, 260) : renderer.width / (w + 1.2);
    const cy = h * scale <= renderer.height - 20 ? (y0 - label + y1) / 2 : y0 - label - 0.4 + renderer.height / (2 * scale);
    // flyTo вписывает круг радиуса r в меньшую сторону экрана с запасом 8 %
    const r = Math.min(renderer.width, renderer.height) / (2 * scale * 1.08);
    return renderer.flyTo([(x0 + x1) / 2, cy, 0], r, ms);
  }

  /** ← → внутри группы: выбранный кадр — соседний по её порядку; вид идёт за ним. */
  function stepSelection(delta) {
    const seq = renderer?.layout?.sequence;
    if (!seq?.length) return false;
    const sel = model.selectedIndices();
    const at = sel.length === 1 ? seq.indexOf(sel[0]) : -1;
    const next = seq[Math.max(0, Math.min(seq.length - 1, at < 0 ? 0 : at + delta))];
    model.select([next]);
    const [sx, sy] = renderer.toScreen(renderer.layout.pos[next * 2], renderer.layout.pos[next * 2 + 1]);
    if (sx < 40 || sy < 40 || sx > renderer.width - 40 || sy > renderer.height - 40) {
      renderer.flyTo([renderer.layout.pos[next * 2], renderer.layout.pos[next * 2 + 1], 0], Math.min(renderer.width, renderer.height) / (2 * renderer.view.scale), 250);
    }
    return true;
  }

  function frameAll(ms = 600) {
    if (scope.closed) return Promise.resolve();
    if (renderer.kind === 'graph') return renderer.frameAll(ms);
    const vis = [];
    for (let i = 0; i < model.n; i++) if (model.visible[i]) vis.push(i);
    const b = renderer.bounds(vis.length ? vis : [...Array(model.n).keys()]);
    if (b) return renderer.flyTo(b.centre, b.radius * 0.8, ms);
    return Promise.resolve();
  }

  // Запоминаем камеру до смены масштаба и геометрии при открытии группы.
  const trail = [];
  let previousView = null;
  window.addEventListener('presentationchange', () => {
    if (!renderer || tower) return;
    if (document.body.classList.contains('immersive')) {
      if (previousView) return;
      previousView = renderer.cameraState();
      if (renderer.kind === 'graph') {
        renderer.resize();
        frameAll(390);
      }
    } else if (previousView) {
      renderer.setCameraState(previousView);
      previousView = null;
    }
  }, { signal: scope.signal });
  function backTo(depth = model.focus.length - 1) {
    if (depth < 0 || depth >= model.focus.length) return;
    const previous = trail[depth];
    trail.length = depth;
    model.select([]);
    model.setFocus(model.focus.slice(0, depth));
    relayoutAndFrame(() => {
      if (!previous || previous.layout !== model.layout || previous.kind !== renderer.kind) return frameAll();
      if (renderer.kind !== 'graph') return renderer.setCameraState(previous.cam);
      const [x, y, scale] = previous.cam;
      return renderer.flyTo([x, y, 0], Math.min(renderer.width, renderer.height) / (2 * scale * 1.08), 420);
    });
  }

  async function flyToGroup(g, enter = true, hubIndex = -1) {
    if (enter) {
      if (model.focusGroup !== g) {
        const cam = renderer.kind === 'graph' ? [renderer.view.x, renderer.view.y, renderer.view.scale] : renderer.cameraState();
        const doubleClick = hubIndex >= 0 && beforeZoom?.hub === hubIndex && performance.now() - beforeZoom.time < 600;
        trail[model.focus.length] = { cam: doubleClick ? beforeZoom.cam : cam, layout: model.layout, kind: renderer.kind };
        beforeZoom = null;
      }
      model.select([]);
      model.enter(g.index);
      // граф раскладывает заново только её кадры — лететь к новым местам, а не к прежним
      if (renderer.kind === 'graph') {
        await relayoutAndFrame(frameTop);
        renderSelection();
        return;
      }
    }
    // в графе — к диску узла (у сгустка в нём и соседи по смыслу), а не к рамке всех кадров
    const hub = renderer.kind === 'graph' && !enter ? renderer.layout?.hubs?.[hubIndex >= 0 ? hubIndex : -1] : null;
    const b = renderer.bounds(hub ? hub.members : g.members);
    if (b) await renderer.flyTo(b.centre, b.radius, 600);
    renderSelection();
  }

  async function setLayout(name) {
    try {
      if (renderer.kind === 'graph') {
        if (name !== 'custom' && model.available.get(name)?.available === false) throw new Error(model.available.get(name).why);
        const r = renderer, flight = r.flight, request = ++frameRequest;
        model.layout = name;
        const layout = await computeGraph();
        if (scope.closed || renderer !== r || request !== frameRequest) return;
        r.setLayout(layout, true);
        if (r.flight === flight) frameAll(600);
        minimap.rebuild();
        view.querySelectorAll('[data-layout]').forEach((b) => b.classList.toggle('on', b.dataset.layout === name));
        renderGroups();
        syncUrlSoon();
        return;
      }
      const pos = await model.setLayout(name);
      renderer.setPositions(pos, true);
      minimap.rebuild();
      view.querySelectorAll('[data-layout]').forEach((b) => b.classList.toggle('on', b.dataset.layout === name));
      renderGroups();
      if (model.exact.get(name) === false || (name === 'similarity' && !model.exactAll)) status(t('Раскладка уточняется — сервер досчитывает её в фоне.'));
      else status('');
      syncUrlSoon();
    } catch (e) {
      toast(String(e.message ?? e), 'warn');
    }
  }

  // ---- панели ----
  /** Легенда цвета: что значит каждый цвет и сколько таких кадров; щелчок — подсветить их
   * (остальное приглушается), ещё щелчок — снять. */
  let legendOn = -1;
  function renderLegend() {
    const box = $('.atlas-legend');
    const items = model.legend ?? [];
    if (model.highlight === null) legendOn = -1;
    box.hidden = !items.length;
    const css = (c) => (c ? `rgb(${Math.round(c[0] * 255)},${Math.round(c[1] * 255)},${Math.round(c[2] * 255)})` : 'transparent');
    box.innerHTML = items.map((it, k) => `<li><button type="button" data-k="${k}" class="${legendOn === k ? 'on' : ''}">
      <span class="swatch" style="background:${css(it.color)}"></span><span class="name">${escapeHtml(it.label)}</span><span class="muted">${it.count}</span></button></li>`).join('');
    box.querySelectorAll('[data-k]').forEach((b) => b.addEventListener('click', () => {
      const k = Number(b.dataset.k);
      legendOn = legendOn === k ? -1 : k;
      if (search.value) { search.value = ''; results.hidden = true; }
      model.highlightBy(legendOn >= 0 ? items[k].test : null);
      renderer?.refreshState();
      timeline.draw();
      renderLegend();
    }));
  }

  /** Пункты цвета и размера без данных — недоступны (с причиной), а не «ничего не меняют». */
  function markOptions() {
    const why = { rating: t('звёзд ещё нет'), score: t('балла ещё нет'), person: t('людей нет (узнавание выключено)'), place: t('мест нет (нет GPS)'), finding: t('находок нет'), visual: t('тем нет'), event: t('событий нет'), series: t('серий нет') };
    for (const sel of ['[data-color]', '[data-size]']) {
      for (const opt of $(sel).options) {
        const ok = model.hasFeature(opt.value);
        opt.disabled = !ok;
        opt.textContent = opt.textContent.replace(/ — .*$/, '') + (ok ? '' : ` — ${why[opt.value] ?? t('нет данных')}`);
      }
    }
  }

  function renderGroups() {
    const box = $('.atlas-groups');
    const kinds = ['event', 'place', 'person', 'visual', 'animal', 'series', 'album', 'manual'];
    const current = HUB_KIND[model.layout] ?? 'event';
    kinds.sort((a, b) => Number(b === current) - Number(a === current));
    const opened = new Map([...box.querySelectorAll('details[data-kind]')].map((d) => [d.dataset.kind, d.open]));
    box.innerHTML = kinds.filter((k) => model.byKind[k]?.length).map((k) => `
      <details data-kind="${k}" ${k === current || opened.get(k) ? 'open' : ''}><summary>${KIND_NAMES[k]} <span class="muted">${model.byKind[k].length}</span></summary>
        <ul>${model.byKind[k].slice(0, 300).map((g) => `<li><button type="button" data-group="${g.index}">${escapeHtml(g.name)} <span class="muted">${g.size}</span></button></li>`).join('')}</ul>
      </details>`).join('');
    box.querySelectorAll('[data-group]').forEach((b) => {
      const group = model.groups[Number(b.dataset.group)];
      const id = labels?.coverIds[group.id];
      if (id && group.members.includes(model.index.get(id))) {
        const cover = new Image();
        cover.alt = '';
        cover.loading = 'lazy';
        cover.src = previewUrl(id, 256);
        b.prepend(cover);
      }
      b.addEventListener('click', () => flyToGroup(group));
    });
  }

  function renderCrumbs() {
    if (scope.closed) return;
    setCrumbs(model.crumbs().map((c, k, all) => (k === all.length - 1 ? { text: c.text } : { text: c.text, href: `#/atlas?${atlasQuery({ focusDepth: c.level })}` })));
    document.querySelectorAll('#crumbs a').forEach((a, k) => a.addEventListener('click', (e) => {
      e.preventDefault();
      backTo(k);
    }));
  }

  function renderSelection() {
    const box = $('.atlas-selection');
    const sel = model.selectedIndices();
    const focus = model.focusGroup;
    $('.atlas').classList.toggle('has-selection', collecting || sel.length > 0 || Boolean(focus));
    $('.map-context').textContent = focus ? focus.name : `${plural(model.n, 'кадр', 'кадра', 'кадров').replace(/^\d+/, num(model.n))} · ${plural(model.groups.filter((g) => !g.gone && g.kind !== 'series' && g.members.length).length, 'группа', 'группы', 'групп')}`;
    $('[data-map=up]').disabled = !focus;
    for (const b of $('.atlas-groups').querySelectorAll('button[data-group]')) {
      b.setAttribute('aria-current', String(Number(b.dataset.group) === focus?.index));
    }
    if (collecting) { renderExportPanel(box); return; }
    if (sel.length === 1) {
      const i = sel[0];
      const d = model.decisionNames[model.decision[i]];
      box.innerHTML = `
        <figure class="atlas-card"></figure>
        <p><b class="dec ${d}">${DECISION_NAMES[d] ?? d}</b> ${model.rating[i] > 0 ? '★'.repeat(model.rating[i]) : ''}
           ${Number.isFinite(model.t[i]) ? `<span class="muted">${new Date(model.t[i] * 1000).toLocaleString(locale, { timeZone: 'UTC' })}</span>` : ''}</p>
        ${model.findings[i].length ? `<p class="warn">${model.findings[i].map((f) => escapeHtml(t(findingText(f)))).join(', ')}</p>` : ''}
        <p class="muted">${model.photoGroups[i].map((g) => escapeHtml(model.groups[g].name)).join(' · ')}</p>
        <div class="buttons">
          <button type="button" data-dec="best">${t('лучший')}</button><button type="button" data-dec="keep">P ${t('оставить')}</button><button type="button" data-dec="reject">X ${t('брак')}</button>
          <button type="button" data-open>${t('открыть')}</button><button type="button" data-graph>G ${t('граф')}</button>${towerButton()}
        </div>`;
    } else if (sel.length > 1) {
      box.innerHTML = `<p><b>${t('Выбрано: {n}', { n: sel.length })}</b></p>
        <div class="buttons"><button type="button" data-dec="best">${t('лучшие')}</button><button type="button" data-dec="keep">P ${t('оставить')}</button><button type="button" data-dec="reject">X ${t('брак')}</button><button type="button" data-frame>F ${t('показать')}</button><button type="button" data-clear>${t('снять')}</button></div>`;
    } else if (focus) {
      const best = model.decisionNames.indexOf('best');
      const share = focus.members.filter((i) => model.decision[i] === best).length;
      box.innerHTML = `<p><b>${escapeHtml(focus.name)}</b></p><p class="muted">${KIND_NAMES[focus.kind] ?? focus.kind}: ${t('{photos}, лучших {best}', { photos: plural(focus.size, 'кадр', 'кадра', 'кадров'), best: share })}</p>
        <div class="buttons">${towerButton()}<button type="button" data-up>⌫ ${t('уровень вверх')}</button><button type="button" data-graph>G ${t('граф')}</button>${focus.kind === 'event' ? `<button type="button" data-act-tour>▶ ${t('экскурсия')}</button>` : ''}</div>`;
    } else {
      const groupsShown = model.groups.filter((g) => !g.gone && g.kind !== 'series' && g.members.length).length;
      box.innerHTML = `<p class="muted">${plural(model.n, 'кадр', 'кадра', 'кадров')} · ${plural(groupsShown, 'группа', 'группы', 'групп')}. ${t('Колесо — масштаб к курсору, перетаскивание — сдвиг; щелчок — выбрать, двойной — открыть; Shift + перетаскивание — рамка, Shift + Alt — лассо; / — поиск.')}</p>`;
    }
    if (focus && focus.members.length && mode === 'graph') {
      const cover = Object.assign(document.createElement('button'), { className: 'btn choose-cover', type: 'button' });
      cover.innerHTML = `${icon('image')}${t('Обложка группы')}`;
      cover.onclick = () => {
        const photos = focus.members.map(i => ({ id: model.ids[i] }));
        coverPicker(focus.name, photos, labels.coverIds[focus.id], id => {
          if (id) labels.coverIds[focus.id] = id;
          else delete labels.coverIds[focus.id];
          savePrefs({ coverIds: labels.coverIds });
          labels.schedule();
          renderGroups();
          renderSelection();
        });
      };
      box.append(cover);
    }
    if (sel.length === 1) showCard(box.querySelector('.atlas-card'), sel[0]);
    box.querySelectorAll('[data-dec]').forEach((b) => b.addEventListener('click', () => decide({ choice: b.dataset.dec })));
    box.querySelector('[data-open]')?.addEventListener('click', () => openPhoto(sel[0]));
    box.querySelector('[data-graph]')?.addEventListener('click', () => toggleGraph(true));
    box.querySelector('[data-frame]')?.addEventListener('click', () => frameSelection());
    box.querySelector('[data-clear]')?.addEventListener('click', () => model.select([]));
    box.querySelector('[data-up]')?.addEventListener('click', () => backTo());
    box.querySelector('[data-act-tour]')?.addEventListener('click', () => startTour());
    box.querySelector('[data-open-tower]')?.addEventListener('click', () => towerAnywhere().catch(reportError));
  }

  // ---- выборка для экспорта ----
  function setCollecting(on) {
    collecting = on;
    $('.atlas').classList.toggle('collecting', on);
    drawExportButton();
    clearHover();
    renderSelection();
    syncUrlSoon();
  }

  /** Щелчок по кадру в режиме отбора: в выборку или из неё. Двойной щелчок (открыть кадр)
   * возвращает то, что сделал его первый щелчок. */
  let lastToggle = null;
  function toggleExport(i, event = null) {
    const adding = !model.exported[i];
    exportSet.toggle([model.entry(i)]);
    if (adding && event && !renderer.reduceMotion) collectMotion(event, previewUrl(model.ids[i], 256), exportBtn);
    lastToggle = { i, time: performance.now() };
    clearHover();
  }
  function undoToggle(i) {
    if (collecting && lastToggle?.i === i && performance.now() - lastToggle.time < 700) exportSet.toggle([model.entry(i)]);
    lastToggle = null;
  }

  /** Кадры, из которых добавлять разом: показанные в группе, куда вошли, или на всей карте. */
  function exportBase() {
    const out = [];
    if (model.focusGroup) { for (const i of model.focusGroup.members) if (model.visible[i]) out.push(i); }
    else for (let i = 0; i < model.n; i++) if (model.visible[i]) out.push(i);
    return out;
  }

  const QUICK = {
    picks: (i) => model.pick[i] === 1,
    best: (i) => model.decisionNames[model.decision[i]] === 'best',
    good: (i) => !['reject', 'duplicate'].includes(model.decisionNames[model.decision[i]]),
    rated: (i) => model.rating[i] >= (prefs().exportStars ?? 3),
    all: () => true,
  };
  function quickList(kind) {
    if (kind === 'selected') return model.selectedIndices();
    return exportBase().filter(QUICK[kind]);
  }

  const thumbs = new Map(); // ключ кадра → элемент миниатюры (картинки не перезагружаются)
  let sizeTimer = null;
  let sizeKey = '';
  function renderExportPanel(box) {
    let panel = box.querySelector('.export-panel');
    if (!panel) {
      box.innerHTML = `<div class="export-panel">
        <div class="export-panel-head"><span class="eyebrow">${t('ВЫБОРКА ДЛЯ ЭКСПОРТА')}</span><button type="button" class="icon-btn" data-export-close title="${t('Закончить отбор (C)')}" aria-label="${t('Закончить отбор')}">${icon('close')}</button></div>
        <p class="export-panel-count"><strong data-n></strong> <span data-word></span> <span class="muted" data-size></span></p>
        <p class="muted export-panel-hint" data-hint></p>
        <div class="export-quick" data-quick></div>
        <div class="export-grid" data-grid></div>
        <p class="muted export-away" data-away hidden></p>
        <div class="export-panel-actions"><button type="button" class="btn" data-sets>${t('Сохранённые выборки')}</button><button type="button" class="btn" data-history>${t('История экспорта')}</button></div>
        <div class="export-panel-actions"><button type="button" class="btn" data-export-clear>${t('Очистить')}</button><button type="button" class="btn primary" data-export-go>${icon('download')}<span>${t('Экспортировать…')}</span></button></div>
      </div>`;
      panel = box.querySelector('.export-panel');
      panel.querySelector('[data-export-close]').addEventListener('click', () => setCollecting(false));
      panel.querySelector('[data-sets]').onclick = () => savedSelectionsDialog().catch(reportError);
      panel.querySelector('[data-history]').onclick = () => exportHistoryDialog().catch(reportError);
      panel.querySelector('[data-export-go]').addEventListener('click', () => exportSelectionDialog().catch(reportError));
      panel.querySelector('[data-export-clear]').addEventListener('click', () => {
        const before = exportSet.clear();
        toast(t('Выборка очищена: {photos}', { photos: plural(before.length, 'кадр', 'кадра', 'кадров') }), 'info', 8000, { actions: [{ label: t('Вернуть'), run: () => exportSet.add(before) }] });
      });
      panel.querySelector('[data-quick]').addEventListener('click', (e) => {
        const b = e.target.closest('[data-add]');
        if (!b || b.disabled) return;
        const n = exportSet.add(quickList(b.dataset.add).map((i) => model.entry(i)));
        toast(t('В выборку добавлено: {photos}', { photos: plural(n, 'кадр', 'кадра', 'кадров') }), 'ok', 2500);
      });
      panel.querySelector('[data-quick]').addEventListener('change', (e) => {
        if (e.target.matches('[data-stars]')) { savePrefs({ exportStars: Number(e.target.value) }); renderExportPanel(box); }
      });
      panel.querySelector('[data-grid]').addEventListener('click', (e) => {
        const fig = e.target.closest('[data-key]');
        if (!fig) return;
        const [shoot, id] = fig.dataset.key.split('\t');
        if (e.target.closest('[data-remove]')) { exportSet.remove([{ shoot, id }]); return; }
        const i = model.index.get(id);
        if (i != null && model.shoots[model.shoot[i]].id === shoot) { model.select([i]); frameSelection(); }
      });
    }
    const n = exportSet.size;
    panel.querySelector('[data-n]').textContent = num(n);
    panel.querySelector('[data-word]').textContent = pluralWord(n, 'кадр', 'кадра', 'кадров');
    panel.querySelector('[data-hint]').textContent = n
      ? t('Щелчок по кадру на карте — добавить или убрать; двойной — открыть.')
      : t('Щёлкайте по кадрам на карте — они попадут в выборку. Shift + рамка — сразу много, Ctrl + Shift + рамка — убрать.');
    // добавить разом: сколько новых даст каждая кнопка
    const fresh = (kind) => quickList(kind).filter((i) => !model.exported[i]).length;
    const stars = prefs().exportStars ?? 3;
    const quick = [
      ['picks', t('Оставленные (P)')], ['best', t('Лучшие')], ['good', t('Без брака')], ['rated', null], ['all', t('Все')],
      ...(model.selectedCount ? [['selected', t('Выделенные')]] : []),
    ].map(([kind, label]) => {
      const k = fresh(kind);
      const title = kind === 'rated'
        ? `<select data-stars aria-label="${t('Звёзд не меньше')}">${[1, 2, 3, 4, 5].map((x) => `<option value="${x}" ${x === stars ? 'selected' : ''}>${t('от {stars}', { stars: '★'.repeat(x) })}</option>`).join('')}</select>`
        : `<span>${label}</span>`;
      return `<div class="export-quick-item">${title}<button type="button" data-add="${kind}" ${k ? '' : 'disabled'} title="${t('Добавить в выборку')}">+${num(k)}</button></div>`;
    }).join('');
    const where = model.focusGroup ? t('Добавить из группы «{name}»', { name: escapeHtml(model.focusGroup.name) }) : t('Добавить с карты');
    panel.querySelector('[data-quick]').innerHTML = `<span class="export-quick-title">${where}</span>${quick}`;
    // миниатюры: последние добавленные — первыми; не на карте (другие съёмки) — бледнее
    const entries = exportSet.entries().reverse();
    const shown = entries.slice(0, 120);
    const keep = new Set();
    const els = shown.map(({ shoot, id }) => {
      const key = `${shoot}\t${id}`;
      keep.add(key);
      let el = thumbs.get(key);
      if (!el) {
        el = document.createElement('figure');
        el.className = 'export-thumb';
        el.dataset.key = key;
        el.innerHTML = `<img alt="" loading="lazy" src="${previewUrl(id, 256)}"><button type="button" class="x" data-remove aria-label="${t('Убрать из выборки')}" title="${t('Убрать из выборки')}">×</button>`;
        thumbs.set(key, el);
      }
      const i = model.index.get(id);
      const here = i != null && model.shoots[model.shoot[i]].id === shoot;
      el.classList.toggle('away', !here);
      el.title = here ? t('Показать на карте') : t('Не на карте — другая съёмка');
      return el;
    });
    for (const k of [...thumbs.keys()]) if (!keep.has(k)) thumbs.delete(k);
    panel.querySelector('[data-grid]').replaceChildren(...els);
    const away = n - model.exportedCount;
    const awayEl = panel.querySelector('[data-away]');
    awayEl.hidden = !away && entries.length <= shown.length;
    awayEl.textContent = [
      away ? t('{photos} — из съёмок, которых нет на карте', { photos: plural(away, 'кадр', 'кадра', 'кадров') }) : '',
      entries.length > shown.length ? t('Показаны последние {n}', { n: shown.length }) : '',
    ].filter(Boolean).join(' · ');
    panel.querySelector('[data-export-clear]').disabled = !n;
    panel.querySelector('[data-export-go]').disabled = !n;
    // объём — планом сервера, после паузы в отборе
    const key = JSON.stringify(exportSet.byShoot());
    if (key !== sizeKey) {
      sizeKey = key;
      panel.querySelector('[data-size]').textContent = '';
      clearTimeout(sizeTimer);
      if (n) {
        sizeTimer = setTimeout(() => {
          api.exportPlan(exportSet.byShoot()).then((plan) => {
            if (scope.closed || sizeKey !== key) return;
            const el = $('.export-panel [data-size]');
            if (el) el.textContent = plan.bytes ? `· ≈ ${formatBytes(plan.bytes)}` : '';
          }).catch(() => {});
        }, 600);
      }
    }
  }

  /** Башня — у группы всегда на виду (левый навигатор бывает свёрнут). */
  function towerButton() {
    if (!model.focusGroup || noWebgl) return '';
    return tower
      ? `<button type="button" data-open-tower class="on" title="${t('Вернуться к карте группы (B, Esc)')}">✕ ${t('закрыть башню')}</button>`
      : `<button type="button" data-open-tower title="${t('Кадры группы по спирали в этом порядке: колесо — вверх и вниз (B)')}">◈ ${t('башня')}</button>`;
  }

  /** Снимок выбранного: раскодированный заранее — сразу; иначе сразу то, что уже есть на
   * странице (превью графа, клетка атласа), и чёткое превью — на его место, как придёт. */
  // Снимок выбранного: пока листают (стрелки, проезд башни), — только то, что уже есть на
  // странице; чёткое превью — когда выбор постоял CARD_SETTLE мс (или башня встала): за
  // каждым шагом не запрашивается и не декодируется снимок, который через миг не нужен
  const CARD_SETTLE = 280;
  let settleTimer = null;
  function showCard(fig, i) {
    const url = previewUrl(model.ids[i], 640);
    const ready = readyImage(url);
    fig.dataset.photo = String(i);
    if (ready) { fig.replaceChildren(ready.cloneNode()); fig.dataset.sharp = '1'; return; }
    // в башне — её превью этого кадра (часто уже своего размера), иначе — превью графа, клетка
    const bitmap = tower?.bestHi(tower.index.get(i) === undefined ? -1 : i, 1280)?.tex?.image ?? null;
    const ph = placeholder(renderer, model, i, Math.max(160, fig.clientWidth || 320) * (window.devicePixelRatio || 1), 640, bitmap);
    if (ph) fig.replaceChildren(ph);
    fig.classList.add('loading');
  }

  /** Выбор постоял — чёткий снимок, соседи в память, граф выбранного. */
  function selectionSettled() {
    clearTimeout(settleTimer);
    settleTimer = null;
    const fig = $('.atlas-selection .atlas-card');
    const sel = model.selectedIndices();
    if (fig && !fig.dataset.sharp && sel.length === 1 && fig.dataset.photo === String(sel[0])) {
      const i = sel[0];
      image(previewUrl(model.ids[i], 640)).ready.then((img) => {
        if (!fig.isConnected || fig.dataset.photo !== String(i)) return;
        fig.classList.remove('loading');
        fig.dataset.sharp = '1';
        fig.replaceChildren(img.cloneNode());
      });
    }
    prefetchAround();
    if (relations?.open) toggleGraph(true);
  }

  function selectionChanged() {
    clearTimeout(settleTimer);
    // башня в движении — дождаться её остановки (onSettle), иначе — паузы в выборе
    settleTimer = tower?.isMoving() ? null : setTimeout(selectionSettled, CARD_SETTLE);
  }

  /** Башня группы: кадры раскладки группы по спирали в том же порядке (tower.js). */
  function openTower(at = null) {
    const L = renderer?.layout;
    if (renderer?.kind !== 'graph' || L?.mode !== 'focus' || !L.sequence.length) return false;
    if (tower) return true;
    tower = new Tower(renderer, $('.atlas-tower'), {
      reduceMotion: $('[data-reduce]').checked,
      speed: prefs().towerSpeed,
      onSpeed: (speed) => savePrefs({ towerSpeed: speed }),
      onSettle: () => selectionSettled(),
      onSelect: (i) => model.select([i]),
      onPick: (i) => { if (!collecting) return false; toggleExport(i); return true; },
      onOpen: (i) => { undoToggle(i); openPhoto(i); },
      onClose: () => closeTower(),
    });
    renderer.override = tower;
    $('.atlas-tower').hidden = false;
    for (const s of ['.atlas-labels', '.atlas-minimap']) $(s).classList.add('under-tower');
    $('.atlas-hover').hidden = true;
    const sel = model.selectedIndices();
    const start = at ?? (sel.length === 1 ? L.sequence.indexOf(sel[0]) : 0);
    tower.open(L.sequence, L.sections, { title: model.focusGroup?.name ?? '', order: ORDERS[model.focusOrder], at: Math.max(0, start) });
    $('.atlas-tower-btn').classList.add('on');
    syncUrlSoon();
    renderSelection();
    return true;
  }

  function closeTower() {
    if (!tower) return;
    tower.close();
    tower = null;
    if (renderer) {
      renderer.override = null;
      renderer.refreshState(); // выбор в башне — и в графе
      renderer.invalidate();
      updateEdges();
    }
    $('.atlas-tower').hidden = true;
    for (const s of ['.atlas-labels', '.atlas-minimap']) $(s).classList.remove('under-tower');
    $('.atlas-tower-btn').classList.remove('on');
    labels?.schedule();
    syncUrlSoon();
    renderSelection();
  }

  /** Башня из любого вида группы: она строится по раскладке графа — из плоского сначала в граф. */
  async function towerAnywhere() {
    if (!model.focusGroup || noWebgl) return false;
    if (tower) { closeTower(); return true; }
    if (renderer?.kind !== 'graph') await makeRenderer('graph');
    const opened = openTower();
    if (!opened) toast(t('Башня строится по кадрам группы — в группе пока нет кадров'), 'info', 2500);
    return opened;
  }

  /** Раскладка группы пересобрана (порядок, решения, новые кадры) — башня по ней, на прежнем
   * месте; вышли из группы — башня закрывается. */
  function syncTower(L) {
    if (!tower) return;
    if (L.mode !== 'focus' || !L.sequence.length) { closeTower(); return; }
    tower.open(L.sequence, L.sections, { title: model.focusGroup?.name ?? '', order: ORDERS[model.focusOrder], at: tower.goal });
  }

  /** Соседи выбранного по порядку группы — в память страницы; сервер готовит остальные
   * кадры группы от этого места. */
  function prefetchAround() {
    const sel = model.selectedIndices();
    const seq = tower?.seq ?? renderer?.layout?.sequence;
    if (sel.length !== 1 || !seq?.length) return;
    const k = seq.indexOf(sel[0]);
    if (k < 0) return;
    const near = [];
    for (const d of [1, -1, 2, 3, -2, 4, 5, -3]) if (seq[k + d] !== undefined) near.push(seq[k + d]);
    prefetch(near.map((j) => previewUrl(model.ids[j], 640)));
    warmServer([...seq.slice(k), ...seq.slice(0, k)].slice(0, 600).map((j) => model.ids[j]));
  }

  /** Связи выбранного (relations.js): кадр — его, иначе — группы, в которую вошли. */
  async function toggleGraph(show = !relations?.open) {
    if (!relations) return;
    if (!show) { relations.hide(); return; }
    const sel = model.selectedIndices();
    const node = sel.length === 1 ? model.ids[sel[0]] : model.focusGroup?.id;
    if (!node) { relations.el.hidden = false; relations.status(t('Выберите кадр или войдите в группу — здесь будут его связи.')); return; }
    if (relations.open && relations.centre === node && relations.data) return; // уже он
    await relations.show(node).catch(reportError);
  }

  /** Узел графа связей: кадр области — выбрать (и в башне — перед глазами), группа — к ней. */
  function pickRelation(id) {
    const i = model.index.get(id);
    if (i != null) {
      model.select([i]);
      if (tower) tower.focusOn(i); else frameSelection();
      return;
    }
    const g = model.groups.find((x) => x.id === id);
    if (g) flyToGroup(g);
    else relations?.status(t('Этого кадра нет в выбранной области Атласа.'));
  }

  function openRelation(id) {
    const i = model.index.get(id);
    if (i != null) { openPhoto(i); return; }
    const g = model.groups.find((x) => x.id === id);
    if (g) { closeTower(); flyToGroup(g, true); return; }
    relations?.status(t('Этого кадра нет в выбранной области Атласа.'));
  }

  async function decide(change) {
    const sel = model.selectedIndices();
    if (!sel.length) return;
    try {
      const patch = change.choice === 'keep' ? old => ({ choice: old.choice === 'best' ? 'best' : 'keep' }) : change;
      await model.decide(sel, patch);
      refreshData();
      renderSelection();
      toast(t('Решение сохранено: {photos}', { photos: plural(sel.length, 'кадр', 'кадра', 'кадров') }), 'ok', 2500);
    } catch (e) { reportError(e); }
  }

  function frameSelection() {
    const sel = model.selectedIndices();
    const b = renderer.bounds(sel.length ? sel : (model.focusGroup?.members ?? []));
    if (b) renderer.flyTo(b.centre, b.radius, 500);
  }

  function openPhoto(i) {
    atlasReturn.hash = `#/atlas?${atlasQuery()}`;
    const shoot = model.shoots[model.shoot[i]].id;
    atlasReturn.preview = { id: model.ids[i], shoot, w: model.w[i], h: model.h[i], canvas: placeholder(renderer, model, i, 1280, 1280) };
    performance.mark('photo:open-request');
    go(`#/s/${encodeURIComponent(shoot)}/p/${encodeURIComponent(model.ids[i])}`);
  }

  async function startTour() {
    const sel = model.selectedIndices();
    let event = model.focusGroup?.kind === 'event' ? model.focusGroup : null;
    if (!event && sel.length) {
      const e = model.of.event[sel[0]];
      event = e >= 0 ? model.groups[e] : null;
    }
    if (!event) { toast(t('Экскурсия — по событию: войдите в событие или выберите кадр в нём'), 'info'); return; }
    try { await tour.start(event); } catch (e) { reportError(e); }
  }

  // ---- поиск ----
  let searchIndex = 0;
  let searchRequest = 0;
  let searchDismissed = true;
  async function runSearch(fly) {
    const request = ++searchRequest;
    try {
      const res = await model.search(search.value);
      if (scope.closed || request !== searchRequest) return;
      renderer.refreshState();
      timeline.draw();
      results.hidden = searchDismissed || !search.value.trim();
      results.innerHTML = res.slice(0, 12).map((r, k) => (r.kind === 'group'
        ? `<button type="button" data-k="${k}">${escapeHtml(r.group.name)} <span class="muted">${KIND_NAMES[r.group.kind] ?? ''} · ${r.group.size}</span></button>`
        : `<button type="button" data-k="${k}">${t('кадров по запросу: {n}', { n: r.photos.length })}</button>`)).join('');
      if (!res.length) results.innerHTML = `<p class="search-empty">${t('Совпадений нет. Попробуйте «резкие портреты» или «от 4 звёзд».')}</p>`;
      results.querySelectorAll('[data-k]').forEach((b) => b.addEventListener('click', () => flyToResult(res[Number(b.dataset.k)])));
      if (fly && res.length) {
        await flyToResult(res[searchIndex % res.length]);
        searchIndex++;
      }
      syncUrlSoon();
    } catch (e) {
      if (!scope.closed && request === searchRequest) toast(String(e.message ?? e), 'warn');
    }
  }

  async function flyToResult(r) {
    searchDismissed = true;
    clearTimeout(searchTimer);
    results.hidden = true;
    if (r.kind === 'group') return flyToGroup(r.group);
    model.select(r.photos);
    return frameSelection();
  }

  // имена групп — сразу; запрос к серверу (язык альбомов) — после паузы в наборе
  let searchTimer = null;
  search.addEventListener('focus', () => { searchDismissed = false; runSearch(false); });
  search.addEventListener('blur', (e) => {
    if (results.contains(e.relatedTarget)) return;
    searchDismissed = true;
    results.hidden = true;
  });
  search.addEventListener('input', () => {
    searchIndex = 0;
    searchRequest++;
    searchDismissed = false;
    clearTimeout(searchTimer);
    searchTimer = setTimeout(() => runSearch(false), /[:<>=]/.test(search.value) ? 160 : 0);
  });
  search.addEventListener('keydown', (e) => {
    if (e.key === 'Enter') {
      e.preventDefault();
      clearTimeout(searchTimer);
      searchDismissed = true;
      // Enter — перелёт; клавиши дальше — пространству (P, X, G, T…), Enter ещё раз в поле — к следующему
      runSearch(true).then(() => { if (!e.shiftKey) $('.atlas').focus(); });
    }
    if (e.key === 'Escape') { clearTimeout(searchTimer); search.value = ''; runSearch(false); search.blur(); }
  });

  // ---- адрес вида ----
  function atlasQuery(extra = {}) {
    const q = new URLSearchParams();
    q.set('scope', model.scope); // всегда: без неё адрес — вход значком (с выбором области)
    q.set('layout', model.layout);
    if (renderer) q.set('cam', renderer.cameraState().join(','));
    const depth = extra.focusDepth ?? model.focus.length;
    const focus = model.focus.slice(0, depth).map((g) => model.groups[g].id);
    if (focus.length) q.set('focus', focus.join(','));
    if (search.value.trim()) q.set('q', search.value.trim());
    if (model.colorBy !== 'photo') q.set('color', model.colorBy);
    if (model.sizeBy !== 'none') q.set('size', model.sizeBy);
    if (model.timeRange) q.set('t', model.timeRange.map((x) => Math.round(x)).join(','));
    if (model.layout === 'custom') q.set('axes', model.customAxes.join(','));
    if (model.focusOrder !== 'defects') q.set('order', model.focusOrder);
    if (tower) q.set('tower', '1');
    if (mode === '2d') q.set('mode', mode);
    if (collecting) q.set('export', '1');
    return q.toString();
  }
  let urlTimer = null;
  // не чаще раза в 300 мс и не «после затишья»: при непрерывной отрисовке (пунктир времени,
  // проезд) вызовы идут каждый кадр, и отложенная запись не наступала бы никогда
  function syncUrlSoon() {
    if (scope.closed || location.hash !== ownedHash) return;
    if (urlTimer) return;
    urlTimer = setTimeout(() => {
      urlTimer = null;
      // Новый hash уже установлен, но его hashchange может ещё ждать в очереди.
      // Таймер старой карты не должен возвращать пользователя обратно.
      if (scope.closed || location.hash !== ownedHash) return;
      const next = `#/atlas?${atlasQuery()}`;
      if (location.hash !== next) history.replaceState(null, '', next);
      ownedHash = location.hash;
    }, 300);
  }

  async function showViews() {
    const r = await fetch('/api/v1/atlas/views').then((x) => x.json());
    const views = r.views ?? [];
    const save = async (list) => {
      const res = await fetch('/api/v1/atlas/views', { method: 'PUT', headers: { 'Content-Type': 'application/json', 'X-PhotoRanker': '1' }, body: JSON.stringify({ views: list }) });
      if (!res.ok) throw new Error(t('виды не сохранить'));
    };
    const form = openDialog(`
      <h2>${t('Сохранённые виды')}</h2>
      <p class="note">${t('Видны на всех устройствах; адрес вида можно и просто скопировать.')}</p>
      <ul class="atlas-views">${views.map((v, k) => `<li><a href="${escapeHtml(v.hash)}" data-k="${k}">${escapeHtml(v.name)}</a> <button type="button" class="icon-btn" data-del="${k}" aria-label="${t('Удалить')}">×</button></li>`).join('') || `<li class="muted">${t('пока нет')}</li>`}</ul>
      <label>${t('Сохранить этот вид как')} <input name="name" maxlength="120" required></label>
      <div class="buttons"><button class="btn" value="cancel">${t('Закрыть')}</button><button class="btn primary" value="save">${t('Сохранить')}</button></div>`,
    async (data) => {
      views.push({ name: String(data.get('name')), hash: `#/atlas?${atlasQuery()}` });
      await save(views);
      toast(t('Вид «{name}» сохранён', { name: data.get('name') }), 'ok');
      return true;
    });
    form.querySelectorAll('[data-k]').forEach((a) => a.addEventListener('click', () => form.closest('dialog').close()));
    form.querySelectorAll('[data-del]').forEach((b) => b.addEventListener('click', async () => {
      views.splice(Number(b.dataset.del), 1);
      await save(views).catch(reportError);
      b.closest('li').remove();
    }));
  }

  // ---- мышь: наведение, щелчок, двойной щелчок ----
  const hover = $('.atlas-hover');
  let hoverTimer = null;
  const hoverAllowed = (i = -1) => {
    const mode = $('[data-hover]').value;
    if (mode !== 'zoom') return mode === 'always';
    if (model.focusGroup) return true;
    if (renderer?.kind === 'graph') return renderer.view.scale >= 48;
    if (renderer?.kind === '2d') return renderer.cardPx() >= 48;
    if (i < 0) return true; // в перспективе размер зависит от глубины именно этого кадра
    const p = renderer.to, depth = renderer.depthOf([p[i * 3], p[i * 3 + 1], p[i * 3 + 2]]);
    const size = 1.6 * renderer.height / (2 * Math.tan(renderer.camera.fov * Math.PI / 360) * Math.max(.1, depth));
    return size * model.sizes[i] >= 48;
  };
  const clearHover = () => {
    cancelAnimationFrame(hoverTimer); clearTimeout(hoverPrefetch);
    hover.hidden = true; setHovered(-1);
  };
  // рёбра — у выделенных (до 8) и под курсором; курсор — с задержкой, чтобы не спрашивать
  // сервер о каждом кадре по пути
  function updateEdges(delay = 0) {
    clearTimeout(edgesTimer);
    edgesTimer = setTimeout(() => {
      const sel = model.selectedIndices().slice(0, 8);
      const src = hovered >= 0 && !sel.includes(hovered) ? [...sel, hovered] : sel;
      model.loadEdges(src).catch(() => {});
    }, delay);
  }
  const setHovered = (i) => {
    if (i === hovered) return;
    hovered = i;
    updateEdges(180);
  };
  stage.addEventListener('pointermove', (e) => {
    if (e.buttons || tower || !hoverAllowed() || renderer.draggingHub >= 0) { clearHover(); return; }
    cancelAnimationFrame(hoverTimer);
    if (e.target !== renderer.canvas) { clearHover(); return; }
    hoverTimer = requestAnimationFrame(() => {
      const r = stage.getBoundingClientRect();
      if (renderer.kind !== 'graph') pickProj = pickProj ?? renderer.projectAll();
      const i = renderer.pick(e.clientX - r.left, e.clientY - r.top, pickProj);
      if (i < 0 || !hoverAllowed(i)) { clearHover(); return; }
      hover.style.transform = `translate(${Math.min(r.width - 230, e.clientX - r.left + 14)}px, ${Math.min(r.height - 200, e.clientY - r.top + 14)}px)`;
      if (i === hovered) return; // тот же кадр — карточку не перерисовывать (и превью не просить)
      hover.hidden = true;
      setHovered(i);
      const d = model.decisionNames[model.decision[i]];
      // задержался на кадре — его снимок для панели загружается заранее (щелчок — сразу)
      clearTimeout(hoverPrefetch);
      hoverPrefetch = setTimeout(() => {
        if (hovered !== i || !hoverAllowed(i) || scope.closed) return;
        const pick = collecting ? `<div class="hover-export">${model.exported[i] ? t('щелчок — убрать из выборки') : t('щелчок — в выборку')}</div>` : '';
        hover.innerHTML = `<img alt="" src="${previewUrl(model.ids[i], 320)}"><div><b class="dec ${d}">${DECISION_NAMES[d] ?? d}</b>${model.findings[i][0] ? ` · <span class="warn">${escapeHtml(t(findingText(model.findings[i][0])))}</span>` : ''}</div>${pick}`;
        hover.hidden = false;
      }, 240);
    });
  });
  stage.addEventListener('pointerleave', clearHover);
  let down = null, lastClick = null;
  stage.addEventListener('pointerdown', (e) => { clearHover(); down = { x: e.clientX, y: e.clientY }; });
  stage.addEventListener('click', (e) => {
    if (e.target !== renderer.canvas) return;
    if (tower || !down || Math.hypot(e.clientX - down.x, e.clientY - down.y) > 4 || e.shiftKey) return;
    if (e.detail > 1) return;
    const r = stage.getBoundingClientRect();
    const i = renderer.pick(e.clientX - r.left, e.clientY - r.top);
    lastClick = { i, x: e.clientX, y: e.clientY, time: performance.now() };
    if (i >= 0 && collecting) { toggleExport(i, e); return; }
    if (i >= 0) {
      const shoot = model.shoots[model.shoot[i]].id;
      loadShoot(shoot).catch(() => {}); // первый щелчок и загрузка сводки идут параллельно
      model.select([i], e.ctrlKey || e.metaKey ? 'add' : 'replace');
    }
    else if (!e.ctrlKey) model.select([]);
  });
  stage.addEventListener('dblclick', (e) => {
    if (e.target !== renderer.canvas) return;
    if (tower) return; // башня открывает сама (по своему попаданию)
    const r = stage.getBoundingClientRect();
    // Панель выбора после первого щелчка меняет размер карты. Открываем тот же кадр.
    const same = lastClick && performance.now() - lastClick.time < 700 && Math.hypot(e.clientX - lastClick.x, e.clientY - lastClick.y) < 6;
    const i = same ? lastClick.i : renderer.pick(e.clientX - r.left, e.clientY - r.top);
    if (i >= 0) { undoToggle(i); openPhoto(i); }
  });

  // ---- события модели ----
  // события модели до создания рисовальщика (начальный фильтр из адреса) — ему ещё нечего обновлять
  offs.push(model.on('selection', () => {
    // граф под башней не виден — его состояние обновится, когда башню закроют
    if (!tower) { renderer?.refreshState(); updateEdges(); }
    tower?.refreshState();
    renderSelection();
    selectionChanged();
  }));
  offs.push(model.on('visibility', () => { if (!renderer) return; renderer.refreshState(); renderer.refreshEdges(); minimap.rebuild(); syncUrlSoon(); relayoutSoon(); }));
  offs.push(model.on('edges', () => renderer?.refreshEdges()));
  offs.push(exportSet.on(() => model.markExported()));
  offs.push(model.on('exported', () => {
    if (!tower) renderer?.refreshState();
    tower?.refreshState();
    drawExportButton();
    if (collecting) renderSelection();
  }));
  offs.push(model.on('colors', () => { renderLegend(); if (!renderer) return; renderer.refreshColors(); tower?.refreshColors(); minimap.rebuild(); }));
  offs.push(model.on('highlight', () => { renderLegend(); tower?.refreshState(); }));
  offs.push(model.on('focus', () => {
    renderCrumbs(); renderSelection(); syncUrlSoon();
    $('.atlas-order').hidden = !model.focusGroup;
    $('.atlas-tower-btn').hidden = !model.focusGroup || noWebgl;
    $('.map-hint .hint-tower').hidden = !model.focusGroup || noWebgl;
    if (!model.focusGroup) closeTower();
  }));
  $('.atlas-tower-btn').addEventListener('click', () => towerAnywhere().catch(reportError));
  offs.push(bindSelection(stage, $('.atlas-overlay'), model, () => (tower ? null : renderer), (inside, { add }) => {
    if (!collecting) return false;
    const list = inside.filter((i) => model.visible[i]).map((i) => model.entry(i));
    // Shift + рамка — добавить, Ctrl + Shift + рамка — убрать
    const n = add ? exportSet.remove(list) : exportSet.add(list);
    const photos = plural(n, 'кадр', 'кадра', 'кадров');
    toast(add ? t('Убрано из выборки: {photos}', { photos }) : t('В выборку добавлено: {photos}', { photos }), 'ok', 2500);
    return true;
  }));
  $('[data-color]').addEventListener('change', (e) => { model.setColorBy(e.target.value); syncUrlSoon(); });
  $('[data-size]').addEventListener('change', (e) => { model.setSizeBy(e.target.value); syncUrlSoon(); });
  $('[data-order]').addEventListener('change', (e) => {
    model.focusOrder = e.target.value;
    relayoutAndFrame(frameTop);
    syncUrlSoon();
  });
  const applyMotion = (reduce) => {
    renderer.reduceMotion = reduce; renderer.refreshEdges();
    if (tower) tower.reduceMotion = reduce;
  };
  $('[data-reduce]').addEventListener('change', (e) => { applyMotion(e.target.checked); savePrefs({ reduceMotion: e.target.checked }); });
  $('[data-links]').addEventListener('change', (e) => {
    savePrefs({ links: e.target.value });
    if (renderer.kind === 'graph') { renderer.linkMode = e.target.value; renderer.refreshState(); }
  });
  $('[data-covers]').addEventListener('change', (e) => { savePrefs({ covers: e.target.checked }); labels.covers = e.target.checked; labels.schedule(); });
  $('[data-hover]').addEventListener('change', (e) => { savePrefs({ hover: e.target.value }); clearHover(); });
  $('[data-reset-positions]').addEventListener('click', () => {
    const positions = { ...(prefs().positions ?? {}) }; delete positions[placementKey()]; savePrefs({ positions });
    relayoutAndFrame();
  });
  window.addEventListener('appearancechange', () => {
    const reduce = motionReduced() || Boolean(prefs().reduceMotion);
    $('[data-reduce]').checked = reduce; applyMotion(reduce);
  }, { signal: scope.signal });
  $('.map-controls').onclick = (e) => {
    const act = e.target.closest('[data-map]')?.dataset.map;
    if (act === 'fit') frameAll();
    if (act === 'up') backTo();
    if (act === 'present') setPresentation(true, true);
    if (act === 'in' || act === 'out') {
      if (tower) tower.zoom(act === 'in' ? 1 / 1.35 : 1.35);
      else if (renderer.zoomAt) renderer.zoomAt(renderer.width / 2, renderer.height / 2, act === 'in' ? 1.35 : 1 / 1.35);
      else for (let i = 0; i < 8; i++) renderer.move(0, act === 'in' ? 1 : -1, 0);
    }
  };
  view.querySelectorAll('[data-layout]').forEach((b) => b.addEventListener('click', () => setLayout(b.dataset.layout)));
  $('[data-act=tour]').addEventListener('click', startTour);
  $('[data-act=views]').addEventListener('click', () => showViews().catch(reportError));

  // ---- начальное состояние из адреса ----
  for (const [name, info] of model.available) {
    const b = view.querySelector(`[data-layout=${name}]`);
    if (b && info.available === false) { b.disabled = true; b.title = info.why; }
  }
  if (model.available.get(params.layout)?.available !== false || params.layout === 'custom') model.layout = params.layout;
  if (params.t?.length === 2) model.timeRange = params.t;
  const stack = params.focus.map((id) => model.groups.findIndex((g) => g.id === id)).filter((g) => g >= 0);
  if (stack.length) model.focus = stack;
  model.refilter();
  let revisionPoll = null, flyTimer = null;
  const keyup = (e) => held.delete(e.code);
  scope.own(() => {
      if (window.__atlas?.model === model) delete window.__atlas;
      clearInterval(revisionPoll);
      clearInterval(flyTimer);
      clearTimeout(edgesTimer);
      clearTimeout(urlTimer); // ушли из Атласа — его адрес не записывать поверх нового
      clearTimeout(hoverPrefetch);
      clearTimeout(searchTimer);
      clearTimeout(settleTimer);
      clearTimeout(sizeTimer);
      clearTimeout(relayoutTimer);
      ++relayoutRun;
      relayoutResolve?.();
      relayoutResolve = null;
      cancelAnimationFrame(hoverTimer);
      forget();
      relations.destroy();
      window.removeEventListener('keyup', keyup);
      tour.stop();
      offs.forEach((f) => f());
      timeline.destroy();
      labels?.destroy();
      unbindDrag?.();
      closeTower();
      renderer?.destroy();
      store?.close();
      search.remove();
      results.remove();
  });
  await makeRenderer(mode);
  scope.check();
  if (params.cam?.length === 6) renderer.setCameraState(params.cam);
  view.querySelectorAll('[data-layout]').forEach((b) => b.classList.toggle('on', b.dataset.layout === model.layout));
  renderGroups();
  renderCrumbs();
  renderSelection();
  renderLegend();
  markOptions();
  $('.atlas-order').hidden = !model.focusGroup;
  $('.atlas-tower-btn').hidden = !model.focusGroup;
  if (params.tower && model.focusGroup) openTower();
  if (params.q) { search.value = params.q; runSearch(false); }
  if (soft && mode === '2d') status(t('Плоский режим: {why}.', { why: soft.text }));
  if (!model.exactAll) status(t('Раскладка уточняется — сервер досчитывает её и миниатюры в фоне.'));
  if (params.bench) {
    runBench(renderer, model, benchErrors)
      .catch((e) => { window.__atlasBench = { error: String(e) }; })
      .then(() => {
        // браузеры без протокола отладки (WebKitGTK — движок окна приложения) присылают итог сами
        const to = new URLSearchParams(location.hash.split('?')[1] ?? '').get('report');
        if (to && /^http:\/\/127\.0\.0\.1:\d+\/?$/.test(to)) {
          fetch(to, { method: 'POST', mode: 'no-cors', body: JSON.stringify({ ...window.__atlasBench, ua: window.navigator.userAgent }) });
        }
      });
  }
  // ручка для проверок в браузере (tests/web/e2e_atlas.mjs): состояние модели и вида
  window.__atlas = {
    model,
    renderer: () => renderer,
    mode: () => mode,
    tour,
    target: () => [renderer.view.x, renderer.view.y, 0],
    layout: () => renderer.layout ?? null,
    minimap,
    enter: (g) => flyToGroup(model.groups[g], true),
    tower: () => tower,
    openTower: (at) => openTower(at),
    closeTower: () => closeTower(),
    step: (d) => stepSelection(d),
    collecting: () => collecting,
    setCollecting: (on) => setCollecting(on),
  };
  const exposed = window.__atlas;
  scope.own(() => { if (window.__atlas === exposed) delete window.__atlas; });

  // данные изменились на сервере (анализ, решения, новые кадры): событие `atlas` — сразу,
  // опрос раз в минуту — страховка (поток событий оборвался). Разница, а не всё заново:
  // прежние кадры перетекают, новые встают на свои места, вид, выделение и фокус — те же.
  let refreshing = null;
  let refreshAgain = false;
  let lastRefresh = 0;
  async function refreshData() {
    if (scope.closed) return;
    if (refreshing) { refreshAgain = true; return; }
    refreshing = (async () => {
      const wait = lastRefresh + 1500 - performance.now(); // не чаще раза в 1,5 с
      if (wait > 0) await new Promise((r) => setTimeout(r, wait));
      lastRefresh = performance.now();
      const before = model.n;
      if (!(await model.load()) || !renderer || scope.closed) return;
      await store.sync();
      if (scope.closed) return;
      if (renderer.kind === 'graph') {
        renderer.update(store.map(), await computeGraph());
        syncTower(renderer.layout);
      }
      else renderer.update(store.map(), await model.positions(model.layout));
      applyTones();
      model.refilter();
      if (search.value.trim()) await runSearch(false);
      renderGroups();
      renderSelection();
      minimap.rebuild();
      updateEdges();
      const added = model.n - before;
      if (added > 0) status(`+${t('{photos} — пространство пополнилось', { photos: plural(added, 'кадр', 'кадра', 'кадров') })}`);
      setTimeout(() => { if ($('.atlas-status')?.textContent.startsWith('+')) status(''); }, 6000);
    })();
    try {
      await refreshing;
    } catch { /* сервер перезапускают — следующее событие или опрос */ } finally {
      refreshing = null;
      if (refreshAgain) { refreshAgain = false; refreshData(); }
    }
  }
  offs.push(events.on('atlas', (d) => { if (d?.scope === model.scope) refreshData(); }));
  offs.push(events.on('reset', () => refreshData()));
  revisionPoll = setInterval(refreshData, 60000);

  // клавиши полёта — пока держат
  flyTimer = setInterval(() => {
    if (!held.size || !renderer) return;
    const dx = (held.has('KeyD') ? 1 : 0) - (held.has('KeyA') ? 1 : 0);
    const dz = (held.has('KeyW') ? 1 : 0) - (held.has('KeyS') ? 1 : 0);
    const dy = (held.has('KeyE') ? 1 : 0) - (held.has('KeyQ') ? 1 : 0);
    if (dx || dy || dz) renderer.move(dx, dy, dz);
  }, 16);
  window.addEventListener('keyup', keyup);

  return {
    destroy: () => scope.dispose(),
    onKey(e) {
      const action = keyAction(e);
      if (action?.type === 'undo' || action?.type === 'redo') {
        e.preventDefault();
        return model[action.type]().finally(() => refreshData()).then((changed) => {
          if (changed) refreshData();
          else toast(action.type === 'undo' ? t('Отменять нечего') : t('Возвращать нечего'), 'info', 1500);
        });
      }
      if (e.ctrlKey || e.metaKey || e.altKey) return;
      const k = e.code;
      if (tour.running) {
        if (k === 'Space') { e.preventDefault(); tour.toggle(); }
        if (k === 'Escape') tour.stop();
        if (k === 'ArrowRight') { e.preventDefault(); tour.next(); }
        if (k === 'ArrowLeft') { e.preventDefault(); tour.prev(); }
        return;
      }
      // Esc над панелью связей — закрыть её (а не снять выбор и не выйти из башни)
      if (k === 'Escape' && relations.open && relations.el.matches(':hover')) { relations.hide(); return; }
      if (tower) {
        const T = tower.T;
        const sec = () => T.sections.findIndex((x) => Math.round(tower.goal) >= x.start && Math.round(tower.goal) < x.end);
        const keys = {
          Escape: () => closeTower(),
          KeyB: () => closeTower(),
          ArrowRight: () => tower.step(1),
          ArrowLeft: () => tower.step(-1),
          ArrowDown: () => tower.go(tower.goal + T.P),
          ArrowUp: () => tower.go(tower.goal - T.P),
          PageDown: () => tower.go(T.sections[Math.min(T.sections.length - 1, sec() + 1)].start),
          PageUp: () => tower.go(T.sections[Math.max(0, sec() - (Math.round(tower.goal) > T.sections[Math.max(0, sec())].start ? 0 : 1))].start),
          Home: () => tower.go(0),
          End: () => tower.go(tower.seq.length - 1),
          Space: () => tower.toggleAuto(),
          BracketLeft: () => tower.setSpeed(-1),
          BracketRight: () => tower.setSpeed(1),
          Equal: () => tower.zoom(1 / 1.25),
          Minus: () => tower.zoom(1.25),
          KeyQ: () => tower.zoom(1.25),
          KeyE: () => tower.zoom(1 / 1.25),
        };
        if (keys[k]) { e.preventDefault(); keys[k](); return; }
        if (k === 'KeyG') { e.preventDefault(); toggleGraph(); return; }
        if (['KeyW', 'KeyA', 'KeyS', 'KeyD', 'KeyT', 'KeyM'].includes(k) || k.startsWith('Digit')) return; // полёт, раскладки — не в башне
      }
      if (k === 'KeyB' && model.focusGroup && !noWebgl) { e.preventDefault(); towerAnywhere().catch(reportError); return; }
      if ((k === 'ArrowRight' || k === 'ArrowLeft') && model.focusGroup && renderer?.kind === 'graph') {
        if (stepSelection(k === 'ArrowRight' ? 1 : -1)) e.preventDefault();
        return;
      }
      if (['KeyW', 'KeyA', 'KeyS', 'KeyD', 'KeyQ', 'KeyE'].includes(k)) { held.add(k); e.preventDefault(); return; }
      if (KEY_LAYOUT[k] && !e.shiftKey) { setLayout(KEY_LAYOUT[k]); return; }
      switch (k) {
        case 'Home': e.preventDefault(); frameAll(); return;
        case 'Equal': e.preventDefault(); $('[data-map=in]').click(); return;
        case 'Minus': e.preventDefault(); $('[data-map=out]').click(); return;
        case 'Slash': e.preventDefault(); search.focus(); search.select(); return;
        case 'KeyF': frameSelection(); return;
        case 'Backspace': e.preventDefault(); backTo(); return;
        case 'Escape': if (model.selectedCount) model.select([]); else backTo(); return;
        case 'KeyP': decide({ choice: 'keep' }); return;
        case 'KeyX': decide({ choice: 'reject' }); return;
        case 'KeyU': decide({ choice: null }); return;
        case 'KeyT': startTour(); return;
        case 'KeyG': toggleGraph(); return;
        case 'KeyM': $('.atlas-minimap').hidden = !$('.atlas-minimap').hidden; return;
        case 'KeyO': openScope(); return;
        case 'KeyC': setCollecting(!collecting); return;
        case 'Enter': { const sel = model.selectedIndices(); if (sel.length === 1) openPhoto(sel[0]); return; }
        default:
      }
      // рейтинг: цифры заняты раскладками — Shift + 0–5 (по коду клавиши: e.key с Shift — «!», «"»…),
      // 0 и цифровой блок — и без Shift
      const digit = /^(?:Digit|Numpad)([0-5])$/.exec(k);
      if (digit && (e.shiftKey || k === 'Digit0' || k.startsWith('Numpad'))) decide({ rating: Number(digit[1]) });
    },
  };
}

/** Сменить область (кнопка «Съёмки»): другая — Атлас заново с ней (вид, раскладка, цвет —
 * прежние; камера, фокус, выбор и отрезок времени принадлежали прежней области). */
function changeScope(chosen, current) {
  savePrefs({ scope: chosen });
  if (chosen === current) return;
  const q = new URLSearchParams(location.hash.split('?')[1] ?? '');
  for (const k of ['cam', 'focus', 'sel', 't', 'q']) q.delete(k);
  q.set('scope', chosen);
  location.hash = `#/atlas?${q}`;
}

/** Замер цены кадра (docs/ATLAS.md, раздел 8; как F0, а): 120 кадров облёта, каждый дожидается
 * видеокарты чтением пикселя. Итог — window.__atlasBench (его читает tools/atlas_bench.mjs). */

async function runBench(renderer, model, errors) {
  await new Promise((r) => setTimeout(r, 1500));
  const frames = 120;
  const times = [];
  const canvas = renderer.canvas;
  const gl = renderer.renderer?.getContext?.();
  const px = new Uint8Array(4);
  const b = renderer.bounds([...Array(model.n).keys()]);
  for (let k = 0; k < frames; k++) {
    const a = (k / frames) * Math.PI * 2;
    if (renderer.kind === 'graph') {
      // облёт по кругу на масштабе «всё видно»: худший случай — все кадры точками и миниатюрами
      renderer.view.x = b.centre[0] + Math.cos(a) * b.radius * 0.1;
      renderer.view.y = b.centre[1] + Math.sin(a) * b.radius * 0.1;
      renderer.view.scale = Math.min(renderer.width, renderer.height) / (2 * b.radius) * (1 + 3 * (k / frames));
    } else {
      renderer.view.x = Math.cos(a) * 10;
      renderer.view.y = Math.sin(a) * 10;
    }
    const t0 = performance.now();
    if (renderer.kind === 'graph') {
      renderer.renderNow();
      gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, px);
    } else {
      renderer.draw();
      canvas.getContext('2d').getImageData(0, 0, 1, 1);
    }
    times.push(performance.now() - t0);
    await new Promise((r) => requestAnimationFrame(r));
  }
  times.sort((x, y) => x - y);
  window.__atlasBench = {
    n: model.n, mode: renderer.kind, width: canvas.width, height: canvas.height,
    median: times[Math.floor(frames / 2)], p95: times[Math.floor(frames * 0.95)],
    cards: renderer.cards?.length ?? 0, pages: model.pages.filter((p) => p.ready).length,
    tones: model.tone ? 1 : 0, errors,
  };
}
