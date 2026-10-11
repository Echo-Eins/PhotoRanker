// Экран Атласа (docs/ATLAS.md): пространство групп и кадров. Модель одна (model.js), рисует
// её граф (graph2d.js — основной вид: узлы-группы дисками кадров, без наложений), сцена 3D или
// запасной плоский режим без WebGL; панели, клавиши, адрес вида — здесь.
import { plural } from '../core.js';
import { atlasReturn, escapeHtml, events, go, openDialog, reportError, setCrumbs, toast } from '../shell.js';
import { Flat2D } from './flat2d.js';
import { Graph2D, loadPageTexture } from './graph2d.js';
import { focusLayout, graphLayout, ORDERS } from './graphlayout.js';
import { chooseScope, existingScope, normalizeScope, scopeOptions, scopeTitle } from './scope.js';
import { forget, image, placeholder, prefetch, previewUrl, readyImage, warmServer } from './prefetch.js';
import { Tower } from './tower.js';
import { RelationsPanel } from './relations.js';
import { Labels } from './labels.js';
import { Minimap } from './minimap.js';
import { PageStore, loadImage } from './pages.js';
import { AtlasModel, DECISION_NAMES, FEATURES, KIND_NAMES, LAYOUTS, quantileAxis } from './model.js';
import { Quality, softwareRenderer } from './quality.js';
import { bindSelection } from './select.js';
import { Timeline } from './timeline.js';
import { Tour } from './tour.js';

// v2: основной вид — граф; прежний выбор «3D» по привычке не переносится
const PREFS = 'photoranker.atlas.v2';
const MODE_TITLES = { graph: '◉ граф', '3d': '◈ 3D', '2d': '▦ плоский' };
const KEY_LAYOUT = { Digit1: 'similarity', Digit2: 'time', Digit3: 'people', Digit4: 'places', Digit5: 'quality', Digit6: 'custom' };
const COLOR_BY = { photo: 'снимок', decision: 'решение', event: 'событие', person: 'человек', place: 'место', visual: 'сгусток', finding: 'находка', score: 'балл', rating: 'рейтинг' };
const SIZE_BY = { none: 'одинаково', score: 'балл', rating: 'рейтинг' };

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
  };
}

/** Область при входе: выбор в окне (Enter — прежняя) или сразу последняя, если так решено;
 * выбирать не из чего (одна съёмка) — вся библиотека. null — отказ. */
async function entryScope(saved) {
  const opts = await scopeOptions(true).catch(() => null);
  if (!opts) return 'library';
  const last = existingScope(saved.scope ?? 'library', opts) ?? 'library';
  if (opts.shoots.length + opts.collections.length <= 1) return last;
  if (saved.askScope === false) return last;
  const chosen = await chooseScope(last, { first: true, ask: true });
  if (!chosen) return null;
  savePrefs({ scope: chosen.scope, askScope: chosen.ask });
  return chosen.scope;
}

export async function renderAtlas(view, hash) {
  const params = parseAtlasParams(hash);
  if (params.entry) {
    const chosen = await entryScope(prefs());
    if (chosen == null) {
      location.hash = '#/'; // отказ — в библиотеку
      return { destroy() {}, onKey() {} };
    }
    params.scope = chosen;
    // адрес — с областью: перезагрузка и «назад» из кадра не спрашивают снова
    history.replaceState(null, '', `#/atlas?scope=${encodeURIComponent(chosen)}`);
  }
  // замер: ошибки страницы — в итог (браузерам без протокола отладки их иначе не увидеть)
  const benchErrors = [];
  if (params.bench) {
    window.addEventListener('error', (e) => benchErrors.push(`${e.message} ${e.filename}:${e.lineno}`));
    window.addEventListener('unhandledrejection', (e) => benchErrors.push(`отказ: ${e.reason?.stack ?? e.reason}`));
  }
  const saved = prefs();
  const reduceMotion = saved.reduceMotion ?? window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  const soft = softwareRenderer();
  // граф дёшев и для программного WebGL; плоский режим на холсте — когда WebGL нет вовсе
  const noWebgl = soft === 'WebGL недоступен';
  let mode = params.mode ?? saved.mode ?? (noWebgl ? '2d' : 'graph');

  view.innerHTML = `
    <div class="atlas" tabindex="-1">
      <aside class="atlas-left">
        <button type="button" class="atlas-scope" title="Что показывать: вся библиотека, съёмки, альбомы (O)"><span class="atlas-scope-icon">▤</span> <span class="atlas-scope-name">${params.scope === 'library' ? 'Вся библиотека' : 'Область…'}</span> <span class="muted">▾</span></button>
        <div class="atlas-groups"></div>
        <label class="atlas-order" hidden title="Порядок кадров в группе (← → — по нему)">Порядок <select data-order>${Object.entries(ORDERS).map(([k, v]) => `<option value="${k}">${v}</option>`).join('')}</select></label>
        <button type="button" class="btn atlas-tower-btn" hidden title="Кадры группы по спирали в этом порядке: колесо — вверх и вниз (B)">◈ башня</button>
        <label>Цвет <select data-color>${Object.entries(COLOR_BY).map(([k, v]) => `<option value="${k}">${v}</option>`).join('')}</select></label>
        <ul class="atlas-legend" aria-label="Легенда цвета: щелчок — подсветить"></ul>
        <label>Размер <select data-size>${Object.entries(SIZE_BY).map(([k, v]) => `<option value="${k}">${v}</option>`).join('')}</select></label>
        <label class="check"><input type="checkbox" data-reduce> уменьшить движение</label>
      </aside>
      <div class="atlas-stage">
        <div class="atlas-overlay"><div class="atlas-labels"></div></div>
        <canvas class="atlas-minimap" title="Мини-карта: щелчок — перелёт (M — скрыть)"></canvas>
        <div class="atlas-hover" hidden></div>
        <div class="atlas-status" aria-live="polite"></div>
        <div class="atlas-tour" hidden></div>
        <div class="atlas-tower" hidden></div>
      </div>
      <aside class="atlas-right"><div class="atlas-selection"><p class="muted">Щелчок — выбрать кадр, двойной — открыть; Shift + перетаскивание — рамка, Shift + Alt — лассо.</p></div></aside>
      <footer class="atlas-bottom">
        <div class="atlas-layouts" role="group" aria-label="Раскладка">${LAYOUTS.map(([k, v], i) => `<button type="button" data-layout="${k}" title="${i + 1}">${v}</button>`).join('')}</div>
        <canvas class="atlas-timeline" aria-label="Лента времени: выделение — фильтр, двойной щелчок — снять"></canvas>
        <div class="atlas-actions">
          <button type="button" data-act="tour" title="Экскурсия по событию (T)">▶ экскурсия</button>
          <button type="button" data-act="views" title="Сохранённые виды">★ виды</button>
          <button type="button" data-act="mode" title="Граф / 3D (V)"></button>
        </div>
      </footer>
    </div>`;
  const $ = (s) => view.querySelector(s);
  const stage = $('.atlas-stage');
  const toolbar = document.querySelector('#toolbar');
  const search = Object.assign(document.createElement('input'), { type: 'search', className: 'atlas-search', placeholder: 'Поиск: группа или запрос (человек:Анна и рейтинг>=4)  /' });
  const results = Object.assign(document.createElement('div'), { className: 'atlas-results' });
  results.hidden = true;
  toolbar.append(search, results);
  $('[data-color]').value = params.color;
  $('[data-size]').value = params.size;
  $('[data-reduce]').checked = reduceMotion;
  $('.atlas-scope').addEventListener('click', () => changeScope(params.scope));
  scopeOptions().then((o) => { $('.atlas-scope-name').textContent = scopeTitle(params.scope, o); }).catch(() => {});

  const model = new AtlasModel(params.scope);
  model.focusOrder = params.order; // порядок кадров внутри группы (вид группы, башня)
  $('[data-order]').value = params.order;
  model.colorBy = params.color;
  model.sizeBy = params.size;
  if (params.axes?.length === 3 && params.axes.every((a) => a in FEATURES)) model.customAxes = params.axes;
  $('.atlas-status').textContent = 'Собираю пространство…';
  await model.load();
  performance.mark('atlas:data'); // замер загрузки: данные, карточки, полные страницы
  $('.atlas-status').textContent = '';
  if (!model.n) {
    stage.innerHTML = model.scope === 'library'
      ? '<div class="empty"><h2>В Атласе пока пусто</h2><p>Импортируйте и разберите съёмку — кадры появятся здесь сами.</p></div>'
      : '<div class="empty"><h2>В выбранной области нет кадров</h2><p>Альбом пуст или съёмка ещё не разобрана.</p><p><button type="button" class="btn" data-rescope>Выбрать другую область</button></p></div>';
    stage.querySelector('[data-rescope]')?.addEventListener('click', () => changeScope(model.scope));
    // первые кадры — экран целиком заново (пространство строится с ними)
    const off = events.on('atlas', (d) => {
      if (d?.scope === model.scope) window.dispatchEvent(new HashChangeEvent('hashchange'));
    });
    return { destroy() { off(); search.remove(); results.remove(); }, onKey() {} };
  }

  let renderer = null;
  let labels = null;
  let quality = null;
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
    closeTower();
    const cam = renderer?.kind === kind ? renderer.cameraState() : null;
    labels?.destroy();
    renderer?.destroy();
    store?.close();
    store = null;
    if (kind === 'graph') {
      try {
        renderer = new Graph2D(stage, model, { reduceMotion: $('[data-reduce]').checked });
      } catch (e) {
        toast(`Граф недоступен (${e.message}) — плоский режим`, 'warn');
        return makeRenderer('2d');
      }
      const rg = renderer;
      store = new PageStore(model, {
        load: (url) => loadPageTexture(url, rg.renderer),
        dispose: (t) => t.dispose(),
        onSwap: (page, t) => { rg.setPage(page, t); tower?.setPage(page, t); },
        image: (t) => t.image,
      });
      quality = null; // плотность пикселей не снижается: резкость важнее (дешевле — точки)
    } else if (kind === '3d') {
      const { Scene3D, loadTexture } = await import('./scene3d.js');
      try {
        renderer = new Scene3D(stage, model, { reduceMotion: $('[data-reduce]').checked });
      } catch (e) {
        toast(`3D недоступно (${e.message}) — плоский режим`, 'warn');
        return makeRenderer('2d');
      }
      const r3 = renderer;
      store = new PageStore(model, {
        load: (url) => loadTexture(url, r3.renderer),
        dispose: (t) => t.dispose(),
        onSwap: (page, t) => r3.setPage(page, t),
        image: (t) => t.image,
      });
      quality = new Quality(renderer, (why) => {
        status(`Видеокарта не тянет 3D: ${why}. V — плоский режим.`);
      });
    } else {
      const r2 = renderer = new Flat2D(stage, model, { reduceMotion: $('[data-reduce]').checked });
      store = new PageStore(model, { load: loadImage, onSwap: (page, img) => r2.setPage(page, img) });
      quality = null;
    }
    await store.sync();
    renderer.build(store.map());
    applyTones();
    performance.mark('atlas:cards');
    store.upgrading?.then(() => performance.mark('atlas:full'));
    stage.prepend(renderer.canvas);
    mode = kind;
    $('[data-act=mode]').textContent = MODE_TITLES[nextMode()];
    labels = new Labels($('.atlas-labels'), model, renderer, (target, enter) => pickLabel(target, enter));
    renderer.onChange(() => { minimap.draw(); pickProj = null; syncUrlSoon(); });
    if (kind === 'graph') {
      renderer.setLayout(await computeGraph(), false);
    } else {
      const pos = await model.positions(model.layout);
      renderer.setPositions(pos, false);
    }
    renderer.refreshEdges();
    if (cam) renderer.setCameraState(cam);
    else frameAll(0);
    minimap.rebuild();
    savePrefs({ mode: kind });
    return renderer;
  }

  /** Следующий вид по V: граф ↔ 3D; без WebGL — только плоский. */
  function nextMode() {
    if (noWebgl) return '2d';
    return mode === 'graph' ? '3d' : 'graph';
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
    return graphLayout({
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
  }

  // фильтры (вход в группу, лента времени) меняют состав графа: раскладка заново, перетеканием
  let relayoutTimer = null;
  let relayoutRun = 0;
  let relayoutDone = Promise.resolve();
  function relayoutSoon(delay = 120) {
    if (renderer?.kind !== 'graph') return relayoutDone;
    clearTimeout(relayoutTimer);
    relayoutDone = new Promise((resolve) => {
      relayoutTimer = setTimeout(async () => {
        const run = ++relayoutRun;
        try {
          const L = await computeGraph();
          if (run !== relayoutRun || renderer?.kind !== 'graph') return;
          renderer.setLayout(L, true);
          minimap.rebuild();
          labels?.schedule();
          // вид группы: сервер готовит превью её кадров по порядку (к щелчку — готовы)
          if (L.mode === 'focus' && L.sequence.length) warmServer(L.sequence.slice(0, 600).map((j) => model.ids[j]));
          syncTower(L);
        } finally {
          resolve();
        }
      }, delay);
    });
    return relayoutDone;
  }

  /** Подпись узла: группа — перелёт к ней (двойной щелчок — вход); узел без группы
   * (решение, «без сгустка») — перелёт к его кадрам. */
  function pickLabel(target, enter) {
    const t = typeof target === 'number' ? { group: target, hub: -1 } : target;
    if (t.group >= 0 && model.groups[t.group]) return flyToGroup(model.groups[t.group], enter, t.hub);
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
  function frameTop(ms = 500) {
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
    const vis = [];
    for (let i = 0; i < model.n; i++) if (model.visible[i]) vis.push(i);
    const b = renderer.bounds(vis.length ? vis : [...Array(model.n).keys()]);
    if (b) return renderer.flyTo(b.centre, b.radius * 0.8, ms);
    return Promise.resolve();
  }

  async function flyToGroup(g, enter = true, hubIndex = -1) {
    if (enter) {
      model.enter(g.index);
      // граф раскладывает заново только её кадры — лететь к новым местам, а не к прежним
      if (renderer.kind === 'graph') {
        await relayoutSoon(0);
        await frameTop(600);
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
        model.layout = name;
        renderer.setLayout(await computeGraph(), true);
        frameAll(600);
        minimap.rebuild();
        view.querySelectorAll('[data-layout]').forEach((b) => b.classList.toggle('on', b.dataset.layout === name));
        syncUrlSoon();
        return;
      }
      const pos = await model.setLayout(name);
      renderer.setPositions(pos, true);
      minimap.rebuild();
      view.querySelectorAll('[data-layout]').forEach((b) => b.classList.toggle('on', b.dataset.layout === name));
      if (model.exact.get(name) === false || (name === 'similarity' && !model.exactAll)) status('Раскладка уточняется — сервер досчитывает её в фоне.');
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
    const why = { rating: 'звёзд ещё нет', score: 'балла ещё нет', person: 'людей нет (узнавание выключено)', place: 'мест нет (нет GPS)', finding: 'находок нет', visual: 'сгустков нет', event: 'событий нет', series: 'серий нет' };
    for (const sel of ['[data-color]', '[data-size]']) {
      for (const opt of $(sel).options) {
        const ok = model.hasFeature(opt.value);
        opt.disabled = !ok;
        opt.textContent = opt.textContent.replace(/ — .*$/, '') + (ok ? '' : ` — ${why[opt.value] ?? 'нет данных'}`);
      }
    }
  }

  function renderGroups() {
    const box = $('.atlas-groups');
    const kinds = ['event', 'place', 'person', 'visual', 'animal', 'series', 'album', 'manual'];
    box.innerHTML = kinds.filter((k) => model.byKind[k]?.length).map((k) => `
      <details ${k === 'event' ? 'open' : ''}><summary>${KIND_NAMES[k]} <span class="muted">${model.byKind[k].length}</span></summary>
        <ul>${model.byKind[k].slice(0, 300).map((g) => `<li><button type="button" data-group="${g.index}">${escapeHtml(g.name)} <span class="muted">${g.size}</span></button></li>`).join('')}</ul>
      </details>`).join('');
    box.querySelectorAll('[data-group]').forEach((b) => b.addEventListener('click', () => flyToGroup(model.groups[Number(b.dataset.group)])));
  }

  function renderCrumbs() {
    setCrumbs(model.crumbs().map((c, k, all) => (k === all.length - 1 ? { text: c.text } : { text: c.text, href: `#/atlas?${atlasQuery({ focusDepth: c.level })}` })));
    document.querySelectorAll('#crumbs a').forEach((a, k) => a.addEventListener('click', (e) => {
      e.preventDefault();
      model.setFocus(model.focus.slice(0, k));
      relayoutSoon(0).then(() => frameAll());
    }));
  }

  function renderSelection() {
    const box = $('.atlas-selection');
    const sel = model.selectedIndices();
    const focus = model.focusGroup;
    if (sel.length === 1) {
      const i = sel[0];
      const d = model.decisionNames[model.decision[i]];
      box.innerHTML = `
        <figure class="atlas-card"></figure>
        <p><b class="dec ${d}">${DECISION_NAMES[d] ?? d}</b> ${model.rating[i] > 0 ? '★'.repeat(model.rating[i]) : ''}
           ${Number.isFinite(model.t[i]) ? `<span class="muted">${new Date(model.t[i] * 1000).toLocaleString('ru-RU', { timeZone: 'UTC' })}</span>` : ''}</p>
        ${model.findings[i].length ? `<p class="warn">${model.findings[i].map(escapeHtml).join(', ')}</p>` : ''}
        <p class="muted">${model.photoGroups[i].map((g) => escapeHtml(model.groups[g].name)).join(' · ')}</p>
        <div class="buttons">
          <button type="button" data-dec="best">P лучший</button><button type="button" data-dec="keep">оставить</button><button type="button" data-dec="reject">X брак</button>
          <button type="button" data-open>открыть</button><button type="button" data-graph>G граф</button>
        </div>`;
    } else if (sel.length > 1) {
      box.innerHTML = `<p><b>Выбрано: ${sel.length}</b></p>
        <div class="buttons"><button type="button" data-dec="best">P лучшие</button><button type="button" data-dec="keep">оставить</button><button type="button" data-dec="reject">X брак</button><button type="button" data-frame>F показать</button><button type="button" data-clear>снять</button></div>`;
    } else if (focus) {
      const best = model.decisionNames.indexOf('best');
      const share = focus.members.filter((i) => model.decision[i] === best).length;
      box.innerHTML = `<p><b>${escapeHtml(focus.name)}</b></p><p class="muted">${KIND_NAMES[focus.kind] ?? focus.kind}: ${focus.size} кадров, лучших ${share}</p>
        <div class="buttons"><button type="button" data-up>⌫ уровень вверх</button><button type="button" data-graph>G граф</button>${focus.kind === 'event' ? '<button type="button" data-act-tour>▶ экскурсия</button>' : ''}</div>`;
    } else {
      const groupsShown = model.groups.filter((g) => !g.gone && g.kind !== 'series' && g.members.length).length;
      box.innerHTML = `<p class="muted">${model.n} кадров · групп ${groupsShown}. Колесо — масштаб к курсору, перетаскивание — сдвиг; щелчок — выбрать, двойной — открыть; Shift + перетаскивание — рамка, Shift + Alt — лассо; / — поиск.</p>`;
    }
    if (sel.length === 1) showCard(box.querySelector('.atlas-card'), sel[0]);
    box.querySelectorAll('[data-dec]').forEach((b) => b.addEventListener('click', () => decide({ choice: b.dataset.dec })));
    box.querySelector('[data-open]')?.addEventListener('click', () => openPhoto(sel[0]));
    box.querySelector('[data-graph]')?.addEventListener('click', () => toggleGraph(true));
    box.querySelector('[data-frame]')?.addEventListener('click', () => frameSelection());
    box.querySelector('[data-clear]')?.addEventListener('click', () => model.select([]));
    box.querySelector('[data-up]')?.addEventListener('click', () => { model.up(); relayoutSoon(0).then(() => frameAll()); });
    box.querySelector('[data-act-tour]')?.addEventListener('click', () => startTour());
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
      onOpen: (i) => openPhoto(i),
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
    if (!node) { relations.el.hidden = false; relations.status('Выберите кадр или войдите в группу — здесь будут его связи.'); return; }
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
    else relations?.status('Этого кадра нет в выбранной области Атласа.');
  }

  function openRelation(id) {
    const i = model.index.get(id);
    if (i != null) { openPhoto(i); return; }
    const g = model.groups.find((x) => x.id === id);
    if (g) { closeTower(); flyToGroup(g, true); return; }
    relations?.status('Этого кадра нет в выбранной области Атласа.');
  }

  async function decide(change) {
    const sel = model.selectedIndices();
    if (!sel.length) return;
    try {
      await model.decide(sel, change);
      renderSelection();
      toast(`Решение для ${sel.length} кадров сохранено`, 'ok', 2500);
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
    go(`#/s/${encodeURIComponent(shoot)}/p/${encodeURIComponent(model.ids[i])}`);
  }

  async function startTour() {
    const sel = model.selectedIndices();
    let event = model.focusGroup?.kind === 'event' ? model.focusGroup : null;
    if (!event && sel.length) {
      const e = model.of.event[sel[0]];
      event = e >= 0 ? model.groups[e] : null;
    }
    if (!event) { toast('Экскурсия — по событию: войдите в событие или выберите кадр в нём', 'info'); return; }
    try { await tour.start(event); } catch (e) { reportError(e); }
  }

  // ---- поиск ----
  let searchIndex = 0;
  async function runSearch(fly) {
    try {
      const res = await model.search(search.value);
      renderer.refreshState();
      timeline.draw();
      results.hidden = !res.length || !search.value.trim();
      results.innerHTML = res.slice(0, 12).map((r, k) => (r.kind === 'group'
        ? `<button type="button" data-k="${k}">${escapeHtml(r.group.name)} <span class="muted">${KIND_NAMES[r.group.kind] ?? ''} · ${r.group.size}</span></button>`
        : `<button type="button" data-k="${k}">кадров по запросу: ${r.photos.length}</button>`)).join('');
      results.querySelectorAll('[data-k]').forEach((b) => b.addEventListener('click', () => flyToResult(res[Number(b.dataset.k)])));
      if (fly && res.length) {
        await flyToResult(res[searchIndex % res.length]);
        searchIndex++;
      }
      syncUrlSoon();
    } catch (e) {
      toast(String(e.message ?? e), 'warn');
    }
  }

  async function flyToResult(r) {
    results.hidden = true;
    if (r.kind === 'group') return flyToGroup(r.group);
    model.select(r.photos);
    return frameSelection();
  }

  // имена групп — сразу; запрос к серверу (язык альбомов) — после паузы в наборе
  let searchTimer = null;
  search.addEventListener('input', () => {
    searchIndex = 0;
    clearTimeout(searchTimer);
    searchTimer = setTimeout(() => runSearch(false), /[:<>=]/.test(search.value) ? 160 : 0);
  });
  search.addEventListener('keydown', (e) => {
    if (e.key === 'Enter') {
      e.preventDefault();
      // Enter — перелёт; клавиши дальше — пространству (P, X, G, T…), Enter ещё раз в поле — к следующему
      runSearch(true).then(() => { if (!e.shiftKey) $('.atlas').focus(); });
    }
    if (e.key === 'Escape') { search.value = ''; runSearch(false); search.blur(); }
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
    q.set('mode', mode);
    return q.toString();
  }
  let urlTimer = null;
  // не чаще раза в 300 мс и не «после затишья»: при непрерывной отрисовке (пунктир времени,
  // проезд) вызовы идут каждый кадр, и отложенная запись не наступала бы никогда
  function syncUrlSoon() {
    if (urlTimer) return;
    urlTimer = setTimeout(() => {
      urlTimer = null;
      const next = `#/atlas?${atlasQuery()}`;
      if (location.hash !== next) history.replaceState(null, '', next);
    }, 300);
  }

  async function showViews() {
    const r = await fetch('/api/v1/atlas/views').then((x) => x.json());
    const views = r.views ?? [];
    const save = async (list) => {
      const res = await fetch('/api/v1/atlas/views', { method: 'PUT', headers: { 'Content-Type': 'application/json', 'X-PhotoRanker': '1' }, body: JSON.stringify({ views: list }) });
      if (!res.ok) throw new Error('виды не сохранить');
    };
    const form = openDialog(`
      <h2>Сохранённые виды</h2>
      <p class="note">Видны на всех устройствах; адрес вида можно и просто скопировать.</p>
      <ul class="atlas-views">${views.map((v, k) => `<li><a href="${escapeHtml(v.hash)}" data-k="${k}">${escapeHtml(v.name)}</a> <button type="button" class="icon-btn" data-del="${k}" aria-label="Удалить">×</button></li>`).join('') || '<li class="muted">пока нет</li>'}</ul>
      <label>Сохранить этот вид как <input name="name" maxlength="120" required></label>
      <div class="buttons"><button class="btn" value="cancel">Закрыть</button><button class="btn primary" value="save">Сохранить</button></div>`,
    async (data) => {
      views.push({ name: String(data.get('name')), hash: `#/atlas?${atlasQuery()}` });
      await save(views);
      toast(`Вид «${data.get('name')}» сохранён`, 'ok');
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
    if (e.buttons || tower) return; // в башне — своё наведение
    cancelAnimationFrame(hoverTimer);
    hoverTimer = requestAnimationFrame(() => {
      const r = stage.getBoundingClientRect();
      pickProj = pickProj ?? renderer.projectAll();
      const i = renderer.pick(e.clientX - r.left, e.clientY - r.top, pickProj);
      if (i < 0) { hover.hidden = true; setHovered(-1); return; }
      hover.hidden = false;
      hover.style.transform = `translate(${Math.min(r.width - 230, e.clientX - r.left + 14)}px, ${Math.min(r.height - 200, e.clientY - r.top + 14)}px)`;
      if (i === hovered) return; // тот же кадр — карточку не перерисовывать (и превью не просить)
      setHovered(i);
      const d = model.decisionNames[model.decision[i]];
      // задержался на кадре — его снимок для панели загружается заранее (щелчок — сразу)
      clearTimeout(hoverPrefetch);
      hoverPrefetch = setTimeout(() => { if (hovered === i) prefetch([previewUrl(model.ids[i], 640)]); }, 140);
      hover.innerHTML = `<img alt="" src="/api/v1/photos/${model.ids[i]}/preview?max=320"><div><b class="dec ${d}">${DECISION_NAMES[d] ?? d}</b>${model.findings[i][0] ? ` · <span class="warn">${escapeHtml(model.findings[i][0])}</span>` : ''}</div>`;
    });
  });
  stage.addEventListener('pointerleave', () => { hover.hidden = true; setHovered(-1); });
  let down = null;
  stage.addEventListener('pointerdown', (e) => { down = { x: e.clientX, y: e.clientY }; });
  stage.addEventListener('click', (e) => {
    if (tower || !down || Math.hypot(e.clientX - down.x, e.clientY - down.y) > 4 || e.shiftKey) return;
    const r = stage.getBoundingClientRect();
    const i = renderer.pick(e.clientX - r.left, e.clientY - r.top);
    if (i >= 0) model.select([i], e.ctrlKey || e.metaKey ? 'add' : 'replace');
    else if (!e.ctrlKey) model.select([]);
  });
  stage.addEventListener('dblclick', (e) => {
    if (tower) return; // башня открывает сама (по своему попаданию)
    const r = stage.getBoundingClientRect();
    const i = renderer.pick(e.clientX - r.left, e.clientY - r.top);
    if (i >= 0) openPhoto(i);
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
  offs.push(model.on('colors', () => { renderLegend(); if (!renderer) return; renderer.refreshColors(); tower?.refreshColors(); minimap.rebuild(); }));
  offs.push(model.on('highlight', () => { renderLegend(); tower?.refreshState(); }));
  offs.push(model.on('focus', () => {
    renderCrumbs(); renderSelection(); syncUrlSoon();
    $('.atlas-order').hidden = !model.focusGroup;
    $('.atlas-tower-btn').hidden = !model.focusGroup;
    if (!model.focusGroup) closeTower();
  }));
  $('.atlas-tower-btn').addEventListener('click', () => (tower ? closeTower() : openTower()));
  offs.push(bindSelection(stage, $('.atlas-overlay'), model, () => (tower ? null : renderer)));
  $('[data-color]').addEventListener('change', (e) => { model.setColorBy(e.target.value); syncUrlSoon(); });
  $('[data-size]').addEventListener('change', (e) => { model.setSizeBy(e.target.value); syncUrlSoon(); });
  $('[data-order]').addEventListener('change', (e) => {
    model.focusOrder = e.target.value;
    relayoutSoon(0).then(() => frameTop());
    syncUrlSoon();
  });
  $('[data-reduce]').addEventListener('change', (e) => { renderer.reduceMotion = e.target.checked; if (tower) tower.reduceMotion = e.target.checked; savePrefs({ reduceMotion: e.target.checked }); });
  view.querySelectorAll('[data-layout]').forEach((b) => b.addEventListener('click', () => setLayout(b.dataset.layout)));
  $('[data-act=tour]').addEventListener('click', startTour);
  $('[data-act=views]').addEventListener('click', () => showViews().catch(reportError));
  $('[data-act=mode]').addEventListener('click', () => makeRenderer(nextMode()).catch(reportError));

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
  await makeRenderer(mode);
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
  if (soft && mode === '2d') status(`Плоский режим: ${soft}.`);
  if (!model.exactAll) status('Раскладка уточняется — сервер досчитывает её и миниатюры в фоне.');
  if (params.bench) {
    runBench(renderer, model, benchErrors)
      .catch((e) => { window.__atlasBench = { error: String(e) }; })
      .then(() => {
        // браузеры без протокола отладки (WebKitGTK — движок окна приложения) присылают итог сами
        const to = new URLSearchParams(location.hash.split('?')[1] ?? '').get('report');
        if (to && /^http:\/\/127\.0\.0\.1:\d+\/?$/.test(to)) {
          fetch(to, { method: 'POST', mode: 'no-cors', body: JSON.stringify({ ...window.__atlasBench, ua: navigator.userAgent }) });
        }
      });
  }
  // ручка для проверок в браузере (tests/web/e2e_atlas.mjs): состояние модели и вида
  window.__atlas = {
    model,
    renderer: () => renderer,
    mode: () => mode,
    tour,
    target: () => (renderer.kind === '3d' ? renderer.controls.target.toArray() : [renderer.view.x, renderer.view.y, 0]),
    layout: () => renderer.layout ?? null,
    enter: (g) => flyToGroup(model.groups[g], true),
    tower: () => tower,
    openTower: (at) => openTower(at),
    closeTower: () => closeTower(),
    step: (d) => stepSelection(d),
  };

  // данные изменились на сервере (анализ, решения, новые кадры): событие `atlas` — сразу,
  // опрос раз в минуту — страховка (поток событий оборвался). Разница, а не всё заново:
  // прежние кадры перетекают, новые встают на свои места, вид, выделение и фокус — те же.
  let refreshing = null;
  let refreshAgain = false;
  let lastRefresh = 0;
  async function refreshData() {
    if (refreshing) { refreshAgain = true; return; }
    refreshing = (async () => {
      const wait = lastRefresh + 1500 - performance.now(); // не чаще раза в 1,5 с
      if (wait > 0) await new Promise((r) => setTimeout(r, wait));
      lastRefresh = performance.now();
      const before = model.n;
      if (!(await model.load()) || !renderer) return;
      await store.sync();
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
      if (added > 0) status(`+${plural(added, 'кадр', 'кадра', 'кадров')} — пространство пополнилось`);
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
  const revisionPoll = setInterval(refreshData, 60000);

  // клавиши полёта — пока держат
  const flyTimer = setInterval(() => {
    if (!held.size || !renderer) return;
    const dx = (held.has('KeyD') ? 1 : 0) - (held.has('KeyA') ? 1 : 0);
    const dz = (held.has('KeyW') ? 1 : 0) - (held.has('KeyS') ? 1 : 0);
    const dy = (held.has('KeyE') ? 1 : 0) - (held.has('KeyQ') ? 1 : 0);
    if (dx || dy || dz) renderer.move(dx, dy, dz);
  }, 16);
  const keyup = (e) => held.delete(e.code);
  window.addEventListener('keyup', keyup);

  return {
    destroy() {
      delete window.__atlas;
      clearInterval(revisionPoll);
      clearInterval(flyTimer);
      clearTimeout(edgesTimer);
      clearTimeout(urlTimer); // ушли из Атласа — его адрес не записывать поверх нового
      clearTimeout(hoverPrefetch);
      clearTimeout(searchTimer);
      clearTimeout(settleTimer);
      forget();
      relations.destroy();
      window.removeEventListener('keyup', keyup);
      tour.stop();
      offs.forEach((f) => f());
      timeline.destroy();
      labels?.destroy();
      closeTower();
      renderer?.destroy();
      store?.close();
      search.remove();
      results.remove();
    },
    onKey(e) {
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
        if (['KeyW', 'KeyA', 'KeyS', 'KeyD', 'KeyV', 'KeyT', 'KeyM'].includes(k) || k.startsWith('Digit')) return; // полёт, раскладки, режимы — не в башне
      }
      if (k === 'KeyB' && model.focusGroup && renderer?.kind === 'graph') { e.preventDefault(); openTower(); return; }
      if ((k === 'ArrowRight' || k === 'ArrowLeft') && model.focusGroup && renderer?.kind === 'graph') {
        if (stepSelection(k === 'ArrowRight' ? 1 : -1)) e.preventDefault();
        return;
      }
      if (['KeyW', 'KeyA', 'KeyS', 'KeyD', 'KeyQ', 'KeyE'].includes(k)) { held.add(k); e.preventDefault(); return; }
      if (KEY_LAYOUT[k] && !e.shiftKey) { setLayout(KEY_LAYOUT[k]); return; }
      switch (k) {
        case 'Slash': e.preventDefault(); search.focus(); search.select(); return;
        case 'KeyF': frameSelection(); return;
        case 'Backspace': e.preventDefault(); if (model.up()) relayoutSoon(0).then(() => frameAll()); return;
        case 'Escape': if (model.selectedCount) model.select([]); else if (model.up()) relayoutSoon(0).then(() => frameAll()); return;
        case 'KeyP': decide({ choice: 'best' }); return;
        case 'KeyX': decide({ choice: 'reject' }); return;
        case 'KeyU': decide({ choice: null }); return;
        case 'KeyT': startTour(); return;
        case 'KeyG': toggleGraph(); return;
        case 'KeyM': $('.atlas-minimap').hidden = !$('.atlas-minimap').hidden; return;
        case 'KeyO': changeScope(model.scope); return;
        case 'KeyV': makeRenderer(nextMode()).catch(reportError); return;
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

/** Замер цены кадра (docs/ATLAS.md, раздел 8; как F0, а): 120 кадров облёта, каждый дожидается
 * видеокарты чтением пикселя. Итог — window.__atlasBench (его читает tools/atlas_bench.mjs). */
/** Сменить область: окно выбора; другая — Атлас заново с ней (вид, раскладка, цвет —
 * прежние; камера, фокус, выбор и отрезок времени принадлежали прежней области). */
async function changeScope(current) {
  const chosen = await chooseScope(current, { ask: prefs().askScope !== false });
  if (!chosen) return;
  savePrefs({ scope: chosen.scope, askScope: chosen.ask });
  if (chosen.scope === current) return;
  const q = new URLSearchParams(location.hash.split('?')[1] ?? '');
  for (const k of ['cam', 'focus', 'sel', 't', 'q']) q.delete(k);
  q.set('scope', chosen.scope);
  location.hash = `#/atlas?${q}`;
}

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
    if (renderer.kind === '3d') {
      const d = b.radius * 1.6;
      renderer.camera.position.set(b.centre[0] + Math.cos(a) * d, b.centre[1] + d * 0.25, b.centre[2] + Math.sin(a) * d);
      renderer.controls.target.set(...b.centre);
      renderer.controls.update();
    } else if (renderer.kind === 'graph') {
      // облёт по кругу на масштабе «всё видно»: худший случай — все кадры точками и миниатюрами
      renderer.view.x = b.centre[0] + Math.cos(a) * b.radius * 0.1;
      renderer.view.y = b.centre[1] + Math.sin(a) * b.radius * 0.1;
      renderer.view.scale = Math.min(renderer.width, renderer.height) / (2 * b.radius) * (1 + 3 * (k / frames));
    } else {
      renderer.view.x = Math.cos(a) * 10;
      renderer.view.y = Math.sin(a) * 10;
    }
    const t0 = performance.now();
    if (renderer.kind === '3d') {
      renderer.renderer.render(renderer.scene, renderer.camera);
      gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, px);
    } else if (renderer.kind === 'graph') {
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
