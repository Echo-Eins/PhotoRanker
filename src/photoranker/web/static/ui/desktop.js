import { ViewLifetime } from './lifetime.js';
// Мост к приложению на ПК (docs/DESKTOP.md, разделы 2 и 9): в окне приложения страница
// сервера получает команды диска — импорт карты и папки, раскладка, отмена. В браузере
// моста нет, и этих экранов нет.
import { api } from './api.js';
import { events, escapeHtml, go, reportError, setCrumbs, toast } from './shell.js';
import { icon } from './icons.js';

const tauri = window.__TAURI__;
export const inApp = Boolean(tauri?.core?.invoke);
const invoke = (cmd, args) => tauri.core.invoke(cmd, args);
const listen = (name, fn) => tauri.event.listen(name, (e) => fn(e.payload));

const MB = (b) => `${(b / 1e6).toFixed(b < 1e7 ? 1 : 0)} МБ`;
const GB = (b) => `${(b / 1e9).toFixed(1)} ГБ`;
const duration = (s) => (s == null ? '' : s < 90 ? `${Math.round(s)} с` : `${Math.round(s / 60)} мин`);

const MODES = [
  ['library', 'Библиотека + виды', 'оригиналы — один раз в «Оригиналы», виды — ссылками на них (место ≈ 0)'],
  ['copies', 'Копии', 'отобранное копируется: флешка, отдать клиенту'],
  ['symlinks', 'Ссылки-ярлыки', 'виды — символьными ссылками на исходные файлы'],
  ['xmp_only', 'Только XMP и отчёт', 'файлы не трогаются: рядом XMP для Lightroom, darktable, digiKam'],
  ['move', 'Перемещение', 'оригиналы переносятся в «Оригиналы» (в пределах диска), с журналом и отменой'],
];

/** Кнопки приложения в шапке и фоновые события: вставили карту, загрузка закончилась. */
export function installDesktop() {
  if (!inApp) return;
  const bar = document.querySelector('.rail-main');
  const link = Object.assign(document.createElement('a'), { className: 'rail-link', href: '#/import', title: 'Импорт с карты или папки' });
  link.dataset.screen = 'import';
  link.innerHTML = `${icon('upload')}<span class="rail-label">Импорт</span>`;
  link.setAttribute('aria-label', 'Импорт');
  bar.append(link);
  listen('card', (src) => {
    const el = toast(`Карта «${src.label}»: новых ${src.new} из ${src.files} (уже импортировано ${src.imported})`, 'info', 0);
    if (src.new > 0) {
      const b = Object.assign(document.createElement('button'), { type: 'button', className: 'btn primary', textContent: 'Импортировать' });
      b.onclick = () => { el.remove(); go(`#/import?path=${encodeURIComponent(src.path)}`); };
      el.querySelector('.text').after(b);
    }
  });
  listen('import-done', (r) => {
    if (r.error) toast(`Загрузка остановилась: ${r.error}`, 'error', 12000);
    else if (r.report) {
      const errs = r.report.errors?.length ?? 0;
      toast(`Загружено: кадров ${r.report.frames}, ${MB(r.report.uploaded_bytes)}${errs ? `, не принято файлов: ${errs}` : ''}`, errs ? 'warn' : 'ok', 9000);
    }
  });
}

// ---- импорт ------------------------------------------------------------------------------

export async function renderImport(view, params, scope = new ViewLifetime()) {
  setCrumbs([{ text: 'Библиотека', href: '#/' }, { text: 'Импорт' }]);
  const toolbar = document.querySelector('#toolbar');
  const pick = Object.assign(document.createElement('button'), { type: 'button', className: 'btn', textContent: 'Выбрать папку…' });
  toolbar.append(Object.assign(document.createElement('span'), { className: 'push' }), pick);
  view.innerHTML = `<div class="scroll"><div class="desk">
    <div class="screen-intro"><div class="eyebrow">НОВАЯ СЪЁМКА</div><h1>Импорт фотографий</h1><p>Выберите карту памяти или папку. Ход загрузки и доступные действия появятся здесь.</p></div>
    <section class="desk-progress" hidden></section>
    <h2>Источники</h2><div class="desk-sources"><p class="muted">Ищем карты и папки…</p></div></div></div>`;
  const box = view.querySelector('.desk-sources');
  const progressBox = view.querySelector('.desk-progress');
  const unlisten = { push: (off) => { scope.own(off); scope.check(); } };
  let destroyed = false;
  scope.own(() => { destroyed = true; });

  function sourceCard(s) {
    const date = new Date().toISOString().slice(0, 10);
    const name = s.kind === 'card' ? `${date} ${s.label}` : s.label;
    const el = document.createElement('form');
    el.className = 'desk-source';
    el.innerHTML = `
      <div class="grow"><div class="title">${s.kind === 'card' ? '💾 ' : '📁 '}${escapeHtml(s.label)}</div>
        <div class="muted">${escapeHtml(s.path)} · файлов ${s.files}, новых ${s.new}${s.imported ? `, уже импортировано ${s.imported}` : ''}</div></div>
      <label>Съёмка <input name="name" value="${escapeHtml(name)}" required></label>
      <label class="check"><input type="checkbox" name="all"> и уже импортированное</label>
      <button class="btn primary">Обработать на сервере</button>`;
    el.onsubmit = async (e) => {
      e.preventDefault();
      const f = new FormData(el);
      try {
        await invoke('import_start', { args: { path: s.path, shoot_name: f.get('name'), everything: Boolean(f.get('all')) } });
      } catch (err) { reportError(err); }
    };
    return el;
  }

  async function refreshSources(extra) {
    try {
      const list = await invoke('sources');
      if (extra && !list.some((s) => s.path === extra.path)) list.unshift(extra);
      if (destroyed) return;
      box.replaceChildren(...(list.length ? list.map(sourceCard) : [Object.assign(document.createElement('p'), { className: 'muted', textContent: 'Вставьте карту памяти или выберите папку.' })]));
    } catch (err) { reportError(err); }
  }

  function renderProgress(state) {
    if (destroyed) return;
    const p = state?.progress;
    progressBox.hidden = !state;
    if (!state) return;
    const pct = p && p.bytes_total ? Math.round((100 * p.bytes_sent) / p.bytes_total) : 0;
    const paused = state.paused || p?.phase === 'paused';
    progressBox.innerHTML = `
      <h2>Загрузка «${escapeHtml(state.shoot_name)}»</h2>
      <div class="progress big"><i style="width:${pct}%"></i></div>
      <p>${p ? `файлов ${p.hashed}/${p.files} прочитано · кадров на сервере ${p.objects_done}/${p.objects_total}
        · ${MB(p.bytes_sent)} из ${MB(p.bytes_total)}${p.bytes_present ? ` (ещё ${MB(p.bytes_present)} уже были на сервере)` : ''}
        · ${MB(p.speed_bps)}/с${p.eta_s != null ? ` · осталось ${duration(p.eta_s)}` : ''}` : 'начинаем…'}</p>
      ${p?.waiting ? `<p class="warn">${escapeHtml(p.waiting)}</p>` : ''}
      ${p?.errors?.length ? `<details><summary>не принято файлов: ${p.errors.length}</summary><ul>${p.errors.map((e) => `<li>${escapeHtml(e.client_path)}: ${escapeHtml(e.message)}</li>`).join('')}</ul></details>` : ''}
      <div class="buttons">
        <button type="button" class="btn" data-a="${paused ? 'resume' : 'pause'}">${paused ? 'Продолжить' : 'Пауза'}</button>
        <button type="button" class="btn" data-a="cancel">Отменить</button>
        ${p?.shoot_id ? `<a class="btn primary" href="#/s/${encodeURIComponent(p.shoot_id)}">Открыть съёмку</a>` : ''}
      </div>`;
    progressBox.querySelectorAll('[data-a]').forEach((b) => (b.onclick = () => invoke('import_control', { action: b.dataset.a }).catch(reportError)));
  }

  pick.onclick = async () => {
    const path = await invoke('pick_folder');
    if (path) refreshSources({ ...(await invoke('scan_source', { path })), kind: 'folder' });
  };
  unlisten.push(await listen('import', (p) => invoke('import_state').then((s) => !destroyed && renderProgress(s ?? { shoot_name: '', progress: p }))));
  unlisten.push(await listen('import-done', () => { renderProgress(null); refreshSources(); }));
  unlisten.push(await listen('card', () => refreshSources()));
  renderProgress(await invoke('import_state'));
  const preset = params?.get('path');
  await refreshSources(preset ? { ...(await invoke('scan_source', { path: preset })), kind: 'card' } : undefined);
  return {
    destroy: () => scope.dispose(),
    onKey() {},
  };
}

// ---- раскладка ---------------------------------------------------------------------------

export async function renderLayout(view, shootId, scope = new ViewLifetime()) {
  const { shoots } = await api.shoots();
  scope.check();
  const shoot = shoots.find((s) => s.id === shootId);
  if (!shoot) throw new Error('нет такой съёмки');
  setCrumbs([{ text: 'Библиотека', href: '#/' }, { text: shoot.name, href: `#/s/${encodeURIComponent(shootId)}` }, { text: 'Раскладка' }]);
  const settings = await invoke('settings');
  scope.check();
  // откуда импортировали на этом ПК; съёмка «по пути» на сервере этого компьютера — её папка
  const source = (await invoke('shoot_source', { shootId }).catch(() => null)) ?? shoot.root ?? '';
  scope.check();
  view.innerHTML = `<div class="scroll"><div class="desk">
    <div class="screen-intro"><div class="eyebrow">ФИНАЛЬНЫЙ ОТБОР</div><h1>Разложить по папкам</h1><p>Выберите способ сохранения и проверьте план перед выполнением.</p></div>
    <form class="desk-form">
      <label>Где лежат файлы съёмки на этом компьютере
        <span class="row"><input name="source" value="${escapeHtml(source ?? '')}" required><button type="button" class="btn" data-pick="source">…</button></span></label>
      <label>Куда разложить (в ней появится папка съёмки)
        <span class="row"><input name="target" value="${escapeHtml(settings.layout_target ?? '')}" required><button type="button" class="btn" data-pick="target">…</button></span></label>
      <fieldset><legend>Как</legend>${MODES.map(([v, t, d]) => `<label class="check"><input type="radio" name="mode" value="${v}" ${settings.layout_mode === v ? 'checked' : ''}> <b>${t}</b> — <span class="muted">${d}</span></label>`).join('')}</fieldset>
      <label>Названия цветных меток (как в вашем Lightroom)
        <select name="labels"><option value="en">Red, Yellow… (английский)</option><option value="ru" ${settings.labels === 'ru' ? 'selected' : ''}>Красный, Желтый… (русский)</option></select></label>
      <label class="check"><input type="checkbox" name="embed"> в копиях JPEG — XMP внутри файла (рейтинг видят Проводник и Dolphin)</label>
      <div class="buttons"><button class="btn primary">Показать план</button></div>
    </form>
    <section class="desk-plan" hidden></section>
    <section class="desk-history"></section></div></div>`;
  const form = view.querySelector('form');
  const planBox = view.querySelector('.desk-plan');
  const historyBox = view.querySelector('.desk-history');
  const unlisten = { push: (off) => { scope.own(off); scope.check(); } };
  let lastPlan = null;

  form.querySelectorAll('[data-pick]').forEach((b) => (b.onclick = async () => {
    const p = await invoke('pick_folder');
    if (p) form.elements[b.dataset.pick].value = p;
    if (b.dataset.pick === 'target') refreshHistory();
  }));

  async function refreshHistory() {
    const target = form.elements.target.value;
    if (!target) { historyBox.replaceChildren(); return; }
    try {
      const list = (await invoke('layout_list', { target })).filter((e) => e.shoot_id === shootId);
      historyBox.innerHTML = list.length
        ? `<h2>Раскладки этой съёмки здесь</h2><ul>${list.map((e) => `<li>${escapeHtml(e.at)} · ревизия ${e.revision} · ${escapeHtml(e.mode)}${e.complete ? '' : ' · <b class="warn">не закончена</b>'}</li>`).join('')}</ul>
           <div class="buttons"><button type="button" class="btn" data-undo="${escapeHtml(list[0].journal)}">Отменить раскладку</button></div>`
        : '';
      historyBox.querySelector('[data-undo]')?.addEventListener('click', async (ev) => {
        if (!confirm('Убрать всё, что раскладки создали в этой папке? Ваши изменения в файлах сохранятся.')) return;
        try {
          const r = await invoke('layout_undo', { path: ev.target.dataset.undo });
          toast(`Отменено: убрано ${r.removed}, возвращено ${r.restored}${r.kept_changed.length ? `, оставлено изменённое вами: ${r.kept_changed.length}` : ''}`, r.kept_changed.length ? 'warn' : 'ok', 9000);
          refreshHistory();
        } catch (err) { reportError(err); }
      });
    } catch { historyBox.replaceChildren(); }
  }

  async function makePlan() {
    const f = new FormData(form);
    await invoke('set_setting', { key: 'layout_target', value: f.get('target') });
    await invoke('set_setting', { key: 'layout_mode', value: f.get('mode') ?? 'library' });
    lastPlan = await invoke('layout_plan', { args: { shoot: shootId, target: f.get('target'), source: f.get('source'), mode: f.get('mode') ?? 'library', labels: f.get('labels'), embed_xmp: Boolean(f.get('embed')) } });
    const s = lastPlan.summary;
    planBox.hidden = false;
    planBox.innerHTML = `<h2>План: ${escapeHtml(s.root)}</h2>
      <p>папок ${s.folders} · ссылок ${s.links} · копий ${s.copies}${s.copy_bytes ? ` (${GB(s.copy_bytes)})` : ''} · ярлыков ${s.symlinks} · переносов ${s.moves} · XMP ${s.xmp}</p>
      ${s.warnings.map((w) => `<p class="warn">⚠ ${escapeHtml(w.text)}</p>`).join('')}
      <pre class="desk-tree">${escapeHtml(lastPlan.tree.join('\n'))}</pre>
      <div class="progress" hidden><i></i></div>
      <div class="buttons"><button type="button" class="btn primary" data-apply>Разложить</button></div>`;
    planBox.querySelector('[data-apply]').onclick = apply;
  }

  async function apply() {
    const bar = planBox.querySelector('.progress');
    bar.hidden = false;
    planBox.querySelector('[data-apply]').disabled = true;
    try {
      const r = await invoke('layout_apply', { planId: lastPlan.id });
      planBox.innerHTML = `<h2>Разложено: ${escapeHtml(r.root)}</h2>
        <p>создано ${r.created} · без изменений ${r.kept} · убрано лишнего ${r.removed}${r.renamed.length ? ` · переименовано (имя было занято): ${r.renamed.length}` : ''}</p>
        ${r.warnings.map((w) => `<p class="warn">⚠ ${escapeHtml(w)}</p>`).join('')}
        ${r.error ? `<p class="error">${escapeHtml(r.error)}</p>` : ''}
        <div class="buttons"><button type="button" class="btn" data-reveal>Открыть папку</button></div>`;
      planBox.querySelector('[data-reveal]').onclick = () => invoke('reveal', { path: r.root }).catch(reportError);
      refreshHistory();
    } catch (err) {
      reportError(err);
      planBox.querySelector('[data-apply]').disabled = false;
    }
  }

  form.onsubmit = (e) => { e.preventDefault(); makePlan().catch(reportError); };
  form.elements.target.addEventListener('change', refreshHistory);
  unlisten.push(await listen('layout', ({ done, total }) => {
    const i = planBox.querySelector('.progress i');
    if (i) i.style.width = `${Math.round((100 * done) / Math.max(total, 1))}%`;
  }));
  // решения изменились — раскладку можно обновить по разнице
  const off = events.on('revision', (d) => {
    if (d?.shoot_id === shootId && historyBox.querySelector('li')) toast('Решения изменились — «Показать план» и «Разложить» обновят раскладку по разнице', 'info', 8000);
  });
  if (!form.querySelector('[name=mode]:checked')) form.querySelector('[name=mode][value=library]').checked = true;
  refreshHistory();
  scope.own(off);
  return { destroy: () => scope.dispose(), onKey() {} };
}
