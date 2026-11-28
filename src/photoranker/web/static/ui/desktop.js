import { ViewLifetime } from './lifetime.js';
// Мост к приложению на ПК (docs/DESKTOP.md, разделы 2 и 9): в окне приложения страница
// сервера получает команды диска — импорт карты и папки, раскладка, отмена. В браузере
// моста нет, и этих экранов нет.
import { api } from './api.js';
import { formatNumber } from './core.js';
import { lang, t } from './i18n.js';
import { events, escapeHtml, go, reportError, setCrumbs, toast } from './shell.js';
import { icon } from './icons.js';

const tauri = window.__TAURI__;
export const inApp = Boolean(tauri?.core?.invoke);
const invoke = (cmd, args) => tauri.core.invoke(cmd, args);
const listen = (name, fn) => tauri.event.listen(name, (e) => fn(e.payload));

const MB = (b) => `${formatNumber(b / 1e6, b < 1e7 ? 1 : 0)} ${t('МБ')}`;
const GB = (b) => `${formatNumber(b / 1e9, 1)} ${t('ГБ')}`;
const duration = (s) => (s == null ? '' : s < 90 ? t('{n} с', { n: Math.round(s) }) : t('{n} мин', { n: Math.round(s / 60) }));

const MODES = [
  ['library', t('Библиотека + виды'), t('оригиналы — один раз в «Оригиналы», виды — ссылками на них (место ≈ 0)')],
  ['copies', t('Копии'), t('отобранное копируется: флешка, отдать клиенту')],
  ['symlinks', t('Ссылки-ярлыки'), t('виды — символьными ссылками на исходные файлы')],
  ['xmp_only', t('Только XMP и отчёт'), t('файлы не трогаются: рядом XMP для Lightroom, darktable, digiKam')],
  ['move', t('Перемещение'), t('оригиналы переносятся в «Оригиналы» (в пределах диска), с журналом и отменой')],
];

/** Кнопки приложения в шапке и фоновые события: вставили карту, загрузка закончилась. */
export function installDesktop() {
  if (!inApp) return;
  // язык страницы — приложению: значок, уведомления, ошибки команд, стартовая страница
  // (смена языка перезагружает страницу, хватает запуска; старое приложение «lang» не знает)
  invoke('set_setting', { key: 'lang', value: lang }).catch(() => {});
  const bar = document.querySelector('.rail-main');
  const link = Object.assign(document.createElement('a'), { className: 'rail-link', href: '#/import', title: t('Импорт с карты или папки') });
  link.dataset.screen = 'import';
  link.innerHTML = `${icon('upload')}<span class="rail-label">${t('Импорт')}</span>`;
  link.setAttribute('aria-label', t('Импорт'));
  bar.append(link);
  listen('card', (src) => {
    const el = toast(t('Карта «{label}»: новых {new} из {files} (уже импортировано {imported})', { label: src.label, new: src.new, files: src.files, imported: src.imported }), 'info', 0);
    if (src.new > 0) {
      const b = Object.assign(document.createElement('button'), { type: 'button', className: 'btn primary', textContent: t('Импортировать') });
      b.onclick = () => { el.remove(); go(`#/import?path=${encodeURIComponent(src.path)}`); };
      el.querySelector('.text').after(b);
    }
  });
  listen('import-done', (r) => {
    if (r.error) toast(t('Загрузка остановилась: {error}', { error: r.error }), 'error');
    else if (r.report) {
      const errs = r.report.errors?.length ?? 0;
      const done = t('Загружено: кадров {frames}, {size}', { frames: r.report.frames, size: MB(r.report.uploaded_bytes) });
      toast(`${done}${errs ? t(', не принято файлов: {n}', { n: errs }) : ''}`, errs ? 'warn' : 'ok', 9000);
    }
  });
}

// ---- импорт ------------------------------------------------------------------------------

export async function renderImport(view, params, scope = new ViewLifetime()) {
  setCrumbs([{ text: t('Библиотека'), href: '#/' }, { text: t('Импорт') }]);
  const toolbar = document.querySelector('#toolbar');
  const pick = Object.assign(document.createElement('button'), { type: 'button', className: 'btn', textContent: t('Выбрать папку…') });
  toolbar.append(Object.assign(document.createElement('span'), { className: 'push' }), pick);
  view.innerHTML = `<div class="scroll"><div class="desk">
    <div class="screen-intro"><div class="eyebrow">${t('НОВАЯ СЪЁМКА')}</div><h1>${t('Импорт фотографий')}</h1><p>${t('Выберите карту памяти или папку. Ход загрузки и доступные действия появятся здесь.')}</p></div>
    <section class="desk-progress" hidden></section>
    <h2>${t('Источники')}</h2><div class="desk-sources"><p class="muted">${t('Ищем карты и папки…')}</p></div></div></div>`;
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
        <div class="muted">${escapeHtml(s.path)} · ${t('файлов {files}, новых {new}', { files: s.files, new: s.new })}${s.imported ? t(', уже импортировано {n}', { n: s.imported }) : ''}</div></div>
      <label>${t('Съёмка')} <input name="name" value="${escapeHtml(name)}" required></label>
      <label class="check"><input type="checkbox" name="all"> ${t('и уже импортированное')}</label>
      <button class="btn primary">${t('Обработать на сервере')}</button>`;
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
      box.replaceChildren(...(list.length ? list.map(sourceCard) : [Object.assign(document.createElement('p'), { className: 'muted', textContent: t('Вставьте карту памяти или выберите папку.') })]));
    } catch (err) { reportError(err); }
  }

  function renderProgress(state) {
    if (destroyed) return;
    const p = state?.progress;
    progressBox.hidden = !state;
    if (!state) return;
    const pct = p && p.bytes_total ? Math.round((100 * p.bytes_sent) / p.bytes_total) : 0;
    const paused = state.paused || p?.phase === 'paused';
    const line = p ? [
      t('файлов {done}/{total} прочитано', { done: p.hashed, total: p.files }),
      t('кадров на сервере {done}/{total}', { done: p.objects_done, total: p.objects_total }),
      `${t('{n} из {total}', { n: MB(p.bytes_sent), total: MB(p.bytes_total) })}${p.bytes_present ? ` ${t('(ещё {size} уже были на сервере)', { size: MB(p.bytes_present) })}` : ''}`,
      t('{speed}/с', { speed: MB(p.speed_bps) }),
      p.eta_s != null ? t('осталось {time}', { time: duration(p.eta_s) }) : '',
    ].filter(Boolean).join(' · ') : t('начинаем…');
    progressBox.innerHTML = `
      <h2>${t('Загрузка «{name}»', { name: escapeHtml(state.shoot_name) })}</h2>
      <div class="progress big"><i style="width:${pct}%"></i></div>
      <p>${line}</p>
      ${p?.waiting ? `<p class="warn">${escapeHtml(p.waiting)}</p>` : ''}
      ${p?.errors?.length ? `<details><summary>${t('не принято файлов: {n}', { n: p.errors.length })}</summary><ul>${p.errors.map((e) => `<li>${escapeHtml(e.client_path)}: ${escapeHtml(e.message)}</li>`).join('')}</ul></details>` : ''}
      <div class="buttons">
        <button type="button" class="btn" data-a="${paused ? 'resume' : 'pause'}">${paused ? t('Продолжить') : t('Пауза')}</button>
        <button type="button" class="btn" data-a="cancel">${t('Отмена')}</button>
        ${p?.shoot_id ? `<a class="btn primary" href="#/s/${encodeURIComponent(p.shoot_id)}">${t('Открыть съёмку')}</a>` : ''}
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
  if (!shoot) throw new Error(t('нет такой съёмки'));
  setCrumbs([{ text: t('Библиотека'), href: '#/' }, { text: shoot.name, href: `#/s/${encodeURIComponent(shootId)}` }, { text: t('Раскладка') }]);
  const settings = await invoke('settings');
  scope.check();
  // откуда импортировали на этом ПК; съёмка «по пути» на сервере этого компьютера — её папка
  const source = (await invoke('shoot_source', { shootId }).catch(() => null)) ?? shoot.root ?? '';
  scope.check();
  view.innerHTML = `<div class="scroll"><div class="desk">
    <div class="screen-intro"><div class="eyebrow">${t('ФИНАЛЬНЫЙ ОТБОР')}</div><h1>${t('Разложить по папкам')}</h1><p>${t('Выберите способ сохранения и проверьте план перед выполнением.')}</p></div>
    <form class="desk-form">
      <label>${t('Где лежат файлы съёмки на этом компьютере')}
        <span class="row"><input name="source" value="${escapeHtml(source ?? '')}" required><button type="button" class="btn" data-pick="source">…</button></span></label>
      <label>${t('Куда разложить (в ней появится папка съёмки)')}
        <span class="row"><input name="target" value="${escapeHtml(settings.layout_target ?? '')}" required><button type="button" class="btn" data-pick="target">…</button></span></label>
      <fieldset><legend>${t('Как')}</legend>${MODES.map(([v, title, d]) => `<label class="check"><input type="radio" name="mode" value="${v}" ${settings.layout_mode === v ? 'checked' : ''}> <b>${title}</b> — <span class="muted">${d}</span></label>`).join('')}</fieldset>
      <label>${t('Названия цветных меток (как в вашем Lightroom)')}
        <select name="labels"><option value="en">${t('Red, Yellow… (английский)')}</option><option value="ru" ${settings.labels === 'ru' ? 'selected' : ''}>${t('Красный, Желтый… (русский)')}</option></select></label>
      <label class="check"><input type="checkbox" name="embed"> ${t('в копиях JPEG — XMP внутри файла (рейтинг видят Проводник и Dolphin)')}</label>
      <div class="buttons"><button class="btn primary">${t('Показать план')}</button></div>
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
        ? `<h2>${t('Раскладки этой съёмки здесь')}</h2><ul>${list.map((e) => `<li>${escapeHtml(e.at)} · ${t('ревизия {n}', { n: e.revision })} · ${escapeHtml(e.mode)}${e.complete ? '' : ` · <b class="warn">${t('не закончена')}</b>`}</li>`).join('')}</ul>
           <div class="buttons"><button type="button" class="btn" data-undo="${escapeHtml(list[0].journal)}">${t('Отменить раскладку')}</button></div>`
        : '';
      historyBox.querySelector('[data-undo]')?.addEventListener('click', async (ev) => {
        if (!confirm(t('Убрать всё, что раскладки создали в этой папке? Ваши изменения в файлах сохранятся.'))) return;
        try {
          const r = await invoke('layout_undo', { path: ev.target.dataset.undo });
          const kept = r.kept_changed.length ? t(', оставлено изменённое вами: {n}', { n: r.kept_changed.length }) : '';
          toast(`${t('Отменено: убрано {removed}, возвращено {restored}', { removed: r.removed, restored: r.restored })}${kept}`, r.kept_changed.length ? 'warn' : 'ok', 9000);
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
    const counts = [
      t('папок {n}', { n: s.folders }), t('ссылок {n}', { n: s.links }),
      `${t('копий {n}', { n: s.copies })}${s.copy_bytes ? ` (${GB(s.copy_bytes)})` : ''}`,
      t('ярлыков {n}', { n: s.symlinks }), t('переносов {n}', { n: s.moves }), `XMP ${s.xmp}`,
    ].join(' · ');
    planBox.innerHTML = `<h2>${t('План: {root}', { root: escapeHtml(s.root) })}</h2>
      <p>${counts}</p>
      ${s.warnings.map((w) => `<p class="warn">⚠ ${escapeHtml(w.text)}</p>`).join('')}
      <pre class="desk-tree">${escapeHtml(lastPlan.tree.join('\n'))}</pre>
      <div class="progress" hidden><i></i></div>
      <div class="buttons"><button type="button" class="btn primary" data-apply>${t('Разложить')}</button></div>`;
    planBox.querySelector('[data-apply]').onclick = apply;
  }

  async function apply() {
    const bar = planBox.querySelector('.progress');
    bar.hidden = false;
    planBox.querySelector('[data-apply]').disabled = true;
    try {
      const r = await invoke('layout_apply', { planId: lastPlan.id });
      const done = [
        t('создано {n}', { n: r.created }), t('без изменений {n}', { n: r.kept }), t('убрано лишнего {n}', { n: r.removed }),
        r.renamed.length ? t('переименовано (имя было занято): {n}', { n: r.renamed.length }) : '',
      ].filter(Boolean).join(' · ');
      planBox.innerHTML = `<h2>${t('Разложено: {root}', { root: escapeHtml(r.root) })}</h2>
        <p>${done}</p>
        ${r.warnings.map((w) => `<p class="warn">⚠ ${escapeHtml(w)}</p>`).join('')}
        ${r.error ? `<p class="error">${escapeHtml(r.error)}</p>` : ''}
        <div class="buttons"><button type="button" class="btn" data-reveal>${t('Открыть папку')}</button></div>`;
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
    if (d?.shoot_id === shootId && historyBox.querySelector('li')) toast(t('Решения изменились — «Показать план» и «Разложить» обновят раскладку по разнице'), 'info', 8000);
  });
  if (!form.querySelector('[name=mode]:checked')) form.querySelector('[name=mode][value=library]').checked = true;
  refreshHistory();
  scope.own(off);
  return { destroy: () => scope.dispose(), onKey() {} };
}
