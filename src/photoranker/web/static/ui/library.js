// Библиотека: съёмки, импорт папки, запуск анализа.
import { ViewLifetime } from './lifetime.js';
import { api } from './api.js';
import { showViewed } from './viewed.js';
import { icon } from './icons.js';
import { assessmentNote, formatDate, plural } from './core.js';
import { attachFolderPicker, cleanPath, examplePath, isFullPath } from './folders.js';
import { locale, num, pluralWord, t } from './i18n.js';
import { escapeHtml, jobs, openDialog, prefs, reportError, routes, setCrumbs, toast } from './shell.js';
import { cardTools, demoDialog, rotateCover } from './collection.js';
import { maybeWelcome } from './guide.js';

export async function renderLibrary(view, scope = new ViewLifetime()) {
  setCrumbs([{ text: t('Библиотека') }]);
  const toolbar = document.querySelector('#toolbar');
  const env = document.createElement('div');
  env.className = 'env push';
  const add = Object.assign(document.createElement('button'), { type: 'button', className: 'btn primary', textContent: t('Импортировать папку') });
  add.innerHTML = `${icon('plus')}<span>${t('Импортировать папку')}</span>`;
  add.onclick = () => importDialog();
  const demo = Object.assign(document.createElement('button'), { type: 'button', className: 'btn demo-link', textContent: t('Демосъёмка'), hidden: true });
  demo.onclick = demoDialog;
  toolbar.append(env, demo, add);

  const scroll = document.createElement('div');
  scroll.className = 'scroll library-scroll';
  const intro = document.createElement('div');
  intro.className = 'library-intro';
  intro.innerHTML = `<h1>${t('Библиотека')}</h1><div class="library-summary" aria-label="${t('Сводка библиотеки')}"></div>`;
  const resume = Object.assign(document.createElement('div'), { className: 'library-resume', hidden: true });
  const controls = Object.assign(document.createElement('div'), { className: 'library-controls' });
  controls.innerHTML = `<label class="search-field">${icon('search')}<input type="search" placeholder="${t('Найти съёмку…')}" aria-label="${t('Найти съёмку')}"></label>
    <div class="seg" role="group" aria-label="${t('Состояние отбора')}"><button type="button" data-filter="all" aria-pressed="true">${t('Все съёмки')}</button><button type="button" data-filter="open" aria-pressed="false">${t('В работе')}</button><button type="button" data-filter="done" aria-pressed="false">${t('Отобраны')}</button><button type="button" data-filter="archived" aria-pressed="false">${t('Архив')}</button></div>
    <select class="sort-select" aria-label="${t('Порядок съёмок')}"><option value="recent">${t('Недавние съёмки')}</option><option value="name">${t('По названию')}</option><option value="photos">${t('По числу кадров')}</option></select>`;
  const list = document.createElement('div');
  list.className = 'library';
  list.innerHTML = `<div class="loading-skeleton" style="grid-column:1/-1" role="status" aria-label="${t('Загрузка съёмок')}"><i></i><i></i><i></i></div>`;
  intro.append(toolbar);
  scope.own(() => { if (toolbar.parentElement === intro) document.querySelector('#view').before(toolbar); });
  scroll.append(intro, resume, controls, list);
  view.append(scroll);

  let destroyed = false;
  let envInfo = null;
  let shoots = [], filter = 'all';
  let sequence = 0;
  const search = controls.querySelector('input');
  const sort = controls.querySelector('select');
  const filters = /** @type {NodeListOf<HTMLButtonElement>} */ (controls.querySelectorAll('[data-filter]'));
  sort.value = prefs.get('librarySort') ?? 'recent';
  function draw() {
    if (!envInfo) return;
    const q = search.value.trim().toLocaleLowerCase(locale);
    const selected = shoots.filter((s) => (!q || s.name.toLocaleLowerCase(locale).includes(q))
      && Boolean(s.archived) === (filter === 'archived')
      && (filter === 'archived' || filter === 'all' || (filter === 'done') === (s.photos > 0 && s.picks + s.rejects >= s.photos)));
    selected.sort(sort.value === 'name' ? (a, b) => a.name.localeCompare(b.name, locale)
      : sort.value === 'photos' ? (a, b) => b.photos - a.photos
        : (a, b) => (b.last ?? '').localeCompare(a.last ?? ''));
    selected.sort((a, b) => Number(!!b.pinned) - Number(!!a.pinned));
    filters.forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.filter === filter)));
    resume.hidden = filter === 'archived' || !resume.querySelector('a');
    if (filter === 'archived' && !q && !selected.length) {
      list.innerHTML = `<div class="empty library-empty">${icon('archive')}<h2>${t('Архив пуст')}</h2><p>${t('Архив скрывает съёмку из общего списка. Её можно вернуть в любой момент.')}</p></div>`;
    } else if (shoots.length && !selected.length) {
      list.innerHTML = `<div class="empty" style="grid-column:1/-1">${icon('search')}<h2>${t('Ничего не нашлось')}</h2><p>${t('Попробуйте другое название или снимите фильтр.')}</p><button class="btn" type="button" data-clear>${t('Сбросить фильтры')}</button></div>`;
      list.querySelector('[data-clear]').addEventListener('click', () => { search.value = ''; filter = 'all'; draw(); search.focus(); });
    } else renderShoots(list, selected, envInfo, refresh);
  }
  search.oninput = draw;
  sort.onchange = () => { prefs.set('librarySort', sort.value); draw(); };
  filters.forEach((b) => { b.onclick = () => { filter = b.dataset.filter; draw(); }; });

  async function refresh() {
    const request = ++sequence;
    try {
      const [data, e] = await Promise.all([api.shoots(), envInfo ? Promise.resolve(envInfo) : api.env()]);
      if (destroyed || request !== sequence) return;
      envInfo = e;
      demo.hidden = !e.capabilities.path_import;
      shoots = data.shoots;
      add.hidden = !e.capabilities.path_import;
      renderEnv(env, e);
      const total = shoots.reduce((n, s) => n + s.photos, 0), picked = shoots.reduce((n, s) => n + s.picks, 0);
      const summary = [
        [shoots.length, pluralWord(shoots.length, 'съёмка', 'съёмки', 'съёмок')],
        [total, pluralWord(total, 'фотография', 'фотографии', 'фотографий')],
        [picked, t('оставлено')],
      ];
      intro.querySelector('.library-summary').innerHTML = summary.map(([n, label]) => `<div><b>${num(n)}</b><span>${label}</span></div>`).join('');
      const last = (prefs.get('recentViews') ?? []).find((x) => shoots.some((s) => s.id === x.id && !s.archived));
      if (!last) resume.replaceChildren();
      resume.hidden = !last;
      if (last) {
        const shot = shoots.find((s) => s.id === last.id);
        const remaining = Math.max(0, shot.photos - shot.picks - shot.rejects);
        const left = remaining ? t('{n} без решения', { n: plural(remaining, 'кадр', 'кадра', 'кадров') }) : t('Отбор завершён');
        const destination = last.review && last.path ? routes.review(last.id, last.path) : last.path ? routes.photo(last.id, last.path) : routes.shoot(last.id);
        resume.innerHTML = `${shot.cover ? `<img alt="" src="${api.previewUrl(shot.cover, 320)}">` : icon('clock')}<div class="resume-text"><strong>${escapeHtml(shot.name)}</strong><p>${left} · ${t('продолжить с прежнего места')}</p></div><a class="btn quiet" href="${destination}">${t('Продолжить')} ${icon('arrow')}</a>`;
      }
      controls.hidden = !shoots.length;
      draw();
    } catch (err) {
      if (destroyed || request !== sequence) return;
      list.innerHTML = `<div class="empty" style="grid-column:1/-1">${icon('server')}<h2>${t('Библиотека недоступна')}</h2><p>${escapeHtml(err.message)}</p><button type="button" class="btn" data-retry>${t('Попробовать снова')}</button></div>`;
      list.querySelector('[data-retry]').addEventListener('click', refresh);
    }
  }

  // ход анализа — на карточке сразу по событию задания; сводка съёмок (готовые кадры,
  // решения) — реже: её сборка на 20 000 кадров не бесплатна
  const unsubscribe = jobs.onFinished(() => refresh());
  const unprogress = jobs.onUpdate((list) => showProgress(list));
  const timer = setInterval(() => {
    if (jobs.list().some((j) => j.state === 'running')) refresh();
  }, 10000);
  scope.own(() => {
      destroyed = true;
      unsubscribe();
      unprogress();
      clearInterval(timer);
  });
  await refresh();
  return {
    destroy: () => scope.dispose(),
    onKey(e) { if (e.key === '/' && !e.ctrlKey && !e.metaKey) { e.preventDefault(); search.focus(); } },
  };
}

function renderEnv(box, env) {
  box.replaceChildren();
  const pill = (on, text, title) => Object.assign(document.createElement('span'), {
    className: `pill ${on ? 'on' : 'off'}`, textContent: text, title,
  });
  const warnings = (env.warnings ?? []).join('\n');
  box.append(
    pill(env.models.available, env.models.available ? t('модели объектов') : t('нет моделей объектов'), env.models.available ? t('Детекция, поза, объекты и цели фокуса доступны. Исполнитель проверяется при запуске анализа.') : warnings),
    pill(env.models.faces, env.models.faces ? t('модели лиц') : t('нет моделей лиц'), env.models.faces ? t('лица, глаза и пробы лиц считаются') : warnings),
  );
}

function renderShoots(list, shoots, env, refresh) {
  if (!shoots.length) {
    list.innerHTML = `
      <div class="empty" style="grid-column: 1 / -1">
        ${icon('image')}
        <h2>${t('Съёмок пока нет')}</h2>
        ${env.capabilities.path_import ? `<p>${t('Импортируйте папку с фотографиями: оригиналы только читаются, ничего не переносится и не меняется. Затем запустите анализ — и отбирайте.')}</p>
        <p><button type="button" class="btn primary" id="empty-import">${t('Импортировать папку')}</button> <a class="btn" href="#/guide">${t('Как это работает')}</a></p>`
        : `<p>${t('Загрузите фотографии через приложение PhotoRanker на ПК. Съёмки появятся в этой библиотеке.')}</p><p><a class="btn" href="#/guide">${t('Как это работает')}</a></p>`}
      </div>`;
    maybeWelcome(true, env.capabilities.path_import); // первый запуск: знакомство окном
    const emptyImport = list.querySelector('#empty-import');
    if (emptyImport) emptyImport.onclick = () => importDialog();
    return;
  }
  // карточки на месте (обложка не перезагружается, фокус клавиатуры не теряется)
  const have = new Map([...list.querySelectorAll('.shoot-card')].map((c) => [c.dataset.shoot, c]));
  const cards = shoots.map((s) => {
    const fresh = shootCard(s, env);
    cardTools(fresh, s, refresh);
    const old = have.get(s.id);
    if (old && old.dataset.cover === fresh.dataset.cover && old.dataset.samples === fresh.dataset.samples) {
      old.querySelector('.card-tools').replaceWith(fresh.querySelector('.card-tools'));
      old.querySelector('.body').replaceWith(fresh.querySelector('.body'));
      old.querySelector('.cover-tag').textContent = fresh.querySelector('.cover-tag').textContent;
      old.summary = fresh.summary;
      return old;
    }
    return fresh;
  });
  list.replaceChildren(...cards);
  showProgress(jobs.list());
}

/** Ход идущего анализа на карточке его съёмки: доля посчитанного и этап — из задания. */
function showProgress(list) {
  for (const card of document.querySelectorAll('.library .shoot-card')) {
    const s = card.summary;
    if (!s) continue;
    const job = list.find((j) => j.kind === 'analyze' && j.shoot_id === s.id && (j.state === 'running' || j.state === 'queued'));
    const bar = /** @type {HTMLDivElement} */ (card.querySelector('.bar'));
    const stage = /** @type {HTMLDivElement} */ (card.querySelector('.phase'));
    if (!bar || !stage) continue;
    bar.hidden = !job && s.done >= s.photos;
    if (job?.state === 'running' && job.total) {
      const pct = Math.min(100, (100 * job.done) / job.total);
      bar.querySelector('i').style.width = `${pct.toFixed(1)}%`;
      bar.querySelector('.num').textContent = `${Math.round(pct)}%`; // как в шапке
      bar.title = t('посчитано {done} из {total} результатов (кадры × стадии)', { done: job.done, total: job.total });
      // сообщение задания приходит с сервера уже на языке страницы: «анализ» — без этапа
      stage.textContent = job.message && job.message !== t('анализ') ? job.message : t('анализ идёт');
      stage.hidden = false;
    } else {
      bar.querySelector('i').style.width = `${s.pct}%`;
      bar.querySelector('.num').textContent = `${s.done}/${s.photos}`;
      bar.title = t('кадры, у которых посчитано всё');
      stage.textContent = job?.state === 'queued' ? t('анализ в очереди') : s.note;
      stage.hidden = !stage.textContent;
    }
  }
}

function shootCard(s, env) {
  const card = document.createElement('article');
  card.className = 'shoot-card';
  card.dataset.shoot = s.id;
  card.dataset.cover = s.cover ?? '';
  card.dataset.samples = JSON.stringify(s.samples);
  const analyzed = s.analyzed.focus ?? 0;
  const basic = s.analyzed.sharpness_map ?? 0;
  const full = env.models.focus;
  const done = full ? analyzed : basic;
  const pct = s.photos ? Math.round((100 * done) / s.photos) : 0;
  const running = jobs.list().find((j) => j.kind === 'analyze' && j.shoot_id === s.id && (j.state === 'running' || j.state === 'queued'));
  const dates = s.first ? (formatDate(s.first) === formatDate(s.last) ? formatDate(s.first) : `${formatDate(s.first)} — ${formatDate(s.last)}`) : t('без даты');
  const undecided = s.photos - s.picks - s.rejects;
  const recent = (prefs.get('recentViews') ?? []).find((x) => x.id === s.id);
  const state = running ? t('Обработка') : s.photos && !undecided ? t('Отбор завершён') : done < s.photos || s.assessment === 'analysis' ? t('Готова к анализу') : t('Готова к отбору');
  card.innerHTML = `
    <button type="button" class="cover" aria-label="${t('Открыть {name}', { name: escapeHtml(s.name) })}">
      ${s.cover ? `<img src="${api.previewUrl(s.cover, 640)}" alt="" loading="lazy" decoding="async">` : icon('image')}
      <span class="cover-tag">${state}</span><span class="cover-open">${icon('arrow')}</span></button>
    <div class="body">
      <h3 title="${escapeHtml(s.root || s.name)}"><a href="${routes.shoot(s.id)}">${escapeHtml(s.name)}</a></h3>
      <div class="meta"><span>${plural(s.photos, 'кадр', 'кадра', 'кадров')}</span><span>${dates}</span></div>
      ${placeLine(s)}
      <div class="decision-meter" role="progressbar" aria-label="${t('Принято решений')}" aria-valuenow="${s.picks + s.rejects}" aria-valuemax="${s.photos || 1}">
        <i style="width:${100 * s.picks / (s.photos || 1)}%"></i><i style="width:${100 * s.rejects / (s.photos || 1)}%"></i></div>
      <div class="bar" title="${t('кадры, у которых посчитано всё')}"><span>${t('анализ')}</span><span class="progress"><i style="width:${pct}%"></i></span><span class="num">${done}/${s.photos}</span></div>
      <div class="phase muted" aria-live="polite" hidden></div>
      <div class="counts">
        <span class="view-count" title="${t('Открыто на этом устройстве')}" hidden>${icon('eye')}<b></b></span>
        <span class="pick" title="${t('оставлено')}">${icon('check')} ${s.picks}</span>
        <span class="reject" title="${t('отклонено')}">${icon('close')} ${s.rejects}</span>
        <span class="muted" title="${t('без решения')}">${t('{n} без решения', { n: undecided })}</span>
        ${s.rated ? `<span class="muted" title="${t('со звёздами')}">★ ${s.rated}</span>` : ''}
        ${s.errors ? `<span class="warn" title="${t('ошибки анализа')}">⚠ ${s.errors}</span>` : ''}
      </div>
      <div class="actions"></div>
    </div>`;
  showViewed(card.querySelector('.view-count'), s.id, s.photos);
  card.summary = { id: s.id, done, pct, photos: s.photos, note: assessmentNote(s.assessment) };
  rotateCover(card.querySelector('.cover'), s);
  card.querySelector('.cover').onclick = () => { location.hash = routes.shoot(s.id); };
  const actions = card.querySelector('.actions');
  const open = Object.assign(document.createElement('a'), { className: 'btn primary', href: routes.shoot(s.id), textContent: t('Отбирать') });
  if (recent?.path) { open.href = recent.review ? routes.review(s.id, recent.path) : routes.photo(s.id, recent.path); open.textContent = t('Продолжить'); }
  open.style.textDecoration = 'none';
  actions.append(open);
  const missing = card.querySelector('[data-unavailable]');
  if (missing) missing.addEventListener('click', () => unavailableDialog(s).catch(reportError));
  if (s.root && s.kind === 'path' && (!s.rootExists || s.unavailable)) {
    const move = Object.assign(document.createElement('button'), { type: 'button', className: 'btn', textContent: t('Указать новое расположение') });
    move.onclick = () => relocateDialog(s);
    actions.append(move);
  }
  if (running) {
    const stop = Object.assign(document.createElement('button'), { type: 'button', className: 'btn', textContent: running.state === 'queued' ? t('В очереди — отменить') : t('Остановить анализ') });
    stop.onclick = () => api.cancelJob(running.id).then(() => jobs.poll()).catch(reportError);
    actions.append(stop);
  } else {
    const label = s.errors ? t('Повторить ошибки') : done === 0 ? t('Анализировать') : done < s.photos ? t('Продолжить анализ') : s.assessment === 'analysis' ? t('Обновить анализ') : t('Проверить новые');
    const go = Object.assign(document.createElement('button'), { type: 'button', className: 'btn', textContent: label });
    go.title = s.errors ? t('повторить неудачные этапы и посчитать недостающее; успешные результаты берутся из кэша')
      : s.assessment === 'analysis' ? t('новая версия анализа: посчитать изменившиеся стадии; остальное берётся из кэша')
        : done >= s.photos ? t('посчитать только недостающее (например, после импорта новых файлов)') : t('посчитанное берётся из кэша');
    go.onclick = async () => {
      try {
        const { job } = await api.analyze(s.id);
        await jobs.track(job);
        toast(t('Анализ «{name}» запущен', { name: s.name }), 'info', 3000);
      } catch (e) {
        reportError(e);
      }
    };
    actions.append(go);
  }
  return card;
}

/** Где лежат файлы съёмки: папка этого компьютера или загрузка с устройств (папку сервера
 * устройствам сети не показывают — root приходит пустым). */
function placeLine(s) {
  if (s.kind === 'upload') return `<div class="meta"><span class="faint">${t('загружена с устройств')}</span></div>`;
  if (!s.root) return `<div class="meta"><span class="faint">${t('папка на компьютере сервера')}</span></div>`;
  return `<div class="meta source-line" title="${escapeHtml(s.root)}"><span class="faint">${escapeHtml(shortPath(s.root))}</span>
        ${s.unavailable ? `<button type="button" class="btn quiet warn" data-unavailable>${t('Недоступных кадров: {n}', { n: s.unavailable })}</button>` : ''}
        ${s.rootExists ? '' : `<span class="warn">${t('папка не найдена')}</span>`}</div>`;
}

async function unavailableDialog(shoot) {
  const form = openDialog(`<h2>${t('Недоступных кадров: {n}', { n: shoot.unavailable })}</h2>
    <ul class="export-files"></ul><div class="buttons"><button type="button" data-more class="btn">${t('Показать ещё')}</button>
    <button class="btn" value="cancel">${t('Закрыть')}</button></div>`, () => true);
  const list = form.querySelector('ul');
  const more = form.querySelector('[data-more]');
  let offset = 0;
  async function load() {
    more.disabled = true;
    try {
      const page = await api.unavailable(shoot.id, offset);
      for (const path of page.paths) {
        const li = document.createElement('li');
        li.textContent = path;
        list.append(li);
      }
      offset += page.paths.length;
      more.hidden = !page.more;
    } finally { more.disabled = false; }
  }
  more.onclick = () => load().catch(reportError);
  await load();
}

function relocateDialog(shoot) {
  const form = openDialog(`<h2>${t('Указать новое расположение')}</h2>
    <label class="field">${t('Папка с фотографиями')}<input name="folder" required></label>
    <button class="btn" type="button" data-browse>${t('Обзор…')}</button><div class="folder-browser" hidden></div>
    <div class="buttons"><button class="btn" value="cancel" formnovalidate>${t('Отмена')}</button>
    <button class="btn primary" value="move">${t('Проверить оригиналы')}</button></div>`, async (data) => {
    const { job } = await api.relocate(shoot.id, cleanPath(data.get('folder')));
    await jobs.track(job);
    return true;
  });
  attachFolderPicker(form.elements.folder, form.querySelector('[data-browse]'), form.querySelector('.folder-browser'), { purpose: 'import' });
}

function shortPath(p) {
  const parts = p.split('/');
  return parts.length > 4 ? `…/${parts.slice(-3).join('/')}` : p;
}

export function importDialog() {
  const form = openDialog(`
    <div class="dialog-eyebrow">${t('НОВАЯ СЪЁМКА')}</div><h2>${t('Импорт папки')}</h2>
    <p class="muted" style="margin:0">${t('Папка на этом компьютере. Оригиналы только читаются; вложенные папки — тоже часть съёмки. Повторный импорт той же папки добавит новые файлы.')}</p>
    <div class="field"><label for="import-folder">${t('Папка с фотографиями')}</label>
      <div class="path-row"><input id="import-folder" name="folder" type="text" required placeholder="${escapeHtml(examplePath(t('2026-10-07 свадьба')))}" autocomplete="off" spellcheck="false">
        <button type="button" class="btn" data-browse aria-expanded="false">${icon('folder')}<span>${t('Обзор…')}</span></button></div></div>
    <div class="folder-browser" hidden></div>
    <label class="field"><span>${t('Название съёмки (по умолчанию — имя папки)')}</span>
      <input name="name" type="text" autocomplete="off"></label>
    <label class="check"><input type="checkbox" name="analyze" checked> ${t('Сразу запустить анализ')}</label>
    <div class="buttons">
      <button class="btn" value="cancel" formnovalidate>${t('Отмена')}</button>
      <button class="btn primary" value="ok">${t('Импортировать')}</button>
    </div>`, async (data) => {
    const folder = cleanPath(data.get('folder'));
    if (!isFullPath(folder)) {
      toast(t('Нужен полный путь к папке, например {example} — или кнопка «Обзор…»', { example: examplePath(t('съёмка')) }), 'warn');
      return false;
    }
    const analyze = data.get('analyze') === 'on';
    const { job } = await api.addShoot(folder, String(data.get('name') ?? '').trim(), analyze);
    prefs.set('importAnalyze', analyze);
    await jobs.track(job);
    toast(analyze ? t('Импорт запущен, за ним — анализ: ход вверху справа') : t('Импорт запущен: следите за ходом вверху справа'), 'info', 3000);
    return true;
  });
  form.elements.analyze.checked = prefs.get('importAnalyze') !== false;
  // название по умолчанию — имя выбранной папки: видно до импорта
  form.elements.folder.addEventListener('input', () => {
    const base = cleanPath(form.elements.folder.value).replace(/[\\/]+$/, '').split(/[\\/]/).pop();
    form.elements.name.placeholder = base || '';
  });
  attachFolderPicker(form.elements.folder, form.querySelector('[data-browse]'), form.querySelector('.folder-browser'), {
    purpose: 'import', hint: t('вложенные папки тоже войдут в съёмку'),
  });
}
