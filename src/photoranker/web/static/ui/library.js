// Библиотека: съёмки, импорт папки, запуск анализа.
import { ViewLifetime } from './lifetime.js';
import { api } from './api.js';
import { icon } from './icons.js';
import { assessmentNote, formatDate, plural } from './core.js';
import { attachFolderPicker, cleanPath, examplePath, isFullPath } from './folders.js';
import { escapeHtml, jobs, openDialog, prefs, reportError, routes, setCrumbs, toast } from './shell.js';

export async function renderLibrary(view, scope = new ViewLifetime()) {
  setCrumbs([{ text: 'Библиотека' }]);
  const toolbar = document.querySelector('#toolbar');
  const env = document.createElement('div');
  env.className = 'env push';
  const add = Object.assign(document.createElement('button'), { type: 'button', className: 'btn primary', textContent: 'Импортировать папку' });
  add.innerHTML = `${icon('plus')}<span>Импортировать папку</span>`;
  add.onclick = () => importDialog();
  toolbar.append(env, add);

  const scroll = document.createElement('div');
  scroll.className = 'scroll library-scroll';
  const intro = document.createElement('div');
  intro.className = 'library-intro';
  intro.innerHTML = '<div><div class="eyebrow">ВАШИ ИСТОРИИ В КАДРАХ</div><h1>Библиотека</h1><p>От первого просмотра до финального отбора.</p></div><div class="library-summary" aria-label="Сводка библиотеки"></div>';
  const resume = Object.assign(document.createElement('div'), { className: 'library-resume', hidden: true });
  const controls = Object.assign(document.createElement('div'), { className: 'library-controls' });
  controls.innerHTML = `<label class="search-field">${icon('search')}<input type="search" placeholder="Найти съёмку…" aria-label="Найти съёмку"></label>
    <div class="seg" role="group" aria-label="Состояние отбора"><button type="button" data-filter="all" aria-pressed="true">Все съёмки</button><button type="button" data-filter="open" aria-pressed="false">В работе</button><button type="button" data-filter="done" aria-pressed="false">Отобраны</button></div>
    <select class="sort-select" aria-label="Порядок съёмок"><option value="recent">Недавние съёмки</option><option value="name">По названию</option><option value="photos">По числу кадров</option></select>`;
  const list = document.createElement('div');
  list.className = 'library';
  list.innerHTML = '<div class="loading-skeleton" style="grid-column:1/-1" role="status" aria-label="Загрузка съёмок"><i></i><i></i><i></i></div>';
  scroll.append(intro, resume, controls, list);
  view.append(scroll);

  let destroyed = false;
  let envInfo = null;
  let shoots = [], filter = 'all';
  const search = controls.querySelector('input');
  const sort = controls.querySelector('select');
  sort.value = prefs.get('librarySort') ?? 'recent';
  function draw() {
    if (!envInfo) return;
    const q = search.value.trim().toLocaleLowerCase('ru');
    const selected = shoots.filter((s) => (!q || s.name.toLocaleLowerCase('ru').includes(q))
      && (filter === 'all' || (filter === 'done') === (s.photos > 0 && s.picks + s.rejects >= s.photos)));
    selected.sort(sort.value === 'name' ? (a, b) => a.name.localeCompare(b.name, 'ru')
      : sort.value === 'photos' ? (a, b) => b.photos - a.photos
        : (a, b) => (b.last ?? '').localeCompare(a.last ?? ''));
    controls.querySelectorAll('[data-filter]').forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.filter === filter)));
    if (shoots.length && !selected.length) {
      list.innerHTML = `<div class="empty" style="grid-column:1/-1">${icon('search')}<h2>Ничего не нашлось</h2><p>Попробуйте другое название или снимите фильтр.</p><button class="btn" type="button" data-clear>Сбросить фильтры</button></div>`;
      list.querySelector('[data-clear]').onclick = () => { search.value = ''; filter = 'all'; draw(); search.focus(); };
    } else renderShoots(list, selected, envInfo);
  }
  search.oninput = draw;
  sort.onchange = () => { prefs.set('librarySort', sort.value); draw(); };
  controls.querySelectorAll('[data-filter]').forEach((b) => { b.onclick = () => { filter = b.dataset.filter; draw(); }; });

  async function refresh() {
    try {
      const [data, e] = await Promise.all([api.shoots(), envInfo ? Promise.resolve(envInfo) : api.env()]);
      envInfo = e;
      if (destroyed) return;
      shoots = data.shoots;
      add.hidden = !e.capabilities.path_import;
      renderEnv(env, e);
      const total = shoots.reduce((n, s) => n + s.photos, 0), picked = shoots.reduce((n, s) => n + s.picks, 0);
      intro.querySelector('.library-summary').innerHTML = [[shoots.length, 'съёмок'], [total, 'фотографий'], [picked, 'оставлено']].map(([n, label]) => `<div><b>${n.toLocaleString('ru')}</b><span>${label}</span></div>`).join('');
      const last = (prefs.get('recentViews') ?? []).find((x) => shoots.some((s) => s.id === x.id));
      resume.hidden = !last;
      if (last) {
        const shot = shoots.find((s) => s.id === last.id);
        const remaining = Math.max(0, shot.photos - shot.picks - shot.rejects);
        resume.innerHTML = `${icon('clock')}<div class="resume-text"><strong>${escapeHtml(shot.name)}</strong><p>${remaining ? `${plural(remaining, 'кадр', 'кадра', 'кадров')} без решения` : 'Все кадры просмотрены'} · продолжить с прежнего места</p></div><a class="btn quiet" href="${last.path ? routes.photo(last.id, last.path) : routes.shoot(last.id)}">Продолжить ${icon('arrow')}</a>`;
      }
      controls.hidden = !shoots.length;
      draw();
    } catch (err) {
      if (destroyed) return;
      list.innerHTML = `<div class="empty" style="grid-column:1/-1">${icon('server')}<h2>Библиотека недоступна</h2><p>${escapeHtml(err.message)}</p><button type="button" class="btn" data-retry>Попробовать снова</button></div>`;
      list.querySelector('[data-retry]').onclick = refresh;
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
    pill(env.models.available, env.models.available ? 'модели объектов' : 'нет моделей объектов', env.models.available ? 'Детекция, поза, объекты и цели фокуса доступны. Исполнитель проверяется при запуске анализа.' : warnings),
    pill(env.models.faces, env.models.faces ? 'модели лиц' : 'нет моделей лиц', env.models.faces ? 'лица, глаза и пробы лиц считаются' : warnings),
  );
}

function renderShoots(list, shoots, env) {
  if (!shoots.length) {
    list.innerHTML = `
      <div class="empty" style="grid-column: 1 / -1">
        ${icon('image')}
        <h2>Съёмок пока нет</h2>
        ${env.capabilities.path_import ? `<p>Импортируйте папку с фотографиями: оригиналы только читаются, ничего не
        переносится и не меняется. Затем запустите анализ — и отбирайте.</p>
        <p><button type="button" class="btn primary" id="empty-import">Импортировать папку</button></p>`
        : '<p>Загрузите фотографии через приложение PhotoRanker на ПК. Съёмки появятся в этой библиотеке.</p>'}
      </div>`;
    const emptyImport = list.querySelector('#empty-import');
    if (emptyImport) emptyImport.onclick = () => importDialog();
    return;
  }
  // карточки на месте (обложка не перезагружается, фокус клавиатуры не теряется)
  const have = new Map([...list.querySelectorAll('.shoot-card')].map((c) => [c.dataset.shoot, c]));
  const cards = shoots.map((s) => {
    const fresh = shootCard(s, env);
    const old = have.get(s.id);
    if (old && old.dataset.cover === fresh.dataset.cover) {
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
    const bar = card.querySelector('.bar');
    const stage = card.querySelector('.phase');
    if (!bar || !stage) continue;
    if (job?.state === 'running' && job.total) {
      const pct = Math.min(100, (100 * job.done) / job.total);
      bar.querySelector('i').style.width = `${pct.toFixed(1)}%`;
      bar.querySelector('.num').textContent = `${Math.round(pct)}%`; // как в шапке
      bar.title = `посчитано ${job.done} из ${job.total} результатов (кадры × стадии)`;
      stage.textContent = job.message && job.message !== 'анализ' ? job.message : 'анализ идёт';
      stage.hidden = false;
    } else {
      bar.querySelector('i').style.width = `${s.pct}%`;
      bar.querySelector('.num').textContent = `${s.done}/${s.photos}`;
      bar.title = 'кадры, у которых посчитано всё';
      stage.textContent = job?.state === 'queued' ? 'анализ в очереди' : s.note;
      stage.hidden = !stage.textContent;
    }
  }
}

function shootCard(s, env) {
  const card = document.createElement('article');
  card.className = 'shoot-card';
  card.dataset.shoot = s.id;
  card.dataset.cover = s.cover ?? '';
  const analyzed = s.analyzed.focus ?? 0;
  const basic = s.analyzed.sharpness_map ?? 0;
  const full = env.models.focus;
  const done = full ? analyzed : basic;
  const pct = s.photos ? Math.round((100 * done) / s.photos) : 0;
  const running = jobs.list().find((j) => j.kind === 'analyze' && j.shoot_id === s.id && (j.state === 'running' || j.state === 'queued'));
  const dates = s.first ? (formatDate(s.first) === formatDate(s.last) ? formatDate(s.first) : `${formatDate(s.first)} — ${formatDate(s.last)}`) : 'без даты';
  const undecided = s.photos - s.picks - s.rejects;
  const recent = (prefs.get('recentViews') ?? []).find((x) => x.id === s.id);
  const state = running ? 'Обработка' : s.photos && !undecided ? 'Отбор завершён' : done < s.photos || s.assessment === 'analysis' ? 'Готова к анализу' : 'Готова к отбору';
  card.innerHTML = `
    <button type="button" class="cover" aria-label="Открыть ${escapeHtml(s.name)}">
      ${s.cover ? `<img src="${api.previewUrl(s.cover, 640)}" alt="" loading="lazy" decoding="async">` : icon('image')}
      <span class="cover-tag">${state}</span><span class="cover-open">${icon('arrow')}</span></button>
    <div class="body">
      <h3 title="${escapeHtml(s.name)}"><a href="${routes.shoot(s.id)}">${escapeHtml(s.name)}</a></h3>
      <div class="meta"><span>${plural(s.photos, 'кадр', 'кадра', 'кадров')}</span><span>${dates}</span></div>
      ${placeLine(s)}
      <div class="bar" title="кадры, у которых посчитано всё"><span>анализ</span><span class="progress"><i style="width:${pct}%"></i></span><span class="num">${done}/${s.photos}</span></div>
      <div class="phase muted" aria-live="polite" hidden></div>
      <div class="counts">
        <span class="pick" title="оставлено">${icon('check')} ${s.picks}</span>
        <span class="reject" title="отклонено">${icon('close')} ${s.rejects}</span>
        <span class="muted" title="без решения">${undecided} без решения</span>
        ${s.rated ? `<span class="muted" title="со звёздами">★ ${s.rated}</span>` : ''}
        ${s.errors ? `<span class="warn" title="ошибки анализа">⚠ ${s.errors}</span>` : ''}
      </div>
      <div class="actions"></div>
    </div>`;
  card.summary = { id: s.id, done, pct, photos: s.photos, note: assessmentNote(s.assessment) };
  card.querySelector('.cover').onclick = () => { location.hash = routes.shoot(s.id); };
  const actions = card.querySelector('.actions');
  const open = Object.assign(document.createElement('a'), { className: 'btn primary', href: routes.shoot(s.id), textContent: 'Отбирать' });
  if (recent?.path) { open.href = routes.photo(s.id, recent.path); open.textContent = 'Продолжить'; }
  open.style.textDecoration = 'none';
  actions.append(open);
  if (running) {
    const stop = Object.assign(document.createElement('button'), { type: 'button', className: 'btn', textContent: running.state === 'queued' ? 'В очереди — отменить' : 'Остановить анализ' });
    stop.onclick = () => api.cancelJob(running.id).then(() => jobs.poll()).catch(reportError);
    actions.append(stop);
  } else {
    const label = s.errors ? 'Повторить ошибки' : done === 0 ? 'Анализировать' : done < s.photos ? 'Продолжить анализ' : s.assessment === 'analysis' ? 'Обновить анализ' : 'Проверить новые';
    const go = Object.assign(document.createElement('button'), { type: 'button', className: 'btn', textContent: label });
    go.title = s.errors ? 'повторить неудачные этапы и посчитать недостающее; успешные результаты берутся из кэша' : s.assessment === 'analysis' ? 'новая версия анализа: посчитать изменившиеся стадии; остальное берётся из кэша' : done >= s.photos ? 'посчитать только недостающее (например, после импорта новых файлов)' : 'посчитанное берётся из кэша';
    go.onclick = async () => {
      try {
        const { job } = await api.analyze(s.id);
        await jobs.track(job);
        toast(`Анализ «${s.name}» запущен`, 'info', 3000);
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
  if (s.kind === 'upload') return '<div class="meta"><span class="faint">загружена с устройств</span></div>';
  if (!s.root) return '<div class="meta"><span class="faint">папка на компьютере сервера</span></div>';
  return `<div class="meta source-line" title="${escapeHtml(s.root)}"><span class="faint">${escapeHtml(shortPath(s.root))}</span>
        ${s.rootExists ? '' : '<span class="warn">папка не найдена</span>'}</div>`;
}

function shortPath(p) {
  const parts = p.split('/');
  return parts.length > 4 ? `…/${parts.slice(-3).join('/')}` : p;
}

export function importDialog() {
  const form = openDialog(`
    <div class="dialog-eyebrow">НОВАЯ СЪЁМКА</div><h2>Импорт папки</h2>
    <p class="muted" style="margin:0">Папка на этом компьютере. Оригиналы только читаются;
      вложенные папки — тоже часть съёмки. Повторный импорт той же папки добавит новые файлы.</p>
    <div class="field"><label for="import-folder">Папка с фотографиями</label>
      <div class="path-row"><input id="import-folder" name="folder" type="text" required placeholder="${escapeHtml(examplePath('2026-10-07 свадьба'))}" autocomplete="off" spellcheck="false">
        <button type="button" class="btn" data-browse aria-expanded="false">${icon('folder')}<span>Обзор…</span></button></div></div>
    <div class="folder-browser" hidden></div>
    <label class="field"><span>Название съёмки (по умолчанию — имя папки)</span>
      <input name="name" type="text" autocomplete="off"></label>
    <label class="check"><input type="checkbox" name="analyze" checked> Сразу запустить анализ</label>
    <div class="buttons">
      <button class="btn" value="cancel" formnovalidate>Отмена</button>
      <button class="btn primary" value="ok">Импортировать</button>
    </div>`, async (data) => {
    const folder = cleanPath(data.get('folder'));
    if (!isFullPath(folder)) {
      toast(`Нужен полный путь к папке, например ${examplePath('съёмка')} — или кнопка «Обзор…»`, 'warn');
      return false;
    }
    const analyze = data.get('analyze') === 'on';
    const { job } = await api.addShoot(folder, String(data.get('name') ?? '').trim(), analyze);
    prefs.set('importAnalyze', analyze);
    await jobs.track(job);
    toast(analyze ? 'Импорт запущен, за ним — анализ: ход вверху справа' : 'Импорт запущен: следите за ходом вверху справа', 'info', 3000);
    return true;
  });
  form.elements.analyze.checked = prefs.get('importAnalyze') !== false;
  // название по умолчанию — имя выбранной папки: видно до импорта
  form.elements.folder.addEventListener('input', () => {
    const base = cleanPath(form.elements.folder.value).replace(/[\\/]+$/, '').split(/[\\/]/).pop();
    form.elements.name.placeholder = base || '';
  });
  attachFolderPicker(form.elements.folder, form.querySelector('[data-browse]'), form.querySelector('.folder-browser'), {
    purpose: 'import', hint: 'вложенные папки тоже войдут в съёмку',
  });
}
