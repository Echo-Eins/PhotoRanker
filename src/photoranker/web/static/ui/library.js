// Библиотека: съёмки, импорт папки, запуск анализа.
import { api } from './api.js';
import { formatDate, plural } from './core.js';
import { escapeHtml, jobs, openDialog, reportError, routes, setCrumbs, toast } from './shell.js';

export async function renderLibrary(view) {
  setCrumbs([{ text: 'Библиотека' }]);
  const toolbar = document.querySelector('#toolbar');
  const env = document.createElement('div');
  env.className = 'env push';
  const add = Object.assign(document.createElement('button'), { type: 'button', className: 'btn primary', textContent: 'Импортировать папку' });
  add.onclick = () => importDialog();
  toolbar.append(env, add);

  const scroll = document.createElement('div');
  scroll.className = 'scroll';
  const list = document.createElement('div');
  list.className = 'library';
  scroll.append(list);
  view.append(scroll);

  let destroyed = false;
  let envInfo = null;

  async function refresh() {
    try {
      const [{ shoots }, e] = await Promise.all([api.shoots(), envInfo ? Promise.resolve(envInfo) : api.env()]);
      envInfo = e;
      if (destroyed) return;
      renderEnv(env, e);
      renderShoots(list, shoots, e);
    } catch (err) {
      reportError(err);
    }
  }

  // ход анализа — на карточке сразу по событию задания; сводка съёмок (готовые кадры,
  // решения) — реже: её сборка на 20 000 кадров не бесплатна
  const unsubscribe = jobs.onFinished(() => refresh());
  const unprogress = jobs.onUpdate((list) => showProgress(list));
  const timer = setInterval(() => {
    if (jobs.list().some((j) => j.state === 'running')) refresh();
  }, 10000);
  await refresh();
  return {
    destroy() {
      destroyed = true;
      unsubscribe();
      unprogress();
      clearInterval(timer);
    },
    onKey() {},
  };
}

function renderEnv(box, env) {
  box.replaceChildren();
  const pill = (on, text, title) => Object.assign(document.createElement('span'), {
    className: `pill ${on ? 'on' : 'off'}`, textContent: text, title,
  });
  const warnings = (env.warnings ?? []).join('\n');
  box.append(
    pill(env.models.gpu, env.models.gpu ? 'модели GPU' : 'нет моделей GPU', env.models.gpu ? 'детекция, поза, объекты и цели фокуса считаются' : warnings),
    pill(env.models.faces, env.models.faces ? 'модели лиц' : 'нет моделей лиц', env.models.faces ? 'лица, глаза и пробы лиц считаются' : warnings),
  );
}

function renderShoots(list, shoots, env) {
  if (!shoots.length) {
    list.innerHTML = `
      <div class="empty" style="grid-column: 1 / -1">
        <h2>Съёмок пока нет</h2>
        <p>Импортируйте папку с фотографиями: оригиналы только читаются, ничего не
        переносится и не меняется. Затем запустите анализ — и отбирайте.</p>
        <p><button type="button" class="btn primary" id="empty-import">Импортировать папку</button></p>
      </div>`;
    list.querySelector('#empty-import').onclick = () => importDialog();
    return;
  }
  // карточки на месте (обложка не перезагружается, фокус клавиатуры не теряется)
  const have = new Map([...list.querySelectorAll('.shoot-card')].map((c) => [c.dataset.shoot, c]));
  const cards = shoots.map((s) => {
    const fresh = shootCard(s, env);
    const old = have.get(s.id);
    if (old && old.dataset.cover === fresh.dataset.cover) {
      old.querySelector('.body').replaceWith(fresh.querySelector('.body'));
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
      stage.textContent = job?.state === 'queued' ? 'анализ в очереди' : '';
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
  card.innerHTML = `
    <button type="button" class="cover" aria-label="Открыть ${escapeHtml(s.name)}"
      style="${s.cover ? `background-image:url('${api.previewUrl(s.cover, 320)}')` : ''}"></button>
    <div class="body">
      <h3 title="${escapeHtml(s.name)}">${escapeHtml(s.name)}</h3>
      <div class="meta"><span>${plural(s.photos, 'кадр', 'кадра', 'кадров')}</span><span>${dates}</span></div>
      ${placeLine(s)}
      <div class="bar" title="кадры, у которых посчитано всё"><span>анализ</span><span class="progress"><i style="width:${pct}%"></i></span><span class="num">${done}/${s.photos}</span></div>
      <div class="phase muted" aria-live="polite" hidden></div>
      <div class="counts">
        <span class="pick" title="оставлено">✓ ${s.picks}</span>
        <span class="reject" title="отклонено">✕ ${s.rejects}</span>
        <span class="muted" title="без решения">○ ${undecided}</span>
        ${s.rated ? `<span class="muted" title="со звёздами">★ ${s.rated}</span>` : ''}
        ${s.errors ? `<span class="warn" title="ошибки анализа">⚠ ${s.errors}</span>` : ''}
      </div>
      <div class="actions"></div>
    </div>`;
  card.summary = { id: s.id, done, pct, photos: s.photos };
  card.querySelector('.cover').onclick = () => { location.hash = routes.shoot(s.id); };
  const actions = card.querySelector('.actions');
  const open = Object.assign(document.createElement('a'), { className: 'btn primary', href: routes.shoot(s.id), textContent: 'Отбирать' });
  open.style.textDecoration = 'none';
  actions.append(open);
  if (running) {
    const stop = Object.assign(document.createElement('button'), { type: 'button', className: 'btn', textContent: running.state === 'queued' ? 'В очереди — отменить' : 'Остановить анализ' });
    stop.onclick = () => api.cancelJob(running.id).then(() => jobs.poll()).catch(reportError);
    actions.append(stop);
  } else {
    const label = done === 0 ? 'Анализировать' : done < s.photos ? 'Продолжить анализ' : 'Проверить новые';
    const go = Object.assign(document.createElement('button'), { type: 'button', className: 'btn', textContent: label });
    go.title = done >= s.photos ? 'посчитать только недостающее (например, после импорта новых файлов)' : 'посчитанное берётся из кэша';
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
  return `<div class="meta" title="${escapeHtml(s.root)}"><span class="faint">${escapeHtml(shortPath(s.root))}</span>
        ${s.rootExists ? '' : '<span class="warn">папка не найдена</span>'}</div>`;
}

function shortPath(p) {
  const parts = p.split('/');
  return parts.length > 4 ? `…/${parts.slice(-3).join('/')}` : p;
}

export function importDialog() {
  openDialog(`
    <h2>Импорт папки</h2>
    <p class="muted" style="margin:0">Папка на этом компьютере. Оригиналы только читаются;
      вложенные папки — тоже часть съёмки. Повторный импорт той же папки добавит новые файлы.</p>
    <label class="field"><span>Папка (полный путь)</span>
      <input name="folder" type="text" required placeholder="/home/…/Фото/2026-10-07 свадьба" autocomplete="off" spellcheck="false"></label>
    <label class="field"><span>Название съёмки (по умолчанию — имя папки)</span>
      <input name="name" type="text" autocomplete="off"></label>
    <div class="buttons">
      <button class="btn" value="cancel" formnovalidate>Отмена</button>
      <button class="btn primary" value="ok">Импортировать</button>
    </div>`, async (data) => {
    const folder = String(data.get('folder') ?? '').trim();
    if (!folder.startsWith('/') && !folder.startsWith('~') && !/^[A-Za-z]:\\/.test(folder)) {
      toast('Нужен полный путь к папке, например /home/user/Фото/съёмка', 'warn');
      return false;
    }
    const { job } = await api.addShoot(folder, String(data.get('name') ?? '').trim());
    await jobs.track(job);
    toast('Импорт запущен: следите за ходом вверху справа', 'info', 3000);
    return true;
  });
}
