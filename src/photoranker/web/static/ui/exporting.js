// Окно экспорта выборки (exportset.js): что выйдет (кадры, файлы с RAW, объём, имена — план
// сервера), куда копировать и как разложить по папкам. Выборку собирают в Атласе; окно — её
// последний шаг.
import { api } from './api.js';
import { plural } from './core.js';
import { exportSet } from './exportset.js';
import { attachFolderPicker, cleanPath, defaultExportFolder, examplePath, isFullPath, joinPath } from './folders.js';
import { inApp } from './desktop.js';
import { icon } from './icons.js';
import { locale, num, pluralWord, t } from './i18n.js';
import { escapeHtml, jobs, openDialog, prefs, reportError, toast } from './shell.js';

/** «340 МБ», «1,2 ГБ» — по языку страницы. */
export function formatBytes(b) {
  const gb = b / 1e9;
  if (gb >= 1) return t('{n} ГБ', { n: (+gb.toFixed(1)).toLocaleString(locale) });
  return t('{n} МБ', { n: Math.max(1, Math.round(b / 1e6)).toLocaleString(locale) });
}

const photosText = (n) => plural(n, 'кадр', 'кадра', 'кадров').replace(/^\d+/, num(n));

/** Список путей выборки — файлом (на компьютере сервера — пути, в сети — имена). */
async function downloadList(photos, flat) {
  const res = await fetch('/api/v1/export.txt', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', 'X-PhotoRanker': '1' },
    body: JSON.stringify({ photos, flat }),
  });
  if (!res.ok) throw new Error((await res.text()) || t('ошибка {status}', { status: res.status }));
  const url = URL.createObjectURL(await res.blob());
  const a = Object.assign(document.createElement('a'), { href: url, download: 'photoranker-export.txt' });
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 10000);
}

export async function savedSelectionsDialog() {
  const { sets } = await api.exportSets();
  openDialog(`<h2>${t('Сохранённые выборки')}</h2>
    <label class="field">${t('Название выборки')}<input name="name" maxlength="160"></label>
    <button class="btn" value="save" ${exportSet.size ? '' : 'disabled'}>${t('Сохранить текущую выборку')}</button>
    <label class="field">${t('Выборка на сервере')}<select name="saved">${sets.map((s) => `<option value="${s.id}">${escapeHtml(s.name)}</option>`).join('')}</select></label>
    <div class="buttons"><button class="btn" value="cancel">${t('Отмена')}</button>
    <button class="btn primary" value="load" ${sets.length ? '' : 'disabled'}>${t('Добавить в выборку')}</button></div>`, async (data, action) => {
    if (action === 'save') {
      const name = String(data.get('name') ?? '').trim();
      if (!name) { toast(t('Введите название выборки'), 'warn'); return false; }
      await api.saveExportSet(name, exportSet.byShoot());
    } else {
      const { photos } = await api.exportSet(data.get('saved'));
      exportSet.add(Object.entries(photos).flatMap(([shoot, ids]) => ids.map((id) => ({ shoot, id }))));
    }
    return true;
  });
}

const outcomes = () => ({ copied: t('Скопирован'), same: t('Уже был'), conflict: t('Конфликт имён'),
  missing: t('Исходный файл отсутствует'), changed: t('Исходный файл изменился'), error: t('Ошибка копирования') });

export async function exportHistoryDialog() {
  const first = await api.exportHistory(0);
  const form = openDialog(`<h2>${t('История экспорта')}</h2><label class="field">${t('Экспорт')}<select name="job"></select></label>
    <button type="button" class="btn" data-older>${t('Предыдущие задания')}</button>
    <button type="button" class="btn" data-retry hidden>${t('Повторить пропущенные')}</button>
    <ul class="export-files" data-files></ul><button type="button" class="btn" data-more>${t('Показать ещё')}</button>
    <div class="buttons"><button class="btn" value="cancel">${t('Закрыть')}</button></div>`, () => true);
  let jobsShown = 0;
  const retry = form.querySelector('[data-retry]');
  const retryable = new Set();
  let filesShown = 0;
  let run = 0;
  const more = form.querySelector('[data-more]');
  const older = form.querySelector('[data-older]');
  const select = form.elements.job;
  const list = form.querySelector('[data-files]');
  const addJobs = (page) => {
    for (const j of page.jobs) {
      select.add(new Option(`#${j.id} · ${new Date(j.created_at).toLocaleString(locale)}`, String(j.id)));
      if (j.retryable) retryable.add(String(j.id));
    }
    jobsShown += page.jobs.length;
    older.hidden = !page.more;
  };
  async function files(reset) {
    const id = ++run;
    retry.hidden = !retryable.has(select.value);
    if (reset) { filesShown = 0; list.replaceChildren(); }
    more.hidden = true;
    if (!select.value) { list.textContent = t('История пуста'); return; }
    const page = await api.exportFiles(select.value, filesShown);
    if (id !== run) return;
    const labels = outcomes();
    for (const f of page.files) {
      const li = document.createElement('li');
      li.textContent = `${f.name} · ${labels[f.outcome] ?? t('В очереди')}`;
      list.append(li);
    }
    filesShown += page.files.length;
    more.hidden = !page.more;
  }
  addJobs(first);
  older.onclick = async () => {
    older.disabled = true;
    try { addJobs(await api.exportHistory(jobsShown)); } catch (e) { reportError(e); }
    finally { older.disabled = false; }
  };
  retry.onclick = async () => {
    retry.disabled = true;
    try {
      const { job } = await api.retryExport(select.value);
      await jobs.track(job);
      toast(t('Копирование запущено'), 'info');
    } catch (e) { reportError(e); }
    finally { retry.disabled = false; }
  };
  select.onchange = () => files(true).catch(reportError);
  more.onclick = () => files(false).catch(reportError);
  await files(true);
}

export async function exportSelectionDialog(entries = exportSet.entries()) {
  if (!entries.length) { toast(t('Выборка пуста: щёлкните по кадрам в Атласе'), 'info'); return; }
  const photos = Object.create(null);
  for (const { shoot, id } of entries) (photos[shoot] ??= []).push(id);
  const shootIds = Object.keys(photos).sort();
  const env = await api.env();
  const canCopy = env.capabilities.copy_export;
  const saved = prefs.get('exportProfile') ?? {};
  const sameShoots = saved.key === shootIds.join(',');
  const many = shootIds.length > 1;
  /** @type {{ photos: number, gone: number, files: number, bytes: number, names: string[], shoots: { id: string, name: string, photos: number }[] } | null} план сервера */
  let plan = null;
  let planRun = 0;
  const form = openDialog(`
    <div class="dialog-eyebrow">${t('ФИНАЛЬНЫЙ ОТБОР')}</div><h2>${t('Экспорт фотографий')}</h2>
    <div class="export-preview" aria-live="polite">
      <div class="export-summary"><strong>${num(entries.length)}</strong><span>${t('{photos} в выборке', { photos: pluralWord(entries.length, 'кадр', 'кадра', 'кадров') })}</span><span class="muted" data-size>${t('считаю…')}</span></div>
      <p class="muted export-shoot" data-shoots></p>
      <div class="export-thumbs">${entries.slice(-12).reverse().map((e) => `<img alt="" loading="lazy" src="/api/v1/photos/${encodeURIComponent(e.id)}/preview?max=256">`).join('')}</div>
      <p class="warn" data-gone hidden></p>
      <details class="export-files"><summary>${t('Показать имена файлов')}</summary><ul data-names></ul><p class="note" data-names-more hidden>${t('Первые 100 имён. Полный перечень — в скачиваемом списке.')}</p></details>
    </div>
    <div class="field" ${canCopy ? '' : 'hidden'}><label for="export-folder">${t('Куда скопировать')}</label>
      <div class="path-row"><input id="export-folder" name="folder" type="text" autocomplete="off" spellcheck="false" placeholder="${escapeHtml(examplePath(t('Отобранное')))}">
        <button type="button" class="btn" data-browse aria-expanded="false">${icon('folder')}<span>${t('Обзор…')}</span></button></div></div>
    <div class="folder-browser" hidden></div>
    <fieldset class="export-structure"><legend>${t('Папки')}</legend>
      <label class="radio"><input type="radio" name="flat" value="tree"> ${many ? t('По съёмкам — каждая в своей папке, с подпапками') : t('Как в съёмке — с подпапками')}</label>
      <label class="radio"><input type="radio" name="flat" value="flat"> ${t('Всё в одну папку')}</label>
    </fieldset>
    <div class="export-destination" ${canCopy ? '' : 'hidden'}></div>
    <p class="note">${canCopy ? t('Исходные файлы не меняются. RAW копируется вместе со своим JPEG. Файл с тем же именем, но другим содержимым, не перезаписывается — он попадёт в отчёт.') : t('На этом устройстве доступен список путей. Копирование в папку можно запустить на компьютере сервера.')}</p>
    ${inApp && !many ? `<p class="note export-layout">${t('Нужны звёзды и метки в Lightroom или darktable?')} <a href="#/layout/${encodeURIComponent(shootIds[0])}">${t('Раскладка на диск с XMP')} →</a></p>` : ''}
    <div class="buttons">
      <button class="btn" value="cancel" formnovalidate>${t('Отмена')}</button>
      <button class="btn" value="list" formnovalidate>${t('Скачать список путей')}</button>
      <button class="btn primary" value="copy" ${canCopy ? '' : 'hidden'}>${t('Копировать {photos}', { photos: photosText(entries.length) })}</button>
    </div>`, async (data, how) => {
    const flat = data.get('flat') === 'flat';
    if (how === 'list') {
      await downloadList(photos, flat);
      return true;
    }
    const folder = cleanPath(data.get('folder'));
    if (!isFullPath(folder)) {
      toast(folder ? t('Нужен полный путь папки, например {example} — или кнопка «Обзор…»', { example: examplePath(t('Отобранное')) }) : t('Укажите папку для копий — кнопка «Обзор…»'), 'warn');
      return false;
    }
    const { job } = await api.exportPhotos(photos, folder, flat);
    await jobs.track(job);
    prefs.set('exportProfile', { ...saved, flat, folder, key: shootIds.join(',') });
    toast(t('Копирование запущено'), 'info', 2500);
    return true;
  });
  form.elements.flat.value = saved.flat ? 'flat' : 'tree';
  if (canCopy) {
    form.elements.folder.value = sameShoots ? saved.folder ?? '' : '';
    attachFolderPicker(form.elements.folder, form.querySelector('[data-browse]'), form.querySelector('.folder-browser'), { purpose: 'export' });
  }

  const drawDestination = () => {
    const folder = cleanPath(form.elements.folder.value);
    const name = plan?.names?.[0];
    form.querySelector('.export-destination').textContent = folder && name ? t('Пример: {path}', { path: joinPath(folder, name) }) : '';
  };

  async function refresh() {
    const run = ++planRun;
    const flat = form.elements.flat.value === 'flat';
    try {
      const next = await api.exportPlan(photos, flat);
      if (run !== planRun || !form.isConnected) return;
      plan = next;
    } catch (e) {
      if (run === planRun && form.isConnected) form.querySelector('[data-size]').textContent = '';
      reportError(e);
      return;
    }
    const extra = plan.files > plan.photos ? ` · ${t('{n} файлов с RAW', { n: num(plan.files) })}` : '';
    form.querySelector('[data-size]').textContent = `${plan.bytes ? `≈ ${formatBytes(plan.bytes)}` : ''}${extra}`;
    form.querySelector('[data-shoots]').textContent = plan.shoots.map((s) => (many ? `${s.name} · ${num(s.photos)}` : s.name)).join(', ');
    const gone = form.querySelector('[data-gone]');
    gone.hidden = !plan.gone;
    gone.textContent = plan.gone ? t('{photos} из выборки больше нет в съёмках — они пропущены.', { photos: photosText(plan.gone) }) : '';
    form.querySelector('[data-names]').innerHTML = plan.names.map((n) => `<li>${escapeHtml(n)}</li>`).join('');
    form.querySelector('[data-names-more]').hidden = plan.files <= plan.names.length;
    const copy = form.querySelector('[value=copy]');
    copy.textContent = plan.photos ? t('Копировать {photos}', { photos: photosText(plan.photos) }) : t('Копировать');
    form.querySelectorAll('[value=list], [value=copy]').forEach((b) => { b.disabled = !plan.photos; });
    drawDestination();
  }

  form.querySelector('.export-structure').addEventListener('change', () => refresh());
  // место по умолчанию — пока человек сам ничего не ввёл (поле папки — первое, фокус в нём сразу)
  let typed = false;
  form.elements.folder.oninput = () => { typed = true; drawDestination(); };
  await refresh();
  if (canCopy && !form.elements.folder.value && form.isConnected) {
    // место по умолчанию — «Изображения\PhotoRanker\<съёмка или «Выборка дата»>», папка создастся
    const today = new Date().toISOString().slice(0, 10);
    const name = many || !plan?.shoots?.length ? t('Выборка {date}', { date: today }) : plan.shoots[0].name;
    defaultExportFolder(name).then((path) => {
      const input = form.elements.folder;
      if (path && !input.value && !typed) { input.value = path; drawDestination(); }
    }).catch(() => {});
  }
}
