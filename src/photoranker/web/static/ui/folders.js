// Выбор папки без ввода пути (импорт и экспорт): в приложении на ПК — системное окно выбора,
// в браузере на компьютере сервера — просмотр его папок (GET /api/v1/folders) прямо под полем
// пути. Поле остаётся: путь можно вставить, в том числе в кавычках из «Копировать как путь».
import { api } from './api.js';
import { icon } from './icons.js';
import { plural } from './core.js';
import { inApp } from './desktop.js';
import { t } from './i18n.js';
import { escapeHtml, prefs } from './shell.js';

/** Путь, как его вставляют: кавычки по краям («Копировать как путь» Проводника) — прочь. */
export const cleanPath = (text) => String(text ?? '').trim().replace(/^["']+|["']+$/g, '').trim();

/** Полный путь: /…, ~/…, C:\…, C:/… или \\сервер\папка. */
export const isFullPath = (p) => /^(\/|~|[A-Za-z]:[\\/]|\\\\)/.test(p);

const windows = /Windows/i.test(navigator.userAgent);
export const examplePath = (tail) => (windows ? `C:\\Users\\…\\Pictures\\${tail}` : t('/home/…/Фото/{tail}', { tail }));
export const joinPath = (dir, name) => {
  const sep = dir.includes('\\') || /^[A-Za-z]:/.test(dir) ? '\\' : '/';
  return `${dir.replace(/[\\/]+$/, '')}${sep}${name}`;
};

/** Кнопка «Обзор…» у поля пути. box — пустой блок под полем: в нём идёт просмотр папок.
 *  purpose — что выбирают (import / export): каждая помнит своё последнее место. */
export function attachFolderPicker(input, button, box, { purpose, hint } = {}) {
  const key = `folder.${purpose}`;
  const pick = (path) => {
    input.value = path;
    input.dispatchEvent(new Event('input', { bubbles: true }));
    prefs.set(key, path);
    box.hidden = true;
    button.setAttribute('aria-expanded', 'false');
    input.focus();
  };
  button.onclick = async () => {
    if (inApp) {
      const path = await window.__TAURI__.core.invoke('pick_folder');
      if (path) pick(path);
      return;
    }
    if (!box.hidden) {
      box.hidden = true;
      button.setAttribute('aria-expanded', 'false');
      return;
    }
    box.hidden = false;
    button.setAttribute('aria-expanded', 'true');
    await show(cleanPath(input.value) || prefs.get(key) || '');
  };

  let current = null;
  async function show(path) {
    box.setAttribute('aria-busy', 'true');
    let data = null, problem = '';
    try {
      data = await api.folders(path);
    } catch (e) {
      problem = e.message;
      // папки нет или нет доступа — к местам компьютера, с причиной
      if (path) data = await api.folders('').catch(() => null);
    }
    box.removeAttribute('aria-busy');
    if (!data) {
      box.innerHTML = `<p class="warn">${escapeHtml(problem || t('папки недоступны'))}</p>`;
      return;
    }
    current = data;
    render(data, problem);
  }

  function render(d, problem) {
    const here = d.path
      ? [d.images ? t('{n} прямо в этой папке', { n: plural(d.images, 'снимок', 'снимка', 'снимков') }) : t('снимков прямо в этой папке нет'),
        d.folders.length ? t('вложенных папок {n}', { n: d.folders.length }) : '', d.truncated ? t('показана часть') : ''].filter(Boolean).join(' · ')
      : t('Выберите, откуда начать');
    box.innerHTML = `
      <div class="fb-head">
        <button type="button" class="icon-btn" data-up title="${t('Папка выше (Backspace)')}" aria-label="${t('Папка выше')}" ${d.parent ? '' : 'disabled'}>${icon('left')}</button>
        <div class="fb-path" title="${escapeHtml(d.path ?? '')}">${escapeHtml(d.path ? (d.path.length > 64 ? `…${d.path.slice(-63)}` : d.path) : t('Места на этом компьютере'))}</div>
      </div>
      <div class="fb-places" role="group" aria-label="${t('Места')}">${d.places.map((p, i) => `<button type="button" class="fb-place" data-place="${i}" title="${escapeHtml(p.path)}">${escapeHtml(p.name)}</button>`).join('')}</div>
      ${problem ? `<p class="warn fb-problem">${escapeHtml(problem)}</p>` : ''}
      <ul class="fb-list" aria-label="${t('Вложенные папки')}">${d.folders.map((f, i) => `<li><button type="button" data-folder="${i}">${icon('folder')}<span>${escapeHtml(f.name)}</span></button></li>`).join('')
        || (d.path ? `<li class="muted fb-empty">${t('вложенных папок нет')}</li>` : '')}</ul>
      <div class="fb-foot"><span class="muted">${escapeHtml(here)}${hint && d.path ? ` · ${escapeHtml(hint)}` : ''}</span>
        <button type="button" class="btn primary" data-choose ${d.path ? '' : 'disabled'}>${t('Выбрать эту папку')}</button></div>`;
    box.querySelector('[data-up]').onclick = () => d.parent && show(d.parent);
    box.querySelectorAll('[data-place]').forEach((b) => { b.onclick = () => show(d.places[Number(b.dataset.place)].path); });
    box.querySelectorAll('[data-folder]').forEach((b) => { b.onclick = () => show(d.folders[Number(b.dataset.folder)].path); });
    box.querySelector('[data-choose]').onclick = () => d.path && pick(d.path);
    box.querySelector('[data-folder], [data-choose]:not([disabled]), [data-place]')?.focus();
  }

  box.addEventListener('keydown', (e) => {
    if (e.key === 'Backspace' && current?.parent && e.target.tagName !== 'INPUT') {
      e.preventDefault();
      show(current.parent);
    }
  });
}

/** Место для копий по умолчанию: «Изображения\PhotoRanker\<съёмка>» этого компьютера. Папку
 *  «Изображения» сервер отмечает kind: 'pictures' (имя места — на языке страницы); у старого
 *  сервера поля нет — по русскому имени. */
export async function defaultExportFolder(shootName) {
  const { places } = await api.folders('');
  const base = places.find((p) => p.kind === 'pictures')
    ?? places.find((p) => p.name.startsWith('Изображения')) // i18n: нет — имя от старого сервера
    ?? places[0];
  if (!base) return '';
  const name = shootName.replace(/[\\/:*?"<>|]+/g, ' ').trim() || t('Съёмка');
  return joinPath(joinPath(base.path, 'PhotoRanker'), name);
}
