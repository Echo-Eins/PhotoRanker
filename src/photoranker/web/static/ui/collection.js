import { api } from './api.js';
import { icon } from './icons.js';
import { t } from './i18n.js';
import { escapeHtml, jobs, openDialog, reportError, toast } from './shell.js';
import { motionReduced } from './workbench.js';

const park = '/static/demo/2017-06-13_Landesgartenschau_Apolda_by_Olaf_Kosinsky-';
export const parkImage = (n) => `${park}${n}.jpg`;

export function demoDialog() {
  openDialog(`<div class="demo-strip">${[28, 100, 84].map(n => `<img alt="" src="${parkImage(n)}">`).join('')}</div>
    <h2>${t('Прогулка по Апольде')}</h2>
    <p>${t('В библиотеку добавятся 16 фотографий парка. После анализа откройте съёмку и нажмите «По сериям», чтобы сравнить кадры и собрать подборку.')}</p>
    <p class="muted">Olaf Kosinsky · Landesgartenschau Apolda, 2017 · Wikimedia Commons · CC BY-SA 3.0 DE</p>
    <div class="buttons"><button class="btn" value="cancel">${t('Отмена')}</button>
      <button class="btn primary" value="ok">${t('Добавить и проанализировать')}</button></div>`, async () => {
    const { job } = await api.demo();
    await jobs.track(job);
    toast(t('Импорт запущен, за ним — анализ: ход вверху справа'), 'info', 3000);
    if (location.hash.startsWith('#/guide')) location.hash = '#/';
    return true;
  });
}

// В памяти только текущая пара слоёв. Обложка не запрашивает соседей до наведения.
export function rotateCover(cover, shoot) {
  const others = [...new Set(shoot.samples ?? [])].filter(id => id !== shoot.cover);
  if (!others.length) return;
  let timer;
  let active;
  let sequence = 0;
  function reset() {
    clearTimeout(timer);
    sequence++;
    active?.remove();
    active = null;
  }
  cover.addEventListener('pointerenter', (e) => {
    reset();
    if (e.pointerType === 'touch' || motionReduced()) return;
    const run = sequence;
    let index = 0;
    async function swap() {
      if (!cover.isConnected || run !== sequence || motionReduced()) return;
      const image = new Image();
      image.alt = '';
      image.className = 'cover-alt';
      image.src = api.previewUrl(others[index++ % others.length], 640);
      try { await image.decode(); } catch { return; }
      if (!cover.isConnected || run !== sequence || motionReduced()) return;
      const prev = active;
      active = image;
      cover.append(image);
      const fade = image.animate([{ opacity: 0 }, { opacity: 1 }], { duration: 460, easing: 'ease-out' });
      fade.onfinish = () => prev?.remove();
      if (others.length > 1) timer = setTimeout(swap, 1900);
    }
    timer = setTimeout(swap, 700);
  });
  cover.addEventListener('pointerleave', () => {
    clearTimeout(timer);
    sequence++;
    const last = active;
    active = null;
    if (last) {
      const current = Number(getComputedStyle(last).opacity);
      last.getAnimations().forEach(a => a.cancel());
      cover.querySelectorAll('.cover-alt').forEach(image => { if (image !== last) image.remove(); });
      last.animate([{ opacity: current }, { opacity: 0 }], { duration: motionReduced() ? 0 : 240 }).onfinish = () => last.remove();
    }
  });
}

export function coverPicker(title, photos, current, onChoose) {
  const form = openDialog(`<h2>${t('Выбрать обложку')}</h2><p class="muted">${escapeHtml(title)}</p>
    <div class="cover-picker"></div>
    <div class="buttons"><button value="cancel" class="btn">${t('Отмена')}</button>
      <button value="reset" class="btn">${t('Автоматически')}</button>
      <button value="save" class="btn primary">${t('Сохранить')}</button></div>`,
  async (data, action) => {
    const id = action === 'reset' ? null : data.get('cover');
    if (!id && action !== 'reset') return false;
    await onChoose(id);
    return true;
  });
  const box = form.querySelector('.cover-picker');
  const save = form.querySelector('[value=save]');
  const choices = [...new Map(photos.map(p => [p.id, p])).values()];
  let offset = 0;
  save.disabled = true;
  function page() {
    const items = choices.slice(offset, offset + 60);
    offset += items.length;
    box.insertAdjacentHTML('beforeend', items.map(p => `<label>
      <input type="radio" name="cover" value="${escapeHtml(p.id)}" aria-label="${escapeHtml(p.path ?? p.id)}" ${p.id === current ? 'checked' : ''}>
      <img alt="" src="${api.previewUrl(p.id, 320)}" loading="lazy"></label>`).join(''));
    if (offset < choices.length) {
      const more = Object.assign(document.createElement('button'), { type: 'button', className: 'btn', textContent: t('Показать ещё') });
      more.onclick = () => { more.remove(); page(); };
      box.append(more);
    }
    save.disabled = !box.querySelector(':checked');
  }
  page();
  box.onchange = () => { save.disabled = false; };
}

export function cardTools(card, shoot, refresh) {
  const pin = shoot.pinned ? t('Открепить') : t('Закрепить');
  const archive = shoot.archived ? t('Вернуть из архива') : t('В архив');
  const tools = document.createElement('div');
  tools.className = 'card-tools';
  tools.innerHTML = `<button type="button" class="icon-btn" data-pin aria-pressed="${!!shoot.pinned}" title="${pin}" aria-label="${pin}">${icon('pin')}</button>
    <button type="button" class="icon-btn" data-cover title="${t('Выбрать обложку')}" aria-label="${t('Выбрать обложку')}">${icon('image')}</button>
    <button type="button" class="icon-btn" data-archive title="${archive}" aria-label="${archive}">${icon(shoot.archived ? 'undo' : 'archive')}</button>`;
  card.append(tools);
  async function change(patch) {
    await api.libraryChange(shoot.id, patch);
    await refresh();
  }
  tools.querySelector('button[data-pin]').addEventListener('click', () => change({ pinned: !shoot.pinned }).catch(reportError));
  tools.querySelector('[data-archive]').addEventListener('click', () => {
    change({ archived: !shoot.archived }).then(() => {
      toast(shoot.archived ? t('Съёмка возвращена') : t('Съёмка в архиве'), 'info', 5000,
        { actions: [{ label: t('Отменить'), run: () => change({ archived: !!shoot.archived }).catch(reportError) }] });
    }).catch(reportError);
  });
  const button = /** @type {HTMLButtonElement} */ (tools.querySelector('[data-cover]'));
  button.disabled = !shoot.photos;
  button.onclick = async () => {
    button.disabled = true;
    try {
      const { photos } = await api.photos(shoot.id);
      if (tools.isConnected) coverPicker(shoot.name, photos, shoot.cover, cover => change({ cover }));
    } catch (e) { reportError(e); }
    finally { button.disabled = false; }
  };
}
