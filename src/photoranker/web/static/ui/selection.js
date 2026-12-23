import { api } from './api.js';
import { plural, groupPhotos } from './core.js';
import { exportHistoryDialog, exportSelectionDialog } from './exporting.js';
import { icon } from './icons.js';
import { num, t } from './i18n.js';
import { escapeHtml, go, openDialog, prefs, reportError, routes } from './shell.js';
import { adviceOn } from './workbench.js';

export function reviewGroups(st) {
  const { groups } = groupPhotos(st.photos, {
    grouping: st.grouping === 'none' ? 'similar' : st.grouping,
    gap: prefs.get('gap'), series: st.seriesInfo,
  });
  // Сводная строка без EXIF/анализа никогда не превращается в «отклонить все».
  return groups.flatMap(g => ['outside', 'untimed'].includes(g.key)
    ? g.photos.map(p => ({ key: p.path, photos: [p] })) : [g]);
}

export const pending = g => g.photos.some(p => p.flag === 'none');
export const disputed = g => g.photos.some(p => p.verdict?.disputed || p.verdict?.leastBad);

export function startReview(st) {
  const groups = reviewGroups(st);
  if (!groups.some(pending)) return summary(st).catch(reportError);
  go(routes.review(st.id, ''));
}

function exportEntries(st, photos) {
  const ids = new Set(photos.map(p => p.id));
  return [...ids].map(id => ({ shoot: st.id, id }));
}

export async function chooseExport(st) {
  await st.history.idle;
  const selected = exportEntries(st, st.order().filter(p => st.selection.has(p.path)));
  const picks = exportEntries(st, st.photos.filter(p => p.flag === 'pick'));
  const choice = (action, symbol, label, entries) => `<button type="button" class="source-choice" data-source="${action}" ${entries && !entries.length ? 'disabled' : ''}>
    ${icon(symbol)} <span>${label}</span>${entries ? `<b>${num(entries.length)}</b>` : icon('right')}</button>`;
  const form = openDialog(`<h2>${t('Какие кадры экспортировать?')}</h2>
    <div class="source-choices">
      ${choice('picks', 'check', t('Оставленные'), picks)}
      ${choice('selection', 'grid', t('Выделенные'), selected)}
      ${choice('atlas', 'atlas', t('Собрать подборку в Атласе'))}
    </div>
    <div class="buttons"><button type="button" data-history class="btn quiet">${t('История экспорта')}</button>
      <button value="cancel" class="btn">${t('Отмена')}</button></div>`, () => true);
  form.querySelector('[data-history]').onclick = () => exportHistoryDialog().catch(reportError);
  form.querySelectorAll('[data-source]').forEach(button => {
    button.onclick = () => {
      const mode = button.dataset.source;
      if (mode === 'atlas') {
        go(`#/atlas?scope=${encodeURIComponent(`shoot:${st.id}`)}&export=1`);
      } else {
        exportSelectionDialog(mode === 'selection' ? selected : picks).catch(reportError);
      }
    };
  });
}

// Время активной работы с этой съёмкой на этом устройстве, без скрытых вкладок и длинных пауз.
export function trackEditing(id, signal) {
  const key = `editSeconds:${id}`;
  let last = performance.now();
  let activeUntil = document.hidden ? 0 : last + 60000;
  function record() {
    const now = performance.now();
    const delta = Math.min(now, activeUntil) - last;
    if (delta > 0) prefs.set(key, (Number(prefs.get(key)) || 0) + delta / 1000);
    last = now;
  }
  const input = () => {
    const now = performance.now();
    if (now > activeUntil) { record(); last = now; }
    activeUntil = now + 60000;
  };
  for (const type of ['pointerdown', 'keydown', 'wheel']) window.addEventListener(type, input, { passive: true, signal });
  const timer = setInterval(record, 5000);
  window.addEventListener('reviewtick', record, { signal });
  document.addEventListener('visibilitychange', () => {
    record();
    if (document.hidden) activeUntil = 0;
    else input();
  }, { signal });
  window.addEventListener('pagehide', record, { signal });
  signal.addEventListener('abort', () => { clearInterval(timer); record(); }, { once: true });
}

export async function summary(st) {
  await st.history.idle;
  const counts = st.counts();
  const picks = st.photos.filter(p => p.flag === 'pick');
  const groups = reviewGroups(st);
  const remaining = groups.filter(pending);
  const unresolved = remaining.filter(disputed);
  window.dispatchEvent(new Event('reviewtick'));
  const seconds = Math.round(prefs.get(`editSeconds:${st.id}`) ?? 0);
  const duration = [Math.floor(seconds / 3600), Math.floor(seconds / 60) % 60, seconds % 60].map(v => String(v).padStart(2, '0')).join(':');
  const stat = (number, label, color = '') => `<div class="${color}"><b>${num(number)}</b>${label}</div>`;
  const gallery = [...picks].sort((a, b) => b.rating - a.rating).slice(0, 8);
  const form = openDialog(`<div class="dialog-eyebrow">${escapeHtml(st.shoot.name)}</div>
    <h2>${counts.unflagged ? t('Итоги отбора') : t('Отбор завершён')}</h2>
    ${gallery.length ? `<div class="summary-picks">${gallery.map(p => `<a href="${routes.photo(st.id, p.path)}" title="${escapeHtml(p.path)}"><img alt="${escapeHtml(p.path)}" src="${api.previewUrl(p.id, 320)}"></a>`).join('')}</div>` : ''}
    <div class="summary-stats">${stat(counts.picks, t('Оставленные'), 'pick')}${stat(counts.rejects, t('Отклонённые'), 'reject')}${stat(counts.unflagged, t('Без решения'))}</div>
    <div class="summary-row">${t('Активное время на этом устройстве')}<b>${duration}</b></div>
    ${adviceOn() && unresolved.length ? `<button type="button" class="source-choice" data-disputed>${icon('compare')} ${t('Проверить спорные серии')}<b>${unresolved.length}</b>${icon('right')}</button>` : ''}
    <div class="buttons"><button class="btn" value="cancel">${t('Закрыть')}</button>
      ${remaining.length ? `<button class="btn" type="button" data-continue>${t('Продолжить')}</button>` : ''}
      <button class="btn primary" type="button" data-picks ${picks.length ? '' : 'disabled'}>${icon('download')}${t('Экспорт оставленных')}</button></div>`, () => true);
  form.querySelector('[data-picks]').onclick = () => exportSelectionDialog(exportEntries(st, picks)).catch(reportError);
  const resume = (group) => {
    form.closest('dialog').close();
    go(routes.review(st.id, group.photos.find(p => p.flag === 'none').path));
  };
  form.querySelector('[data-continue]')?.addEventListener('click', () => resume(remaining[0]));
  form.querySelector('[data-disputed]')?.addEventListener('click', () => resume(unresolved[0]));
}

export function confirmSeries(count) {
  if (!count || prefs.get('acceptWithoutPrompt')) return Promise.resolve(true);
  return new Promise(resolve => {
    const form = openDialog(`<h2>${t('Выбрать лучший кадр?')}</h2>
      <p>${t('Текущий кадр станет лучшим. В отклонённые попадут {frames} без решения.', { frames: plural(count, 'кадр', 'кадра', 'кадров') })}</p>
      <p class="muted">${t('Оставленные дубли сохранятся. Отменить действие можно сочетанием Ctrl+Z.')}</p>
      <label class="radio"><input type="checkbox" name="remember">${t('Больше не спрашивать на этом устройстве')}</label>
      <div class="buttons"><button class="btn" value="cancel">${t('Отмена')}</button><button class="btn primary" value="accept">${t('Выбрать и отклонить остальные')}</button></div>`, data => {
      if (data.has('remember')) prefs.set('acceptWithoutPrompt', true);
      resolve(true);
      return true;
    });
    form.closest('dialog').addEventListener('close', () => resolve(false), { once: true });
  });
}
