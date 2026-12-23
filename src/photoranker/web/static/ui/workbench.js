import { presentationControls, setPresentation } from './presentation.js';
import { icon } from './icons.js';
import { LANGS, lang, setLang, t } from './i18n.js';
import { openDialog, prefs } from './shell.js';

export const motionReduced = () => prefs.get('motion') === 'reduce'
  || (prefs.get('motion') !== 'full' && matchMedia('(prefers-reduced-motion: reduce)').matches);

function applyPreferences() {
  document.body.dataset.density = prefs.get('density') ?? 'comfortable';
  document.body.dataset.motion = motionReduced() ? 'reduce' : 'full';
  document.body.classList.toggle('rail-expanded', Boolean(prefs.get('railExpanded')));
  applyAdvice();
  const b = document.querySelector('#rail-toggle');
  b?.setAttribute('aria-expanded', String(Boolean(prefs.get('railExpanded'))));
}

/** Подсказки системы на экране или нет (слепой отбор): всё, что предлагает система, —
 *  с классом advice и скрывается одним правилом стилей. */
export function applyAdvice() {
  document.body.dataset.advice = prefs.get('advice') === false ? 'off' : 'on';
}

export const adviceOn = () => prefs.get('advice') !== false;

export function setScreen(name) {
  if (document.body.classList.contains('immersive')) setPresentation(false);
  document.body.dataset.screen = name;
  document.querySelectorAll('.rail-link').forEach((a) => {
    const on = a.dataset.screen === name || (a.dataset.screen === 'library' && ['shoot', 'photo', 'compare', 'review'].includes(name));
    if (on) a.setAttribute('aria-current', 'page'); else a.removeAttribute('aria-current');
  });
}

export function rememberView(shoot, path = null, review = false) {
  const previous = prefs.get('recentViews') ?? [];
  const recent = previous.filter((x) => x.id !== shoot.id);
  const last = previous.find(x => x.id === shoot.id);
  recent.unshift({ id: shoot.id, name: shoot.name, path: path ?? last?.path ?? null, review: path ? review : !!last?.review, time: Date.now() });
  prefs.set('recentViews', recent.slice(0, 20));
}

/** Кнопка языка в левой панели: два языка — щелчок переключает. Подсказка — на обоих
 * языках: найти её должен и тот, кто не читает нынешний. */
const LANG_LABEL = 'Язык · Language'; // i18n: нет — подпись на обоих языках: найдёт и тот, кто не читает нынешний

function installLanguage() {
  const b = document.querySelector('#lang-button');
  const other = lang === 'ru' ? 'en' : 'ru';
  b.querySelector('.rail-lang').textContent = lang.toUpperCase();
  b.title = lang === 'ru' ? 'Язык: русский · Switch to English' : 'Language: English · Переключить на русский'; // i18n: нет — подсказка на обоих языках
  b.onclick = () => setLang(other);
}

export function installWorkbench() {
  document.querySelector('.skip-link').onclick = (e) => { e.preventDefault(); document.querySelector('#view').focus(); };
  document.querySelectorAll('[data-icon]').forEach((el) => { el.innerHTML = icon(el.dataset.icon); });
  applyPreferences();
  installLanguage();
  matchMedia('(prefers-reduced-motion: reduce)').addEventListener('change', () => {
    applyPreferences(); window.dispatchEvent(new CustomEvent('appearancechange'));
  });
  document.querySelector('#rail-toggle').onclick = () => {
    prefs.set('railExpanded', !prefs.get('railExpanded')); applyPreferences();
  };
  presentationControls();
  document.querySelector('#focus-mode').onclick = () => setPresentation(!document.body.classList.contains('focus-mode'));
  document.querySelector('#appearance-button').onclick = () => {
    const form = openDialog(`<div class="dialog-eyebrow">${t('РАБОЧЕЕ ПРОСТРАНСТВО')}</div><h2>${t('Настроить под себя')}</h2>
      <p class="muted">${t('Параметры сохраняются на этом устройстве.')}</p>
      <label class="field"><span>${t('Плотность интерфейса')}</span><select name="density"><option value="comfortable">${t('Комфортная')}</option><option value="compact">${t('Компактная')}</option></select></label>
      <label class="field"><span>${LANG_LABEL}</span><select name="lang">${LANGS.map(([k, v]) => `<option value="${k}">${v}</option>`).join('')}</select></label>
      <label class="field"><span>${t('Движение')}</span><select name="motion"><option value="system">${t('Как в системе')}</option><option value="full">${t('Плавные переходы')}</option><option value="reduce">${t('Минимум анимации')}</option></select></label>
      <label class="radio"><input type="checkbox" name="advance">${t('После решения переходить к следующему кадру')}</label>
      <label class="radio"><input type="checkbox" name="confirmSeries">${t('Подтверждать отклонение остальных кадров серии')}</label>
      <label class="radio"><input type="checkbox" name="personal">${t('По сериям: учитывать мой выбор среди равноценных кадров')}</label>
      <p class="note">${t('После трёх серий с оставленными и отклонёнными кадрами порядок кандидатов учитывает ваш выбор в этой съёмке.')}</p>
      <div class="buttons"><button class="btn" value="cancel">${t('Отмена')}</button><button class="btn primary" value="save">${t('Сохранить')}</button></div>`, (data) => {
      prefs.set('density', data.get('density')); prefs.set('motion', data.get('motion'));
      prefs.set('advance', Boolean(data.get('advance'))); applyPreferences();
      window.dispatchEvent(new CustomEvent('appearancechange'));
      prefs.set('acceptWithoutPrompt', !data.has('confirmSeries'));
      prefs.set('personalReview', data.has('personal'));
      setLang(String(data.get('lang'))); // другой язык — перезагрузка страницы
      return true;
    });
    form.elements.density.value = prefs.get('density') ?? 'comfortable';
    form.elements.lang.value = lang;
    form.elements.motion.value = prefs.get('motion') ?? 'system';
    form.elements.confirmSeries.checked = !prefs.get('acceptWithoutPrompt');
    form.elements.personal.checked = Boolean(prefs.get('personalReview'));
    form.elements.advance.checked = prefs.get('advance');
  };
}

/** Изменение ширины инспектора мышью и клавиатурой; подписки принадлежат экрану. */
export function resizePanel(panel, { key = 'panelWidth', min = 290, max = 520 } = {}) {
  const handle = document.createElement('div');
  handle.className = 'panel-resizer'; handle.tabIndex = 0;
  handle.setAttribute('role', 'separator'); handle.setAttribute('aria-orientation', 'vertical');
  handle.setAttribute('aria-label', t('Ширина панели сведений'));
  const controller = new AbortController(), { signal } = controller;
  const set = (width) => {
    const n = Math.max(min, Math.min(max, width));
    panel.style.setProperty('--inspector-width', `${n}px`);
    handle.setAttribute('aria-valuenow', String(n));
    handle.setAttribute('aria-valuemin', String(min)); handle.setAttribute('aria-valuemax', String(max));
    prefs.set(key, n);
  };
  set(Number(prefs.get(key)) || 344);
  panel.before(handle);
  let drag = null;
  handle.addEventListener('pointerdown', (e) => {
    if (e.button !== 0) return;
    drag = { x: e.clientX, width: panel.getBoundingClientRect().width };
    handle.setPointerCapture(e.pointerId); e.preventDefault();
    handle.classList.add('dragging');
  }, { signal });
  handle.addEventListener('pointermove', (e) => { if (drag) set(drag.width + drag.x - e.clientX); }, { signal });
  const stop = () => { drag = null; handle.classList.remove('dragging'); };
  handle.addEventListener('pointerup', stop, { signal });
  handle.addEventListener('pointercancel', stop, { signal });
  handle.addEventListener('keydown', (e) => {
    if (!['ArrowLeft', 'ArrowRight', 'Home', 'End'].includes(e.key)) return;
    e.preventDefault();
    set(e.key === 'Home' ? min : e.key === 'End' ? max : Number(prefs.get(key)) + (e.key === 'ArrowLeft' ? 20 : -20));
  }, { signal });
  return () => { controller.abort(); handle.remove(); };
}
