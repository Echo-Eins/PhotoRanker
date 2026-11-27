// Язык интерфейса (docs/I18N.md): русский — исходный, английский — перевод. Строки пишутся
// по-русски прямо в коде и оборачиваются в t(); по-английски t() берёт перевод из словаря
// (i18n/en.js), а без перевода оставляет русский текст — tools/i18n_check.py ловит это заранее.
// Язык живёт на устройстве (localStorage) и в cookie photoranker_lang: по ней сервер переводит
// свои тексты — ошибки, ход задач, журнал решений, имена групп. Словарь грузится вместе со
// страницей, синхронно: многие подписи собираются ещё при загрузке модулей.
import EN from './i18n/en.js';

export const LANGS = [['ru', 'Русский'], ['en', 'English']]; // i18n: нет — имя языка на нём самом
const KEY = 'photoranker.lang';
const COOKIE = 'photoranker_lang';
const DICTS = { en: EN };

function detect() {
  if (typeof document === 'undefined') return 'ru'; // проверки в Node — исходные строки
  try {
    const saved = localStorage.getItem(KEY);
    if (saved && LANGS.some(([k]) => k === saved)) return saved;
  } catch { /* приватный режим: язык системы */ }
  const system = String(navigator.languages?.[0] ?? navigator.language ?? 'ru').toLowerCase();
  return /^(ru|uk|be|kk)\b/.test(system) ? 'ru' : 'en';
}

/** Язык страницы: 'ru' | 'en'. */
export const lang = detect();
/** Правила чисел и дат для toLocaleString: «20 000» и «7 окт.» или «20,000» и «Oct 7». */
export const locale = lang === 'en' ? 'en-US' : 'ru-RU';
const dict = DICTS[lang] ?? null;

if (typeof document !== 'undefined') {
  document.documentElement.lang = lang;
  document.cookie = `${COOKIE}=${lang}; path=/; max-age=31536000; SameSite=Strict`;
}

/** Строка на языке страницы; {имя} — подстановки из params: t('Выбрано: {n}', { n: 3 }). */
export function t(text, params) {
  let s = dict?.[text] ?? text;
  if (params) s = s.replace(/\{(\w+)\}/g, (m, k) => (k in params ? String(params[k]) : m));
  return s;
}

/** Слово при числе: русские три формы (1 кадр, 2 кадра, 5 кадров); по-английски — пара из
 * словаря по ключу «кадр|кадра|кадров»: [единственное, множественное]. */
export function pluralWord(n, one, few, many) {
  const forms = dict?.[`${one}|${few}|${many}`];
  if (Array.isArray(forms)) return Math.abs(n) === 1 ? forms[0] : forms[1];
  const n10 = n % 10;
  const n100 = n % 100;
  return n10 === 1 && n100 !== 11 ? one : n10 >= 2 && n10 <= 4 && (n100 < 12 || n100 > 14) ? few : many;
}

/** Число с разрядами по языку: 20 000 / 20,000. */
export const num = (n) => Number(n).toLocaleString(locale);

/** Сменить язык: запомнить и перезагрузить страницу (подписи собраны при загрузке модулей). */
export function setLang(next) {
  if (next === lang || !LANGS.some(([k]) => k === next)) return;
  try { localStorage.setItem(KEY, next); } catch { /* приватный режим: только cookie */ }
  document.cookie = `${COOKIE}=${next}; path=/; max-age=31536000; SameSite=Strict`;
  location.reload();
}

/** Неизменная разметка страницы (index.html): текст элементов с data-t и подсказки
 * title, aria-label, placeholder — на язык страницы. */
export function translateStatic(root = document) {
  if (!dict) return;
  for (const el of root.querySelectorAll('[data-t]')) el.textContent = t(el.textContent.trim());
  for (const attr of ['title', 'aria-label', 'placeholder']) {
    for (const el of root.querySelectorAll(`[${attr}]`)) el.setAttribute(attr, t(el.getAttribute(attr)));
  }
}
