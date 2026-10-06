// Чистая логика страницы разметки: без DOM и сети. Проверяется тестами node --test
// (tests/web/core.test.mjs), страница только рисует и вызывает эти функции.

export const PREVIEW_SIZES = [320, 1280, 1920, 2560, 3840];

/** Ближайший размер превью не меньше нужного (сервер кэширует только эти размеры). */
export function previewSize(px) {
  for (const size of PREVIEW_SIZES) if (size >= px) return size;
  return PREVIEW_SIZES[PREVIEW_SIZES.length - 1];
}

/**
 * Решения прохода «Серии» из номеров серий: 'new' — кадр начинает серию, 'same' —
 * продолжает серию предыдущего размеченного кадра, null — кадр ещё не размечен.
 */
export function decisionsFromSeries(series) {
  let last = null;
  return series.map((s) => {
    if (s === null || s === undefined) return null;
    const decision = last !== null && last === s ? 'same' : 'new';
    last = s;
    return decision;
  });
}

/**
 * Номера серий из решений. 'new' открывает следующую серию, 'same' продолжает последнюю
 * открытую (если открытой ещё нет — открывает первую). Номера идут подряд с 1, поэтому
 * серия всегда непрерывна по времени, как требуют правила.
 */
export function seriesFromDecisions(decisions) {
  let k = 0;
  return decisions.map((d) => {
    if (d === null) return null;
    if (d === 'new' || k === 0) k += 1;
    return k;
  });
}

/** Перенумерация в порядке первого появления: одинаковые разбиения дают одинаковый массив. */
export function canonicalSeries(series) {
  const numbers = new Map();
  return series.map((s) => {
    if (s === null || s === undefined) return null;
    if (!numbers.has(s)) numbers.set(s, numbers.size + 1);
    return numbers.get(s);
  });
}

/** Одно ли это разбиение на серии (номера могут отличаться). */
export function samePartition(a, b) {
  const ca = canonicalSeries(a);
  const cb = canonicalSeries(b);
  return ca.length === cb.length && ca.every((x, i) => x === cb[i]);
}

/** Серия → номера кадров по порядку. */
export function seriesMembers(series) {
  const members = new Map();
  series.forEach((s, i) => {
    if (s === null) return;
    if (!members.has(s)) members.set(s, []);
    members.get(s).push(i);
  });
  return members;
}

/** Следующий уровень дефекта по кругу: 0 → 1 → 2 → 0. */
export function cycleLevel(level) {
  return ((level ?? 0) + 1) % 3;
}

/** Первый неразмеченный (по серии) кадр начиная с from, по кругу; −1 — все размечены. */
export function nextUndecided(decisions, from) {
  for (let k = 0; k < decisions.length; k += 1) {
    const i = (from + k) % decisions.length;
    if (decisions[i] === null) return i;
  }
  return -1;
}

/** Разница времени съёмки для подписи: «+0,4 с», «+12 с», «+3 мин», «+2 ч». */
export function formatDelta(ms) {
  if (ms === null || Number.isNaN(ms)) return '';
  const sign = ms < 0 ? '−' : '+';
  const s = Math.abs(ms) / 1000;
  if (s < 10) return `${sign}${s.toFixed(1).replace('.', ',')} с`;
  if (s < 120) return `${sign}${Math.round(s)} с`;
  if (s < 7200) return `${sign}${Math.round(s / 60)} мин`;
  return `${sign}${Math.round(s / 3600)} ч`;
}

/** Время съёмки из строки шаблона «ГГГГ-ММ-ДД ЧЧ:ММ:СС.сс» в миллисекундах; null — нет. */
export function parseTime(text) {
  if (!text) return null;
  const m = /^(\d{4})-(\d{2})-(\d{2}) (\d{2}):(\d{2}):(\d{2})(?:\.(\d+))?$/.exec(text);
  if (!m) return null;
  const frac = m[7] ? Number(`0.${m[7]}`) : 0;
  return Date.UTC(+m[1], +m[2] - 1, +m[3], +m[4], +m[5], +m[6]) + Math.round(frac * 1000);
}

/** Отмена и повтор: хранит снимки состояния (небольшие массивы), не больше limit. */
export class History {
  constructor(limit = 300) {
    this.past = [];
    this.future = [];
    this.limit = limit;
  }

  record(state) {
    this.past.push(structuredClone(state));
    if (this.past.length > this.limit) this.past.shift();
    this.future = [];
  }

  undo(current) {
    if (this.past.length === 0) return null;
    this.future.push(structuredClone(current));
    return this.past.pop();
  }

  redo(current) {
    if (this.future.length === 0) return null;
    this.past.push(structuredClone(current));
    return this.future.pop();
  }
}
