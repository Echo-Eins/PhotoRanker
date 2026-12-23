// Выборка для экспорта: кадры любых съёмок, собранные щелчками в Атласе (docs/ATLAS.md,
// раздел «Экспорт из Атласа»). Живёт на этом устройстве (localStorage) и общая для вкладок:
// событие storage приносит правку из соседней. Ключ кадра — съёмка и кадр: один и тот же файл
// может лежать в двух съёмках.
const KEY = 'photoranker.export.v1';

const keyOf = (shoot, id) => `${shoot}\t${id}`;

function read() {
  try {
    const raw = JSON.parse(localStorage.getItem(KEY) ?? '[]');
    // по порядку добавления: последним добавленный — в конце
    return new Map((Array.isArray(raw) ? raw : []).filter((e) => e && e.s && e.p).map((e) => [keyOf(e.s, e.p), { shoot: e.s, id: e.p }]));
  } catch {
    return new Map();
  }
}

let items = read();
const listeners = new Set();

function save() {
  try {
    localStorage.setItem(KEY, JSON.stringify([...items.values()].map((e) => ({ s: e.shoot, p: e.id }))));
  } catch { /* приватный режим или место кончилось: выборка живёт до закрытия страницы */ }
  emit();
}

function emit() {
  for (const fn of listeners) fn();
}

if (typeof window !== 'undefined') {
  window.addEventListener('storage', (e) => {
    if (e.key !== KEY && e.key !== null) return;
    items = read();
    emit();
  });
}

export const exportSet = {
  get size() { return items.size; },
  has: (shoot, id) => items.has(keyOf(shoot, id)),
  /** Кадры по порядку добавления: { shoot, id }. */
  entries: () => [...items.values()],
  /** Для сервера: съёмка → её кадры. */
  byShoot() {
    const out = Object.create(null);
    for (const { shoot, id } of items.values()) (out[shoot] ??= []).push(id);
    return out;
  },
  add(list) {
    let n = 0;
    for (const { shoot, id } of list) {
      const k = keyOf(shoot, id);
      if (!items.has(k)) { items.set(k, { shoot, id }); n++; }
    }
    if (n) save();
    return n;
  },
  remove(list) {
    let n = 0;
    for (const { shoot, id } of list) if (items.delete(keyOf(shoot, id))) n++;
    if (n) save();
    return n;
  },
  /** Все уже в выборке — убрать их; иначе — добавить недостающие. Возвращает, что сделано. */
  toggle(list) {
    if (list.length && list.every(({ shoot, id }) => items.has(keyOf(shoot, id)))) {
      this.remove(list);
      return 'removed';
    }
    this.add(list);
    return 'added';
  },
  /** Очистить; возвращает прежнее — для «Вернуть». */
  clear() {
    const before = this.entries();
    items = new Map();
    save();
    return before;
  },
  on(fn) {
    listeners.add(fn);
    return () => listeners.delete(fn);
  },
};
