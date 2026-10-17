// Область Атласа (docs/ATLAS.md, раздел 2): что показывать — вся библиотека, одна или несколько
// съёмок, альбомы и коллекции. Выбор — до начала работы (последний помнится: Enter — открыть
// с ним же) и в любой момент кнопкой «Область».
import { plural as pluralRaw } from '../core.js';
import { escapeHtml } from '../shell.js';

let cached = null;
// «20 000 кадров», а не «20000 кадров»
const plural = (n, ...forms) => pluralRaw(n, ...forms).replace(/^\d+/, n.toLocaleString('ru-RU'));

/** Съёмки и альбомы для выбора (GET /api/v1/atlas/scopes), один раз за страницу. */
export async function scopeOptions(force = false) {
  if (!cached || force) cached = fetch('/api/v1/atlas/scopes').then((r) => (r.ok ? r.json() : { shoots: [], collections: [] }));
  return cached;
}

/** Разбор строки области: null — вся библиотека; иначе множества съёмок и групп. */
export function parseScope(scope) {
  if (!scope || scope === 'library') return null;
  const shoots = new Set();
  const groups = new Set();
  for (const item of scope.split(',')) {
    const [kind, ...rest] = item.split(':');
    const id = rest.join(':');
    if (kind === 'shoot' && id) shoots.add(id);
    if (kind === 'group' && id) groups.add(id);
  }
  return { shoots, groups };
}

/** Строка области из множеств: все съёмки без альбомов — «library»; иначе — по порядку
 * (как normalize_scope сервера: одна область — одна строка, события сверяются по ней). */
export function buildScope(shoots, groups, total = Infinity) {
  if (shoots.size >= total && !groups.size) return 'library';
  const out = [...[...shoots].sort().map((s) => `shoot:${s}`), ...[...groups].sort().map((g) => `group:${g}`)].join(',');
  return out || 'library';
}

export function normalizeScope(scope) {
  const p = parseScope(scope);
  return p ? buildScope(p.shoots, p.groups) : 'library';
}

/** Область без исчезнувших съёмок и альбомов; не осталось ничего — null. */
export function existingScope(scope, options) {
  const p = parseScope(scope);
  if (!p) return 'library';
  const shoots = new Set([...p.shoots].filter((id) => options.shoots.some((s) => s.id === id)));
  const groups = new Set([...p.groups].filter((id) => options.collections.some((c) => c.id === id)));
  return shoots.size || groups.size ? buildScope(shoots, groups, options.shoots.length) : null;
}

/** Подпись области: «Вся библиотека», имя съёмки, «3 съёмки и 1 альбом». */
export function scopeTitle(scope, options) {
  const p = parseScope(scope);
  if (!p) return 'Вся библиотека';
  const names = [
    ...options.shoots.filter((s) => p.shoots.has(s.id)).map((s) => s.name),
    ...options.collections.filter((c) => p.groups.has(c.id)).map((c) => c.name),
  ];
  if (names.length === 1) return names[0];
  const parts = [];
  if (p.shoots.size) parts.push(plural(p.shoots.size, 'съёмка', 'съёмки', 'съёмок'));
  if (p.groups.size) parts.push(plural(p.groups.size, 'альбом', 'альбома', 'альбомов'));
  return parts.join(' и ') || 'Вся библиотека';
}

const day = (sec) => (Number.isFinite(sec) ? new Date(sec * 1000).toLocaleDateString('ru-RU', { timeZone: 'UTC', day: 'numeric', month: 'short', year: 'numeric' }) : null);

/**
 * Окно выбора области; Promise<{ scope, ask } | null — отказ>. current — нынешняя область,
 * ask — спрашивать ли при каждом входе в Атлас (иначе открывается последняя выбранная).
 */
export async function chooseScope(current, { first = false, ask = true } = {}) {
  const opts = await scopeOptions(true);
  const total = opts.shoots.length;
  const p = parseScope(current);
  const shoots = new Set(p ? [...p.shoots].filter((id) => opts.shoots.some((s) => s.id === id)) : opts.shoots.map((s) => s.id));
  const groups = new Set(p ? [...p.groups].filter((id) => opts.collections.some((c) => c.id === id)) : []);
  const dlg = document.querySelector('#dialog');
  return new Promise((resolve) => {
    const row = (kind, it, on) => {
      const range = kind === 'shoot' ? [day(it.first), day(it.last)].filter(Boolean) : [];
      const when = range.length === 2 && range[0] !== range[1] ? `${range[0]} — ${range[1]}` : range[0] ?? '';
      const count = it.photos != null ? plural(it.photos, 'кадр', 'кадра', 'кадров') : (it.kind === 'album' ? 'умный альбом' : '');
      return `<li data-name="${escapeHtml(it.name.toLocaleLowerCase('ru'))}"><label class="scope-row">
        <input type="checkbox" data-kind="${kind}" value="${escapeHtml(it.id)}" ${on ? 'checked' : ''}>
        ${kind === 'shoot' && it.cover ? `<img alt="" loading="lazy" src="/api/v1/photos/${encodeURIComponent(it.cover)}/preview?max=128">` : '<span class="scope-icon">▤</span>'}
        <span class="scope-name">${escapeHtml(it.name)}</span>
        <span class="muted">${escapeHtml([count, when].filter(Boolean).join(' · '))}</span></label></li>`;
    };
    dlg.innerHTML = `<form method="dialog" class="scope-form">
      <h2 id="dialog-title">${first ? 'Атлас: что показывать' : 'Область Атласа'}</h2>
      <div class="scope-tools">
        <input type="search" class="scope-filter" placeholder="Найти съёмку или альбом" autocomplete="off">
        <button type="button" class="btn" data-all>Все</button><button type="button" class="btn" data-none>Ничего</button>
      </div>
      <div class="scope-lists">
        <h3>Съёмки <span class="muted">${total}</span></h3>
        <ul>${opts.shoots.map((s) => row('shoot', s, shoots.has(s.id))).join('') || '<li class="muted">съёмок нет</li>'}</ul>
        ${opts.collections.length ? `<h3>Альбомы и коллекции <span class="muted">${opts.collections.length}</span></h3>
        <ul>${opts.collections.map((c) => row('group', c, groups.has(c.id))).join('')}</ul>` : ''}
      </div>
      <p class="scope-summary muted" aria-live="polite"></p>
      <label class="check"><input type="checkbox" data-ask ${ask ? 'checked' : ''}> спрашивать при входе в Атлас (иначе — сразу последняя область; сменить — кнопкой «Область»)</label>
      <div class="buttons"><button class="btn" value="cancel">${first ? 'В библиотеку' : 'Отмена'}</button><button class="btn primary" value="ok">Открыть Атлас</button></div>
    </form>`;
    const form = dlg.querySelector('form');
    dlg.setAttribute('aria-labelledby', 'dialog-title');
    const boxes = () => [...form.querySelectorAll('input[type=checkbox]')];
    const summary = () => {
      const on = boxes().filter((b) => b.checked);
      const s = on.filter((b) => b.dataset.kind === 'shoot');
      const g = on.filter((b) => b.dataset.kind === 'group');
      const frames = s.reduce((a, b) => a + (opts.shoots.find((x) => x.id === b.value)?.photos ?? 0), 0);
      form.querySelector('.scope-summary').textContent = !on.length
        ? 'Ничего не выбрано'
        : s.length === total && !g.length
          ? `Вся библиотека · ${plural(frames, 'кадр', 'кадра', 'кадров')}`
          : `Выбрано: ${[s.length ? plural(s.length, 'съёмка', 'съёмки', 'съёмок') : '', g.length ? plural(g.length, 'альбом', 'альбома', 'альбомов') : ''].filter(Boolean).join(' и ')}${s.length ? ` · ${plural(frames, 'кадр', 'кадра', 'кадров')}${g.length ? ' и кадры альбомов' : ''}` : ''}`;
      form.querySelector('button[value=ok]').disabled = !on.length;
    };
    form.addEventListener('change', (e) => { if (!e.target.matches('[data-ask]')) summary(); });
    form.querySelector('[data-all]').addEventListener('click', () => { for (const b of boxes()) if (b.dataset.kind === 'shoot' && !b.closest('li').hidden) b.checked = true; summary(); });
    form.querySelector('[data-none]').addEventListener('click', () => { for (const b of boxes()) b.checked = false; summary(); });
    form.querySelector('.scope-filter').addEventListener('input', (e) => {
      const q = e.target.value.trim().toLocaleLowerCase('ru');
      for (const li of form.querySelectorAll('li[data-name]')) li.hidden = Boolean(q) && !li.dataset.name.includes(q);
    });
    let done = false;
    const finish = (value) => { if (done) return; done = true; resolve(value); };
    form.addEventListener('submit', (e) => {
      if (e.submitter?.value !== 'ok') return finish(null);
      const s = new Set(boxes().filter((b) => b.checked && b.dataset.kind === 'shoot').map((b) => b.value));
      const g = new Set(boxes().filter((b) => b.checked && b.dataset.kind === 'group').map((b) => b.value));
      finish({ scope: buildScope(s, g, total), ask: form.querySelector('[data-ask]').checked });
    });
    dlg.addEventListener('close', () => finish(null), { once: true });
    summary();
    dlg.showModal();
    form.querySelector('button[value=ok]').focus(); // Enter — открыть с прежним выбором
  });
}
