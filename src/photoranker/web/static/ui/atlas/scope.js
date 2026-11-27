// Область Атласа (docs/ATLAS.md, раздел 2): что показывать — вся библиотека, одна или несколько
// съёмок, альбомы и коллекции. Выбор — кнопкой «Съёмки» на панели Атласа (O): список с
// галочками выпадает под ней, Атлас перестраивается сам вскоре после последней галочки.
import { plural as pluralRaw } from '../core.js';
import { locale, num, t } from '../i18n.js';
import { escapeHtml } from '../shell.js';

let cached = null;
// «20 000 кадров», а не «20000 кадров»
const plural = (n, ...forms) => pluralRaw(n, ...forms).replace(/^\d+/, num(n));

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
  if (!p) return t('Вся библиотека');
  const names = [
    ...options.shoots.filter((s) => p.shoots.has(s.id)).map((s) => s.name),
    ...options.collections.filter((c) => p.groups.has(c.id)).map((c) => c.name),
  ];
  if (names.length === 1) return names[0];
  const parts = [];
  if (p.shoots.size) parts.push(plural(p.shoots.size, 'съёмка', 'съёмки', 'съёмок'));
  if (p.groups.size) parts.push(plural(p.groups.size, 'альбом', 'альбома', 'альбомов'));
  return (parts.length === 2 ? t('{a} и {b}', { a: parts[0], b: parts[1] }) : parts[0]) || t('Вся библиотека');
}

/** Подпись кнопки: одна съёмка или альбом — его имя; иначе «Съёмки: 3 из 12», «Все съёмки · 12». */
export function scopeButtonText(scope, options) {
  const p = parseScope(scope);
  const total = options.shoots.length;
  if (!p) return total === 1 ? options.shoots[0].name : total ? t('Все съёмки · {n}', { n: num(total) }) : t('Вся библиотека');
  if (p.shoots.size + p.groups.size === 1) return scopeTitle(scope, options);
  const albums = p.groups.size ? ` + ${plural(p.groups.size, 'альбом', 'альбома', 'альбомов')}` : '';
  return p.shoots.size ? `${t('Съёмки: {n} из {total}', { n: p.shoots.size, total })}${albums}` : plural(p.groups.size, 'альбом', 'альбома', 'альбомов');
}

const day = (sec) => (Number.isFinite(sec) ? new Date(sec * 1000).toLocaleDateString(locale, { timeZone: 'UTC', day: 'numeric', month: 'short', year: 'numeric' }) : null);

const APPLY_AFTER = 450; // мс после последней галочки: щелчки подряд — одна перестройка

/** Открытый список: живёт в <body> и переживает перестройку Атласа (новая кнопка его подхватывает). */
let pop = null;

/**
 * Кнопка «Съёмки» для панели Атласа. scope — нынешняя область; apply(scope) — сменить её
 * (Атлас перестраивается и создаёт новую кнопку — открытый список переходит к ней).
 */
export function scopeButton(scope, apply) {
  const btn = Object.assign(document.createElement('button'), { type: 'button', className: 'btn atlas-scope-btn', title: t('Какие съёмки и альбомы показать в Атласе (O)') });
  btn.setAttribute('aria-haspopup', 'dialog');
  btn.setAttribute('aria-expanded', 'false');
  btn.innerHTML = `<span class="atlas-scope-icon" aria-hidden="true">▤</span><span class="atlas-scope-name">${t('Съёмки')}</span><span class="atlas-scope-caret" aria-hidden="true">▾</span>`;
  btn.addEventListener('click', () => (pop?.open ? pop.close() : openScope(btn, scope, apply)));
  scopeOptions().then((o) => { btn.querySelector('.atlas-scope-name').textContent = scopeButtonText(scope, o); }).catch(() => {});
  if (pop?.open) pop.adopt(btn, scope, apply);
  return btn;
}

/** Открыть или закрыть список у кнопки (клавиша O). */
export function toggleScope(btn, scope, apply) {
  if (pop?.open) pop.close();
  else openScope(btn, scope, apply);
}

async function openScope(btn, scope, apply) {
  const opts = await scopeOptions(true);
  pop?.close();
  pop = new ScopePop(opts);
  pop.adopt(btn, scope, apply);
}

class ScopePop {
  constructor(opts) {
    this.opts = opts;
    this.open = true;
    this.timer = null;
    this.el = document.createElement('div');
    this.el.className = 'scope-pop';
    this.el.setAttribute('role', 'dialog');
    this.el.setAttribute('aria-label', t('Что показать в Атласе'));
    const row = (kind, it) => {
      const range = kind === 'shoot' ? [day(it.first), day(it.last)].filter(Boolean) : [];
      const when = range.length === 2 && range[0] !== range[1] ? `${range[0]} — ${range[1]}` : range[0] ?? '';
      const count = it.photos != null ? plural(it.photos, 'кадр', 'кадра', 'кадров') : (it.kind === 'album' ? t('умный альбом') : '');
      return `<li data-name="${escapeHtml(it.name.toLocaleLowerCase('ru'))}"><label class="scope-row">
        <input type="checkbox" data-kind="${kind}" value="${escapeHtml(it.id)}">
        ${kind === 'shoot' && it.cover ? `<img alt="" loading="lazy" src="/api/v1/photos/${encodeURIComponent(it.cover)}/preview?max=128">` : '<span class="scope-icon">▤</span>'}
        <span class="scope-name">${escapeHtml(it.name)}</span>
        <span class="muted">${escapeHtml([count, when].filter(Boolean).join(' · '))}</span></label></li>`;
    };
    this.el.innerHTML = `
      <div class="scope-tools">
        <input type="search" class="scope-filter" placeholder="${t('Найти съёмку или альбом')}" autocomplete="off" aria-label="${t('Найти съёмку или альбом')}">
        <button type="button" class="btn" data-all>${t('Все')}</button><button type="button" class="btn" data-none>${t('Ничего')}</button>
      </div>
      <div class="scope-lists">
        <h3>${t('Съёмки')} <span class="muted">${opts.shoots.length}</span></h3>
        <ul>${opts.shoots.map((s) => row('shoot', s)).join('') || `<li class="muted">${t('съёмок нет')}</li>`}</ul>
        ${opts.collections.length ? `<h3>${t('Альбомы и коллекции')} <span class="muted">${opts.collections.length}</span></h3>
        <ul>${opts.collections.map((c) => row('group', c)).join('')}</ul>` : ''}
      </div>
      <p class="scope-summary muted" aria-live="polite"></p>`;
    this.el.addEventListener('change', () => this.changed());
    this.el.querySelector('[data-all]').addEventListener('click', () => {
      for (const b of this.boxes()) if (b.dataset.kind === 'shoot' && !b.closest('li').hidden) b.checked = true;
      this.changed();
    });
    this.el.querySelector('[data-none]').addEventListener('click', () => { for (const b of this.boxes()) b.checked = false; this.changed(); });
    this.el.querySelector('.scope-filter').addEventListener('input', (e) => {
      const q = e.target.value.trim().toLocaleLowerCase('ru');
      for (const li of this.el.querySelectorAll('li[data-name]')) li.hidden = Boolean(q) && !li.dataset.name.includes(q);
    });
    this.el.addEventListener('keydown', (e) => { if (e.key === 'Escape') { e.preventDefault(); this.close(); this.btn?.focus(); } });
    this.onDown = (e) => { if (!this.el.contains(e.target) && !this.btn?.contains(e.target)) this.close(); };
    this.onPlace = () => this.place();
    this.onRoute = () => { if (!location.hash.startsWith('#/atlas')) this.close(); };
    document.addEventListener('pointerdown', this.onDown, true);
    window.addEventListener('resize', this.onPlace);
    window.addEventListener('hashchange', this.onRoute);
    document.body.append(this.el);
  }

  boxes() { return [...this.el.querySelectorAll('input[type=checkbox]')]; }

  /** Кнопка (новая после перестройки Атласа) и нынешняя область: галочки — по ней. */
  adopt(btn, scope, apply) {
    this.btn?.setAttribute('aria-expanded', 'false');
    this.btn = btn;
    this.apply = apply;
    btn.setAttribute('aria-expanded', 'true');
    if (!this.timer) {
      const p = parseScope(scope);
      for (const b of this.boxes()) {
        b.checked = b.dataset.kind === 'shoot' ? !p || p.shoots.has(b.value) : Boolean(p?.groups.has(b.value));
      }
    }
    this.summary();
    requestAnimationFrame(() => this.place());
    if (!this.el.contains(document.activeElement)) this.el.querySelector('.scope-filter').focus({ preventScroll: true });
  }

  place() {
    if (!this.btn?.isConnected) return;
    const r = this.btn.getBoundingClientRect();
    const width = Math.min(460, innerWidth - 24);
    this.el.style.width = `${width}px`;
    this.el.style.left = `${Math.max(12, Math.min(r.left, innerWidth - width - 12))}px`;
    this.el.style.top = `${r.bottom + 6}px`;
    this.el.style.maxHeight = `${Math.max(220, innerHeight - r.bottom - 18)}px`;
  }

  chosen() {
    const on = this.boxes().filter((b) => b.checked);
    return {
      shoots: new Set(on.filter((b) => b.dataset.kind === 'shoot').map((b) => b.value)),
      groups: new Set(on.filter((b) => b.dataset.kind === 'group').map((b) => b.value)),
    };
  }

  summary() {
    const { shoots, groups } = this.chosen();
    const total = this.opts.shoots.length;
    const frames = [...shoots].reduce((a, id) => a + (this.opts.shoots.find((x) => x.id === id)?.photos ?? 0), 0);
    const text = !shoots.size && !groups.size
      ? t('Ничего не выбрано — отметьте хотя бы одну съёмку или альбом')
      : shoots.size === total && !groups.size
        ? `${t('Вся библиотека')} · ${plural(frames, 'кадр', 'кадра', 'кадров')}`
        : this.chosenText(shoots, groups, frames);
    this.el.querySelector('.scope-summary').textContent = text;
    this.el.classList.toggle('empty-choice', !shoots.size && !groups.size);
  }

  /** «Выбрано: 2 съёмки и 1 альбом · 840 кадров и кадры альбомов». */
  chosenText(shoots, groups, frames) {
    const s = shoots.size ? plural(shoots.size, 'съёмка', 'съёмки', 'съёмок') : '';
    const g = groups.size ? plural(groups.size, 'альбом', 'альбома', 'альбомов') : '';
    const what = s && g ? t('{a} и {b}', { a: s, b: g }) : s || g;
    const photos = plural(frames, 'кадр', 'кадра', 'кадров');
    const count = !shoots.size ? '' : groups.size ? t('{photos} и кадры альбомов', { photos }) : photos;
    return t('Выбрано: {what}', { what }) + (count ? ` · ${count}` : '');
  }

  changed() {
    this.summary();
    clearTimeout(this.timer);
    this.timer = setTimeout(() => this.commit(), APPLY_AFTER);
  }

  /** Применить выбранное (пустой выбор не применяется — Атлас остаётся прежним). */
  commit() {
    clearTimeout(this.timer);
    this.timer = null;
    const { shoots, groups } = this.chosen();
    if (!shoots.size && !groups.size) return;
    this.apply?.(buildScope(shoots, groups, this.opts.shoots.length));
  }

  close() {
    if (!this.open) return;
    if (this.timer) this.commit();
    this.open = false;
    this.btn?.setAttribute('aria-expanded', 'false');
    document.removeEventListener('pointerdown', this.onDown, true);
    window.removeEventListener('resize', this.onPlace);
    window.removeEventListener('hashchange', this.onRoute);
    this.el.remove();
    if (pop === this) pop = null;
  }
}
