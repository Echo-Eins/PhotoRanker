// Последовательная проверка работает с полными сериями съёмки, независимо от фильтров сетки.
import { api } from './api.js';
import { findingText, keyAction, relativeSync, seriesAcceptPlan } from './core.js';
import { icon } from './icons.js';
import { t } from './i18n.js';
import { confirmSeries, disputed, pending, reviewGroups, summary } from './selection.js';
import { escapeHtml, go, prefs, reportError, routes, setCrumbs } from './shell.js';
import { Stage } from './viewer.js';
import { adviceOn, rememberView } from './workbench.js';

// Явные предпочтения считаются заново по сохранённым решениям, в том числе после отмены.
// При равном качестве можно учесть выбор фотографа среди уже разобранных дублей.
function traits(p) {
  const issues = p.verdict?.findings ?? [];
  const severity = key => Math.max(0, ...issues.filter(([code]) => code.startsWith(key)).map(([, value]) => value));
  return [p.verdict?.sharpness ?? 0, -(p.closed ?? 0), -severity('exposure.'), -severity('crop.'), -severity('blur.')];
}

function preferences(groups, current) {
  const weights = [0, 0, 0, 0, 0];
  let samples = 0;
  for (const group of groups) {
    if (group === current) continue;
    const picked = group.photos.find(p => p.choice === 'best') ?? group.photos.find(p => p.flag === 'pick');
    const others = group.photos.filter(p => p.flag === 'reject' && p.verdict?.analyzed);
    if (!picked?.verdict?.analyzed || !others.length) continue;
    const good = traits(picked);
    for (const p of others) {
      traits(p).forEach((value, i) => { weights[i] += Math.sign(good[i] - value) / others.length; });
    }
    samples++;
  }
  return { samples, weights };
}

function suggestion(group, profile) {
  const free = group.photos.filter(p => p.flag === 'none');
  const pool = free.length ? free : group.photos;
  if (!adviceOn()) return pool[0];
  const standard = pool.find(p => p.verdict?.best) ?? pool.find(p => p.verdict?.leastBad) ?? pool[0];
  if (!profile || profile.samples < 3 || !standard.verdict?.disputed) return standard;
  const equivalent = pool.filter(p => p.verdict?.best || p.verdict?.outcome === 'equal');
  const score = p => traits(p).reduce((sum, v, i) => sum + v * profile.weights[i], 0);
  return equivalent.reduce((best, p) => score(p) > score(best) ? p : best, standard);
}

export class SeriesReview {
  constructor(root, st, path) {
    this.st = st;
    this.root = root;
    this.active = 0;
    this.slots = [];
    setCrumbs([{ text: t('Библиотека'), href: routes.library() }, { text: st.shoot.name, href: routes.shoot(st.id) }, { text: t('По сериям') }]);
    document.querySelector('#toolbar').innerHTML = `<a class="btn" href="${routes.shoot(st.id)}">${icon('grid')}${t('Сетка')}</a>
      <button class="icon-btn" data-review="prev" title="${t('Предыдущая серия')}">${icon('left')}</button>
      <strong data-position></strong>
      <button class="icon-btn" data-review="next" title="${t('Следующая серия')}">${icon('right')}</button>
      <span class="review-progress muted"></span><span class="spacer"></span>
      <button class="btn" data-review="zoom">100 %</button>
      <button class="btn" data-review="summary">${icon('trace')}${t('Итоги')}</button>`;
    root.innerHTML = `<div class="review-work">
      <div class="review-pair"></div><div class="review-strip"></div>
      <div class="review-choices">
        <button class="icon-btn" data-review="undo" title="${t('Отменить решение')}">${icon('undo')}</button>
        <button class="btn pick" data-review="pick">${icon('check')}${t('Оставить')} <kbd>P</kbd></button>
        <button class="btn reject" data-review="reject">${icon('close')}${t('Отклонить')} <kbd>X</kbd></button>
        <button class="btn primary" data-review="accept"></button>
        <button class="btn" data-review="skip">${t('Пропустить')} <kbd>N</kbd></button>
      </div></div>`;
    this.pair = root.querySelector('.review-pair');
    for (let i = 0; i < 2; i++) {
      const pane = document.createElement('section');
      pane.className = 'review-pane';
      pane.innerHTML = '<header></header><div></div>';
      this.pair.append(pane);
      pane.onpointerdown = () => this.activate(i);
      const stage = new Stage(pane.lastElementChild, { onUserView: (before, after) => {
        const other = this.slots[1 - i];
        if (other?.photo) other.stage.setView(relativeSync(other.stage.view, other.stage.dims, before, after, stage.dims));
      } });
      stage.shootId = st.id;
      this.slots.push({ pane, stage, photo: null });
    }
    const actions = /** @type {NodeListOf<HTMLButtonElement>} */ (document.querySelectorAll('[data-review]'));
    this.controls = new Map([...actions].map(b => [b.dataset.review, b]));
    for (const b of actions) {
      if (b.title) b.setAttribute('aria-label', b.title);
    }
    for (const [action, b] of this.controls) b.onclick = () => this.act(action).catch(reportError);
    this.strip = root.querySelector('.review-strip');
    this.resize = new ResizeObserver(() => this.reveal());
    this.resize.observe(this.strip);
    this.strip.onclick = e => {
      const button = e.target.closest('button');
      if (!button || this.busy) return;
      this.choose(this.group.photos[Number(button.dataset.index)]);
    };
    this.unsubscribe = st.subscribe(() => {
      if (!this.busy) this.render(this.path);
    });
    this.render(path);
    const chosen = this.group?.photos.find(p => p.path === path && p.flag === 'none');
    if (chosen) this.choose(chosen);
  }

  render(path) {
    if (!this.root.isConnected) return;
    this.groups = reviewGroups(this.st);
    if (!this.groups.length) return go(routes.shoot(this.st.id));
    const match = this.groups.find(g => g.photos.some(p => p.path === path));
    const first = this.groups.find(g => pending(g) && g.photos.length > 1);
    this.group = match ?? first ?? this.groups.find(pending) ?? this.groups[0];
    const profile = prefs.get('personalReview') && adviceOn() ? preferences(this.groups, this.group) : null;
    const primary = suggestion(this.group, profile);
    this.preferred = primary !== suggestion(this.group, null) ? primary : null;
    this.index = this.groups.indexOf(this.group);
    const others = this.group.photos.filter(p => p !== primary);
    if (adviceOn()) others.sort((a, b) => (a.verdict?.rank ?? Infinity) - (b.verdict?.rank ?? Infinity));
    const previous = this.slots.map(slot => this.group.photos.find(p => p.path === slot.photo?.path));
    const same = previous[0] && previous.some(p => p?.path === path);
    this.show(0, same ? previous[0] : primary);
    this.show(1, same && previous[1] ? previous[1] : others.find(p => p.flag === 'none') ?? others[0]);
    this.root.style.setProperty('--review-progress', `${100 * this.groups.filter(g => !pending(g)).length / this.groups.length}%`);
    this.controls.get('prev').disabled = this.index === 0;
    this.controls.get('next').disabled = this.index === this.groups.length - 1;
    this.controls.get('undo').disabled = !this.st.history.done.length;
    document.querySelector('[data-position]').textContent = t('Серия {n} из {total}', { n: this.index + 1, total: this.groups.length });
    const check = this.groups.filter(g => pending(g) && disputed(g)).length;
    const progress = document.querySelector('.review-progress');
    progress.textContent = t('Оставлено {n}', { n: this.st.counts().picks }) + (adviceOn() ? ' · ' + t('Спорных серий осталось {n}', { n: check }) : '');
    if (profile) progress.setAttribute('title', t('Для порядка равноценных кадров учтено серий: {n}', { n: profile.samples }));
    this.strip.innerHTML = this.group.photos.map((p, i) => `<button type="button" class="${p.flag}" data-index="${i}" title="${escapeHtml(p.path)}"><img alt="${escapeHtml(p.path)}" loading="lazy" src="${api.previewUrl(p.id, 320)}">${p.flag === 'pick' ? icon('check') : ''}</button>`).join('');
    this.activate(same && previous[this.active] ? this.active : 0);
  }

  show(index, photo) {
    const slot = this.slots[index];
    slot.pane.hidden = !photo;
    if (photo) {
      if (slot.photo?.id !== photo.id) slot.stage.setPhoto(photo);
      const label = photo === this.preferred ? t('По вашему выбору') : photo.verdict?.best ? t('Выбор системы') : '';
      const issue = photo.verdict?.findings[0]?.[0];
      const hint = adviceOn() ? label || (issue ? findingText(issue) : '') : '';
      slot.pane.firstElementChild.innerHTML = `<span>${escapeHtml(photo.path.split('/').at(-1))}</span><b>${escapeHtml(hint)}</b>${photo.flag !== 'none' ? icon(photo.flag === 'pick' ? 'check' : 'close', photo.flag) : ''}`;
    }
    slot.photo = photo;
  }

  activate(index) {
    if (!this.slots[index]?.photo || this.busy) return;
    this.active = index;
    this.slots.forEach((s, i) => s.pane.classList.toggle('active', i === index));
    const photo = this.slots[index].photo;
    this.path = this.st.focus = photo.path;
    this.st.selection = new Set([this.path]);
    this.st.anchor = this.path;
    rememberView(this.st.shoot, this.path, true);
    history.replaceState(null, '', routes.review(this.st.id, this.path));
    for (const [i, b] of [...this.strip.children].entries()) {
      b.setAttribute('aria-pressed', String(this.group.photos[i] === photo));
    }
    this.reveal();
    const n = seriesAcceptPlan(this.group.photos, this.path).reject.length;
    this.controls.get('accept').hidden = this.group.photos.length === 1;
    this.controls.get('accept').title = t('Выбрать лучший и перейти дальше (A)');
    this.controls.get('accept').textContent = n ? t('Выбрать этот · отклонить {n}', { n }) : t('Лучший в серии');
  }

  reveal() {
    this.strip.querySelector('[aria-pressed=true]')?.scrollIntoView({ block: 'nearest', inline: 'center' });
  }

  choose(photo) {
    const index = this.slots.findIndex(slot => slot.photo === photo);
    if (index >= 0) return this.activate(index);
    this.show(1, photo);
    this.activate(1);
  }

  async act(action) {
    if (this.busy || !this.group) return;
    if (action === 'summary') return summary(this.st);
    if (action === 'zoom') {
      const reset = this.slots.some(s => s.photo && s.stage.zoomed);
      const current = this.path;
      const targets = await Promise.all(this.slots.map(s => s.photo && this.st.details(s.photo.path)));
      if (this.path !== current || !this.root.isConnected) return;
      this.slots.forEach(({ stage, photo }, i) => {
        if (!photo) return;
        const r = targets[i]?.main?.region;
        if (reset) stage.fit();
        else if (r?.type === 'disk') stage.zoomToPoint(r.x, r.y, false);
        else if (r?.box) stage.zoomToPoint((r.box[0] + r.box[2]) / 2, (r.box[1] + r.box[3]) / 2, false);
        else stage.toggleZoom(stage.dims.W / 2, stage.dims.H / 2, false);
      });
      return;
    }
    if (action === 'prev' || action === 'next') {
      const g = this.groups[this.index + (action === 'next' ? 1 : -1)];
      if (g) this.render(g.photos[0].path);
      return;
    }
    const previous = this.path;
    this.busy = true;
    let target = previous;
    let finish = false;
    try {
      if (action === 'undo' || action === 'redo') {
        const step = (action === 'undo' ? this.st.history.done : this.st.history.undone).at(-1);
        await this.st[action]();
        target = this.st.byId.get(step?.[0]?.key)?.[0]?.path ?? previous;
      } else {
        if (action === 'accept' && this.group.photos.length > 1) {
          const plan = seriesAcceptPlan(this.group.photos, this.path);
          if (!await confirmSeries(plan.reject.length) || !this.root.isConnected) return;
          await this.st.applySeriesPlan(plan);
        } else if (action !== 'skip') {
          await this.st.decide([this.path], { type: 'flag', flag: action === 'accept' ? 'pick' : action });
        }
        const groups = reviewGroups(this.st);
        const here = groups.findIndex(g => g.photos.some(p => p.path === previous));
        const first = action === 'skip' ? here + 1 : here;
        const next = groups.slice(first).find(pending) ?? groups.slice(0, here).find(pending);
        if (next) {
          target = next.photos.find(p => p.flag === 'none').path;
          this.slots.forEach(slot => { slot.photo = null; });
        } else finish = true;
      }
    } finally {
      this.busy = false;
      this.render(target);
    }
    if (finish && this.root.isConnected) await summary(this.st);
  }

  onKey(e) {
    const a = keyAction(e);
    if (!a || e.repeat && a.type !== 'move') return;
    e.preventDefault();
    if (this.busy) return;
    if (a.type === 'move') {
      const list = this.group.photos;
      const step = ['ArrowLeft', 'ArrowUp'].includes(a.key) ? -1 : 1;
      const at = list.findIndex(p => p.path === this.path);
      this.choose(list[(at + step + list.length) % list.length]);
    } else if (a.type === 'flag') return this.act(a.flag);
    else if (a.type === 'rate') return this.st.decide([this.path], a);
    else if (['undo', 'redo', 'accept', 'zoom'].includes(a.type)) return this.act(a.type);
    else if (a.type === 'nextSeries') return this.act(a.back ? 'prev' : 'skip');
    else if (a.type === 'back' || a.type === 'grid') go(routes.shoot(this.st.id));
    else if (a.type === 'open') go(routes.photo(this.st.id, this.path));
  }

  destroy() {
    this.unsubscribe();
    this.resize.disconnect();
    for (const s of this.slots) s.stage.destroy();
  }
}
