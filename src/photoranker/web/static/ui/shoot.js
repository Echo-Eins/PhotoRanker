// Съёмка: общее состояние (кадры, выделение, история решений) и сетка.
import { api } from './api.js';
import { DecisionJournal } from './decisions.js';
import { icon } from './icons.js';
import {
  GRADE_LIMITS, arrange, assessmentNote, boundaryText, findingText, formatTime, gridLayout, keyAction,
  levelName, moveFocus, nextSeriesTarget, pickCandidates, plural, rangeSelect, seriesAcceptPlan, seriesTail, shiftText,
  sharpnessPercent, sharpnessText, visibleRows,
} from './core.js';
import { attachFolderPicker, cleanPath, defaultExportFolder, examplePath, isFullPath, joinPath } from './folders.js';
import { locale, num, pluralWord, t } from './i18n.js';
import { inApp } from './desktop.js';
import { devMode, escapeHtml, events, go, jobs, openDialog, prefs, reportError, routes, setCrumbs, toast } from './shell.js';
import { JournalPanel } from './trace-ui.js';
import { adviceOn, applyAdvice } from './workbench.js';

// ---- состояние съёмки ----

const states = new Map();

export async function loadShoot(id) {
  let st = states.get(id);
  if (!st) {
    st = new ShootState(id);
    states.set(id, st);
    if (states.size > 3) {
      const old = [...states.keys()].find((key) => key !== id && !states.get(key).listeners.size && !states.get(key).history.pending);
      if (old) { states.get(old).stopSync(); states.delete(old); }
    }
  }
  states.delete(id);
  states.set(id, st);
  if (!st.loaded) await (st._loading ?? st.reload());
  return st;
}

export class ShootState {
  constructor(id) {
    this.id = id;
    this.loaded = false;
    this.detailsVersion = 0;
    this.photos = [];
    this.byPath = new Map();
    this.byId = new Map();
    this.selection = new Set();
    this.focus = null;
    this.anchor = null;
    this.history = new DecisionJournal({
      read: (id) => this.byId.get(id)?.[0],
      paint: (items) => {
        this.mutationGeneration = (this.mutationGeneration ?? 0) + 1;
        for (const { key, value } of items) {
          for (const p of this.byId.get(key) ?? []) {
            Object.assign(p, value);
            p.flag = p.choice === 'reject' ? 'reject' : p.choice ? 'pick' : 'none';
          }
        }
        this.invalidate();
      },
      write: async (items) => {
        const r = await api.decide(this.id, items.map(({ key, ...patch }) => ({ photo_id: key, ...patch })));
        // Ревизия записи не подтверждает остальные данные снимка: событие revision
        // должно перечитать и изменения, совершённые другим клиентом до этой записи.
        this.scheduleReload();
        return r.items.map(({ photo_id, ...value }) => ({ key: photo_id, value }));
      },
      refresh: () => this.reload({ force: true }),
    });
    this.filter = { flag: prefs.get('flag'), closedEyes: false, soft: false, best: false, rejected: false, unanalyzed: false, boundaries: false };
    this.seriesInfo = new Map();
    this.listeners = new Set();
    this._arranged = null;
    this._details = new Map();
  }

  /** Подробности кадра для слоёв и панели; кэш живёт до перезагрузки съёмки (после
   *  анализа они другие). Флаг и звёзды берутся из сводки — они меняются чаще. */
  details(path) {
    if (!this._details.has(path)) {
      const p = this.byPath.get(path);
      this._details.set(path, api.photo(this.id, p ? p.id : path).catch((e) => {
        this._details.delete(path);
        throw e;
      }));
      if (this._details.size > 80) this._details.delete(this._details.keys().next().value);
    }
    return this._details.get(path);
  }

  async reload({ force = false } = {}) {
    if (!force && this.history.pending) {
      await this.history.idle;
      return this.reload();
    }
    // Один запрос на состояние; событие во время запроса запускает ещё одну сверку.
    if (this._loading) {
      if (force) return this._loading.catch(() => {}).then(() => this.reload({ force: true }));
      this._reloadAgain = true;
      return this._loading;
    }
    const run = async () => {
      do {
        this._reloadAgain = false;
        const generation = this.mutationGeneration;
        const data = await api.photos(this.id, !this.loaded);
        if (generation !== this.mutationGeneration) { this.scheduleReload(); return; }
        if (!force && this.history.pending) { this.scheduleReload(); return; }
        if (this.loaded && data.shoot.revision === this.revision && !force) continue;
        this.shoot = data.shoot;
        this.revision = data.shoot.revision ?? 0;
        this.thresholds = data.thresholds;
        this.hasSeries = data.series !== null && data.series !== undefined;
        this.seriesInfo = new Map((data.series?.items ?? []).map((i) => [i.index, i]));
        this._seriesGroups = null; // id групп серий — заново: состав мог измениться
        this.ranking = data.ranking ?? null;
        this.assessment = data.assessment ?? 'none';
        this.photos = data.photos;
        this.byPath = new Map(this.photos.map((p) => [p.path, p]));
        this.byId = new Map();
        for (const p of this.photos) {
          if (!this.byId.has(p.id)) this.byId.set(p.id, []);
          this.byId.get(p.id).push(p);
        }
        for (const path of this.selection) if (!this.byPath.has(path)) this.selection.delete(path);
        if (this.focus && !this.byPath.has(this.focus)) this.focus = null;
        this.loaded = true;
        this._details.clear();
        this.detailsVersion++;
        this.invalidate();
      } while (this._reloadAgain);
    };
    this._loading = run().finally(() => { this._loading = null; });
    return this._loading;
  }

  scheduleReload() {
    if (this._refreshTimer) return;
    this._refreshTimer = setTimeout(() => {
      this._refreshTimer = null;
      this.reload().catch(reportError);
    }, 300);
  }

  startSync() {
    if (this._sync) return;
    this._sync = [
      events.on('revision', (d) => { if (d?.shoot_id === this.id && d.revision > (this.revision ?? 0)) this.scheduleReload(); }),
      events.on('reset', () => this.scheduleReload()),
      jobs.onFinished((j) => { if (j.shoot_id === this.id) this.scheduleReload(); }),
    ];
    this._poll = setInterval(() => this.scheduleReload(), 15000);
    if (this.loaded) this.scheduleReload();
  }

  stopSync() {
    for (const off of this._sync ?? []) off();
    this._sync = null;
    clearInterval(this._poll);
    clearTimeout(this._refreshTimer);
    this._refreshTimer = null;
  }

  /** Путь кадра по пути или по photo_id (ссылки манифеста ведут по id). */
  resolve(key) {
    if (this.byPath.has(key)) return key;
    return this.photos.find((p) => p.id === key)?.path ?? key;
  }

  invalidate() {
    this._arranged = null;
    for (const fn of this.listeners) {
      try { fn(); } catch (e) { reportError(e); }
    }
  }

  subscribe(fn) {
    this.listeners.add(fn);
    this.startSync();
    return () => {
      this.listeners.delete(fn);
      if (!this.listeners.size) this.stopSync();
    };
  }

  /** Группировка: B включает и выключает, список выбирает — по сходству или по паузам. */
  get grouping() { return prefs.get('bursts') ? prefs.get('grouping') : 'none'; }

  /** Группы на показ и оценки резкости — пересчитываются при изменении данных и фильтров. */
  arranged() {
    if (!this._arranged) {
      // без подсказок порядок «по оценке» системы не применяется
      const sort = !adviceOn() && prefs.get('sort') === 'rank' ? 'time' : prefs.get('sort');
      this._arranged = arrange(this.photos, { grouping: this.grouping, gap: prefs.get('gap'), sort, filter: this.filter, series: this.seriesInfo });
      this._order = this._arranged.groups.flatMap((g) => g.photos);
    }
    return this._arranged;
  }

  /** Кадры в порядке показа (с фильтром и сортировкой) — по ним листает просмотр. */
  order() {
    this.arranged();
    return this._order;
  }

  /** Серия кадра (по времени, без фильтра) — для ленты и сравнения. */
  burstOf(path) {
    const g = this.arranged().groups.find((x) => x.photos.some((p) => p.path === path));
    return g ?? null;
  }

  grade(path) {
    return this.arranged().grades.get(path) ?? null;
  }

  counts() {
    const c = { all: this.photos.length, picks: 0, rejects: 0, unflagged: 0, kept: 0 };
    for (const p of this.photos) {
      if (p.flag === 'pick') c.picks++;
      else if (p.flag === 'reject') c.rejects++;
      else c.unflagged++;
    }
    c.kept = c.all - c.rejects;
    return c;
  }

  decide(paths, action) {
    return this.history.execute(paths.map((path) => this.byPath.get(path)?.id).filter(Boolean), (old) => action.type === 'rate'
      ? { rating: action.rating } : { choice: choiceFor(action.flag, old.choice) }).finally(() => this.invalidate());
  }

  async undo() {
    try { if (!await this.history.undo()) toast(t('Отменять нечего'), 'info', 1500); }
    finally { this.invalidate(); }
  }

  /** A: кадр — лучший в своей серии (как она показана), остальные без решения — в брак;
   *  одним шагом истории (Ctrl+Z). → путь, куда идти дальше (предложение следующей серии
   *  без решения), или null. Следующая серия выбирается до записи: фильтр «без решения»
   *  уберёт из показа решённые кадры, а со следующими сериями запись ничего не делает. */
  async acceptSeries(path) {
    if (this.arranged().kind === 'none') {
      // без серий вся съёмка — одна группа: «остальные в брак» отклонило бы всё
      toast(t('Серии скрыты — B: показать серии, затем A'), 'info', 3000);
      return null;
    }
    const g = this.burstOf(path);
    if (!g || g.photos.length < 2) {
      toast(t('Кадр один в серии: P — оставить, X — отклонить'), 'info', 2500);
      return null;
    }
    const next = nextSeriesTarget(this.arranged().groups, path, false, adviceOn());
    const plan = seriesAcceptPlan(g.photos, path);
    const keys = [plan.best, ...plan.reject].filter(Boolean);
    if (keys.length) {
      await this.history.execute(keys, (old) => ({ choice: old.id === plan.best ? 'best' : 'reject' }))
        .finally(() => this.invalidate());
    }
    const name = path.split('/').at(-1);
    const head = plan.reject.length
      ? t('Лучший в серии — {name}, в брак — {n}', { name, n: plural(plan.reject.length, 'кадр', 'кадра', 'кадров') })
      : t('Лучший в серии — {name}', { name });
    toast(`${head}${keys.length ? ` · ${t('Ctrl+Z — отменить')}` : ''}`, 'info', 3500);
    if (!next) toast(t('Серий без решения дальше нет'), 'info', 3000);
    return next;
  }

  // -- правки серий (docs/GROUPS.md, раздел 3): сервер записывает их связями кадров и
  //    пересчитывает серии и выбор лучшего; новый состав приходит событием revision --

  /** id группы серии, в которой кадр; null — групп ещё нет (серии синхронизируются). */
  async seriesGroupOf(photoId) {
    if (!this._seriesGroups) {
      this._seriesGroups = api.seriesGroups(this.id).then((r) => {
        const map = new Map();
        for (const g of r.groups) for (const pid of g.photos) map.set(pid, g.id);
        return map;
      }).catch((e) => { this._seriesGroups = null; throw e; });
    }
    return (await this._seriesGroups).get(photoId) ?? null;
  }

  /** Кадры с path и дальше — отдельной серией. */
  async splitSeriesAt(path) {
    const tail = seriesTail(this.photos, path);
    if (!tail) return seriesToast(this.byPath.get(path)?.series == null ? t('Серий ещё нет — нужен анализ') : t('Кадр первый в серии: делить нечего'));
    return this.editSeries(tail[0], (group) => api.splitGroup(group, tail),
      t('С этого кадра — новая серия ({n})', { n: plural(tail.length, 'кадр', 'кадра', 'кадров') }));
  }

  /** Выделенные кадры одной серии — отдельной серией. */
  async seriesFromSelection(paths) {
    const ps = paths.map((x) => this.byPath.get(x)).filter(Boolean);
    const series = new Set(ps.map((x) => x.series));
    if (!ps.length || series.has(null) || series.has(undefined)) return seriesToast(t('Выделите кадры серии (нужен анализ)'));
    if (series.size > 1) return seriesToast(t('Выделены кадры разных серий: отдельной серией — только кадры одной'));
    const all = this.photos.filter((x) => x.series === ps[0].series);
    if (all.length === ps.length) return seriesToast(t('Выделена вся серия: она и так отдельная'));
    const ids = ps.map((x) => x.id);
    return this.editSeries(ids[0], (group) => api.splitGroup(group, ids),
      t('{n} — отдельной серией', { n: plural(ids.length, 'кадр', 'кадра', 'кадров') }));
  }

  /** Серию кадра — в предыдущую (по времени первого кадра). */
  async mergeSeriesBefore(path) {
    const p = this.byPath.get(path);
    if (p?.series == null) return seriesToast(t('Серий ещё нет — нужен анализ'));
    if (p.series === 0) return seriesToast(t('Это первая серия съёмки: объединять не с чем'));
    const prev = this.photos.find((x) => x.series === p.series - 1);
    if (!prev) return seriesToast(t('Предыдущей серии нет'));
    const into = await this.seriesGroupOf(prev.id);
    return this.editSeries(p.id, (group) => {
      if (!into) throw new Error(t('серии ещё обновляются — повторите через несколько секунд'));
      return api.mergeGroup(group, into);
    }, t('Серия объединена с предыдущей'));
  }

  async editSeries(photoId, run, done) {
    const group = await this.seriesGroupOf(photoId);
    if (!group) return seriesToast(t('Серии ещё обновляются — повторите через несколько секунд'));
    const r = await run(group);
    this._seriesGroups = null;
    const edits = r?.edits ?? [];
    toast(t('{done}. Серии и выбор лучшего пересчитываются…', { done }), 'info', 10000, {
      actions: edits.length ? [{
        label: t('Отменить'),
        run: async () => {
          for (const id of edits) await api.undoEdit(id);
          this._seriesGroups = null;
          toast(t('Правка серий отменена — пересчёт…'), 'info', 4000);
        },
      }] : [],
    });
    return r;
  }

  async redo() {
    try { if (!await this.history.redo()) toast(t('Возвращать нечего'), 'info', 1500); }
    finally { this.invalidate(); }
  }

}

function seriesToast(text) {
  toast(text, 'info', 3500);
  return null;
}

/** Выбор API для флага страницы: pick — «оставить», но «лучший» остаётся лучшим. */
export function choiceFor(flag, current) {
  if (flag === 'pick') return current === 'best' ? 'best' : 'keep';
  if (flag === 'reject') return 'reject';
  return null;
}

// ---- значки ----

export function flagMark(flag) {
  return flag === 'pick' ? '✓' : flag === 'reject' ? '✕' : '';
}

export function starsHtml(rating, always = false) {
  if (!rating && !always) return '';
  return `<span class="stars" aria-label="${t('{n} из 5', { n: rating })}">${'★'.repeat(rating)}<span class="off">${'★'.repeat(5 - rating)}</span></span>`;
}

const EYE_SVG = '<svg viewBox="0 0 24 24" aria-hidden="true"><path fill="currentColor" d="M2 12c2.6-3.6 6-5.5 10-5.5S19.4 8.4 22 12c-.4.5-.8 1-1.2 1.4l-1.5-1.3c.2-.2.3-.3.5-.5-2.2-2.5-4.8-3.6-7.8-3.6S6.4 9.2 4.2 11.6c2 2.3 4.4 3.5 7.1 3.6l-1 1.9C6.8 16.8 4.1 15 2 12zm4.5 5.6 11-11 1.4 1.4-11 11z"/></svg>';

export function photoTitle(p, grade) {
  const parts = [p.path];
  if (p.time) parts.push(formatTime(p.time));
  if (p.exposure) parts.push(p.exposure);
  const v = adviceOn() ? p.verdict : null;
  if (v && v.analyzed) {
    const place = v.of > 1 ? t('место {rank} из {of} в серии', { rank: v.rank, of: v.of }) : t('одиночный кадр');
    const equal = v.disputed && (v.best || v.outcome === 'equal');
    parts.push(v.rejected ? (v.leastBad ? t('{place} · брак, лучший из брака', { place }) : t('{place} · брак', { place }))
      : equal ? (v.note && v.best ? t('из равноценных выбрала модель: {note}', { note: v.note }) : t('равноценен лучшему: различия только при 100 %'))
        : v.best && v.of > 1 ? t('лучший в серии') : place);
    if (v.findings.length) parts.push(v.findings.map(([code]) => findingText(code)).join(', '));
  }
  if (p.main && adviceOn()) {
    parts.push(`${levelName(p.main.level)}: ${sharpnessText(grade)}`);
  } else if (p.main) {
    // без подсказок — без сравнения с лучшим
  } else if (p.analysis !== 'done') {
    parts.push(p.analysis === 'error' ? t('анализ: ошибка') : t('не проанализирован'));
  }
  if (p.faces && !v) parts.push(p.closed ? t('лиц {faces}, глаза закрыты у {closed}', { faces: p.faces, closed: p.closed }) : t('лиц {faces}', { faces: p.faces }));
  return parts.join(' · ');
}

const VISIBLE_SEVERITY = 0.5; // RankingParams.visible_severity: с неё мягкость видна на экране

const FINDING_MARKS = [
  ['eyes.', 'eyes'],
  ['blur.', 'blur'],
  ['focus.', 'focus'],
  ['framing.', 'cut'],
  ['exposure.', 'exposure'],
];

export function badgesHtml(p, grade) {
  const bits = [starsHtml(p.rating), '<span class="spacer"></span>'];
  const v = p.verdict;
  if (v) {
    for (const [prefix, kind] of FINDING_MARKS) {
      // резкость, мягкая только при 100 % (тяжесть ниже VISIBLE), — в подсказке, не значком
      const found = v.findings.filter(([code, sev]) => code.startsWith(prefix)
        && !((prefix === 'focus.' || prefix === 'blur.') && sev < VISIBLE_SEVERITY));
      if (!found.length) continue;
      const text = found.map(([code]) => findingText(code)).join(', ');
      bits.push(kind === 'eyes'
        ? `<span class="eyes-closed advice" title="${text}">${EYE_SVG}${found.length > 1 ? found.length : ''}</span>`
        : `<span class="finding ${kind} advice" title="${text}">${{ blur: '≋', focus: '◌', cut: '⌗', exposure: '◐' }[kind]}</span>`);
    }
    const defects = v.findings.map(([c]) => findingText(c)).join(', ');
    if (v.leastBad) bits.push(`<span class="verdict least advice" title="${t('в серии брак у всех кадров, у этого — наименьший: {defects}', { defects })}">${t('лучший из брака')}</span>`);
    else if (v.rejected) bits.push(`<span class="verdict bad advice" title="${t('брак: {defects}', { defects })}">${t('брак')}</span>`);
    // зелёный — только бесспорный лучший и выбор модели; в спорной серии лучший — контуром,
    // равноценные — тихой меткой: их бывает больше половины серии, и сплошной зелёный терял смысл
    else if (v.best && v.of > 1 && v.note) bits.push(`<span class="verdict best advice" title="${escapeHtml(t('из равноценных выбрала модель: {note}', { note: v.note }))}">${t('выбор модели')}</span>`);
    else if (v.best && v.of > 1 && v.disputed) bits.push(`<span class="verdict maybe advice" title="${t('лучший в серии из {n}, но у него есть равноценные — различия только при 100 %, выбор за вами', { n: v.of })}">${t('лучший?')}</span>`);
    else if (v.best && v.of > 1) bits.push(`<span class="verdict best advice" title="${t('лучший в серии из {n}', { n: v.of })}">${t('лучший')}</span>`);
    else if (v.outcome === 'equal') bits.push(`<span class="verdict equal advice" title="${t('равноценен лучшему: различия только при 100 %')}">≈</span>`);
  } else if (p.closed > 0) {
    bits.push(`<span class="eyes-closed advice" title="${t('глаза закрыты (предварительно)')}">${EYE_SVG}${p.closed > 1 ? p.closed : ''}</span>`);
  }
  if (p.analysis === 'none' || p.analysis === 'partial') bits.push(`<span class="no-analysis" title="${t('не проанализирован')}">…</span>`);
  if (p.analysis === 'error') bits.push(`<span class="warn" title="${t('ошибка анализа')}">⚠</span>`);
  // точка — только мягкость, видимая на экране (по ней и оценка); разница при 100 % — в подсказке
  if (v?.analyzed) {
    if (v.visible > 0) bits.push(`<span class="dot soft advice" title="${t('мягче лучшего на экране')}${grade ? `; ${sharpnessText(grade)}` : ''}"></span>`);
  } else if (grade) bits.push(`<span class="dot ${grade.grade} advice" title="${levelName(p.main.level)}: ${sharpnessText(grade)}"></span>`);
  else if (p.main) bits.push(`<span class="dot none advice" title="${t('не с чем сравнить в серии')}"></span>`);
  return bits.join('');
}

// ---- сетка ----

const GAP = 14;
const HEADER = 46;

export class ShootView {
  constructor(root, state) {
    this.root = root;
    this.st = state;
    this.cells = new Map();
    this.layout = null;
    setCrumbs([{ text: t('Библиотека'), href: routes.library() }, { text: state.shoot.name, title: state.shoot.root }]);
    this.buildToolbar();
    this.scroll = Object.assign(document.createElement('div'), { className: 'scroll with-status' });
    this.grid = Object.assign(document.createElement('div'), { className: 'grid' });
    this.grid.setAttribute('role', 'listbox');
    this.grid.setAttribute('aria-multiselectable', 'true');
    this.grid.setAttribute('aria-label', t('Кадры съёмки'));
    this.scroll.append(this.grid);
    this.status = Object.assign(document.createElement('div'), { className: 'status-line' });
    this.selectionBar = Object.assign(document.createElement('div'), { className: 'selection-bar', hidden: true });
    this.selectionBar.setAttribute('role', 'toolbar');
    this.selectionBar.setAttribute('aria-label', t('Действия с выбранными кадрами'));
    this.selectionBar.innerHTML = `<span class="selection-count"></span><span class="selection-divider"></span>
      <button type="button" class="btn quiet pick" data-action="pick">${icon('check')}<span>${t('Оставить')}</span><kbd>P</kbd></button>
      <button type="button" class="btn quiet reject" data-action="reject">${icon('close')}<span>${t('Отклонить')}</span><kbd>X</kbd></button>
      <button type="button" class="btn quiet" data-action="none" title="${t('Снять решение (U)')}">${icon('undo')}<span>${t('Снять')}</span></button>
      <button type="button" class="btn" data-action="compare">${icon('compare')}<span>${t('Сравнить')}</span><kbd>C</kbd></button>
      <button type="button" class="btn quiet" data-action="series" title="${t('Выделенные кадры одной серии — отдельной серией')}">${icon('split')}<span>${t('Отдельной серией')}</span></button>
      <button type="button" class="icon-btn" data-action="clear" title="${t('Снять выделение (Esc)')}" aria-label="${t('Снять выделение')}">${icon('close')}</button>`;
    this.selectionBar.onclick = (e) => {
      const action = e.target.closest('[data-action]')?.dataset.action;
      if (!action) return;
      if (action === 'clear') { this.st.selection.clear(); this.repaint(); }
      else if (action === 'compare') this.compare();
      else if (action === 'series') this.st.seriesFromSelection(this.targets()).catch(reportError);
      else this.st.decide(this.targets(), { type: 'flag', flag: action }).catch(reportError);
    };
    root.append(this.scroll, this.status, this.selectionBar);
    // журнал решений съёмки (режим разработчика): справа, сетка уступает ему место
    this.journal = new JournalPanel(root, state.id, { onOpen: (photoId) => go(routes.photo(this.st.id, this.st.resolve(photoId))) });
    this.onScroll = () => this.renderVisible();
    this.scroll.addEventListener('scroll', this.onScroll, { passive: true });
    this.resizer = new ResizeObserver(() => this.relayout());
    this.resizer.observe(this.scroll);
    this.grid.addEventListener('click', (e) => this.onClick(e));
    this.grid.addEventListener('dblclick', (e) => {
      const cell = e.target.closest('.cell');
      if (cell) go(routes.photo(this.st.id, cell.dataset.path));
    });
    this.unsubscribe = this.st.subscribe(() => {
      this.syncGroupingSelect();
      this.relayout();
    });
    this.relayout();
    this.restoreScroll();
    root.focus({ preventScroll: true });
  }

  destroy() {
    try { sessionStorage.setItem(`scroll:${this.st.id}`, String(this.scroll.scrollTop)); } catch {}
    this.unsubscribe();
    this.resizer.disconnect();
    this.journal.destroy();
  }

  restoreScroll() {
    let saved = 0;
    try { saved = Number(sessionStorage.getItem(`scroll:${this.st.id}`) ?? 0); } catch {}
    if (this.st.focus) this.revealFocus();
    else if (saved) this.scroll.scrollTop = saved;
  }

  // -- панель инструментов --

  buildToolbar() {
    const tb = document.querySelector('#toolbar');
    const seg = document.createElement('div');
    seg.className = 'seg';
    seg.setAttribute('role', 'group');
    seg.setAttribute('aria-label', t('Флаги'));
    this.flagButtons = {};
    for (const [key, text] of [['all', t('Все')], ['picks', t('Оставленные')], ['unflagged', t('Без решения')], ['rejects', t('Отклонённые')], ['kept', t('Кроме отклонённых')]]) {
      const b = Object.assign(document.createElement('button'), { type: 'button' });
      b.dataset.key = key;
      b.innerHTML = `${text}<span class="n"></span>`;
      b.onclick = () => {
        this.st.filter.flag = key;
        prefs.set('flag', key);
        this.st.invalidate();
      };
      this.flagButtons[key] = b;
      seg.append(b);
    }
    const chip = (text, key, title, advice = true) => {
      const b = Object.assign(document.createElement('button'), { type: 'button', className: advice ? 'chip advice' : 'chip', textContent: text, title });
      b.onclick = () => {
        this.st.filter[key] = !this.st.filter[key];
        this.st.invalidate();
      };
      return b;
    };
    this.chips = {
      best: chip(t('Лучшие'), 'best', t('лучший кадр каждой серии и одиночные кадры без брака')),
      rejected: chip(t('Брак'), 'rejected', t('кадры с тяжёлыми находками: шевелёнка, фокус мимо, смаз, закрытые глаза')),
      closedEyes: chip(t('Глаза закрыты'), 'closedEyes', t('у кого-то из группы закрыты глаза')),
      soft: chip(t('Нерезкие'), 'soft', t('фокус мимо, мягко, смаз; без оценок — резкость главной цели ниже {pct} % от лучшего кадра серии', { pct: sharpnessPercent(GRADE_LIMITS.ok) })),
      disputed: chip(t('Проверить выбор'), 'disputed', t('близкие оценки лучших кадров или лучший из серии, где у всех найдены дефекты')),
      boundaries: chip(t('Границы серий'), 'boundaries', t('серии, где граница сомнительна (возможно, это одна серия с предыдущей) или внутри есть кадр, мало похожий на остальные; S — разделить с кадра, M — объединить с предыдущей'), false),
    };
    const sort = document.createElement('select');
    sort.setAttribute('aria-label', t('Порядок'));
    sort.innerHTML = `<option value="time">${t('По времени')}</option><option value="rank">${t('По оценке')}</option><option value="sharpness">${t('Резкие вперёд')}</option>`;
    sort.value = prefs.get('sort');
    sort.onchange = () => {
      prefs.set('sort', sort.value);
      this.st.invalidate();
    };
    const bursts = document.createElement('select');
    bursts.setAttribute('aria-label', t('Серии'));
    bursts.title = t('Серии: по сходству кадров (считает анализ) или по паузе между кадрами (B — показать / скрыть)');
    bursts.innerHTML = `<option value="0">${t('Без серий')}</option><option value="similar">${t('Серии по сходству')}</option>`
      + [1, 2, 3, 5, 10, 30, 60].map((s) => `<option value="${s}">${t('Серии: пауза ≤ {s} с', { s })}</option>`).join('');
    bursts.onchange = () => {
      const v = bursts.value;
      prefs.set('bursts', v !== '0');
      if (v === 'similar') prefs.set('grouping', 'similar');
      else if (v !== '0') {
        prefs.set('grouping', 'gap');
        prefs.set('gap', Number(v));
      }
      this.st.invalidate();
    };
    this.burstsSelect = bursts;
    this.syncGroupingSelect();
    const size = Object.assign(document.createElement('input'), { type: 'range', min: '120', max: '360', step: '20', value: String(prefs.get('cell')) });
    size.setAttribute('aria-label', t('Размер миниатюр'));
    size.oninput = () => {
      prefs.set('cell', Number(size.value));
      this.relayout();
    };
    const sizeLabel = Object.assign(document.createElement('label'), { className: 'inline', title: t('Размер миниатюр') });
    sizeLabel.append(t('Размер'), size);
    this.analyzeBtn = Object.assign(document.createElement('button'), { type: 'button', className: 'btn', textContent: t('Анализ') });
    this.analyzeBtn.onclick = () => this.analyze();
    this.analyzeBtn.classList.add('mobile-icon-action');
    const exportBtn = Object.assign(document.createElement('button'), { type: 'button', className: 'btn', textContent: t('Экспорт') });
    exportBtn.classList.add('primary'); exportBtn.innerHTML = `${icon('download')}${t('Экспорт')}`;
    exportBtn.onclick = () => exportDialog(this.st).catch(reportError);
    this.pickBestBtn = Object.assign(document.createElement('button'), { type: 'button', className: 'btn', textContent: t('Отобрать лучшие') });
    this.pickBestBtn.onclick = () => this.pickBest();
    this.pickBestBtn.classList.add('mobile-icon-action');
    this.pickBestBtn.innerHTML = `${icon('star')}<span>${t('Отобрать лучшие')}</span>`;
    this.pickBestBtn.setAttribute('aria-label', t('Отобрать лучшие'));
    this.pickBestBtn.classList.add('advice');
    // спорные серии — модели VLM (выбор среди равноценных); кнопка — если модель задана
    this.refineBtn = Object.assign(document.createElement('button'), { type: 'button', className: 'btn advice', hidden: true });
    this.refineBtn.innerHTML = `${icon('spark')}<span>${t('Спросить модель')}</span>`;
    this.refineBtn.title = t('спорные серии (у лучшего есть равноценные) — выбор моделью по моменту и выражению; локально');
    this.refineBtn.onclick = () => this.refine();
    this.vlm = false;
    api.env().then((e) => { this.vlm = Boolean(e.capabilities?.vlm); this.syncToolbar(); }).catch(() => {});
    const primary = Object.assign(document.createElement('div'), { className: 'shoot-primary' });
    const actions = Object.assign(document.createElement('div'), { className: 'shoot-actions' });
    this.undoBtn = Object.assign(document.createElement('button'), { type: 'button', className: 'icon-btn', title: t('Отменить решение (Ctrl+Z)') });
    this.redoBtn = Object.assign(document.createElement('button'), { type: 'button', className: 'icon-btn', title: t('Вернуть решение (Ctrl+Shift+Z)') });
    this.undoBtn.setAttribute('aria-label', t('Отменить решение')); this.redoBtn.setAttribute('aria-label', t('Вернуть решение'));
    this.undoBtn.innerHTML = icon('undo'); this.redoBtn.innerHTML = icon('redo');
    this.undoBtn.onclick = () => this.st.undo().catch(reportError); this.redoBtn.onclick = () => this.st.redo().catch(reportError);
    const journalBtn = Object.assign(document.createElement('button'), { type: 'button', className: 'btn dev-only', title: t('Журнал решений съёмки (J)') });
    journalBtn.innerHTML = `${icon('trace')}<span>${t('Журнал решений')}</span>`;
    journalBtn.onclick = () => this.journal.toggle();
    actions.append(this.undoBtn, this.redoBtn, this.analyzeBtn, this.pickBestBtn, this.refineBtn, journalBtn, exportBtn);
    primary.append(seg, actions);
    const secondary = Object.assign(document.createElement('div'), { className: 'shoot-secondary' });
    secondary.id = 'shoot-filters';
    secondary.classList.toggle('filters-open', Boolean(prefs.get('shootFiltersOpen')));
    this.filtersToggle = Object.assign(document.createElement('button'), { type: 'button', className: 'btn filters-toggle' });
    this.filtersToggle.setAttribute('aria-controls', secondary.id);
    this.filtersToggle.setAttribute('aria-expanded', String(Boolean(prefs.get('shootFiltersOpen'))));
    this.filtersToggle.onclick = () => {
      const on = secondary.classList.toggle('filters-open'); prefs.set('shootFiltersOpen', on);
      this.filtersToggle.setAttribute('aria-expanded', String(on));
    };
    const recommendations = Object.assign(document.createElement('span'), { className: 'filter-label', textContent: t('Рекомендации') });
    recommendations.title = t('Предварительная оценка системы; ваши решения показаны отдельно');
    recommendations.classList.add('advice');
    const geometry = Object.assign(document.createElement('details'), { className: 'view-options' });
    geometry.innerHTML = `<summary>${icon('sliders')}<span>${t('Вид сетки')}</span></summary><div class="view-options-body"></div>`;
    // слепой отбор: подсказки системы скрыты — для замера их пользы (docs/CALIBRATION.md)
    const advice = Object.assign(document.createElement('label'), { className: 'inline', title: t('Выключите, чтобы отбирать без влияния системы: скрыты лучший, брак, находки, резкость относительно серии, «Отобрать лучшие» и рекомендации') });
    const adviceBox = Object.assign(document.createElement('input'), { type: 'checkbox', checked: adviceOn() });
    adviceBox.onchange = () => {
      prefs.set('advice', adviceBox.checked);
      applyAdvice();
      if (!adviceBox.checked) for (const k of ['best', 'disputed', 'rejected', 'closedEyes', 'soft']) this.st.filter[k] = false;
      this.st.invalidate();
    };
    advice.append(adviceBox, t('Подсказки системы'));
    geometry.querySelector('div').append(bursts, sizeLabel, advice);
    secondary.append(recommendations, this.chips.best, this.chips.disputed, this.chips.boundaries, this.chips.rejected, this.chips.closedEyes, this.chips.soft, sort, geometry);
    tb.append(primary, this.filtersToggle, secondary);
  }

  syncToolbar() {
    const c = this.st.counts();
    const n = { all: c.all, picks: c.picks, unflagged: c.unflagged, rejects: c.rejects, kept: c.kept };
    for (const [key, b] of Object.entries(this.flagButtons)) {
      b.setAttribute('aria-pressed', String(this.st.filter.flag === key));
      b.querySelector('.n').textContent = n[key];
    }
    for (const [key, b] of Object.entries(this.chips)) b.setAttribute('aria-pressed', String(Boolean(this.st.filter[key])));
    const running = jobs.list().some((j) => j.kind === 'analyze' && j.shoot_id === this.st.id && (j.state === 'running' || j.state === 'queued'));
    const missing = this.st.photos.filter((p) => p.analysis !== 'done').length;
    const outdated = !missing && this.st.assessment === 'analysis';
    const analysisText = running ? t('Анализ идёт…') : missing ? t('Анализ ({n})', { n: missing }) : outdated ? t('Обновить анализ') : t('Анализ');
    this.analyzeBtn.innerHTML = `${icon('spark')}<span>${analysisText}</span>`;
    this.analyzeBtn.setAttribute('aria-label', analysisText);
    this.analyzeBtn.disabled = running;
    this.analyzeBtn.title = missing ? t('не проанализировано: {n}', { n: missing }) : outdated ? assessmentNote('analysis') : t('всё посчитано; запуск проверит новые файлы');
    this.chips.boundaries.hidden = !this.st.hasSeries;
    this.pickBestBtn.disabled = !this.st.ranking;
    this.pickBestBtn.title = this.st.ranking ? t('лучший кадр каждой серии и одиночные кадры без брака — «оставить»') : assessmentNote(this.st.assessment) || t('нужен анализ с оценками');
    const refining = jobs.list().some((j) => j.kind === 'refine' && j.shoot_id === this.st.id && (j.state === 'running' || j.state === 'queued'));
    this.refineBtn.hidden = !(this.vlm && this.st.ranking?.disputed);
    this.refineBtn.disabled = refining;
    this.undoBtn.disabled = !this.st.history.done.length;
    this.redoBtn.disabled = !this.st.history.undone.length;
    const activeFilters = Object.keys(this.chips).filter((k) => this.st.filter[k]).length;
    this.filtersToggle.innerHTML = `${icon('sliders')}${t('Фильтры и вид')}${activeFilters ? ` · ${activeFilters}` : ''}`;
  }

  /** «Оставить» — лучшему кадру каждой серии и одиночным кадрам без брака; лучшему из брака
   *  (в сериях, где брак у всех) — только если фотограф отметит это в диалоге. Кадры с
   *  решением не трогаются; всё одним шагом, который отменяет Ctrl+Z. */
  pickBest() {
    const { best, least } = pickCandidates(this.st.photos);
    if (!best.length && !least.length) {
      toast(this.st.ranking ? t('Лучшие кадры уже отобраны или по ним есть решения') : t('Оценок пока нет — запустите анализ'), 'info');
      return;
    }
    const inSeries = best.filter((p) => p.verdict.of > 1).length;
    const singles = best.length - inSeries;
    const best1 = inSeries ? t('лучший кадр в {n}', { n: plural(inSeries, 'серии', 'сериях', 'сериях') }) : '';
    const single = singles ? t('{n} без брака', { n: plural(singles, 'одиночный кадр', 'одиночных кадра', 'одиночных кадров') }) : '';
    const what = best1 && single ? t('{a} и {b}', { a: best1, b: single }) : best1 || single;
    openDialog(`<h2>${t('Отобрать лучшие')}</h2>
      <p>${what ? t('Отметить «оставить»: {what}.', { what }) : t('Кадров без брака, которые можно отобрать, нет.')} ${t('Кадры, по которым уже есть решение, не трогаются.')}</p>
      ${least.length ? `<label class="radio"><input type="checkbox" name="least"> ${t('и лучший из брака в {n}, где брак у всех кадров', { n: plural(least.length, 'серии', 'сериях', 'сериях') })}</label>` : ''}
      <p class="muted">${t('Оценка предварительная ({model}); отменить — Ctrl+Z.', { model: escapeHtml(this.st.ranking?.model ?? '') })}</p>
      <div class="buttons"><button class="btn" value="cancel" formnovalidate>${t('Отмена')}</button><button class="btn primary" value="ok">${t('Отобрать')}</button></div>`,
    async (data) => {
      const chosen = [...best, ...(data.get('least') ? least : [])];
      if (chosen.length) await this.st.decide(chosen.map((p) => p.path), { type: 'flag', flag: 'pick' });
      toast(t('Отобрано: {n}', { n: chosen.length }), 'info');
      return true;
    });
  }

  async refine() {
    try {
      const { job } = await api.refine(this.st.id);
      await jobs.track(job);
      toast(t('Спорные серии ({n}) — модели', { n: this.st.ranking?.disputed ?? 0 }), 'info', 3000);
      this.syncToolbar();
    } catch (e) {
      reportError(e);
    }
  }

  async analyze() {
    try {
      const { job } = await api.analyze(this.st.id);
      await jobs.track(job);
      this.syncToolbar();
    } catch (e) {
      reportError(e);
    }
  }

  // -- раскладка и отрисовка --

  relayout() {
    const { groups } = this.st.arranged();
    const width = this.scroll.clientWidth - 48;
    if (width <= 0) return;
    this.layout = gridLayout(groups, { width, cell: prefs.get('cell'), gap: GAP, header: HEADER, showHeaders: this.st.arranged().kind !== 'none' });
    // ячейки переиспользуются (миниатюры не мигают); заголовки серий — заново: числа меняются
    for (const [key, el] of this.cells) {
      if (key.startsWith('h:')) {
        el.remove();
        this.cells.delete(key);
      }
    }
    this.grid.querySelector('.empty')?.remove();
    if (!this.layout.flat.length) {
      for (const el of this.cells.values()) el.remove();
      this.cells.clear();
      this.grid.insertAdjacentHTML('beforeend', this.st.photos.length
        ? `<div class="empty"><h2>${t('Под фильтр ничего не попало')}</h2><p>${t('Снимите фильтр вверху.')}</p></div>`
        : `<div class="empty"><h2>${t('В съёмке нет кадров')}</h2></div>`);
      this.grid.style.height = 'auto';
    } else {
      this.grid.style.height = `${this.layout.height}px`;
    }
    this.renderVisible();
    this.syncToolbar();
    this.renderStatus();
  }

  renderVisible() {
    if (!this.layout) return;
    const rows = visibleRows(this.layout, this.scroll.scrollTop, this.scroll.clientHeight);
    const keep = new Set();
    const dpr = window.devicePixelRatio || 1;
    for (const row of rows) {
      if (row.kind === 'header') {
        for (const head of row.heads) {
          const key = `h:${head.group.key}`;
          keep.add(key);
          if (!this.cells.has(key)) this.cells.set(key, this.headerEl(row, head));
        }
        continue;
      }
      row.items.forEach((p, i) => {
        const key = `c:${p.path}`;
        const thumb = Math.max(row.h, row.ws[i]) * dpr > 480 ? 1280 : 320;
        keep.add(key);
        let el = this.cells.get(key);
        if (!el) {
          el = document.createElement('div');
          el.className = 'cell';
          el.dataset.path = p.path;
          el.setAttribute('role', 'option');
          el.innerHTML = `<img alt="" loading="lazy" decoding="async" src="${api.previewUrl(p.id, thumb)}"><span class="flag"></span><span class="name"></span><div class="badges"></div>`;
          this.grid.append(el);
          this.cells.set(key, el);
        }
        const img = el.querySelector('img');
        const src = api.previewUrl(p.id, thumb);
        if (img.getAttribute('src') !== src) img.src = src;
        el.style.cssText = `left:${row.xs[i]}px;top:${row.y}px;width:${row.ws[i]}px;height:${row.h}px`;
        this.paintCell(el, p);
      });
    }
    for (const [key, el] of this.cells) {
      if (!keep.has(key)) {
        el.remove();
        this.cells.delete(key);
      }
    }
  }

  /** Список серий показывает выбранное; «по сходству» без посчитанных серий — подсказка. */
  syncGroupingSelect() {
    const sel = this.burstsSelect;
    if (!sel) return;
    const sim = sel.querySelector('option[value=similar]');
    sim.textContent = this.st.hasSeries ? t('Серии по сходству') : t('Серии по сходству (нужен анализ; пока по паузам)');
    sel.value = !prefs.get('bursts') ? '0' : prefs.get('grouping') === 'similar' ? 'similar' : String(prefs.get('gap'));
  }

  /** Заголовок группы — над её ячейками: число кадров (или имя особой группы), время,
   *  «сравнить». В узком заголовке первым обрезается время. */
  headerEl(row, head) {
    const g = head.group;
    const el = document.createElement('div');
    el.className = 'group-head';
    el.style.cssText = `top:${row.y}px;height:${row.h}px;left:${head.x}px;width:${head.w}px`;
    const times = g.photos.map((p) => p.time).filter(Boolean).sort();
    const span = times.length ? (times[0] === times.at(-1) ? formatTime(times[0]) : `${formatTime(times[0])}–${formatTime(times.at(-1))}`) : '';
    const shown = g.photos.length;
    const total = plural(g.total, 'кадр', 'кадра', 'кадров');
    const count = shown < g.total ? t('{n} (показано {shown})', { n: total, shown }) : total;
    const title = g.title ?? (g.key === 'all' ? t('Все кадры') : null);
    el.innerHTML = `${title ? `<b>${escapeHtml(title)}</b><span>${count}</span>` : `<b>${count}</b>`}<span class="faint time">${span}</span>`;
    const why = boundaryText(g.info);
    el.title = [title, count, span, why && t('отдельно от предыдущей: {why}', { why })].filter(Boolean).join(' · ');
    if (g.info?.clock) {
      const c = g.info.clock;
      const mark = Object.assign(document.createElement('span'), { className: 'series-clock', textContent: `⏱ ${shiftText(c.offset)}` });
      mark.title = t('Часы этой камеры поправлены на {shift} — по {pairs} почти одинаковых кадров с другой камерой; время в подписи — по часам камеры, место серии — по поправленному',
        { shift: shiftText(c.offset), pairs: plural(c.pairs, 'паре', 'парам', 'парам') });
      el.append(mark);
    }
    if (g.info?.joinDoubt || g.info?.splitDoubt) {
      const mark = Object.assign(document.createElement('span'), { className: 'series-doubt', textContent: g.info.joinDoubt ? t('граница?') : t('две?') });
      mark.title = g.info.joinDoubt
        ? t('Граница сомнительна: {why}. Возможно, это одна серия с предыдущей — M или «объединить»', { why: why || t('решение близко к порогу') })
        : t('В серии есть кадр, мало похожий на остальные: возможно, серий две — S на первом кадре второй');
      el.append(mark);
    }
    const equal = g.photos.filter((p) => p.verdict?.analyzed && !p.verdict.rejected && (p.verdict.outcome === 'equal' || (p.verdict.best && p.verdict.disputed)));
    if (equal.length >= 2) {
      const chosen = equal.find((p) => p.verdict.best && p.verdict.note);
      const mark = Object.assign(document.createElement('span'), {
        className: 'series-equal advice',
        textContent: chosen ? t('из {n} равноценных выбрала модель', { n: equal.length }) : t('равноценны {n} из {total}', { n: equal.length, total: g.photos.length }),
      });
      mark.title = chosen ? t('модель: {note}', { note: chosen.verdict.note }) : t('различия между ними только при 100 % — выбор за вами («сравнить» или N)');
      el.append(mark);
    }
    if (shown >= 2) {
      const b = Object.assign(document.createElement('button'), { type: 'button', className: 'compare-link', textContent: t('сравнить') });
      b.onclick = () => go(routes.compare(this.st.id, pickForCompare(this.st, g, g.photos[0].path)));
      el.append(b);
    }
    if (g.index > 0) {
      const b = Object.assign(document.createElement('button'), { type: 'button', className: 'compare-link series-merge', textContent: t('объединить') });
      b.title = t('Объединить с предыдущей серией (M)');
      b.onclick = () => this.st.mergeSeriesBefore(g.photos[0].path).catch(reportError);
      el.append(b);
    }
    this.grid.append(el);
    return el;
  }

  paintCell(el, p) {
    const grade = this.st.grade(p.path);
    el.classList.toggle('reject', p.flag === 'reject');
    el.classList.toggle('selected', this.st.selection.has(p.path));
    el.classList.toggle('focused', this.st.focus === p.path);
    el.setAttribute('aria-selected', String(this.st.selection.has(p.path)));
    const flag = el.querySelector('.flag');
    flag.className = `flag ${p.flag}`;
    flag.textContent = flagMark(p.flag);
    el.querySelector('.name').textContent = p.path.split('/').at(-1);
    el.querySelector('.badges').innerHTML = badgesHtml(p, grade);
    el.title = photoTitle(p, grade);
  }

  repaint() {
    for (const [key, el] of this.cells) {
      if (!key.startsWith('c:')) continue;
      const p = this.st.byPath.get(key.slice(2));
      if (p) this.paintCell(el, p);
    }
    this.syncToolbar();
    this.renderStatus();
  }

  renderStatus() {
    const sel = this.st.selection.size;
    const flat = this.layout?.flat ?? [];
    const focused = this.st.focus ? this.st.byPath.get(this.st.focus) : null;
    this.selectionBar.hidden = !sel;
    this.selectionBar.querySelector('.selection-count').textContent = t('{n} выбрано', { n: sel });
    this.selectionBar.querySelector('[data-action=compare]').disabled = !this.targets().length;
    const parts = [t('{shown} / {total} кадров', { shown: num(flat.length), total: num(this.st.photos.length) })];
    if (sel > 1) parts.push(`<span class="status-selected">${t('выделено {n}', { n: sel })}</span>`);
    if (focused) parts.push(`<span class="status-filename">${escapeHtml(focused.path)}</span>`);
    parts.push(`<span class="status-keys"><kbd>Enter</kbd> ${t('просмотр')} <kbd>P</kbd> ${t('оставить')} <kbd>X</kbd> ${t('отклонить')} <kbd>A</kbd> ${t('лучший в серии')} <kbd>N</kbd> ${t('следующая')} <kbd>?</kbd> ${t('клавиши')}</span>`);
    this.status.innerHTML = parts.map((x) => `<span>${x}</span>`).join('');
  }

  // -- выбор и клавиши --

  indexOf(path) {
    return this.layout ? this.layout.flat.findIndex((p) => p.path === path) : -1;
  }

  setFocus(path, { extend = false, toggle = false } = {}) {
    const st = this.st;
    if (extend && st.anchor && this.layout) {
      st.selection = new Set(rangeSelect(this.layout, this.indexOf(st.anchor), this.indexOf(path)));
    } else if (toggle) {
      if (st.selection.has(path)) st.selection.delete(path);
      else st.selection.add(path);
      st.anchor = path;
    } else {
      st.selection = new Set([path]);
      st.anchor = path;
    }
    st.focus = path;
    this.repaint();
    this.revealFocus();
  }

  revealFocus() {
    const i = this.indexOf(this.st.focus);
    if (i < 0 || !this.layout) return;
    const row = this.layout.rows.find((r) => r.kind === 'cells' && i >= r.start && i < r.start + r.items.length);
    const top = this.scroll.scrollTop;
    const h = this.scroll.clientHeight;
    if (row.y < top + 8) this.scroll.scrollTop = Math.max(0, row.y - HEADER - GAP);
    else if (row.y + row.h > top + h - 8) this.scroll.scrollTop = row.y + row.h - h + GAP;
    this.renderVisible();
  }

  onClick(e) {
    const cell = e.target.closest('.cell');
    if (!cell) return;
    this.setFocus(cell.dataset.path, { extend: e.shiftKey, toggle: e.ctrlKey || e.metaKey });
  }

  targets() {
    const st = this.st;
    if (st.selection.size) return this.layout.flat.filter((p) => st.selection.has(p.path)).map((p) => p.path);
    return st.focus ? [st.focus] : [];
  }

  async onKey(e) {
    const a = keyAction(e);
    if (!a || !this.layout) return;
    const st = this.st;
    const flat = this.layout.flat;
    if (['flag', 'rate', 'undo', 'redo', 'selectAll', 'open', 'compare', 'move', 'back', 'bursts', 'split', 'merge', 'accept', 'nextSeries'].includes(a.type)) e.preventDefault();
    switch (a.type) {
      case 'move': {
        if (!flat.length) return;
        const from = st.focus ? this.indexOf(st.focus) : -1;
        const to = from < 0 ? 0 : moveFocus(this.layout, from, a.key);
        this.setFocus(flat[to].path, { extend: a.extend });
        return;
      }
      case 'flag':
      case 'rate': {
        const paths = this.targets();
        if (!paths.length) return toast(t('Выберите кадр (щелчок или стрелки)'), 'info', 2000);
        const before = this.indexOf(paths[0]);
        await st.decide(paths, a);
        if (paths.length === 1 && prefs.get('advance') && this.layout.flat.length) {
          // кадр мог уйти из показа (фильтр «без решения») — тогда следующий встал на его место
          const after = this.layout.flat;
          const stays = this.indexOf(paths[0]) >= 0;
          const next = after[Math.min(stays ? before + 1 : before, after.length - 1)];
          this.setFocus(next.path);
        }
        return;
      }
      case 'undo': return st.undo();
      case 'redo': return st.redo();
      case 'selectAll':
        st.selection = new Set(flat.map((p) => p.path));
        return this.repaint();
      case 'back':
        st.selection.clear();
        return this.repaint();
      case 'open':
        if (st.focus) go(routes.photo(st.id, st.focus));
        return;
      case 'compare': return this.compare();
      case 'trace': return this.journal.toggle();
      case 'devmode': return devMode.toggle();
      case 'accept': {
        if (!st.focus) return toast(t('Встаньте на кадр, который лучший в серии'), 'info', 2000);
        const next = await st.acceptSeries(st.focus).catch(reportError);
        if (next) this.setFocus(next);
        return;
      }
      case 'nextSeries': {
        const next = nextSeriesTarget(st.arranged().groups, st.focus, a.back);
        if (next) this.setFocus(next);
        else toast(a.back ? t('Раньше серий без решения нет') : t('Дальше серий без решения нет'), 'info', 2000);
        return;
      }
      case 'split':
      case 'merge': {
        if (this.st.arranged().kind !== 'similar') return toast(t('Правка серий — при сериях по сходству (Вид сетки)'), 'info', 3000);
        if (!st.focus) return toast(t('Встаньте на кадр (щелчок или стрелки)'), 'info', 2000);
        if (a.type === 'split') return st.splitSeriesAt(st.focus).catch(reportError);
        return st.mergeSeriesBefore(st.focus).catch(reportError);
      }
      case 'bursts': {
        prefs.set('bursts', !prefs.get('bursts'));
        this.syncGroupingSelect();
        st.invalidate();
        return;
      }
      default:
    }
  }

  compare() {
    const st = this.st;
    const sel = this.targets();
    if (sel.length >= 2) {
      if (sel.length > 4) toast(t('Сравниваются первые 4 выделенных кадра'), 'info', 2500);
      return go(routes.compare(st.id, sel.slice(0, 4)));
    }
    if (!st.focus) return toast(t('Выделите 2–4 кадра или встаньте на кадр серии'), 'info', 2500);
    const g = st.burstOf(st.focus);
    if (!g || g.photos.length < 2) return toast(t('В серии один кадр — выделите кадры для сравнения (Ctrl+щелчок)'), 'info', 3000);
    go(routes.compare(st.id, pickForCompare(st, g, st.focus)));
  }
}

/** До 4 кадров серии: этот и самые резкие из остальных, по времени. */
export function pickForCompare(st, group, path) {
  const others = group.photos.filter((p) => p.path !== path);
  others.sort((a, b) => (st.grade(a.path)?.ratio ?? Infinity) - (st.grade(b.path)?.ratio ?? Infinity));
  const chosen = new Set([path, ...others.slice(0, 3).map((p) => p.path)]);
  return group.photos.filter((p) => chosen.has(p.path)).map((p) => p.path);
}

// ---- экспорт ----

export async function exportDialog(st) {
  await st.history.idle;
  const env = await api.env();
  const canCopy = env.capabilities.copy_export;
  const saved = prefs.get('exportProfile') ?? {};
  const WHICH = ['picks', 'not_rejected', 'rated'];
  let which = WHICH.includes(saved.which) ? saved.which : 'picks';
  let minRating = Math.max(1, Math.min(5, Number(saved.minRating) || 1));
  const of = (w) => st.photos.filter((p) => (w === 'picks' ? p.flag === 'pick' : w === 'not_rejected' ? p.flag !== 'reject' : p.rating >= minRating));
  const selected = () => of(which);
  const stars = (n) => '★'.repeat(n);
  const save = () => prefs.set('exportProfile', { which, minRating, flat: form.elements.flat.value === 'flat', folder: canCopy ? form.elements.folder.value.trim() : saved.folder ?? '' });
  const tile = (w, title, hint) => `<label class="export-choice" data-which="${w}">
      <input type="radio" name="which" value="${w}">
      <span class="export-choice-title">${title}</span>
      <span class="export-choice-count" data-count="${w}"></span>
      <span class="export-choice-hint">${hint}</span></label>`;
  const form = openDialog(`
    <div class="dialog-eyebrow">${t('ФИНАЛЬНЫЙ ОТБОР')}</div><h2>${t('Экспорт фотографий')}</h2>
    <p class="muted export-shoot">${escapeHtml(st.shoot.name)}</p>
    <fieldset class="export-choices"><legend>${t('Что взять')}</legend>
      ${tile('picks', t('Оставленные'), t('отмеченные «оставить» (P)'))}
      ${tile('not_rejected', t('Всё, кроме брака'), t('и ещё не просмотренные'))}
      ${tile('rated', t('По звёздам'), `<select name="minRating" aria-label="${t('Звёзд не меньше')}">${[1, 2, 3, 4, 5].map((n) => `<option value="${n}">${t('от {stars}', { stars: stars(n) })}</option>`).join('')}</select>`)}
    </fieldset>
    <div class="export-preview" aria-live="polite"></div>
    <div class="field" ${canCopy ? '' : 'hidden'}><label for="export-folder">${t('Куда скопировать')}</label>
      <div class="path-row"><input id="export-folder" name="folder" type="text" autocomplete="off" spellcheck="false" placeholder="${escapeHtml(examplePath(t('Отобранное')))}">
        <button type="button" class="btn" data-browse aria-expanded="false">${icon('folder')}<span>${t('Обзор…')}</span></button></div></div>
    <div class="folder-browser" hidden></div>
    <fieldset class="export-structure" ${canCopy ? '' : 'hidden'}><legend>${t('Папки')}</legend>
      <label class="radio"><input type="radio" name="flat" value="tree"> ${t('Как в съёмке — с подпапками')}</label>
      <label class="radio"><input type="radio" name="flat" value="flat"> ${t('Всё в одну папку')}</label>
    </fieldset>
    <div class="export-destination" ${canCopy ? '' : 'hidden'}></div>
    <p class="note">${canCopy ? t('Исходные файлы не меняются. RAW копируется вместе со своим JPEG. Файл с тем же именем, но другим содержимым, не перезаписывается — он попадёт в отчёт.') : t('На этом устройстве доступен список путей. Копирование в папку можно запустить на компьютере сервера.')}</p>
    ${inApp ? `<p class="note export-layout">${t('Нужны звёзды и метки в Lightroom или darktable?')} <a href="#/layout/${encodeURIComponent(st.id)}">${t('Раскладка на диск с XMP')} →</a></p>` : ''}
    <div class="buttons">
      <button class="btn" value="cancel" formnovalidate>${t('Отмена')}</button>
      <button class="btn" value="list" formnovalidate>${t('Скачать список путей')}</button>
      <button class="btn primary" value="copy" ${canCopy ? '' : 'hidden'}></button>
    </div>`, async (data, how) => {
    if (!selected().length) { toast(t('По этим условиям нет кадров для экспорта'), 'info'); return false; }
    if (how === 'list') {
      const a = Object.assign(document.createElement('a'), { href: api.exportListUrl(st.id, which, minRating) });
      document.body.append(a);
      a.click();
      a.remove();
      save();
      return true;
    }
    const folder = cleanPath(data.get('folder'));
    if (!isFullPath(folder)) {
      toast(folder ? t('Нужен полный путь папки, например {example} — или кнопка «Обзор…»', { example: examplePath(t('Отобранное')) }) : t('Укажите папку для копий — кнопка «Обзор…»'), 'warn');
      return false;
    }
    const { job } = await api.exportCopy(st.id, folder, which, minRating, data.get('flat') === 'flat');
    await jobs.track(job);
    save();
    toast(t('Копирование запущено'), 'info', 2500);
    return true;
  });
  form.elements.minRating.value = String(minRating);
  form.elements.folder.value = canCopy ? saved.folder ?? '' : '';
  form.elements.flat.value = saved.flat ? 'flat' : 'tree';
  if (canCopy) {
    attachFolderPicker(form.elements.folder, form.querySelector('[data-browse]'), form.querySelector('.folder-browser'), { purpose: 'export' });
    // первый экспорт: место по умолчанию — «Изображения\PhotoRanker\<съёмка>», папка создастся
    if (!form.elements.folder.value) {
      defaultExportFolder(st.shoot.name).then((path) => {
        const input = form.elements.folder;
        if (path && !input.value && document.activeElement !== input) { input.value = path; drawDestination(); }
      }).catch(() => {});
    }
  }
  const drawDestination = () => {
    const folder = cleanPath(form.elements.folder.value), p = selected()[0];
    const name = p && form.elements.flat.value === 'flat' ? p.path.split('/').pop() : p?.path;
    form.querySelector('.export-destination').textContent = folder && name ? t('Пример: {path}', { path: joinPath(folder, name) }) : '';
  };
  const draw = () => {
    for (const w of WHICH) {
      const n = of(w).length;
      form.querySelector(`[data-count="${w}"]`).textContent = plural(n, 'кадр', 'кадра', 'кадров').replace(/^\d+/, num(n));
      form.querySelector(`[data-which="${w}"]`).classList.toggle('on', w === which);
    }
    form.querySelector(`input[name=which][value="${which}"]`).checked = true;
    const photos = selected(), preview = form.querySelector('.export-preview');
    const bytes = photos.reduce((a, p) => a + (p.bytes ?? 0), 0);
    const { best } = pickCandidates(st.photos);
    const empty = which === 'picks' && !photos.length;
    preview.innerHTML = `<div class="export-summary"><strong>${num(photos.length)}</strong><span>${t('{photos} в экспорте', { photos: pluralWord(photos.length, 'кадр', 'кадра', 'кадров') })}</span>
        <span class="muted">${bytes ? `≈ ${formatBytes(bytes)} · ` : ''}${t('из {n}', { n: num(st.photos.length) })}</span></div>
      ${photos.length ? `<div class="export-thumbs">${photos.slice(0, 8).map((p) => `<img alt="${escapeHtml(p.path)}" title="${escapeHtml(p.path)}" loading="lazy" src="${api.previewUrl(p.id, 320)}">`).join('')}${photos.length > 8 ? `<span>+${num(photos.length - 8)}</span>` : ''}</div>
      <details class="export-files"><summary>${t('Показать имена файлов')}</summary><ul>${photos.slice(0, 100).map((p) => `<li>${escapeHtml(p.path)}</li>`).join('')}</ul>${photos.length > 100 ? `<p class="note">${t('Первые 100 имён. Полный перечень — в скачиваемом списке.')}</p>` : ''}</details>`
    : empty && best.length ? `<div class="export-empty"><p>${t('Ещё ничего не оставлено. Система может отметить лучший кадр в каждой серии — потом его можно поменять.')}</p>
        <button type="button" class="btn primary" data-pick-best>${icon('star')}<span>${t('Отобрать лучшие · {n}', { n: num(best.length) })}</span></button></div>`
    : `<p class="muted">${empty ? t('Ещё ничего не оставлено: отметьте кадры клавишей P или выберите «Всё, кроме брака».') : t('По этим условиям кадров нет.')}</p>`}`;
    preview.querySelector('[data-pick-best]')?.addEventListener('click', async (e) => {
      e.currentTarget.disabled = true;
      try {
        await st.decide(best.map((p) => p.path), { type: 'flag', flag: 'pick' });
        await st.history.idle;
        toast(t('Отобрано: {n}. Отменить — Ctrl+Z.', { n: best.length }), 'ok', 4000);
      } catch (err) { reportError(err); }
      draw();
    });
    const copy = form.querySelector('[value=copy]');
    copy.textContent = photos.length ? t('Копировать {photos}', { photos: plural(photos.length, 'кадр', 'кадра', 'кадров').replace(/^\d+/, num(photos.length)) }) : t('Копировать');
    form.querySelectorAll('[value=list], [value=copy]').forEach((b) => { b.disabled = !photos.length; });
    drawDestination();
  };
  form.querySelector('.export-choices').addEventListener('change', (e) => {
    if (e.target.name === 'which') which = e.target.value;
    if (e.target.name === 'minRating') { minRating = Number(e.target.value); which = 'rated'; }
    draw();
  });
  // список звёзд внутри плитки: щелчок по нему — выбор плитки, без смены звёзд
  form.elements.minRating.addEventListener('click', () => { if (which !== 'rated') { which = 'rated'; draw(); } });
  form.querySelector('.export-structure').addEventListener('change', drawDestination);
  form.elements.folder.oninput = drawDestination;
  draw();
}

/** «340 МБ», «1,2 ГБ» — по языку страницы. */
function formatBytes(b) {
  const gb = b / 1e9;
  if (gb >= 1) return t('{n} ГБ', { n: (+gb.toFixed(1)).toLocaleString(locale) });
  return t('{n} МБ', { n: Math.max(1, Math.round(b / 1e6)).toLocaleString(locale) });
}
