// Чистая логика интерфейса отбора — без DOM, проверяется `node --test tests/web/ui-core.test.mjs`.
import { lang, locale, pluralWord, t } from './i18n.js';

/** Кадры подряд с паузой не больше gap секунд — одна серия. Без времени — отдельная группа
 *  в конце. gap ≤ 0 — всё одной группой. Кадры — в порядке времени (как отдаёт сервер). */
export function groupBursts(photos, gapSeconds) {
  const timed = photos.filter((p) => p.ts !== null && p.ts !== undefined);
  const untimed = photos.filter((p) => p.ts === null || p.ts === undefined);
  const groups = [];
  if (gapSeconds <= 0) {
    if (photos.length) groups.push({ key: 'all', title: null, photos: [...photos] });
    return groups;
  }
  let current = null;
  let last = null;
  for (const p of timed) {
    if (current === null || p.ts - last > gapSeconds) {
      current = { key: `t${p.ts}`, title: null, start: p.ts, photos: [] };
      groups.push(current);
    }
    current.photos.push(p);
    last = p.ts;
  }
  if (untimed.length) groups.push({ key: 'untimed', title: t('Без времени съёмки'), photos: untimed });
  return groups;
}

/** Серии по сходству (номер серии считает сервер). Группа — в порядке её первого кадра,
 *  кадры внутри — как пришли (по времени). Кадры без номера (импортированы после анализа
 *  или анализ не дошёл) — отдельной группой в конце. */
export function groupSeries(photos, info = new Map()) {
  const byIndex = new Map();
  const groups = [];
  const outside = [];
  for (const p of photos) {
    if (p.series === null || p.series === undefined) {
      outside.push(p);
      continue;
    }
    let g = byIndex.get(p.series);
    if (!g) {
      g = { key: `s${p.series}`, title: null, photos: [], index: p.series, info: info.get(p.series) ?? null };
      byIndex.set(p.series, g);
      groups.push(g);
    }
    g.photos.push(p);
  }
  // по номеру серии: стадия серий упорядочила их по поправленному времени (часы камер),
  // а кадры приходят по времени камеры — у второй камеры с отстающими часами раньше
  groups.sort((a, b) => a.index - b.index);
  if (outside.length) groups.push({ key: 'outside', title: t('Вне серий — нужен анализ'), photos: outside });
  return groups;
}

/** Как группировать: grouping — 'similar' (по сходству; если серий нет — по паузам),
 *  'gap' (пауза ≤ gap секунд), 'none'. → {kind: 'similar'|'gap'|'none', groups}. */
export function groupPhotos(photos, { grouping, gap, series }) {
  if (grouping === 'none' || !(gap > 0 || grouping === 'similar')) {
    return { kind: 'none', groups: groupBursts(photos, 0) };
  }
  if (grouping === 'similar' && photos.some((p) => p.series !== null && p.series !== undefined)) {
    return { kind: 'similar', groups: groupSeries(photos, series) };
  }
  return { kind: 'gap', groups: groupBursts(photos, gap > 0 ? gap : 3) };
}

export const GRADES = ['sharp', 'ok', 'soft'];
export const GRADE_LIMITS = { sharp: 1.15, ok: 1.4 }; // σ / лучший σ той же цели в серии

/** Резкость относительно лучшего кадра серии в процентах (σ — ширина края: вдвое шире —
 *  50 %); фотографу понятнее, чем пиксели. */
export function sharpnessPercent(ratio) {
  return Math.round(100 / ratio);
}

/** Резкость главной цели словами: «резче всех в серии», «резкость 77 % от лучшего в
 *  серии»; grade — из gradeSharpness, без него — сравнить не с чем. */
export function sharpnessText(grade) {
  if (!grade) return t('в серии не с чем сравнить');
  if (grade.ratio <= 1.0001) return t('резче всех в серии');
  return t('резкость {pct} % от лучшего в серии', { pct: sharpnessPercent(grade.ratio) });
}

/** Коротко — для шапки панели сравнения: «97 %», у лучшего — «лучший». */
export function sharpnessShort(grade) {
  if (!grade) return '';
  return grade.ratio <= 1.0001 ? t('лучший') : `${sharpnessPercent(grade.ratio)} %`;
}

/** Резкость главной цели относительно лучших кадров серии. Сравниваются только кадры с
 *  целью одного уровня (глаз с глазом): σ глаза и σ тела — разные величины. Кадр, которому
 *  не с чем сравнить, — без оценки. → Map(path → {grade, ratio, best}). */
export function gradeSharpness(groups) {
  const out = new Map();
  for (const g of groups) {
    const byLevel = new Map();
    for (const p of g.photos) {
      const m = p.main;
      if (!m || m.sigma === null || m.sigma === undefined) continue;
      if (!byLevel.has(m.level)) byLevel.set(m.level, []);
      byLevel.get(m.level).push(p);
    }
    for (const same of byLevel.values()) {
      if (same.length < 2) continue;
      const best = Math.min(...same.map((p) => p.main.sigma));
      for (const p of same) {
        const ratio = p.main.sigma / best;
        const grade = ratio <= GRADE_LIMITS.sharp ? 'sharp' : ratio <= GRADE_LIMITS.ok ? 'ok' : 'soft';
        out.set(p.path, { grade, ratio, best });
      }
    }
  }
  return out;
}

export const FLAG_FILTERS = {
  all: () => true,
  picks: (p) => p.flag === 'pick',
  unflagged: (p) => p.flag === 'none',
  rejects: (p) => p.flag === 'reject',
  kept: (p) => p.flag !== 'reject',
};

/** Находки: код → слова для людей (photoranker.domain.findings). Значения — русские, как в
 *  словаре сервера (их сверяет test_server_manifest.py); на язык страницы — findingText(). */
export const FINDING_TEXT = {
  'focus.missed': 'фокус мимо', // i18n: нет — сверяется с сервером (test_server_manifest), перевод при показе
  'focus.soft_overall': 'мягко', // i18n: нет — сверяется с сервером (test_server_manifest), перевод при показе
  'blur.camera_shake': 'шевелёнка', // i18n: нет — сверяется с сервером (test_server_manifest), перевод при показе
  'blur.subject_motion': 'смаз объекта', // i18n: нет — сверяется с сервером (test_server_manifest), перевод при показе
  'eyes.closed': 'закрыты глаза', // i18n: нет — сверяется с сервером (test_server_manifest), перевод при показе
  'eyes.half_closed': 'полузакрыты глаза', // i18n: нет — сверяется с сервером (test_server_manifest), перевод при показе
  'exposure.highlights_clipped': 'выбиты света', // i18n: нет — сверяется с сервером (test_server_manifest), перевод при показе
  'exposure.shadows_crushed': 'провалены тени', // i18n: нет — сверяется с сервером (test_server_manifest), перевод при показе
  'exposure.subject_under': 'недодержка', // i18n: нет — сверяется с сервером (test_server_manifest), перевод при показе
  'exposure.subject_over': 'пересвет', // i18n: нет — сверяется с сервером (test_server_manifest), перевод при показе
  'framing.subject_cut': 'срезано лицо', // i18n: нет — сверяется с сервером (test_server_manifest), перевод при показе
  'framing.cut_at_joint': 'край по суставу', // i18n: нет — сверяется с сервером (test_server_manifest), перевод при показе
};

/** Итог кадра в серии (photoranker.domain.ranking.Outcome): слова для сетки и панели. */
export const OUTCOME_TEXT = {
  best: t('лучший'),
  equal: t('равноценен лучшему'),
  spare: t('запасной'),
  weak: t('слабее лучшего'),
  reject: t('брак'),
};

/** Признаки ранжирования: имя → слова (photoranker.analysis.ranking); русские, как у
 *  FINDING_TEXT, на язык страницы — featureText(). */
export const FEATURE_TEXT = {
  'focus.visible': 'мягче на экране (от лучшего в серии)', // i18n: нет — сверяется с сервером (test_server_manifest), перевод при показе
  'focus.fine': 'мягче при 100 % (от лучшего в серии)', // i18n: нет — сверяется с сервером (test_server_manifest), перевод при показе
  'defect.minor': 'мелкие дефекты резкости — видны при 100 %', // i18n: нет — сверяется с сервером (test_server_manifest), перевод при показе
  // признаки выражения: в объяснении — когда калибровка даст им вес
  'face.smile': 'улыбка', // i18n: нет — сверяется с сервером (test_server_manifest), перевод при показе
  'face.facing': 'лица к камере', // i18n: нет — сверяется с сервером (test_server_manifest), перевод при показе
  'eyes.open_min': 'глаза открыты', // i18n: нет — сверяется с сервером (test_server_manifest), перевод при показе
  'exposure.ev_off': 'экспозиция не как у серии', // i18n: нет — сверяется с сервером (test_server_manifest), перевод при показе
  ...FINDING_TEXT,
};

export const findingText = (code) => (FINDING_TEXT[code] ? t(FINDING_TEXT[code]) : code);
export const featureText = (name) => (FEATURE_TEXT[name] ? t(FEATURE_TEXT[name]) : name);

/** Почему кадр a выше или ниже b в одной серии (оценки — из сведений кадра): порядок
 *  (брак ниже любого без брака, иначе — место) и вклады признаков, которые различаются
 *  сильнее всего. → {order: 1 — a выше, −1 — ниже, 0 — наравне; reasons: [{feature, diff}]}
 *  или null — оценок нет. diff > 0 — у a этот вклад больше (в его пользу). */
export function compareVerdicts(a, b, limit = 3) {
  if (!a?.analyzed || !b?.analyzed) return null;
  const order = a.rejected !== b.rejected ? (a.rejected ? -1 : 1) : Math.sign(b.rank - a.rank);
  const amounts = (v) => new Map((v.contributions ?? []).map((c) => [c.feature, c.amount]));
  const weights = new Map([...(a.contributions ?? []), ...(b.contributions ?? [])].map((c) => [c.feature, c.weight]));
  const ma = amounts(a);
  const mb = amounts(b);
  const reasons = [...new Set([...ma.keys(), ...mb.keys()])]
    .map((feature) => ({ feature, diff: (ma.get(feature) ?? 0) - (mb.get(feature) ?? 0), bad: (weights.get(feature) ?? 0) < 0 }))
    .filter((r) => Math.abs(r.diff) >= 0.01)
    .sort((x, y) => Math.abs(y.diff) - Math.abs(x.diff))
    .slice(0, limit);
  return { order, reasons };
}

// Достоинство кадра коротко — для «обращённость к камере ниже»
const MERIT = {
  'face.smile': t('улыбка'),
  'face.facing': t('обращённость к камере'),
  'eyes.open_min': t('открытость глаз'),
};

// с чем сравнивали: выше, ниже, наравне и «у него — дефект» — целыми фразами (порядок слов)
const AGAINST = {
  pinned: {
    above: t('выше опорного'), below: t('ниже опорного'), level: t('наравне с опорным'),
    has: (what) => t('у опорного — {what}', { what }),
  },
  best: {
    above: t('выше лучшего'), below: t('ниже лучшего'), level: t('наравне с лучшим'),
    has: (what) => t('у лучшего — {what}', { what }),
  },
};

/** Та же разница словами — у кого что: «ниже лучшего: фокус мимо, мягче на экране;
 *  зато у лучшего — пересвет». Дефект (вес < 0) называется у того, у кого он; достоинство
 *  (вес > 0) — «выше» или «ниже». against — с чем сравнивали: закреплённый кадр (pinned)
 *  или лучший из сравниваемых (best). */
export function compareText(cmp, against = 'pinned') {
  if (!cmp) return '';
  const ref = AGAINST[against];
  const head = cmp.order > 0 ? ref.above : cmp.order < 0 ? ref.below : ref.level;
  const merit = (f) => MERIT[f] ?? featureText(f);
  // diff < 0 — против этого кадра: его дефект или его достоинство меньше
  const minus = cmp.reasons.filter((r) => r.diff < 0).map((r) => (r.bad ? featureText(r.feature) : t('{what} ниже', { what: merit(r.feature) })));
  const plus = cmp.reasons.filter((r) => r.diff > 0).map((r) => (r.bad ? ref.has(featureText(r.feature)) : t('{what} выше', { what: merit(r.feature) })));
  const list = plus.join(', ');
  const parts = [minus.join(', '), plus.length ? (minus.length ? t('зато {list}', { list }) : list) : ''].filter(Boolean);
  return parts.length ? `${head}: ${parts.join('; ')}` : head;
}

/** Числа той же разницы — для подсказки: вклады признаков в балл. */
export function compareNumbers(cmp) {
  if (!cmp) return '';
  return cmp.reasons.map((r) => `${featureText(r.feature)} ${r.diff > 0 ? '+' : '−'}${formatNumber(Math.abs(r.diff))}`).join(' · ');
}

/** Есть ли у кадра находка с кодом, начинающимся с prefix ('eyes.', 'focus.', …). */
export function hasFinding(p, prefix) {
  return Boolean(p.verdict?.findings.some(([code]) => code.startsWith(prefix)));
}

/** Кого «Отобрать лучшие» отметит «оставить»: best — лучшие кадры серий и одиночные кадры
 *  без брака; least — лучший из брака в сериях, где брак у всех (только по выбору
 *  фотографа). Кадры, по которым уже есть решение, не трогаются. */
export function pickCandidates(photos) {
  const free = photos.filter((p) => p.flag === 'none');
  return { best: free.filter((p) => p.verdict?.best), least: free.filter((p) => p.verdict?.leastBad) };
}

/** filter: {flag, closedEyes, soft, best, rejected, unanalyzed}. С оценками ранжирования
 *  «глаза» и «нерезкие» — по находкам; без них — по предварительным пометкам. */
export function matches(p, filter, grades) {
  if (!(FLAG_FILTERS[filter.flag] ?? FLAG_FILTERS.all)(p)) return false;
  if (filter.closedEyes && !(p.verdict ? hasFinding(p, 'eyes.') : p.closed > 0)) return false;
  if (filter.soft) {
    const soft = p.verdict ? hasFinding(p, 'focus.') || hasFinding(p, 'blur.') : grades.get(p.path)?.grade === 'soft';
    if (!soft) return false;
  }
  if (filter.best && !p.verdict?.best) return false;
  if (filter.rejected && !p.verdict?.rejected) return false;
  if (filter.disputed && !(p.verdict?.disputed || p.verdict?.leastBad)) return false;
  if (filter.unanalyzed && p.analysis === 'done') return false;
  return true;
}

/** Порядок внутри группы: время (как пришло); резкость — сначала лучшие по серии, затем
 *  по σ; оценка — по месту в серии (ранжирование). Кадры без оценки — в конце, по времени. */
export function sortPhotos(photos, sort, grades) {
  if (sort === 'rank') {
    return photos
      .map((p, i) => [p.verdict ? p.verdict.rank : Infinity, i, p])
      .sort(([a, i], [b, j]) => a - b || i - j)
      .map(([, , p]) => p);
  }
  if (sort !== 'sharpness') return [...photos];
  const key = (p) => {
    const g = grades.get(p.path);
    if (g) return [0, g.ratio, p.main.sigma];
    if (p.main && p.main.sigma !== null) return [1, Infinity, p.main.sigma];
    return [2, Infinity, Infinity];
  };
  return photos
    .map((p, i) => [key(p), i, p])
    .sort(([a, i], [b, j]) => a[0] - b[0] || a[1] - b[1] || a[2] - b[2] || i - j)
    .map(([, , p]) => p);
}

/** Группы, готовые к показу: отфильтрованы, отсортированы, пустые убраны.
 *  kind — какая группировка на деле применилась (см. groupPhotos). */
export function arrange(photos, { grouping = 'gap', gap, sort, filter, series }) {
  const { kind, groups } = groupPhotos(photos, { grouping, gap, series });
  const grades = gradeSharpness(groups);
  const doubtful = filter.boundaries ? doubtfulGroups(groups) : null;
  const shown = [];
  for (const [i, g] of groups.entries()) {
    if (doubtful && !doubtful.has(i)) continue;
    const kept = sortPhotos(g.photos.filter((p) => matches(p, filter, grades)), sort, grades);
    if (kept.length) shown.push({ ...g, photos: kept, total: g.photos.length });
  }
  return { kind, groups: shown, grades };
}

/** Серии, которые стоит проверить: граница сомнительна (тогда и предыдущая — сравнить с
 *  ней) или внутри есть кадр, едва похожий на серию. → Set номеров групп. */
export function doubtfulGroups(groups) {
  const out = new Set();
  groups.forEach((g, i) => {
    if (g.info?.splitDoubt) out.add(i);
    if (g.info?.joinDoubt) {
      out.add(i);
      if (i > 0) out.add(i - 1);
    }
  });
  return out;
}

/** Почему серия отдельно от предыдущей — словами (info из сводки серий). */
export function boundaryText(info) {
  if (!info?.cut) return '';
  const noSim = info.similarity === null || info.similarity === undefined;
  switch (info.cut) {
    case 'orientation': return t('другая ориентация кадра');
    case 'similarity': return noSim ? t('другой сюжет, план или место')
      : t('другой сюжет, план или место (сходство {v})', { v: formatNumber(info.similarity, 2) });
    case 'scale': {
      const s = info.scale;
      if (!s) return t('сменилась крупность людей');
      return s > 1 ? t('люди крупнее в {k} раза', { k: formatNumber(s, 1) }) : t('люди мельче в {k} раза', { k: formatNumber(1 / s, 1) });
    }
    case 'composition': return t('сменился состав группы');
    case 'edit': return t('так разделили вы');
    default: return '';
  }
}

/** «Лучший в серии» (A): кадр best — лучший, остальные кадры показанной серии без
 *  решения — в брак; кадры с решением (оставленные запасными, уже отклонённые) не
 *  трогаются. → {best: id | null (уже лучший), reject: [id]}. */
export function seriesAcceptPlan(photos, bestPath) {
  const best = photos.find((p) => p.path === bestPath);
  return {
    best: best && best.choice !== 'best' ? best.id : null,
    reject: photos.filter((p) => p.path !== bestPath && p.flag === 'none').map((p) => p.id),
  };
}

/** Куда дальше (N, после A): первая серия после текущей (back — до неё), где есть кадры
 *  без решения, — её предложение системы, если оно не решено, иначе первый нерешённый.
 *  Одиночки пропускаются: их решают P и X. null — таких серий нет. */
export function nextSeriesTarget(groups, fromPath, back = false, proposal = true) {
  const at = groups.findIndex((g) => g.photos.some((p) => p.path === fromPath));
  const order = back ? groups.slice(0, Math.max(at, 0)).reverse() : groups.slice(at + 1);
  for (const g of order) {
    if (g.photos.length < 2) continue;
    const free = g.photos.filter((p) => p.flag === 'none');
    if (!free.length) continue;
    // без подсказок (слепой отбор) — первый нерешённый, а не предложение системы
    const proposed = proposal ? free.find((p) => p.verdict?.best) : null;
    return (proposed ?? free[0]).path;
  }
  return null;
}

/** Сдвиг часов словами: «+59 мин 55 с», «−1 ч 2 мин». */
export function shiftText(seconds) {
  const sign = seconds < 0 ? '−' : '+';
  let s = Math.round(Math.abs(seconds));
  const h = Math.floor(s / 3600); s -= h * 3600;
  const m = Math.floor(s / 60); s -= m * 60;
  return sign + [h ? t('{n} ч', { n: h }) : '', m ? t('{n} мин', { n: m }) : '', s && !h ? t('{n} с', { n: s }) : ''].filter(Boolean).join(' ');
}

/** Кадры серии с этого и дальше (по времени) — то, что станет отдельной серией; null —
 *  кадр первый в серии или не в серии. */
export function seriesTail(photos, path) {
  const p = photos.find((x) => x.path === path);
  if (!p || p.series === null || p.series === undefined) return null;
  const members = photos.filter((x) => x.series === p.series);
  const at = members.findIndex((x) => x.path === path);
  return at > 0 ? members.slice(at).map((x) => x.id) : null;
}

// Пропорции ячеек: панорама и «столбик» уже этого — с полями (иначе одна ячейка на строку)
const ASPECT_MIN = 0.5;
const ASPECT_MAX = 2.4;
const STRETCH_MAX = 1.6; // полную строку растягиваем до ширины не больше чем во столько раз
const SHRINK_MIN = 0.6; // и ужимаем, взяв в ряд ещё кадр, не ниже такой доли высоты

/** Пропорция кадра для сетки (ширина / высота, канонический кадр); без размеров — квадрат. */
export function cellAspect(p) {
  const a = p.w > 0 && p.h > 0 ? p.w / p.h : 1;
  return Math.min(ASPECT_MAX, Math.max(ASPECT_MIN, a));
}

/** Раскладка виртуальной сетки: ряды по пропорциям кадров (как в «Фото» и Lightroom CC) —
 *  у портретного кадра узкая ячейка, у альбомного широкая, полей вокруг снимка нет. Высота
 *  ряда — cell; полный ряд растягивается до ширины (не больше STRETCH_MAX), последний ряд
 *  группы — нет. Короткие группы (уместились в остаток ряда) укладываются подряд — одиночные
 *  серии не съедают по целому ряду; группа длиннее ряда занимает свои ряды, следующая — с
 *  нового. Над рядом, где начинается хотя бы одна группа, — полоса заголовков: у каждой свой,
 *  над её ячейками (heads: {group, x, w, col, count}). Ряд ячеек: start — индекс первой в flat,
 *  xs и ws — левый край и ширина каждой. */
export function gridLayout(groups, { width, cell, gap, header, showHeaders }) {
  const lines = [];
  const flat = [];
  const natural = (items) => items.reduce((sum, p) => sum + cellAspect(p) * cell, 0) + gap * Math.max(0, items.length - 1);
  let cur = null;
  const open = (packable) => { cur = { heads: [], items: [], start: flat.length, packable, justify: false }; };
  const flush = () => {
    if (cur && cur.items.length) lines.push(cur);
    cur = null;
  };
  const put = (g, items, head) => {
    if (head) cur.heads.push({ group: g, col: cur.items.length, count: items.length });
    cur.items.push(...items);
    flat.push(...items);
  };
  for (const g of groups) {
    const w = natural(g.photos);
    if (w <= width) {
      const room = cur && cur.packable ? width - natural(cur.items) - gap : -1;
      if (room < w) {
        flush();
        open(true);
      }
      put(g, g.photos, true);
      continue;
    }
    flush();
    let first = true;
    let row = [];
    const emit = (items, justify) => {
      open(false);
      cur.justify = justify;
      put(g, items, first);
      first = false;
      flush();
    };
    // перенос ряда — как ближе к высоте cell: растянуть ряд без следующего кадра или ужать
    // вместе с ним (на телефоне один портретный кадр иначе растягивался на весь экран)
    const heightOf = (items) => (width - gap * (items.length - 1)) / items.reduce((sum, p) => sum + cellAspect(p), 0);
    const far = (h) => Math.abs(Math.log(h / cell));
    for (const p of g.photos) {
      if (row.length && natural([...row, p]) > width) {
        const stretched = Math.min(heightOf(row), cell * STRETCH_MAX);
        const shrunk = heightOf([...row, p]);
        if (shrunk >= cell * SHRINK_MIN && far(shrunk) < far(stretched)) {
          emit([...row, p], true);
          row = [];
          continue;
        }
        emit(row, true);
        row = [];
      }
      row.push(p);
    }
    if (row.length) emit(row, natural(row) > width); // одна панорама шире ряда — ужать
  }
  flush();
  const rows = [];
  let y = gap;
  for (const l of lines) {
    const aspects = l.items.map(cellAspect);
    const sum = aspects.reduce((a, b) => a + b, 0);
    const free = width - gap * (l.items.length - 1);
    let h = cell;
    if (l.justify) h = Math.min(cell * STRETCH_MAX, free / sum); // и растянутый, и ужатый
    else if (sum * cell > free) h = free / sum; // не шире окна
    const ws = aspects.map((a) => a * h);
    const xs = [];
    let x = 0;
    for (const w of ws) {
      xs.push(x);
      x += w + gap;
    }
    if (showHeaders && l.heads.length) {
      rows.push({
        kind: 'header', y, h: header,
        heads: l.heads.map((hd) => ({ ...hd, x: xs[hd.col], w: xs[hd.col + hd.count - 1] + ws[hd.col + hd.count - 1] - xs[hd.col] })),
      });
      y += header;
    }
    rows.push({ kind: 'cells', y, h, start: l.start, items: l.items, xs, ws });
    y += h + gap;
  }
  return { rows, flat, height: y };
}

/** Строки, которые видны в окне [top, top+height) с запасом overscan пикселей. */
export function visibleRows(layout, top, height, overscan = 400) {
  const from = top - overscan;
  const to = top + height + overscan;
  return layout.rows.filter((r) => r.y + r.h >= from && r.y <= to);
}

/** Куда переходит фокус по клавише: по ячейкам с учётом разрывов между группами. */
export function moveFocus(layout, index, key) {
  const n = layout.flat.length;
  if (!n) return -1;
  const i = Math.min(Math.max(index, 0), n - 1);
  const cellRows = layout.rows.filter((r) => r.kind === 'cells');
  const rowOf = cellRows.findIndex((r) => i >= r.start && i < r.start + r.items.length);
  const here = cellRows[rowOf];
  const col = i - here.start;
  const center = here.xs ? here.xs[col] + here.ws[col] / 2 : col;
  const pageRows = 4;
  // вниз и вверх — к ячейке соседнего ряда, ближайшей по середине: ряды разной ширины
  const toRow = (k) => {
    const r = cellRows[Math.min(Math.max(k, 0), cellRows.length - 1)];
    if (!r.xs) return r.start + Math.min(col, r.items.length - 1);
    let best = 0;
    r.xs.forEach((x, j) => {
      const d = Math.abs(x + r.ws[j] / 2 - center);
      if (d < Math.abs(r.xs[best] + r.ws[best] / 2 - center)) best = j;
    });
    return r.start + best;
  };
  switch (key) {
    case 'ArrowRight': return Math.min(i + 1, n - 1);
    case 'ArrowLeft': return Math.max(i - 1, 0);
    case 'ArrowDown': return toRow(rowOf + 1);
    case 'ArrowUp': return toRow(rowOf - 1);
    case 'PageDown': return toRow(rowOf + pageRows);
    case 'PageUp': return toRow(rowOf - pageRows);
    case 'Home': return 0;
    case 'End': return n - 1;
    default: return i;
  }
}

/** Выделение от a до b включительно (индексы в плоском порядке). */
export function rangeSelect(layout, a, b) {
  const [lo, hi] = a <= b ? [a, b] : [b, a];
  return layout.flat.slice(lo, hi + 1).map((p) => p.path);
}

/** Клавиша → действие; null — клавишу интерфейс не трогает. По физической клавише
 *  (e.code): P, X, U и цифры работают в любой раскладке. */
export function keyAction(e) {
  const mod = e.ctrlKey || e.metaKey;
  const code = e.code || '';
  if (mod && !e.altKey) {
    if (code === 'KeyZ') return { type: e.shiftKey ? 'redo' : 'undo' };
    if (code === 'KeyY') return { type: 'redo' };
    if (code === 'KeyA') return { type: 'selectAll' };
    return null;
  }
  if (mod || e.altKey) return null;
  if (code === 'KeyN') return { type: 'nextSeries', back: Boolean(e.shiftKey) };
  // журнал решений: J — панель (в кадре — ход решения, в сетке — журнал съёмки), Shift+J — режим
  if (code === 'KeyJ') return { type: e.shiftKey ? 'devmode' : 'trace' };
  const digit = /^(?:Digit|Numpad)([0-5])$/.exec(code);
  if (digit) return { type: 'rate', rating: Number(digit[1]) };
  const byCode = {
    KeyP: { type: 'flag', flag: 'pick' },
    KeyX: { type: 'flag', flag: 'reject' },
    KeyU: { type: 'flag', flag: 'none' },
    KeyC: { type: 'compare' },
    KeyZ: { type: 'zoom' },
    KeyH: { type: 'layer', layer: 'heat' },
    KeyO: { type: 'layer', layer: 'objects' },
    KeyF: { type: 'layer', layer: 'faces' },
    KeyT: { type: 'layer', layer: 'targets' },
    KeyK: { type: 'layer', layer: 'pose' },
    KeyI: { type: 'panel' },
    KeyG: { type: 'grid' },
    KeyB: { type: 'bursts' },
    KeyS: { type: 'split' },
    KeyA: { type: 'accept' },
    KeyM: { type: 'merge' },
    Enter: { type: 'open' },
    NumpadEnter: { type: 'open' },
    Space: { type: 'open' },
    Escape: { type: 'back' },
  };
  if (code === 'Slash' && e.shiftKey) return { type: 'help' };
  if (e.key === '?') return { type: 'help' };
  if (byCode[code]) return byCode[code];
  if (['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown', 'Home', 'End', 'PageUp', 'PageDown'].includes(code)) {
    return { type: 'move', key: code, extend: e.shiftKey };
  }
  return null;
}

/** История решений: каждый шаг — пачка изменений [{path, before, after}]. */
export class History {
  constructor(limit = 500) {
    this.limit = limit;
    this.done = [];
    this.undone = [];
  }
  push(changes) {
    const real = changes.filter((c) => c.before.flag !== c.after.flag || c.before.rating !== c.after.rating);
    if (!real.length) return null;
    this.done.push(real);
    if (this.done.length > this.limit) this.done.shift();
    this.undone = [];
    return real;
  }
  undo() {
    const step = this.done.pop();
    if (!step) return null;
    this.undone.push(step);
    return step.map((c) => ({ path: c.path, ...c.before }));
  }
  redo() {
    const step = this.undone.pop();
    if (!step) return null;
    this.done.push(step);
    return step.map((c) => ({ path: c.path, ...c.after }));
  }
}

/** Решение для пачки кадров: действие flag/rate → изменения [{path, before, after}]. */
export function decide(photos, action) {
  return photos.map((p) => {
    const before = { flag: p.flag, rating: p.rating };
    const after = { ...before };
    if (action.type === 'flag') after.flag = action.flag;
    if (action.type === 'rate') after.rating = action.rating;
    return { path: p.path, before, after };
  });
}

// ---- масштаб и сдвиг снимка ----
// view = {s, x, y}: s — пикселей экрана (CSS) на пиксель кадра, (x, y) — где на сцене лежит
// левый верхний угол кадра.

/** Вписать кадр w×h в сцену W×H. */
export function fitView(w, h, W, H, pad = 0) {
  const s = Math.min((W - 2 * pad) / w, (H - 2 * pad) / h);
  return { s, x: (W - w * s) / 2, y: (H - h * s) / 2 };
}

/** Масштаб s вокруг точки сцены (px, py): точка кадра под ней остаётся под ней. */
export function zoomAround(view, s, px, py) {
  const ix = (px - view.x) / view.s;
  const iy = (py - view.y) / view.s;
  return { s, x: px - ix * s, y: py - iy * s };
}

/** Точка кадра (ix, iy) — в центр сцены при масштабе s. */
export function centerOn(ix, iy, s, W, H) {
  return { s, x: W / 2 - ix * s, y: H / 2 - iy * s };
}

/** Не давать утащить кадр за край: если кадр больше сцены — края не отходят внутрь,
 *  если меньше — он по центру. */
export function clampView(view, w, h, W, H) {
  const cw = w * view.s;
  const ch = h * view.s;
  const x = cw <= W ? (W - cw) / 2 : Math.min(0, Math.max(W - cw, view.x));
  const y = ch <= H ? (H - ch) / 2 : Math.min(0, Math.max(H - ch, view.y));
  return { s: view.s, x, y };
}

/** Тот же участок кадра в другой панели сравнения: по долям кадра, а не по пикселям —
 *  кадры серии бывают разного размера (повёрнутые, обрезанные). */
export function syncView(view, from, to) {
  const k = (view.s * from.w) / to.w;
  const cx = (from.W / 2 - view.x) / (view.s * from.w);
  const cy = (from.H / 2 - view.y) / (view.s * from.h);
  return { s: k, x: to.W / 2 - cx * to.w * k, y: to.H / 2 - cy * to.h * k };
}

/** Центр сцены в долях кадра. */
export function viewCenter(view, dims) {
  return [(dims.W / 2 - view.x) / (view.s * dims.w), (dims.H / 2 - view.y) / (view.s * dims.h)];
}

/** Повторить в другой панели то же движение, а не ту же точку: после «к глазам» панели
 *  стоят каждая на своём глазу, и сдвиг одной сдвигает остальные на ту же долю кадра,
 *  масштаб — в то же число раз. */
export function relativeSync(other, otherDims, before, after, dims) {
  const k = after.s / before.s;
  const [bx, by] = viewCenter(before, dims);
  const [ax, ay] = viewCenter(after, dims);
  const [ox, oy] = viewCenter(other, otherDims);
  const s = other.s * k;
  const cx = ox + (ax - bx);
  const cy = oy + (ay - by);
  return { s, x: otherDims.W / 2 - cx * otherDims.w * s, y: otherDims.H / 2 - cy * otherDims.h * s };
}

// ---- подписи ----

const LEVEL_NAMES = { eye: t('глаз'), face: t('лицо'), head: t('голова'), body: t('тело'), object: t('предмет'), frame: t('кадр') };
export const levelName = (level) => LEVEL_NAMES[level] ?? level;

/** Почему у съёмки нет рекомендаций, хотя кадры посчитаны: оценку посчитала прежняя версия.
 *  stale сервер пересчитывает сам (секунды, без моделей), analysis ждёт анализа кадров. */
export function assessmentNote(state) {
  return {
    stale: t('оценка устарела — пересчитывается'),
    analysis: t('оценка устарела — нужен анализ кадров'),
    error: t('оценка не посчитана: ошибка'),
  }[state] ?? '';
}

/** С чем в оценке кадра p фотограф может не согласиться (photos — кадры съёмки): «этот лучше
 *  лучшего» — если лучший в его серии другой кадр; «не брак» — если система его отбраковала.
 *  Несогласия — пары и метки калибровки по обычному отбору (docs/CALIBRATION.md, 6а);
 *  уже записанные (feedback) не предлагаются. */
export function disagreementOptions(p, photos, feedback = []) {
  const v = p.verdict;
  if (!v?.analyzed) return [];
  const out = [];
  if (!v.best && p.series !== null && p.series !== undefined) {
    const best = photos.find((q) => q !== p && q.series === p.series && q.verdict?.best);
    if (best) out.push({ kind: 'prefer', other: best, text: t('этот кадр лучше выбранного системой лучшим — {path}', { path: best.path }) });
  }
  if (v.rejected) out.push({ kind: 'not_reject', other: null, text: t('это не брак') });
  const done = (o) => feedback.some((f) => f.photo_id === p.id && f.kind === o.kind && (f.other_id ?? null) === (o.other?.id ?? null));
  return out.filter((o) => !done(o));
}

/** Записанное несогласие кадра — словами; byId — кадры съёмки по photo_id. */
export function feedbackText(item, byId) {
  if (item.kind === 'not_reject') return t('вы отметили: не брак');
  const other = byId.get(item.other_id);
  return other ? t('вы отметили: лучше, чем {path}', { path: other.path }) : t('вы отметили: лучше, чем кадр, выбранный системой');
}

/** Дробное число с заданным числом знаков: «1,23» по-русски, «1.23» по-английски. */
export function formatNumber(v, digits = 2) {
  if (v === null || v === undefined) return '—';
  const s = v.toFixed(digits);
  return lang === 'en' ? s : s.replace('.', ',');
}

export function formatTime(iso) {
  if (!iso) return '';
  return iso.slice(11, 19);
}

/** Дата из ISO по правилам языка: 07.10.2026 / 10/07/2026. */
export function formatDate(iso) {
  if (!iso) return '';
  const [y, m, d] = iso.slice(0, 10).split('-').map(Number);
  return new Date(Date.UTC(y, m - 1, d)).toLocaleDateString(locale, { day: '2-digit', month: '2-digit', year: 'numeric', timeZone: 'UTC' });
}

/** «5 кадров» — по-русски три формы; на другом языке — формы из словаря (i18n.js). */
export function plural(n, one, few, many) {
  return `${n} ${pluralWord(n, one, few, many)}`;
}
