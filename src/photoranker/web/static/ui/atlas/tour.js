// Экскурсия (PLATFORM, 6.4): события в хронологии, лучший кадр серии — крупно. Снимок
// показывается, когда он загружен и раскодирован (отсчёт идёт с этого момента, а не с
// запроса), следующий загружается заранее; внизу — лента следующих кадров и ход времени.
// Пробел — пауза, ← → — назад и вперёд, Esc — стоп. «Уменьшить движение» — без перелётов.
import { locale, t } from '../i18n.js';

const SHOW_MS = 4000;
const MAX_STOPS = 60; // экскурсия по событию в 15 000 кадров — не 5 000 остановок
const IMAGE = 1280; // превью остановки (длинная сторона)
const STRIP = 6;

export class Tour {
  constructor(model, getRenderer, overlay) {
    this.model = model;
    this.getRenderer = getRenderer;
    this.overlay = overlay;
    this.running = false;
    this.paused = false;
    this.step = 0;
    this.cache = new Map(); // кадр → Promise<HTMLImageElement>
  }

  /** Остановки: лучший кадр каждой серии из нескольких кадров и сильные одиночные (лучший,
   * оставить); больше MAX_STOPS — поровну по времени, из каждого отрезка — лучший по баллу. */
  stops(event) {
    const m = this.model;
    const inEvent = new Set(event.members);
    const rank = (i) => {
      const d = m.decisionNames[m.decision[i]];
      return d === 'best' ? 0 : d === 'keep' ? 1 : d === 'review' ? 2 : 3;
    };
    const better = (a, b) => rank(a) - rank(b) || (m.score[b] || 0) - (m.score[a] || 0);
    const covered = new Set();
    const cands = [];
    for (const g of m.byKind.series ?? []) {
      const members = g.members.filter((i) => inEvent.has(i));
      if (members.length < 2) continue;
      members.sort(better);
      cands.push({ photo: members[0], group: g });
      for (const i of members) covered.add(i);
    }
    for (const i of event.members) if (!covered.has(i) && rank(i) <= 1) cands.push({ photo: i, group: null });
    if (!cands.length) for (const i of event.members) cands.push({ photo: i, group: null });
    const t = (s) => (Number.isFinite(m.t[s.photo]) ? m.t[s.photo] : Infinity);
    cands.sort((a, b) => t(a) - t(b) || a.photo - b.photo);
    if (cands.length <= MAX_STOPS) return cands;
    const out = [];
    for (let k = 0; k < MAX_STOPS; k++) {
      const part = cands.slice(Math.floor((k * cands.length) / MAX_STOPS), Math.floor(((k + 1) * cands.length) / MAX_STOPS));
      part.sort((a, b) => better(a.photo, b.photo));
      out.push(part[0]);
    }
    return out.sort((a, b) => t(a) - t(b));
  }

  image(i) {
    if (!this.cache.has(i)) {
      const img = new Image();
      img.alt = '';
      img.decoding = 'async';
      img.src = `/api/v1/photos/${encodeURIComponent(this.model.ids[i])}/preview?max=${IMAGE}`;
      this.cache.set(i, img.decode().then(() => img, () => img));
      if (this.cache.size > 12) this.cache.delete(this.cache.keys().next().value);
    }
    return this.cache.get(i);
  }

  async start(event) {
    const stops = this.stops(event);
    if (!stops.length) throw new Error(t('в событии нет кадров для экскурсии'));
    this.running = true;
    this.paused = false;
    this.step = 0;
    this.overlay.hidden = false;
    this.overlay.innerHTML = '<div class="tour-card"><div class="tour-frame"><div class="tour-wait">' + t('загружаю снимок…') + '</div></div><figcaption></figcaption><div class="tour-bar"><i></i></div><div class="tour-strip"></div></div>';
    const frame = this.overlay.querySelector('.tour-frame');
    const caption = this.overlay.querySelector('figcaption');
    const bar = this.overlay.querySelector('.tour-bar i');
    const strip = this.overlay.querySelector('.tour-strip');
    while (this.running && this.step < stops.length) {
      const k = this.step;
      const { photo, group } = stops[k];
      const r = this.getRenderer();
      const b = r?.bounds([photo]);
      if (b) r.flyTo(b.centre, 2.5, 700); // фоном: снимок уже крупно
      const img = await this.image(photo);
      if (!this.running) break;
      for (let j = 1; j <= 2 && k + j < stops.length; j++) this.image(stops[k + j].photo); // заранее
      frame.replaceChildren(img);
      const time = Number.isFinite(this.model.t[photo]) ? new Date(this.model.t[photo] * 1000).toLocaleString(locale, { timeZone: 'UTC', day: 'numeric', month: 'long', hour: '2-digit', minute: '2-digit' }) : '';
      caption.innerHTML = `<b>${escape(event.name)}</b> · ${t('{n} из {total}', { n: k + 1, total: stops.length })}${time ? ` · ${escape(time)}` : ''}${group ? ` · ${escape(group.name)}` : ''} <span class="muted">${t('пробел — пауза, ← → — листать, Esc — стоп')}</span>`;
      strip.innerHTML = stops.slice(k + 1, k + 1 + STRIP).map((s) => `<img alt="" loading="lazy" src="/api/v1/photos/${encodeURIComponent(this.model.ids[s.photo])}/preview?max=128">`).join('');
      // отсчёт — с показа; пауза его останавливает; листание — сразу
      let shown = 0;
      let last = performance.now();
      const at = this.step;
      while (this.running && this.step === at && shown < SHOW_MS) {
        await new Promise((res) => setTimeout(res, 50));
        const now = performance.now();
        if (!this.paused) shown += now - last;
        last = now;
        bar.style.width = `${Math.min(100, (100 * shown) / SHOW_MS)}%`;
      }
      if (this.step === at) this.step++;
    }
    this.stop();
  }

  toggle() { this.paused = !this.paused; this.overlay.classList.toggle('paused', this.paused); }
  next() { this.step++; }
  prev() { this.step = Math.max(0, this.step - 1); }

  stop() {
    this.running = false;
    this.overlay.hidden = true;
    this.overlay.classList.remove('paused');
    this.overlay.replaceChildren();
  }
}

function escape(s) {
  return String(s).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[c]);
}
