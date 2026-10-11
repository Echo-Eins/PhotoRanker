// Экскурсия (PLATFORM, 6.4): камера летит по событию в хронологии от серии к серии, показывая
// лучший кадр крупно (3 с); пробел — пауза, Esc — стоп. Готовое слайд-шоу для семьи и
// клиента. «Уменьшить движение» — без перелётов, только смена кадров.

const SHOW_MS = 3000;

export class Tour {
  constructor(model, getRenderer, overlay) {
    this.model = model;
    this.getRenderer = getRenderer;
    this.overlay = overlay;
    this.running = false;
    this.paused = false;
  }

  /** Остановки: лучший кадр каждой серии события по времени (без серий — лучшие кадры). */
  stops(event) {
    const m = this.model;
    const best = m.decisionNames.indexOf('best');
    const pick = (members) => [...members].sort((a, b) => (m.decision[b] === best) - (m.decision[a] === best) || (m.score[b] || 0) - (m.score[a] || 0))[0];
    const series = (m.byKind.series ?? []).filter((g) => g.members.some((i) => event.members.includes(i)));
    const stops = series.length
      ? series.map((g) => ({ photo: pick(g.members.filter((i) => event.members.includes(i))), group: g }))
      : event.members.filter((i) => m.decision[i] === best).map((i) => ({ photo: i, group: null }));
    const t = (s) => (Number.isFinite(m.t[s.photo]) ? m.t[s.photo] : Infinity);
    return stops.filter((s) => s.photo != null).sort((a, b) => t(a) - t(b));
  }

  async start(event) {
    const stops = this.stops(event);
    if (!stops.length) throw new Error('в событии нет кадров для экскурсии');
    this.running = true;
    this.paused = false;
    this.overlay.hidden = false;
    for (let k = 0; k < stops.length && this.running; k++) {
      const { photo, group } = stops[k];
      const r = this.getRenderer();
      const b = r.bounds([photo]);
      if (b) await r.flyTo(b.centre, r.kind === '2d' ? 4 : 2.2, 700);
      this.overlay.innerHTML = `<figure><img alt="" src="/api/v1/photos/${this.model.ids[photo]}/preview?max=1920"><figcaption>${escape(event.name)} · ${k + 1} из ${stops.length}${group ? ` · ${escape(group.name)}` : ''} <span class="muted">пробел — пауза, Esc — стоп</span></figcaption></figure>`;
      const until = performance.now() + SHOW_MS;
      while (this.running && (this.paused || performance.now() < until)) await new Promise((res) => setTimeout(res, 100));
    }
    this.stop();
  }

  toggle() { this.paused = !this.paused; }

  stop() {
    this.running = false;
    this.overlay.hidden = true;
    this.overlay.replaceChildren();
  }
}

function escape(s) {
  return String(s).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[c]);
}
