// Страницы миниатюр Атласа (docs/ATLAS.md, раздел 2): сначала уменьшенные (клетка
// texture.small px — в 16 раз легче), и карточки появляются сразу; полные приходят следом по
// одной и подменяются на месте. При новых данных перечитываются только страницы, у которых
// сменилась версия. Один и тот же порядок — для текстур графа и картинок плоского режима.
import { t } from '../i18n.js';

export class PageStore {
  /**
   * @param model    модель Атласа (pages, texture)
   * @param load     url → Promise<страница | null> (текстура или картинка)
   * @param dispose  освободить страницу
   * @param onSwap   (номер, страница) — полная пришла на место уменьшенной
   * @param image    страница → картинка (для средних цветов миниатюр)
   */
  constructor(model, { load, dispose = () => {}, onSwap = () => {}, image = (x) => x }) {
    this.model = model;
    this.load = load;
    this.dispose = dispose;
    this.onSwap = onSwap;
    this.image = image;
    this.items = new Map(); // страница → { version, obj, full }
    this.closed = false;
    this.upgrading = null;
  }

  url(page, version, small) {
    return `/api/v1/atlas/page/${page}?v=${encodeURIComponent(version)}${small ? '&small=1' : ''}`;
  }

  /** Привести к страницам модели; true — набор изменился (сцену пора перестроить). */
  async sync() {
    const want = new Map(this.model.pages.filter((p) => p.ready).map((p) => [p.page, p.version]));
    let changed = false;
    for (const [page, it] of [...this.items]) {
      if (!want.has(page)) {
        this.dispose(it.obj);
        this.items.delete(page);
        changed = true;
      }
    }
    const small = Boolean(this.model.texture.small);
    await Promise.all([...want].map(async ([page, version]) => {
      const it = this.items.get(page);
      if (it && it.version === version) return;
      const obj = await this.load(this.url(page, version, small)).catch(() => null);
      if (!obj || this.closed) { if (obj) this.dispose(obj); return; }
      const now = this.items.get(page);
      if (now) this.dispose(now.obj);
      this.items.set(page, { version, obj, full: !small });
      changed = true;
    }));
    this.upgrade();
    return changed;
  }

  map() {
    return new Map([...this.items].map(([page, it]) => [page, it.obj]));
  }

  images() {
    return new Map([...this.items].map(([page, it]) => [page, this.image(it.obj)]));
  }

  /** Полные страницы — фоном, по одной (не отнимая сеть и видеокарту у первого кадра). */
  upgrade() {
    if (this.upgrading) return this.upgrading;
    this.upgrading = (async () => {
      for (;;) {
        const next = [...this.items].find(([, it]) => !it.full);
        if (!next || this.closed) break;
        const [page, it] = next;
        const obj = await this.load(this.url(page, it.version, false)).catch(() => null);
        const now = this.items.get(page);
        if (this.closed || !obj || !now || now.version !== it.version) {
          if (obj) this.dispose(obj);
          if (!obj && now) now.full = true; // полной нет — остаётся уменьшенная
          continue;
        }
        this.dispose(now.obj);
        this.items.set(page, { ...now, obj, full: true });
        this.onSwap(page, obj);
      }
      this.upgrading = null;
    })();
    return this.upgrading;
  }

  close() {
    this.closed = true;
    for (const it of this.items.values()) this.dispose(it.obj);
    this.items.clear();
  }
}

/** Картинка страницы (плоский режим и средние цвета). */
export function loadImage(url) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.decoding = 'async';
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error(t('страница {url}', { url })));
    img.src = url;
  });
}
