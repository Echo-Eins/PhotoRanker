// Превью заранее (docs/ATLAS.md, раздел 5.5). В памяти страницы — раскодированные картинки
// кадров, которые вот-вот понадобятся (соседи выбранного по порядку группы, кадр под
// курсором): щелчок показывает снимок сразу, а не после запроса и декодирования. Сервер
// готовит превью группы, в которую вошли (POST /api/v1/photos/warm): к щелчку файл уже
// лежит в кэше, а не уменьшается из 60-мегапиксельного исходника. Пока чёткое превью в пути,
// панель показывает то, что уже есть на странице: превью графа или клетку страницы атласа.
import { api } from '../api.js';

const KEEP = 48; // раскодированных картинок в памяти
const decoded = new Map(); // адрес → { img, ready: Promise<HTMLImageElement>, done }

export const previewUrl = (id, size) => `/api/v1/photos/${encodeURIComponent(id)}/preview?max=${size}`;

/** Картинка по адресу, раскодированная (из памяти — сразу). */
export function image(url) {
  let it = decoded.get(url);
  if (it) {
    decoded.delete(url); // давние вытесняются первыми
    decoded.set(url, it);
    return it;
  }
  const img = new Image();
  img.alt = '';
  img.decoding = 'async';
  img.src = url;
  it = { img, done: false };
  it.ready = img.decode().then(() => { it.done = true; return img; }, () => img);
  decoded.set(url, it);
  while (decoded.size > KEEP) decoded.delete(decoded.keys().next().value);
  return it;
}

/** Уже раскодирована — картинка; иначе null. */
export function readyImage(url) {
  const it = decoded.get(url);
  return it?.done ? it.img : null;
}

/** Забыть раскодированные картинки (ушли из Атласа — память странице больше не нужна). */
export function forget() {
  for (const it of decoded.values()) if (!it.done) it.img.src = ''; // незавершённые — отменить
  decoded.clear();
}

/** Загрузить и раскодировать заранее. */
export function prefetch(urls) {
  for (const url of urls) image(url);
}

let warmTimer = null;
let lastWarm = '';

/** Сервер — подготовить превью этих кадров фоном (по порядку; прежний запрос отменяется). */
export function warmServer(ids, sizes = [640]) {
  const key = `${sizes.join(',')}|${ids.length}|${ids.slice(0, 4).join(',')}`;
  if (!ids.length || key === lastWarm) return;
  clearTimeout(warmTimer);
  warmTimer = setTimeout(() => {
    lastWarm = key;
    api.warmPreviews(ids.slice(0, 600), sizes).catch(() => { /* не критично: превью сделается по запросу */ });
  }, 150);
}

/**
 * Заглушка, пока чёткое превью в пути: лучшее, что уже есть на странице, — превью графа
 * (ImageBitmap) или клетка страницы атласа (HTMLImageElement), — на холст размером w × h.
 */
export function placeholder(renderer, model, i, w, h, bitmap = null) {
  let src = null;
  let sx = 0; let sy = 0; let sw = 0; let sh = 0;
  const tile = renderer?.tiles?.best?.(i, 1280);
  if (bitmap?.width) {
    src = bitmap; // превью, которое уже показывает башня
    sw = src.width; sh = src.height;
  } else if (tile?.tex?.image) {
    src = tile.tex.image;
    sw = src.width; sh = src.height;
  } else if (model.cell[i] >= 0 && renderer?.pages) {
    const perRow = model.texture.per_row;
    const page = Math.floor(model.cell[i] / (perRow * perRow));
    const pageImg = renderer.pages.get(page)?.image;
    if (pageImg?.width) {
      const local = model.cell[i] - page * perRow * perRow;
      const cell = pageImg.width / perRow; // уменьшенная страница — клетка мельче
      const k = cell / model.texture.cell;
      const w0 = model.w[i]; const h0 = model.h[i];
      const fit = w0 >= h0 ? [model.texture.cell, (model.texture.cell * h0) / w0] : [(model.texture.cell * w0) / h0, model.texture.cell];
      src = pageImg;
      sx = (local % perRow) * cell; sy = Math.floor(local / perRow) * cell;
      sw = Math.max(1, Math.round(fit[0] * k)); sh = Math.max(1, Math.round(fit[1] * k));
    }
  }
  if (!src) return null;
  const canvas = document.createElement('canvas');
  const scale = Math.min(w / sw, h / sh);
  canvas.width = Math.max(1, Math.round(sw * scale));
  canvas.height = Math.max(1, Math.round(sh * scale));
  const ctx = canvas.getContext('2d');
  ctx.imageSmoothingQuality = 'high';
  try {
    ctx.drawImage(src, sx, sy, sw, sh, 0, 0, canvas.width, canvas.height);
  } catch {
    return null; // картинку уже освободили
  }
  return canvas;
}
