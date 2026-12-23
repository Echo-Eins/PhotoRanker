// Переходы работают поверх уже готовой сцены. Ввод не ждёт окончания анимации.
import { motionReduced } from './workbench.js';

const ease = 'cubic-bezier(.2,.72,.24,1)';
let flight;

export function stopFlight() {
  flight?.remove();
  flight = null;
}

function overlay(image, from, to, destination, collecting = false) {
  if (!image?.src || !from.width || !to.width || motionReduced()) return;
  stopFlight();
  const copy = document.createElement('img');
  copy.alt = '';
  copy.src = image.currentSrc || image.src;
  copy.className = 'flight-copy';
  Object.assign(copy.style, { left: `${from.x}px`, top: `${from.y}px`, width: `${from.width}px`, height: `${from.height}px` });
  document.body.append(copy);
  flight = copy;
  const transform = `translate(${to.x - from.x}px,${to.y - from.y}px) scale(${to.width / from.width},${to.height / from.height})`;
  const animation = copy.animate([
    { transform: 'none', opacity: 1, borderRadius: '8px' },
    { transform, opacity: collecting ? 0 : 1, borderRadius: '2px' },
  ], { duration: collecting ? 275 : 215, easing: ease, fill: 'forwards' });
  animation.onfinish = () => {
    if (flight !== copy) return;
    if (collecting || !destination || destination.complete) stopFlight();
    else {
      const finish = () => { if (flight === copy) stopFlight(); };
      destination.addEventListener('load', finish, { once: true });
      setTimeout(finish, 450);
    }
  };
}

export function photoOrigin() {
  stopFlight();
  if (motionReduced()) return null;
  const frame = document.querySelector('.loupe .stage .canvas');
  const cell = document.querySelector('.cell.focused');
  if (!frame && !cell) return null;
  const img = frame?.querySelector('img') ?? cell?.querySelector('img');
  if (!img?.naturalWidth) return null;
  const rect = img.getBoundingClientRect();
  if (rect.height > innerHeight || rect.width > innerWidth || rect.bottom < 0 || rect.top > innerHeight) return null;
  return { img: { src: img.currentSrc || img.src }, rect, cell: !!cell, path: cell?.getAttribute('data-path') ?? document.querySelector('.filmstrip .current')?.getAttribute('data-path') };
}

export function connectPhoto(origin, path) {
  if (!origin || path !== origin.path) return;
  const dest = document.querySelector(origin.cell ? '.loupe .canvas img' : '.cell.focused img');
  if (!dest) return;
  const rect = dest.getBoundingClientRect();
  if (rect.bottom <= 0 || rect.top >= innerHeight) return;
  overlay(origin.img, origin.rect, rect, dest);
}

export function collectMotion(event, src, button) {
  if (!button || motionReduced()) return;
  const from = { x: event.clientX - 26, y: event.clientY - 20, width: 52, height: 40 };
  const to = button.getBoundingClientRect();
  if (to.width && from.width) {
    overlay({ src }, from, { x: to.x + to.width / 2 - 7, y: to.y + to.height / 2 - 7, width: 14, height: 14 }, null, true);
  }
  button.animate([{ transform: 'scale(1)' }, { transform: 'scale(1.055)' }, { transform: 'scale(1)' }], { duration: 230, easing: ease });
}

export function gridRects(cells) {
  if (motionReduced()) return null;
  const rects = new Map();
  for (const [key, cell] of cells) {
    if (key.startsWith('c:')) rects.set(key, cell.getBoundingClientRect());
  }
  return rects;
}

export function moveGrid(cells, rects) {
  if (!rects || motionReduced()) return;
  const moves = [];
  for (const [key, cell] of cells) {
    if (!key.startsWith('c:')) continue;
    cell.getAnimations().filter(a => a.id === 'grid-move').forEach(a => a.cancel());
    const before = rects.get(key);
    const after = cell.getBoundingClientRect();
    if (!after.width || !after.height || after.bottom < 0 || after.top > innerHeight) continue;
    const start = before
      ? { transform: `translate(${before.x - after.x}px,${before.y - after.y}px) scale(${before.width / after.width},${before.height / after.height})` }
      : { opacity: 0, transform: 'scale(.975)' };
    moves.push({ cell, start });
  }
  for (const { cell, start } of moves) {
    cell.animate([start, { transform: 'none', opacity: 1 }], { id: 'grid-move', duration: 196, easing: ease });
  }
}
