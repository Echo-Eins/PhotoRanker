// Ручное размещение — смещение готовой группы, без изменения её состава и порядка.
export function translateHub(layout, index, dx, dy) {
  const h = layout.hubs[index];
  if (!h || !Number.isFinite(dx) || !Number.isFinite(dy)) return;
  h.x += dx; h.y += dy; h.labelX += dx; h.labelY += dy;
  for (const i of h.members) { layout.pos[i * 2] += dx; layout.pos[i * 2 + 1] += dy; }
}

export function updateBounds(layout) {
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
  for (let k = 0; k < layout.pos.length; k += 2) {
    const x = layout.pos[k], y = layout.pos[k + 1];
    if (!Number.isFinite(x) || !Number.isFinite(y)) continue;
    x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y);
  }
  for (const h of layout.hubs) y0 = Math.min(y0, h.labelY - 2);
  layout.bounds = Number.isFinite(x0) ? { x0: x0 - .5, y0: y0 - .5, x1: x1 + .5, y1: y1 + .5 } : { x0: -1, y0: -1, x1: 1, y1: 1 };
}

export const hubKey = (hub, groups) => hub.group >= 0 ? `group:${groups[hub.group]?.id ?? hub.key}` : hub.key;

export function applyOffsets(layout, offsets, groups) {
  if (!offsets || layout.mode === 'focus') return layout;
  layout.hubs.forEach((h, k) => {
    const delta = offsets[hubKey(h, groups)];
    if (Array.isArray(delta) && delta.length === 2) translateHub(layout, k, ...delta);
  });
  updateBounds(layout);
  return layout;
}

/** Подпись — ручка группы; фон остаётся ручкой камеры. Shift — рамка выделения. */
export function bindHubDrag(layer, renderer, onCommit) {
  const ctl = new AbortController(), options = { signal: ctl.signal };
  let drag = null, suppressClick = false, frame = null, clickTimer = null;
  const flush = () => {
    frame = null;
    if (!drag?.moved) return;
    const dx = (drag.x - drag.appliedX) / renderer.view.scale;
    const dy = (drag.y - drag.appliedY) / renderer.view.scale;
    renderer.translateHub(drag.hub, dx, dy);
    drag.appliedX = drag.x; drag.appliedY = drag.y;
    drag.dx += dx; drag.dy += dy;
  };
  layer.addEventListener('pointerdown', (e) => {
    const el = e.target.closest('.atlas-label[data-hub]');
    if (!el || e.button !== 0 || e.shiftKey || renderer.kind !== 'graph' || renderer.layout?.mode === 'focus') return;
    const hub = Number(el.dataset.hub);
    if (!renderer.layout.hubs[hub]) return;
    suppressClick = false;
    clearTimeout(clickTimer);
    drag = { hub, layout: renderer.layout, x: e.clientX, y: e.clientY, startX: e.clientX, startY: e.clientY, appliedX: e.clientX, appliedY: e.clientY, dx: 0, dy: 0, moved: false };
    e.stopPropagation();
  }, options);
  layer.addEventListener('pointermove', (e) => {
    if (!drag || drag.layout !== renderer.layout) return;
    drag.x = e.clientX; drag.y = e.clientY;
    if (!drag.moved && Math.hypot(drag.x - drag.startX, drag.y - drag.startY) < 5) return;
    if (!drag.moved) {
      drag.moved = true;
      renderer.beginHubDrag(drag.hub);
      layer.setPointerCapture(e.pointerId);
      layer.classList.add('dragging-cluster');
    }
    e.preventDefault(); e.stopPropagation();
    if (frame == null) frame = requestAnimationFrame(flush);
  }, options);
  const finish = (e) => {
    if (!drag) return;
    if (frame != null) cancelAnimationFrame(frame);
    if (drag.moved && drag.layout === renderer.layout) {
      if (e.type === 'pointerup') { drag.x = e.clientX; drag.y = e.clientY; }
      flush(); renderer.endHubDrag(); onCommit(drag.hub, drag.dx, drag.dy);
      suppressClick = true; e.preventDefault(); e.stopPropagation();
      clickTimer = setTimeout(() => { suppressClick = false; }, 350);
    }
    drag = null; layer.classList.remove('dragging-cluster');
    if (layer.hasPointerCapture(e.pointerId)) layer.releasePointerCapture(e.pointerId);
  };
  layer.addEventListener('pointerup', finish, options);
  layer.addEventListener('pointercancel', finish, options);
  layer.addEventListener('lostpointercapture', finish, options);
  layer.addEventListener('pointerleave', (e) => { if (drag && !drag.moved) finish(e); }, options);
  for (const type of ['click', 'dblclick']) layer.addEventListener(type, (e) => {
    if (suppressClick) { e.preventDefault(); e.stopImmediatePropagation(); }
  }, { ...options, capture: true });
  return () => { ctl.abort(); clearTimeout(clickTimer); if (frame != null) cancelAnimationFrame(frame); layer.classList.remove('dragging-cluster'); };
}
