// Выделение рамкой (Shift + перетаскивание) и лассо (Shift + Alt) — по экранным
// координатам кадров на процессоре (F0, а: 0,1 мс на 20 000), в 3D и 2D одинаково.

/** onRegion(inside, { add }) — забрать рамку себе (отбор в выборку): вернула true — выделение
 * не меняется. */
export function bindSelection(stage, overlay, model, getRenderer, onRegion = null) {
  let drag = null;
  const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
  svg.classList.add('atlas-select');
  overlay.append(svg);
  const path = document.createElementNS('http://www.w3.org/2000/svg', 'path');
  svg.append(path);

  const local = (e) => {
    const r = stage.getBoundingClientRect();
    return [e.clientX - r.left, e.clientY - r.top];
  };
  const onDown = (e) => {
    if (!e.shiftKey || e.button !== 0 || !getRenderer()) return; // нет рисовальщика (башня) — не выделяем
    if (e.target.closest('.map-controls, .atlas-minimap, .atlas-rel, .atlas-tour')) return;
    e.preventDefault();
    e.stopPropagation(); // камера не крутится, пока выделяем
    drag = { lasso: e.altKey, add: e.ctrlKey || e.metaKey, points: [local(e)] };
    stage.setPointerCapture(e.pointerId);
  };
  const onMove = (e) => {
    if (!drag) return;
    e.stopPropagation();
    drag.points.push(local(e));
    const [a] = drag.points;
    const b = drag.points[drag.points.length - 1];
    path.setAttribute('d', drag.lasso
      ? `M${drag.points.map((p) => p.join(',')).join('L')}Z`
      : `M${a[0]},${a[1]}L${b[0]},${a[1]}L${b[0]},${b[1]}L${a[0]},${b[1]}Z`);
  };
  const onUp = (e) => {
    if (!drag) return;
    e.stopPropagation();
    const renderer = getRenderer();
    if (!renderer) { onCancel(); return; }
    const proj = renderer.projectAll();
    drag.points.push(local(e)); // последний pointermove мог быть объединён браузером
    const pts = drag.points;
    const inside = [];
    if (drag.lasso && pts.length > 2) {
      for (let i = 0; i < model.n; i++) if (proj[i * 3 + 2] && pointInPolygon(proj[i * 3], proj[i * 3 + 1], pts)) inside.push(i);
    } else {
      const [a] = pts;
      const b = pts[pts.length - 1];
      const [x0, x1] = [Math.min(a[0], b[0]), Math.max(a[0], b[0])];
      const [y0, y1] = [Math.min(a[1], b[1]), Math.max(a[1], b[1])];
      for (let i = 0; i < model.n; i++) {
        if (!proj[i * 3 + 2]) continue;
        const x = proj[i * 3]; const y = proj[i * 3 + 1];
        if (x >= x0 && x <= x1 && y >= y0 && y <= y1) inside.push(i);
      }
    }
    if (!onRegion?.(inside, { add: drag.add })) model.select(inside, drag.add ? 'add' : 'replace');
    path.setAttribute('d', '');
    drag = null;
  };
  const onCancel = () => {
    drag = null;
    path.setAttribute('d', '');
  };
  stage.addEventListener('pointerdown', onDown, true);
  stage.addEventListener('pointermove', onMove, true);
  stage.addEventListener('pointerup', onUp, true);
  stage.addEventListener('pointercancel', onCancel, true);
  stage.addEventListener('lostpointercapture', onCancel);
  return () => {
    stage.removeEventListener('pointerdown', onDown, true);
    stage.removeEventListener('pointermove', onMove, true);
    stage.removeEventListener('pointerup', onUp, true);
    stage.removeEventListener('pointercancel', onCancel, true);
    stage.removeEventListener('lostpointercapture', onCancel);
    svg.remove();
  };
}

export function pointInPolygon(x, y, poly) {
  let inside = false;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const [xi, yi] = poly[i];
    const [xj, yj] = poly[j];
    if ((yi > y) !== (yj > y) && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi) inside = !inside;
  }
  return inside;
}
