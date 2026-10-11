// Локальный граф выбранного (PLATFORM, 6.4): соседи на 1–2 шага плоской схемой, как в
// Obsidian; щелчок по узлу — выбрать и лететь к нему.

const KIND_LABEL = {
  similar: 'похож', duplicate: 'дубликат', time: 'рядом во времени', member: 'состоит в',
  group_similar: 'похожие группы', cooccur: 'вместе на кадре', contains: 'входит в',
};

export async function showGraph(panel, model, node, hops, onPick) {
  panel.innerHTML = '<p class="muted">Соседи…</p>';
  const r = await fetch(`/api/v1/graph/neighbors?node=${encodeURIComponent(node)}&hops=${hops}&limit=60`);
  const data = await r.json();
  if (!r.ok) { panel.textContent = data.error ?? 'граф не получить'; return; }
  const nodes = data.nodes.map((n, k) => ({ ...n, k, x: Math.cos(k * 2.4) * (40 + k * 3), y: Math.sin(k * 2.4) * (40 + k * 3), vx: 0, vy: 0 }));
  const at = new Map(nodes.map((n) => [n.id, n]));
  const centre = at.get(data.center);
  if (centre) { centre.x = 0; centre.y = 0; centre.fixed = true; }
  const edges = data.edges.filter((e) => at.has(e.a) && at.has(e.b));
  // небольшая силовая раскладка: 220 шагов, детерминированно
  for (let step = 0; step < 220; step++) {
    for (const a of nodes) for (const b of nodes) {
      if (a === b) continue;
      const dx = a.x - b.x; const dy = a.y - b.y;
      const d2 = Math.max(25, dx * dx + dy * dy);
      a.vx += (dx / d2) * 220; a.vy += (dy / d2) * 220;
    }
    for (const e of edges) {
      const a = at.get(e.a); const b = at.get(e.b);
      const dx = b.x - a.x; const dy = b.y - a.y;
      const d = Math.hypot(dx, dy) || 1;
      const f = (d - 70) * 0.02;
      a.vx += (dx / d) * f; a.vy += (dy / d) * f; b.vx -= (dx / d) * f; b.vy -= (dy / d) * f;
    }
    for (const n of nodes) {
      if (n.fixed) { n.vx = 0; n.vy = 0; continue; }
      n.x += Math.max(-8, Math.min(8, n.vx)); n.y += Math.max(-8, Math.min(8, n.vy));
      n.vx *= 0.5; n.vy *= 0.5;
    }
  }
  const xs = nodes.map((n) => n.x); const ys = nodes.map((n) => n.y);
  const pad = 30;
  const [x0, x1, y0, y1] = [Math.min(...xs) - pad, Math.max(...xs) + pad, Math.min(...ys) - pad, Math.max(...ys) + pad];
  const svg = [`<svg class="atlas-graph" viewBox="${x0} ${y0} ${x1 - x0} ${y1 - y0}" role="img" aria-label="Соседи выбранного">`];
  for (const e of edges) {
    const a = at.get(e.a); const b = at.get(e.b);
    svg.push(`<line class="edge ${e.kind}" x1="${a.x}" y1="${a.y}" x2="${b.x}" y2="${b.y}"><title>${KIND_LABEL[e.kind] ?? e.kind}</title></line>`);
  }
  for (const n of nodes) {
    const isPhoto = n.type === 'photo';
    const name = isPhoto ? '' : n.name;
    svg.push(`<g class="node ${n.type} ${n.kind}${n.id === data.center ? ' centre' : ''}" data-id="${n.id}" transform="translate(${n.x},${n.y})">`);
    if (isPhoto) svg.push(`<image href="/api/v1/photos/${n.id}/preview?max=320" x="-14" y="-14" width="28" height="28" preserveAspectRatio="xMidYMid slice"/><rect x="-14" y="-14" width="28" height="28"/>`);
    else svg.push(`<circle r="${6 + Math.min(10, Math.sqrt(n.size))}"/><text y="-12">${escape(name)}</text>`);
    svg.push('</g>');
  }
  svg.push('</svg>');
  panel.innerHTML = svg.join('');
  panel.querySelectorAll('.node').forEach((el) => el.addEventListener('click', () => onPick(el.dataset.id)));
  void model;
}

function escape(s) {
  return String(s).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[c]);
}
