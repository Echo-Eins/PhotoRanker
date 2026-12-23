import { icon } from './icons.js';
import { t } from './i18n.js';
import { prefs } from './shell.js';

export function presentationEnabled() {
  return ['photo', 'compare', 'review', 'atlas'].includes(document.body.dataset.screen);
}

// У браузера и окон WebView разные права на Fullscreen API. Режим внутри окна доступен всегда.
export function setPresentation(on, clean = false) {
  const full = on && presentationEnabled();
  document.body.classList.toggle('focus-mode', on);
  document.body.classList.toggle('immersive', full);
  document.body.classList.toggle('lights-out', full && clean);
  document.body.classList.remove('idle-controls');
  document.querySelector('#focus-mode').setAttribute('aria-pressed', String(on));
  if (full && !document.fullscreenElement && document.fullscreenEnabled && navigator.userActivation?.isActive) {
    document.documentElement.requestFullscreen().catch(() => {});
  }
  if (!on && document.fullscreenElement === document.documentElement) document.exitFullscreen().catch(() => {});
  window.dispatchEvent(new Event('presentationchange'));
}

export function presentationControls() {
  const b = document.createElement('button');
  b.type = 'button';
  b.className = 'icon-btn leave-presentation';
  b.title = t('Выйти из просмотра (Esc)');
  b.setAttribute('aria-label', b.title);
  b.innerHTML = icon('close');
  b.onclick = () => setPresentation(false);
  document.body.append(b);
  let idle;
  function reveal() {
    clearTimeout(idle);
    document.body.classList.remove('idle-controls');
    if (!document.body.classList.contains('immersive')) return;
    idle = setTimeout(() => document.body.classList.add('idle-controls'), 1900);
  }
  document.addEventListener('pointermove', () => {
    if (document.body.classList.contains('immersive')) reveal();
  });
  document.addEventListener('pointerdown', e => {
    if (e.pointerType === 'touch' && document.body.classList.contains('lights-out')) setPresentation(false);
    else reveal();
  });
  document.addEventListener('fullscreenchange', () => {
    if (!document.fullscreenElement && document.body.classList.contains('immersive')) setPresentation(false);
  });
  window.addEventListener('presentationchange', reveal);
  window.addEventListener('keydown', e => {
    if (e.target instanceof Element && e.target.closest('input,textarea,select,dialog,.welcome,[contenteditable=true]') || e.ctrlKey || e.metaKey || e.altKey || !presentationEnabled()) return;
    if (e.code === 'Escape' && document.body.classList.contains('immersive')) {
      e.preventDefault();
      setPresentation(false);
    } else if (e.code === 'KeyL' && !e.repeat && !document.querySelector('.atlas-tour:not([hidden])')) {
      e.preventDefault();
      setPresentation(!document.body.classList.contains('lights-out'), true);
    }
  }, true);
}

export function filmControls(film, signal) {
  const host = film.parentElement;
  const toggle = document.createElement('button');
  toggle.type = 'button';
  toggle.className = 'icon-btn film-toggle';
  toggle.innerHTML = icon('film');
  toggle.title = t('Лента кадров (D)');
  toggle.setAttribute('aria-label', toggle.title);
  const handle = document.createElement('div');
  handle.className = 'film-handle';
  handle.tabIndex = 0;
  handle.setAttribute('role', 'separator');
  handle.setAttribute('aria-orientation', 'horizontal');
  handle.setAttribute('aria-label', t('Высота ленты'));
  handle.setAttribute('aria-valuemin', '54');
  handle.setAttribute('aria-valuemax', '190');
  film.before(handle);
  function paint() {
    const height = Math.max(54, Math.min(190, Number(prefs.get('filmHeight')) || 90));
    host.style.setProperty('--film-height', `${height}px`);
    handle.setAttribute('aria-valuenow', String(height));
    const hidden = Boolean(prefs.get('filmHidden'));
    handle.hidden = film.hidden = hidden;
    toggle.setAttribute('aria-pressed', String(!hidden));
    film.querySelector('.current')?.scrollIntoView({ block: 'nearest', inline: 'nearest' });
  }
  toggle.onclick = () => { prefs.set('filmHidden', !film.hidden); paint(); };
  paint();
  let grab = null;
  handle.onpointerdown = e => {
    if (e.button !== 0) return;
    handle.setPointerCapture(e.pointerId);
    grab = { y: e.clientY, height: film.offsetHeight };
  };
  handle.onpointermove = e => {
    if (!grab) return;
    host.style.setProperty('--film-height', `${Math.max(54, Math.min(190, grab.height + grab.y - e.clientY))}px`);
  };
  handle.onlostpointercapture = () => {
    grab = null;
    prefs.set('filmHeight', film.offsetHeight);
    paint();
  };
  handle.onkeydown = e => {
    if (!['ArrowUp', 'ArrowDown'].includes(e.key)) return;
    e.preventDefault();
    prefs.set('filmHeight', film.offsetHeight + (e.key === 'ArrowUp' ? 12 : -12));
    paint();
  };
  window.addEventListener('keydown', e => {
    if (e.code !== 'KeyD' || e.repeat || e.altKey || e.ctrlKey || e.metaKey || e.target instanceof Element && e.target.closest('input,textarea,select,dialog')) return;
    e.preventDefault();
    toggle.click();
  }, { signal });
  return toggle;
}

// Удержание V не меняет сохранённые настройки диагностики. Потеря фокуса тоже отпускает V.
export function layerPreview(draw, signal, panel = null) {
  let held = false;
  let hover = '';
  const restore = () => {
    if (held || hover) { held = false; hover = ''; draw(); }
  };
  window.addEventListener('keydown', e => {
    if (e.code !== 'KeyV' || e.repeat || e.altKey || e.ctrlKey || e.metaKey || e.target instanceof Element && e.target.closest('input,textarea,select,dialog')) return;
    e.preventDefault();
    held = true;
    draw();
  }, { signal });
  window.addEventListener('keyup', e => { if (e.code === 'KeyV') restore(); }, { signal });
  window.addEventListener('blur', restore, { signal });
  if (panel) {
    panel.addEventListener('pointerover', e => {
      const row = e.target instanceof Element && e.target.closest('[data-diagnostic]');
      const key = row?.dataset.diagnostic ?? '';
      if (hover !== key) { hover = key; draw(); }
    }, { signal });
    panel.addEventListener('pointerleave', restore, { signal });
  }
  return () => {
    if (held) return { targets: true, faces: true, objects: true, pose: true, heat: true };
    const layers = prefs.get('layers');
    return hover ? { ...layers, [hover]: true } : layers;
  };
}
