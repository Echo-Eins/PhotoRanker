// Стартовая страница приложения (docs/DESKTOP.md, разделы 2 и 14): свой сервер и компоненты
// (самостоятельная сборка), серверы, сопряжение, подключение.
import EN from './start-en.js';

const { invoke } = window.__TAURI__.core;
const { listen } = window.__TAURI__.event;
const $ = (s) => document.querySelector(s);
const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[c]);

// Язык — приложения (docs/I18N.md, app_info.lang): его сообщает страница сервера, до неё —
// язык ОС. Строки — по-русски, t() берёт перевод из start-en.js, без перевода — русский.
const info = await invoke('app_info');
const lang = info.lang ?? 'ru';
const dict = lang === 'en' ? EN : null;
const t = (text, params) => {
  let s = dict?.[text] ?? text;
  if (params) s = s.replace(/\{(\w+)\}/g, (m, k) => (k in params ? String(params[k]) : m));
  return s;
};
document.documentElement.lang = lang;
for (const el of document.querySelectorAll('[data-t]')) el.textContent = t(el.textContent.trim());
for (const el of document.querySelectorAll('[placeholder]')) el.placeholder = t(el.placeholder);

function notice(text, bad = false) {
  const el = $('#notice');
  el.hidden = !text;
  el.textContent = text ?? '';
  el.classList.toggle('bad', bad);
}

async function connect(id) {
  try {
    notice(t('Подключаемся…'));
    location.href = await invoke('connect', { serverId: id });
  } catch (e) {
    notice(String(e), true);
  }
}

async function forget(id, name) {
  if (!confirm(t('Выйти с сервера «{name}»? Устройство будет отозвано, понадобится новое сопряжение.', { name }))) return;
  try {
    await invoke('forget_server', { serverId: id });
    await render();
  } catch (e) {
    notice(String(e), true);
  }
}

async function render() {
  const list = $('#servers');
  const [paired, local] = await Promise.all([invoke('servers'), invoke('local_server').catch(() => null)]);
  const items = [];
  const seen = new Set();
  for (const s of local ? [local, ...paired.filter((p) => p.id !== local.id)] : paired) {
    if (seen.has(s.id)) continue;
    seen.add(s.id);
    const where = s.fingerprint ? t('{url} · устройство «{device}»', { url: s.url, device: s.device_name ?? '' }) : t('этот компьютер');
    items.push(`<li><div class="grow"><div class="name">${esc(s.name)}</div><div class="meta">${esc(where)}</div></div>
      <button data-connect="${esc(s.id)}">${t('Открыть')}</button>
      ${s.fingerprint ? `<button class="secondary" data-forget="${esc(s.id)}" data-name="${esc(s.name)}">${t('Выйти')}</button>` : ''}</li>`);
  }
  list.innerHTML = items.join('') || `<li class="mute">${t('Сопряжённых серверов нет. Добавьте сервер ниже — код покажет страница сервера (⚙ → Сопряжение).')}</li>`;
  list.querySelectorAll('[data-connect]').forEach((b) => (b.onclick = () => connect(b.dataset.connect)));
  list.querySelectorAll('[data-forget]').forEach((b) => (b.onclick = () => forget(b.dataset.forget, b.dataset.name)));
  // найденные в сети — подсказкой адреса
  invoke('discover').then((found) => {
    const fresh = found.filter((f) => !seen.has(f.id));
    for (const f of fresh) {
      const li = document.createElement('li');
      const address = f.urls?.[0] ?? f.addresses.join(', ');
      li.innerHTML = `<div class="grow"><div class="name">${esc(f.name)}</div><div class="meta">${esc(t('найден в сети · {address}', { address }))}</div></div><button class="secondary">${t('Сопрячь…')}</button>`;
      li.querySelector('button').onclick = () => {
        const url = f.addresses.find((a) => !a.includes(':')) ?? f.addresses[0];
        $('#pair-form [name=url]').value = `${url}:${f.port}`;
        probe();
        $('#pair-form [name=code]').focus();
      };
      list.append(li);
    }
  }).catch(() => {});
}

let probed = null;
async function probe() {
  const url = $('#pair-form [name=url]').value;
  probed = null;
  $('#fingerprint').hidden = true;
  try {
    const p = await invoke('probe', { url });
    probed = { url, ...p };
    $('#fp-intro').innerHTML = t('Сервер «{name}». Сверьте отпечаток с экраном сервера (⚙ → Сопряжение):', { name: `<b>${esc(p.name)}</b>` });
    $('#fp-text').textContent = p.fingerprint_text;
    $('#pair-form [name=fp_ok]').checked = false;
    $('#fingerprint').hidden = false;
    notice('');
  } catch (e) {
    notice(String(e), true);
  }
}

async function pairWith(url, fingerprint, code, name) {
  notice(t('Сопряжение…'));
  const server = await invoke('pair_server', { url, fingerprint, code, name: name ?? '' });
  notice('');
  await connect(server.id);
}

$('#probe').onclick = probe;
$('#pair-form').onsubmit = async (e) => {
  e.preventDefault();
  const f = new FormData(e.target);
  try {
    if (!probed || probed.url !== f.get('url')) await probe();
    if (!probed) return;
    if (!f.get('fp_ok')) {
      notice(t('Сверьте отпечаток с экраном сервера и отметьте «Совпадает»: так приложение знает, что говорит именно с вашим сервером.'), true);
      return;
    }
    await pairWith(probed.url, probed.fingerprint, f.get('code'), f.get('name'));
  } catch (err) {
    notice(String(err), true);
  }
};

async function pairByLink(link) {
  const l = await invoke('parse_pair_link', { link });
  const urls = l.port ? l.hosts.map((h) => (h.includes(':') ? `https://[${h}]:${l.port}` : `https://${h}:${l.port}`)) : [];
  if (!l.fingerprint) throw new Error(t('в ссылке нет отпечатка — сопрягите по адресу и коду'));
  let last = t('в ссылке нет адресов сервера');
  for (const url of urls) {
    try {
      return await pairWith(url, l.fingerprint, l.code, '');
    } catch (e) {
      last = String(e);
    }
  }
  throw new Error(last);
}

$('#link-form').onsubmit = async (e) => {
  e.preventDefault();
  try {
    await pairByLink(new FormData(e.target).get('link'));
  } catch (err) {
    notice(String(err), true);
  }
};

// ---- свой сервер (самостоятельная сборка, раздел 14) ----

const mb = (b) => (b >= 1 << 30 ? `${(b / 2 ** 30).toFixed(1)} ${t('ГБ')}` : `${Math.max(1, Math.round(b / 2 ** 20))} ${t('МБ')}`);
let embedded = null; // состояние из embedded_status; null — сборка без своего сервера
let progress = {}; // id → последний ход установки

function renderEmbedded() {
  const phase = embedded.phase;
  const state = $('#emb-state');
  const detail = $('#emb-detail');
  state.className = 'name';
  $('#emb-open').hidden = phase.state !== 'running';
  $('#emb-restart').hidden = !['failed', 'stopped', 'running'].includes(phase.state);
  $('#emb-restart').textContent = phase.state === 'running' ? t('Перезапустить') : t('Запустить');
  detail.hidden = phase.state !== 'failed';
  if (phase.state === 'starting') {
    state.textContent = t('Сервер запускается…');
    state.classList.add('wait');
    $('#emb-meta').textContent = t('первый запуск после установки — до минуты');
  } else if (phase.state === 'running') {
    state.textContent = t('Сервер работает');
    state.classList.add('ok');
    $('#emb-meta').textContent = t('{url} · данные: {data}', { url: phase.url, data: embedded.data });
  } else if (phase.state === 'failed') {
    state.textContent = t('Сервер не запустился');
    state.classList.add('bad');
    $('#emb-meta').textContent = t('журнал: {log}', { log: embedded.log });
    detail.textContent = phase.detail;
  } else {
    state.textContent = t('Сервер остановлен');
    $('#emb-meta').textContent = '';
  }
}

function renderComponents() {
  const list = $('#component-list');
  list.innerHTML = embedded.components.map((c) => {
    const p = progress[c.id];
    const busy = Boolean(p) || embedded.installing;
    const inst = c.installed;
    let state = '';
    if (inst) {
      const cls = inst.verified === false ? 'bad' : inst.verified ? 'ok' : 'warn';
      const word = inst.verified === false ? t('стоит, но не работает') : t('стоит');
      state = `<div class="state ${cls}">${word} · ${esc(inst.version)}${inst.detail ? ` · ${esc(inst.detail)}` : ''}</div>`;
    } else if (!c.recommended) {
      state = `<div class="state warn">${t('видеокарты NVIDIA не видно — пользы от компонента не будет')}</div>`;
    }
    const size = c.size ? ` · ${mb(c.size)}` : '';
    const install = c.source === 'file' ? t('Поставить из файла…') : `${t('Скачать и поставить')}${size}`;
    const bar = p
      ? `<div class="progress"><span>${esc(p.stage)}</span>${p.total ? `<progress max="${p.total}" value="${p.done}"></progress><span>${mb(p.done)} / ${mb(p.total)}</span>` : '<progress></progress>'}<button class="secondary" data-cancel>${t('Отменить')}</button></div>`
      : '';
    return `<li data-id="${esc(c.id)}"><div class="grow"><div class="name">${esc(c.title)}</div>
      <div class="meta">${esc(c.description)}</div>${state}</div>
      <div class="actions">${inst ? `<button class="secondary" data-remove ${busy ? 'disabled' : ''}>${t('Удалить')}</button>` : ''}
        <button data-install ${busy || (c.source === 'download' && !c.recommended) ? 'disabled' : ''}>${inst ? t('Поставить заново') : install}</button></div>${bar}</li>`;
  }).join('');
  list.querySelectorAll('li').forEach((li) => {
    const c = embedded.components.find((x) => x.id === li.dataset.id);
    const btn = (s) => li.querySelector(s);
    if (btn('[data-install]')) btn('[data-install]').onclick = () => installComponent(c);
    if (btn('[data-remove]')) btn('[data-remove]').onclick = () => removeComponent(c);
    if (btn('[data-cancel]')) btn('[data-cancel]').onclick = () => invoke('component_cancel');
  });
}

async function refreshEmbedded() {
  embedded = await invoke('embedded_status');
  if (!embedded) return;
  $('#this-pc').hidden = false;
  $('#components').hidden = false;
  renderEmbedded();
  renderComponents();
}

async function installComponent(c) {
  let pack = null;
  if (c.source === 'file') {
    pack = await invoke('pick_component_pack');
    if (!pack) return;
  } else if (!confirm(t('Скачать «{title}» ({size}) с PyPI и поставить? Сервер перезапустится после установки.', { title: c.title, size: mb(c.size) }))) {
    return;
  }
  try {
    progress[c.id] = { stage: t('подготовка'), done: 0, total: 0 };
    renderComponents();
    await invoke('component_install', { id: c.id, pack });
  } catch (e) {
    delete progress[c.id];
    notice(String(e), true);
    renderComponents();
  }
}

async function removeComponent(c) {
  if (!confirm(t('Удалить «{title}»? Сервер перезапустится.', { title: c.title }))) return;
  try {
    notice(t('Удаляем «{title}»…', { title: c.title }));
    await invoke('component_remove', { id: c.id });
    notice('');
  } catch (e) {
    notice(String(e), true);
  }
  await refreshEmbedded();
}

/** Вход в свой сервер без лишнего шага: при запуске приложения, если других серверов нет. */
async function autoEnter() {
  if (sessionStorage.getItem('entered') || location.hash === '#components' || location.search) return;
  if (embedded?.phase.state !== 'running') return;
  const paired = await invoke('servers');
  if (paired.some((s) => s.fingerprint)) return; // есть сопряжённые — выбирает человек
  const local = await invoke('local_server').catch(() => null);
  if (!local) return;
  sessionStorage.setItem('entered', '1');
  await connect(local.id);
}

$('#emb-open').onclick = async () => {
  const local = await invoke('local_server').catch(() => null);
  if (local) await connect(local.id);
  else notice(t('Сервер этого компьютера не отвечает'), true);
};
$('#emb-restart').onclick = async () => {
  try {
    await invoke('embedded_restart');
  } catch (e) {
    notice(String(e), true);
  }
};

listen('embedded', async (e) => {
  if (!embedded) return;
  embedded.phase = e.payload;
  renderEmbedded();
  if (e.payload.state === 'running') {
    await render();
    await autoEnter();
  }
});
listen('component-progress', (e) => {
  progress[e.payload.id] = e.payload;
  if (embedded) renderComponents();
});
listen('component-done', async (e) => {
  delete progress[e.payload.id];
  const c = embedded?.components.find((x) => x.id === e.payload.id);
  const title = c?.title ?? e.payload.id;
  if (e.payload.ok) notice(`${t('«{title}» поставлен', { title })}${e.payload.detail ? `: ${e.payload.detail}` : ''}`);
  else notice(t('«{title}»: {detail}', { title, detail: e.payload.detail ?? t('не получилось') }), true);
  await refreshEmbedded();
});

(async () => {
  $('#version').textContent = t('Приложение {version}', { version: info.version });
  const params = new URLSearchParams(location.search);
  if (params.get('reason') === 'unauthorized') notice(t('Сервер отозвал это устройство — нужно сопряжение заново.'), true);
  else if (params.get('reason') === 'pair') notice(t('Нужно сопряжение с сервером.'), true);
  else if (info.secrets_warning) notice(info.secrets_warning, true);
  await refreshEmbedded();
  if (location.hash === '#components') $('#components').scrollIntoView();
  await render();
  await autoEnter();
  const link = params.get('link');
  if (link) {
    try {
      await pairByLink(link);
    } catch (e) {
      notice(String(e), true);
    }
  }
})();
