// Стартовая страница приложения (docs/DESKTOP.md, разделы 2 и 14): свой сервер и компоненты
// (самостоятельная сборка), серверы, сопряжение, подключение.
const { invoke } = window.__TAURI__.core;
const { listen } = window.__TAURI__.event;
const $ = (s) => document.querySelector(s);
const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[c]);

function notice(text, bad = false) {
  const el = $('#notice');
  el.hidden = !text;
  el.textContent = text ?? '';
  el.classList.toggle('bad', bad);
}

async function connect(id) {
  try {
    notice('Подключаемся…');
    location.href = await invoke('connect', { serverId: id });
  } catch (e) {
    notice(String(e), true);
  }
}

async function forget(id, name) {
  if (!confirm(`Выйти с сервера «${name}»? Устройство будет отозвано, понадобится новое сопряжение.`)) return;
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
    const where = s.fingerprint ? `${s.url} · устройство «${s.device_name ?? ''}»` : 'этот компьютер';
    items.push(`<li><div class="grow"><div class="name">${esc(s.name)}</div><div class="meta">${esc(where)}</div></div>
      <button data-connect="${esc(s.id)}">Открыть</button>
      ${s.fingerprint ? `<button class="secondary" data-forget="${esc(s.id)}" data-name="${esc(s.name)}">Выйти</button>` : ''}</li>`);
  }
  list.innerHTML = items.join('') || '<li class="mute">Сопряжённых серверов нет. Добавьте сервер ниже — код покажет страница сервера (⚙ → Сопряжение).</li>';
  list.querySelectorAll('[data-connect]').forEach((b) => (b.onclick = () => connect(b.dataset.connect)));
  list.querySelectorAll('[data-forget]').forEach((b) => (b.onclick = () => forget(b.dataset.forget, b.dataset.name)));
  // найденные в сети — подсказкой адреса
  invoke('discover').then((found) => {
    const fresh = found.filter((f) => !seen.has(f.id));
    for (const f of fresh) {
      const li = document.createElement('li');
      li.innerHTML = `<div class="grow"><div class="name">${esc(f.name)}</div><div class="meta">найден в сети · ${esc(f.urls?.[0] ?? f.addresses.join(', '))}</div></div><button class="secondary">Сопрячь…</button>`;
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
    $('#fp-name').textContent = p.name;
    $('#fp-text').textContent = p.fingerprint_text;
    $('#pair-form [name=fp_ok]').checked = false;
    $('#fingerprint').hidden = false;
    notice('');
  } catch (e) {
    notice(String(e), true);
  }
}

async function pairWith(url, fingerprint, code, name) {
  notice('Сопряжение…');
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
      notice('Сверьте отпечаток с экраном сервера и отметьте «Совпадает»: так приложение знает, что говорит именно с вашим сервером.', true);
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
  if (!l.fingerprint) throw new Error('в ссылке нет отпечатка — сопрягите по адресу и коду');
  let last = 'в ссылке нет адресов сервера';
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

const mb = (b) => (b >= 1 << 30 ? `${(b / 2 ** 30).toFixed(1)} ГБ` : `${Math.max(1, Math.round(b / 2 ** 20))} МБ`);
let embedded = null; // состояние из embedded_status; null — сборка без своего сервера
let progress = {}; // id → последний ход установки

function renderEmbedded() {
  const phase = embedded.phase;
  const state = $('#emb-state');
  const detail = $('#emb-detail');
  state.className = 'name';
  $('#emb-open').hidden = phase.state !== 'running';
  $('#emb-restart').hidden = !['failed', 'stopped', 'running'].includes(phase.state);
  $('#emb-restart').textContent = phase.state === 'running' ? 'Перезапустить' : 'Запустить';
  detail.hidden = phase.state !== 'failed';
  if (phase.state === 'starting') {
    state.textContent = 'Сервер запускается…';
    state.classList.add('wait');
    $('#emb-meta').textContent = 'первый запуск после установки — до минуты';
  } else if (phase.state === 'running') {
    state.textContent = 'Сервер работает';
    state.classList.add('ok');
    $('#emb-meta').textContent = `${phase.url} · данные: ${embedded.data}`;
  } else if (phase.state === 'failed') {
    state.textContent = 'Сервер не запустился';
    state.classList.add('bad');
    $('#emb-meta').textContent = `журнал: ${embedded.log}`;
    detail.textContent = phase.detail;
  } else {
    state.textContent = 'Сервер остановлен';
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
      const word = inst.verified === false ? 'стоит, но не работает' : 'стоит';
      state = `<div class="state ${cls}">${word} · ${esc(inst.version)}${inst.detail ? ` · ${esc(inst.detail)}` : ''}</div>`;
    } else if (!c.recommended) {
      state = '<div class="state warn">видеокарты NVIDIA не видно — пользы от компонента не будет</div>';
    }
    const size = c.size ? ` · ${mb(c.size)}` : '';
    const install = c.source === 'file' ? 'Поставить из файла…' : `Скачать и поставить${size}`;
    const bar = p
      ? `<div class="progress"><span>${esc(p.stage)}</span>${p.total ? `<progress max="${p.total}" value="${p.done}"></progress><span>${mb(p.done)} / ${mb(p.total)}</span>` : '<progress></progress>'}<button class="secondary" data-cancel>Отменить</button></div>`
      : '';
    return `<li data-id="${esc(c.id)}"><div class="grow"><div class="name">${esc(c.title)}</div>
      <div class="meta">${esc(c.description)}</div>${state}</div>
      <div class="actions">${inst ? `<button class="secondary" data-remove ${busy ? 'disabled' : ''}>Удалить</button>` : ''}
        <button data-install ${busy || (c.source === 'download' && !c.recommended) ? 'disabled' : ''}>${inst ? 'Поставить заново' : install}</button></div>${bar}</li>`;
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
  } else if (!confirm(`Скачать «${c.title}» (${mb(c.size)}) с PyPI и поставить? Сервер перезапустится после установки.`)) {
    return;
  }
  try {
    progress[c.id] = { stage: 'подготовка', done: 0, total: 0 };
    renderComponents();
    await invoke('component_install', { id: c.id, pack });
  } catch (e) {
    delete progress[c.id];
    notice(String(e), true);
    renderComponents();
  }
}

async function removeComponent(c) {
  if (!confirm(`Удалить «${c.title}»? Сервер перезапустится.`)) return;
  try {
    notice(`Удаляем «${c.title}»…`);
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
  else notice('Сервер этого компьютера не отвечает', true);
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
  if (e.payload.ok) notice(`«${c?.title ?? e.payload.id}» поставлен${e.payload.detail ? `: ${e.payload.detail}` : ''}`);
  else notice(`«${c?.title ?? e.payload.id}»: ${e.payload.detail ?? 'не получилось'}`, true);
  await refreshEmbedded();
});

(async () => {
  const info = await invoke('app_info');
  $('#version').textContent = `Приложение ${info.version}`;
  const params = new URLSearchParams(location.search);
  if (params.get('reason') === 'unauthorized') notice('Сервер отозвал это устройство — нужно сопряжение заново.', true);
  else if (params.get('reason') === 'pair') notice('Нужно сопряжение с сервером.', true);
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
