// Стартовая страница приложения (docs/DESKTOP.md, раздел 2): серверы, сопряжение, подключение.
const { invoke } = window.__TAURI__.core;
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

(async () => {
  const info = await invoke('app_info');
  $('#version').textContent = `Приложение ${info.version}`;
  const params = new URLSearchParams(location.search);
  if (params.get('reason') === 'unauthorized') notice('Сервер отозвал это устройство — нужно сопряжение заново.', true);
  else if (params.get('reason') === 'pair') notice('Нужно сопряжение с сервером.', true);
  else if (info.secrets_warning) notice(info.secrets_warning, true);
  await render();
  const link = params.get('link');
  if (link) {
    try {
      await pairByLink(link);
    } catch (e) {
      notice(String(e), true);
    }
  }
})();
