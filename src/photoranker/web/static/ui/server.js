// Сервер: состояние (задания, модели, видеокарта, место, загрузки), устройства и сопряжение
// (docs/SERVER.md, разделы 9–10). Устройства и коды сопряжения — только на компьютере
// сервера; устройству в сети страница показывает состояние и «выйти».
import { ViewLifetime } from './lifetime.js';
import { api } from './api.js';
import { escapeHtml, jobs, openDialog, reportError, setCrumbs, toast } from './shell.js';

const bytes = (n) => {
  if (n === null || n === undefined) return '—';
  const units = ['Б', 'КБ', 'МБ', 'ГБ', 'ТБ'];
  let i = 0;
  let v = n;
  while (v >= 1024 && i < units.length - 1) { v /= 1024; i += 1; }
  return `${v.toFixed(v >= 100 || i === 0 ? 0 : 1).replace('.', ',')} ${units[i]}`;
};

const duration = (s) => {
  const d = Math.floor(s / 86400);
  const h = Math.floor((s % 86400) / 3600);
  const m = Math.floor((s % 3600) / 60);
  return d ? `${d} д ${h} ч` : h ? `${h} ч ${m} мин` : `${m} мин`;
};

/** Время сервера (UTC) — по часам этого компьютера. */
const when = (iso) => {
  if (!iso) return '—';
  const d = new Date(iso);
  return Number.isNaN(d.getTime())
    ? iso
    : d.toLocaleString('ru-RU', { day: '2-digit', month: '2-digit', year: 'numeric', hour: '2-digit', minute: '2-digit' });
};

export async function renderServer(view, scope = new ViewLifetime()) {
  setCrumbs([{ text: 'Библиотека', href: '#/' }, { text: 'Сервер' }]);
  const scroll = document.createElement('div');
  scroll.className = 'scroll';
  const page = document.createElement('div');
  page.className = 'server-page';
  scroll.append(page);
  view.append(scroll);

  const [info, me] = await Promise.all([api.server(), api.me()]);
  scope.check();
  const local = Boolean(me.local);
  page.innerHTML = `
    <div class="screen-intro"><div class="eyebrow">РАБОЧЕЕ ПРОСТРАНСТВО</div><h1>Сервер и устройства</h1><p>Состояние обработки, подключённые устройства и доступ к библиотеке.</p></div>
    <section class="srv-card" id="srv-status"><h2>Состояние</h2><div class="body">…</div></section>
    ${local ? `
    <section class="srv-card" id="srv-pair">
      <h2>Сопряжение</h2>
      <div class="body"></div>
    </section>
    <section class="srv-card" id="srv-devices"><h2>Устройства</h2><div class="body">…</div></section>` : `
    <section class="srv-card" id="srv-me"><h2>Это устройство</h2><div class="body"></div></section>`}`;

  let destroyed = false;
  let pairingTimer = null;

  // ---- состояние ----
  async function refreshStatus() {
    try {
      const [st, restore] = await Promise.all([
        api.status(),
        fetch('/api/v1/restore').then((r) => (r.ok ? r.json() : null)).catch(() => null),
      ]);
      if (destroyed) return;
      const modes = (restore?.modes ?? []).filter((m) => m.available).map((m) => escapeHtml(m.title));
      const restoreText = modes.length ? modes.join(', ')
        : 'модели не установлены — на компьютере с сервером: <code>photoranker fetch-models --from КАТАЛОГ</code>';
      const box = page.querySelector('#srv-status .body');
      const gpu = st.gpu.length
        ? st.gpu.map((g) => `${escapeHtml(g.name)}: ${bytes(g.memory_used_mb == null ? null : g.memory_used_mb * 2 ** 20)} из ${bytes(g.memory_total_mb == null ? null : g.memory_total_mb * 2 ** 20)}, загрузка ${g.utilization == null ? '—' : `${g.utilization} %`}`).join('<br>')
        : 'нет NVIDIA или nvidia-smi';
      const failed = st.jobs.failed.slice(0, 5).map((j) => `<li><b>${escapeHtml(j.title)}</b> — ${escapeHtml(j.error ?? '')}</li>`).join('');
      const free = st.disk.free_bytes;
      const low = free - st.disk.reserve_bytes < 5 * 2 ** 30;
      box.innerHTML = `
        <dl class="facts">
          <dt>Сервер</dt><dd>${escapeHtml(info.name)} · версия ${escapeHtml(st.version)} · работает ${duration(st.uptime_s)}</dd>
          <dt>Сеть</dt><dd>${info.network.enabled ? `включена, порт ${info.network.port}` : 'выключена (только этот компьютер)'}</dd>
          <dt>Задания</dt><dd>${st.jobs.running.length ? st.jobs.running.map((j) => escapeHtml(j.title)).join(', ') : 'ничего не идёт'}${st.jobs.queued ? ` · в очереди ${st.jobs.queued}` : ''}</dd>
          <dt>Модели</dt><dd>${st.models.available ? 'установлены' : 'не установлены'}${st.models.warnings.length ? `<br><span class="warn">${st.models.warnings.map(escapeHtml).join('<br>')}</span>` : ''}${st.models.notes?.length ? `<br><span class="muted">${st.models.notes.map(escapeHtml).join('<br>')}</span>` : ''}</dd>
          <dt>Восстановление деталей</dt><dd>${restoreText}</dd>
          <dt>Видеокарта</dt><dd>${gpu}</dd>
          <dt>Диск</dt><dd class="${low ? 'warn' : ''}">свободно ${bytes(free)} из ${bytes(st.disk.total_bytes)}${st.disk.path ? ` · ${escapeHtml(st.disk.path)}` : ''}</dd>
          <dt>Каталог</dt><dd>${bytes(st.sizes.catalog_bytes)}</dd>
          <dt>Загрузки</dt><dd>объектов ${st.uploads.objects} (${bytes(st.sizes.objects_bytes)})${st.sizes.parts_bytes ? ` · недогружено ${bytes(st.sizes.parts_bytes)}` : ''}${st.uploads.open_batches ? ` · открытых пакетов ${st.uploads.open_batches}` : ''}${st.uploads.unreadable ? ` · <span class="warn">не читаются ${st.uploads.unreadable}</span>` : ''}</dd>
        </dl>
        ${failed ? `<h3>Последние ошибки заданий</h3><ul class="errors">${failed}</ul>` : ''}
        ${local ? '<p><button type="button" class="btn" id="srv-gc">Очистить хранилище</button> <span class="muted">— убрать загруженное, на что не ссылается ни одна съёмка, и недогруженное дольше недели</span></p>' : ''}`;
      box.querySelector('#srv-gc')?.addEventListener('click', async () => {
        try {
          const { job } = await api.collectGarbage();
          jobs.track(job);
          toast('Очистка хранилища поставлена в очередь', 'info');
        } catch (e) {
          reportError(e);
        }
      });
    } catch (e) {
      reportError(e);
    }
  }

  // ---- сопряжение ----
  function renderPairIntro() {
    const box = page.querySelector('#srv-pair .body');
    if (!box) return;
    const fp = info.network.fingerprint;
    box.innerHTML = info.network.enabled
      ? `<p>Приложение на ноутбуке или телефоне входит кодом с этого экрана. Код действует
           5 минут и подходит одному устройству; QR несёт ещё адрес и отпечаток сертификата —
           приложение проверит, что говорит именно с этим сервером.</p>
         <p><button type="button" class="btn primary" id="srv-new-code">Новое устройство</button></p>
         ${fp ? `<p class="muted">Отпечаток сертификата: <code class="fp">${escapeHtml(fp.slice(0, 32))}…</code></p>` : ''}`
      : `<p>Сервер запущен без сети: устройства не смогут подключиться. Запустите
           <code>photoranker serve --network</code> — появится HTTPS для домашней сети и вход
           кодом.</p>`;
    box.querySelector('#srv-new-code')?.addEventListener('click', newCode);
  }

  async function newCode() {
    try {
      const p = await api.newPairing();
      const box = page.querySelector('#srv-pair .body');
      box.innerHTML = `
        <div class="pairing">
          <div class="qr" aria-label="QR-код сопряжения">${p.qr_svg}</div>
          <div>
            <div class="code" aria-label="Код сопряжения">${escapeHtml(p.code.slice(0, 3))} ${escapeHtml(p.code.slice(3))}</div>
            <p class="muted">Действует ещё <b id="srv-left">5:00</b>. Отпечаток:</p>
            <p><code class="fp">${escapeHtml(p.fingerprint ?? '—')}</code></p>
            <p><button type="button" class="btn" id="srv-again">Другой код</button></p>
          </div>
        </div>`;
      box.querySelector('#srv-again').addEventListener('click', newCode);
      clearInterval(pairingTimer);
      const until = Date.parse(p.expires_at);
      const tick = () => {
        const left = Math.max(0, Math.round((until - Date.now()) / 1000));
        const el = page.querySelector('#srv-left');
        if (el) el.textContent = `${Math.floor(left / 60)}:${String(left % 60).padStart(2, '0')}`;
        if (!left) {
          clearInterval(pairingTimer);
          renderPairIntro();
        }
      };
      tick();
      pairingTimer = setInterval(tick, 1000);
    } catch (e) {
      reportError(e);
    }
  }

  // ---- устройства ----
  async function refreshDevices() {
    const box = page.querySelector('#srv-devices .body');
    if (!box) return;
    try {
      const { devices } = await api.devices();
      if (destroyed) return;
      const alive = devices.filter((d) => !d.revoked_at);
      const gone = devices.filter((d) => d.revoked_at);
      if (!devices.length) {
        box.innerHTML = '<p class="muted">Сопряжённых устройств нет.</p>';
        return;
      }
      const row = (d) => `
        <tr class="${d.revoked_at ? 'revoked' : ''}">
          <td>${escapeHtml(d.name)}</td>
          <td>${d.kind === 'app' ? 'приложение' : 'браузер'}</td>
          <td>${when(d.created_at)}</td>
          <td>${when(d.last_seen_at)}</td>
          <td>${d.revoked_at ? `отозвано ${when(d.revoked_at)}` : `<button type="button" class="btn danger" data-revoke="${escapeHtml(d.id)}" data-name="${escapeHtml(d.name)}">Отозвать</button>`}</td>
        </tr>`;
      box.innerHTML = `
        <table class="devices">
          <thead><tr><th>Имя</th><th>Вид</th><th>Сопряжено</th><th>Последний вход</th><th></th></tr></thead>
          <tbody>${[...alive, ...gone].map(row).join('')}</tbody>
        </table>`;
      box.querySelectorAll('[data-revoke]').forEach((b) => b.addEventListener('click', () => revoke(b.dataset.revoke, b.dataset.name)));
    } catch (e) {
      reportError(e);
    }
  }

  function revoke(id, name) {
    openDialog(`
      <h2>Отозвать «${escapeHtml(name)}»?</h2>
      <p>Устройство сразу потеряет доступ; снова войти можно только новым кодом сопряжения.
        Его загрузки и решения остаются.</p>
      <div class="buttons"><button class="btn" value="cancel">Отмена</button>
        <button class="btn danger" value="ok">Отозвать</button></div>`, async () => {
      await api.revokeDevice(id);
      toast(`«${name}» отозвано`, 'ok');
      refreshDevices();
      return true;
    });
  }

  // ---- это устройство (из сети) ----
  function renderMe() {
    const box = page.querySelector('#srv-me .body');
    if (!box) return;
    const d = me.device;
    box.innerHTML = d
      ? `<p>${escapeHtml(d.name || 'Браузер')} · вход ${when(d.created_at)}</p>
         <p><button type="button" class="btn" id="srv-logout">Выйти</button></p>`
      : '<p class="muted">Вход не выполнен.</p>';
    box.querySelector('#srv-logout')?.addEventListener('click', async () => {
      try {
        await api.revokeDevice(d.id);
      } finally {
        location.href = '/pair';
      }
    });
  }

  refreshStatus();
  if (local) {
    renderPairIntro();
    refreshDevices();
  } else {
    renderMe();
  }
  const timer = setInterval(() => {
    if (document.visibilityState === 'visible') refreshStatus();
  }, 5000);
  scope.own(() => {
      destroyed = true;
      clearInterval(timer);
      clearInterval(pairingTimer);
  });
  return {
    destroy: () => scope.dispose(),
    onKey() {},
  };
}
