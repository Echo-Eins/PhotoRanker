// Сервер: состояние (задания, модели, видеокарта, место, загрузки), устройства и сопряжение
// (docs/SERVER.md, разделы 9–10). Устройства и коды сопряжения — только на компьютере
// сервера; устройству в сети страница показывает состояние и «выйти».
import { ViewLifetime } from './lifetime.js';
import { api } from './api.js';
import { formatNumber } from './core.js';
import { locale, t } from './i18n.js';
import { escapeHtml, jobs, openDialog, reportError, setCrumbs, toast } from './shell.js';

const UNITS = [t('Б'), t('КБ'), t('МБ'), t('ГБ'), t('ТБ')];

const bytes = (n) => {
  if (n === null || n === undefined) return '—';
  let i = 0;
  let v = n;
  while (v >= 1024 && i < UNITS.length - 1) { v /= 1024; i += 1; }
  return `${formatNumber(v, v >= 100 || i === 0 ? 0 : 1)} ${UNITS[i]}`;
};

const duration = (s) => {
  const d = Math.floor(s / 86400);
  const h = Math.floor((s % 86400) / 3600);
  const m = Math.floor((s % 3600) / 60);
  return d ? t('{d} д {h} ч', { d, h }) : h ? t('{h} ч {m} мин', { h, m }) : t('{n} мин', { n: m });
};

/** Время сервера (UTC) — по часам этого компьютера. */
const when = (iso) => {
  if (!iso) return '—';
  const d = new Date(iso);
  return Number.isNaN(d.getTime())
    ? iso
    : d.toLocaleString(locale, { day: '2-digit', month: '2-digit', year: 'numeric', hour: '2-digit', minute: '2-digit' });
};

export async function renderServer(view, scope = new ViewLifetime()) {
  setCrumbs([{ text: t('Библиотека'), href: '#/' }, { text: t('Сервер') }]);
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
    <div class="screen-intro"><div class="eyebrow">${t('РАБОЧЕЕ ПРОСТРАНСТВО')}</div><h1>${t('Сервер и устройства')}</h1><p>${t('Состояние обработки, подключённые устройства и доступ к библиотеке.')}</p></div>
    <section class="srv-card" id="srv-status"><h2>${t('Состояние')}</h2><div class="body">…</div></section>
    ${local ? `
    <section class="srv-card" id="srv-pair">
      <h2>${t('Сопряжение')}</h2>
      <div class="body"></div>
    </section>
    <section class="srv-card" id="srv-devices"><h2>${t('Устройства')}</h2><div class="body">…</div></section>` : `
    <section class="srv-card" id="srv-me"><h2>${t('Это устройство')}</h2><div class="body"></div></section>`}`;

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
        : t('модели не установлены — на компьютере с сервером: {cmd}', { cmd: `<code>photoranker fetch-models --from ${t('КАТАЛОГ')}</code>` });
      const box = page.querySelector('#srv-status .body');
      const gpu = st.gpu.length
        ? st.gpu.map((g) => t('{name}: {used} из {total}, загрузка {load}', {
          name: escapeHtml(g.name),
          used: bytes(g.memory_used_mb == null ? null : g.memory_used_mb * 2 ** 20),
          total: bytes(g.memory_total_mb == null ? null : g.memory_total_mb * 2 ** 20),
          load: g.utilization == null ? '—' : `${g.utilization} %`,
        })).join('<br>')
        : t('нет NVIDIA или nvidia-smi');
      const failed = st.jobs.failed.slice(0, 5).map((j) => `<li><b>${escapeHtml(j.title)}</b> — ${escapeHtml(j.error ?? '')}</li>`).join('');
      const free = st.disk.free_bytes;
      const low = free - st.disk.reserve_bytes < 5 * 2 ** 30;
      box.innerHTML = `
        <dl class="facts">
          <dt>${t('Сервер')}</dt><dd>${t('{name} · версия {version} · работает {uptime}', { name: escapeHtml(info.name), version: escapeHtml(st.version), uptime: duration(st.uptime_s) })}</dd>
          <dt>${t('Сеть')}</dt><dd>${info.network.enabled ? t('включена, порт {port}', { port: info.network.port }) : t('выключена (только этот компьютер)')}</dd>
          <dt>${t('Задания')}</dt><dd>${st.jobs.running.length ? st.jobs.running.map((j) => escapeHtml(j.title)).join(', ') : t('ничего не идёт')}${st.jobs.queued ? ` · ${t('в очереди {n}', { n: st.jobs.queued })}` : ''}</dd>
          <dt>${t('Модели')}</dt><dd>${st.models.available ? t('установлены') : t('не установлены')}${st.models.warnings.length ? `<br><span class="warn">${st.models.warnings.map(escapeHtml).join('<br>')}</span>` : ''}${st.models.notes?.length ? `<br><span class="muted">${st.models.notes.map(escapeHtml).join('<br>')}</span>` : ''}</dd>
          <dt>${t('Восстановление деталей')}</dt><dd>${restoreText}</dd>
          <dt>${t('Видеокарта')}</dt><dd>${gpu}</dd>
          <dt>${t('Диск')}</dt><dd class="${low ? 'warn' : ''}">${t('свободно {free} из {total}', { free: bytes(free), total: bytes(st.disk.total_bytes) })}${st.disk.path ? ` · ${escapeHtml(st.disk.path)}` : ''}</dd>
          <dt>${t('Каталог')}</dt><dd>${bytes(st.sizes.catalog_bytes)}</dd>
          <dt>${t('Загрузки')}</dt><dd>${t('объектов {n} ({size})', { n: st.uploads.objects, size: bytes(st.sizes.objects_bytes) })}${st.sizes.parts_bytes ? ` · ${t('недогружено {size}', { size: bytes(st.sizes.parts_bytes) })}` : ''}${st.uploads.open_batches ? ` · ${t('открытых пакетов {n}', { n: st.uploads.open_batches })}` : ''}${st.uploads.unreadable ? ` · <span class="warn">${t('не читаются {n}', { n: st.uploads.unreadable })}</span>` : ''}</dd>
        </dl>
        ${failed ? `<h3>${t('Последние ошибки заданий')}</h3><ul class="errors">${failed}</ul>` : ''}
        ${local ? `<p><button type="button" class="btn" id="srv-gc">${t('Очистить хранилище')}</button> <span class="muted">— ${t('убрать загруженное, на что не ссылается ни одна съёмка, и недогруженное дольше недели')}</span></p>` : ''}`;
      box.querySelector('#srv-gc')?.addEventListener('click', async () => {
        try {
          const { job } = await api.collectGarbage();
          jobs.track(job);
          toast(t('Очистка хранилища поставлена в очередь'), 'info');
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
      ? `<p>${t('Приложение на ноутбуке или телефоне входит кодом с этого экрана. Код действует 5 минут и подходит одному устройству; QR несёт ещё адрес и отпечаток сертификата — приложение проверит, что говорит именно с этим сервером.')}</p>
         <p><button type="button" class="btn primary" id="srv-new-code">${t('Новое устройство')}</button></p>
         ${fp ? `<p class="muted">${t('Отпечаток сертификата:')} <code class="fp">${escapeHtml(fp.slice(0, 32))}…</code></p>` : ''}`
      : `<p>${t('Сервер запущен без сети: устройства не смогут подключиться. Запустите {cmd} — появится HTTPS для домашней сети и вход кодом.', { cmd: '<code>photoranker serve --network</code>' })}</p>`;
    box.querySelector('#srv-new-code')?.addEventListener('click', newCode);
  }

  async function newCode() {
    try {
      const p = await api.newPairing();
      const box = page.querySelector('#srv-pair .body');
      box.innerHTML = `
        <div class="pairing">
          <div class="qr" aria-label="${t('QR-код сопряжения')}">${p.qr_svg}</div>
          <div>
            <div class="code" aria-label="${t('Код сопряжения')}">${escapeHtml(p.code.slice(0, 3))} ${escapeHtml(p.code.slice(3))}</div>
            <p class="muted">${t('Действует ещё {left}. Отпечаток:', { left: '<b id="srv-left">5:00</b>' })}</p>
            <p><code class="fp">${escapeHtml(p.fingerprint ?? '—')}</code></p>
            <p><button type="button" class="btn" id="srv-again">${t('Другой код')}</button></p>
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
        box.innerHTML = `<p class="muted">${t('Сопряжённых устройств нет.')}</p>`;
        return;
      }
      const row = (d) => `
        <tr class="${d.revoked_at ? 'revoked' : ''}">
          <td>${escapeHtml(d.name)}</td>
          <td>${d.kind === 'app' ? t('приложение') : t('браузер')}</td>
          <td>${when(d.created_at)}</td>
          <td>${when(d.last_seen_at)}</td>
          <td>${d.revoked_at ? t('отозвано {when}', { when: when(d.revoked_at) }) : `<button type="button" class="btn danger" data-revoke="${escapeHtml(d.id)}" data-name="${escapeHtml(d.name)}">${t('Отозвать')}</button>`}</td>
        </tr>`;
      box.innerHTML = `
        <table class="devices">
          <thead><tr><th>${t('Имя')}</th><th>${t('Вид')}</th><th>${t('Сопряжено')}</th><th>${t('Последний вход')}</th><th></th></tr></thead>
          <tbody>${[...alive, ...gone].map(row).join('')}</tbody>
        </table>`;
      box.querySelectorAll('[data-revoke]').forEach((b) => b.addEventListener('click', () => revoke(b.dataset.revoke, b.dataset.name)));
    } catch (e) {
      reportError(e);
    }
  }

  function revoke(id, name) {
    openDialog(`
      <h2>${t('Отозвать «{name}»?', { name: escapeHtml(name) })}</h2>
      <p>${t('Устройство сразу потеряет доступ; снова войти можно только новым кодом сопряжения. Его загрузки и решения остаются.')}</p>
      <div class="buttons"><button class="btn" value="cancel">${t('Отмена')}</button>
        <button class="btn danger" value="ok">${t('Отозвать')}</button></div>`, async () => {
      await api.revokeDevice(id);
      toast(t('«{name}» отозвано', { name }), 'ok');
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
      ? `<p>${escapeHtml(d.name || t('Браузер'))} · ${t('вход {when}', { when: when(d.created_at) })}</p>
         <p><button type="button" class="btn" id="srv-logout">${t('Выйти')}</button></p>`
      : `<p class="muted">${t('Вход не выполнен.')}</p>`;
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
