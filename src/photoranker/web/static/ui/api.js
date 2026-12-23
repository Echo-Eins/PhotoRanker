// Запросы к серверу (API v1, docs/SERVER.md). Изменяющие — с заголовком X-PhotoRanker: без
// него сервер их не примет (защита от запросов чужих страниц в том же браузере). Браузер в
// сети без входа получает 401 — тогда страница входа по коду сопряжения.
import { t } from './i18n.js';

export class ApiError extends Error {
  constructor(status, message, cause) {
    super(message, { cause });
    this.status = status;
  }
}

async function request(method, url, body) {
  const init = { method, headers: {}, signal: AbortSignal.timeout(60000) };
  if (method !== 'GET') init.headers['X-PhotoRanker'] = '1';
  if (body !== undefined) {
    init.headers['Content-Type'] = 'application/json';
    init.body = JSON.stringify(body);
  }
  let response;
  try {
    response = await fetch(url, init);
  } catch (error) {
    throw new ApiError(0, t('сервер не отвечает — он запущен? (photoranker serve)'), error);
  }
  if (response.status === 401) {
    location.href = '/pair';
    throw new ApiError(401, t('нужен вход: код сопряжения с экрана сервера'));
  }
  const text = await response.text();
  let data = null;
  try {
    data = text ? JSON.parse(text) : null;
  } catch {
    if (response.ok) throw new ApiError(502, t('сервер вернул повреждённый ответ; обновите страницу'));
  }
  if (!response.ok) {
    const detail = data?.error ?? (Array.isArray(data?.detail) ? data.detail.map((d) => d.msg).join('; ') : data?.detail);
    throw new ApiError(response.status, detail || text || t('ошибка {status}', { status: response.status }));
  }
  return data;
}

const enc = encodeURIComponent;

export const api = {
  env: () => request('GET', '/api/v1/env'),
  shoots: () => request('GET', '/api/v1/shoots'),
  demo: () => request('POST', '/api/v1/demo', {}),
  libraryChange: (id, fields) => request('PUT', `/api/v1/shoots/${enc(id)}/library`, fields),
  addShoot: (path, name, analyze = false) => request('POST', '/api/v1/shoots', { path, name: name || null, analyze }),
  /** Папки компьютера сервера (только с него самого): выбор папки импорта и экспорта. */
  folders: (path = '') => request('GET', `/api/v1/folders?path=${enc(path)}`),
  revealFolder: (path) => request('POST', '/api/v1/folders/reveal', { path }),
  photos: (shoot, warm = false) => request('GET', `/api/v1/shoots/${enc(shoot)}/photos?warm=${warm}`),
  photo: (shoot, photoId) => request('GET', `/api/v1/shoots/${enc(shoot)}/photos/${enc(photoId)}`),
  /** items: [{photo_id, choice?, rating?, color?}] — чего нет, то не меняется. */
  decide: (shoot, items) => request('PUT', `/api/v1/shoots/${enc(shoot)}/decisions`, { items }),
  readDecisions: (items) => request('POST', '/api/v1/decisions/read', { items }),
  decideMany: (items) => request('PUT', '/api/v1/decisions', { items }),
  /** Несогласия с оценкой системы: prefer — photo_id лучше other_id, not_reject — не брак. */
  feedback: (shoot) => request('GET', `/api/v1/shoots/${enc(shoot)}/feedback`),
  addFeedback: (shoot, kind, photoId, otherId = null) =>
    request('POST', `/api/v1/shoots/${enc(shoot)}/feedback`, { kind, photo_id: photoId, other_id: otherId }),
  removeFeedback: (shoot, id) => request('DELETE', `/api/v1/shoots/${enc(shoot)}/feedback/${id}`),
  refine: (shoot, force = false) => request('POST', `/api/v1/shoots/${enc(shoot)}/refine`, { force }),
  analyze: (shoot, force = false) => request('POST', `/api/v1/shoots/${enc(shoot)}/analyze`, { force }),
  // серии — группы съёмки: правка (разделить, объединить) пересчитывает серии и выбор лучшего
  seriesGroups: (shoot) => request('GET', `/api/v1/groups?shoot_id=${enc(shoot)}&kind=series`),
  splitGroup: (group, photos) => request('POST', `/api/v1/groups/${enc(group)}/split`, { photos }),
  mergeGroup: (group, into) => request('POST', `/api/v1/groups/${enc(group)}/merge`, { into }),
  undoEdit: (id) => request('DELETE', `/api/v1/edits/${id}`),
  /** Выборка из Атласа (съёмка → кадры): план — что выйдет; копия — заданием. */
  exportSets: () => request('GET', '/api/v1/export/sets'),
  exportSet: (id) => request('GET', `/api/v1/export/sets/${enc(id)}`),
  saveExportSet: (name, photos) => request('POST', '/api/v1/export/sets', { name, photos }),
  exportHistory: (offset) => request('GET', `/api/v1/export/history?offset=${offset}`),
  exportFiles: (id, offset = 0) => request('GET', `/api/v1/jobs/${enc(id)}/files?offset=${offset}`),
  retryExport: (id) => request('POST', `/api/v1/jobs/${enc(id)}/retry`),
  relocate: (id, path) => request('POST', `/api/v1/shoots/${enc(id)}/relocate`, { path }),
  unavailable: (id, offset) => request('GET', `/api/v1/shoots/${enc(id)}/unavailable?offset=${offset}`),
  exportPlan: (photos, flat = false) => request('POST', '/api/v1/export/plan', { photos, flat }),
  exportPhotos: (photos, folder, flat = false) => request('POST', '/api/v1/export', { photos, folder, flat }),
  /** Журнал решений (режим разработчика): ход выбора кадра и хроника съёмки. */
  trace: (shoot, photoId) => request('GET', `/api/v1/shoots/${enc(shoot)}/photos/${enc(photoId)}/trace`),
  journal: (shoot, limit = 300) => request('GET', `/api/v1/shoots/${enc(shoot)}/journal?limit=${limit}`),
  jobs: () => request('GET', '/api/v1/jobs'),
  server: () => request('GET', '/api/v1/server'),
  status: () => request('GET', '/api/v1/status'),
  devices: () => request('GET', '/api/v1/devices'),
  me: () => request('GET', '/api/v1/devices/me'),
  revokeDevice: (id) => request('DELETE', `/api/v1/devices/${enc(id)}`),
  newPairing: () => request('POST', '/api/v1/pairings'),
  collectGarbage: () => request('POST', '/api/v1/gc'),
  cancelJob: (id) => request('POST', `/api/v1/jobs/${id}/cancel`),
  previewUrl: (photoId, max) => `/api/v1/photos/${photoId}/preview?max=${max}`,
  /** Подготовить превью кадров фоном (по порядку; прежний такой запрос отменяется). */
  warmPreviews: (ids, sizes) => request('POST', '/api/v1/photos/warm', { ids, sizes }),
  originalUrl: (photoId) => `/api/v1/photos/${photoId}/original`,
  heatmapUrl: (photoId, version, measure = 'log_ratio') =>
    `/api/v1/photos/${photoId}/heatmap.png?measure=${measure}&v=${enc(version ?? '')}`,
};
