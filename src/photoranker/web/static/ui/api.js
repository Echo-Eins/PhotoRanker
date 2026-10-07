// Запросы к серверу. Изменяющие — с заголовком X-PhotoRanker: без него сервер их не примет
// (защита от запросов чужих страниц в том же браузере).

export class ApiError extends Error {
  constructor(status, message) {
    super(message);
    this.status = status;
  }
}

async function request(method, url, body) {
  const init = { method, headers: {} };
  if (method !== 'GET') init.headers['X-PhotoRanker'] = '1';
  if (body !== undefined) {
    init.headers['Content-Type'] = 'application/json';
    init.body = JSON.stringify(body);
  }
  let response;
  try {
    response = await fetch(url, init);
  } catch {
    throw new ApiError(0, 'сервер не отвечает — он запущен? (photoranker ui)');
  }
  const text = await response.text();
  let data = null;
  try {
    data = text ? JSON.parse(text) : null;
  } catch {
    data = null;
  }
  if (!response.ok) {
    const detail = data?.error ?? (Array.isArray(data?.detail) ? data.detail.map((d) => d.msg).join('; ') : data?.detail);
    throw new ApiError(response.status, detail || text || `ошибка ${response.status}`);
  }
  return data;
}

const enc = encodeURIComponent;

export const api = {
  env: () => request('GET', '/api/env'),
  shoots: () => request('GET', '/api/shoots'),
  addShoot: (folder, name) => request('POST', '/api/shoots', { folder, name: name || null }),
  photos: (shoot) => request('GET', `/api/shoots/${enc(shoot)}/photos`),
  photo: (shoot, path) => request('GET', `/api/shoots/${enc(shoot)}/photo?path=${enc(path)}`),
  decide: (shoot, items) => request('PUT', `/api/shoots/${enc(shoot)}/decisions`, { items }),
  analyze: (shoot, force = false) => request('POST', `/api/shoots/${enc(shoot)}/analyze`, { force }),
  exportCopy: (shoot, folder, which, minRating) =>
    request('POST', `/api/shoots/${enc(shoot)}/export`, { folder, which, minRating }),
  exportListUrl: (shoot, which, minRating) =>
    `/api/shoots/${enc(shoot)}/export.txt?which=${enc(which)}&minRating=${minRating}`,
  jobs: () => request('GET', '/api/jobs'),
  cancelJob: (id) => request('POST', `/api/jobs/${id}/cancel`),
  previewUrl: (photoId, max) => `/api/preview/${photoId}?max=${max}`,
  originalUrl: (photoId) => `/api/original/${photoId}`,
  heatmapUrl: (photoId, version, measure = 'log_ratio') =>
    `/api/heatmap/${photoId}.png?measure=${measure}&v=${enc(version ?? '')}`,
};
