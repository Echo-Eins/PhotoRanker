// Локальная отметка просмотра. Один ключ на пару съёмка–снимок, без копий фото и путей.
// IndexedDB не заставляет переписывать всю историю при каждом нажатии стрелки.
let store;
function database() {
  if (!store) store = new Promise((resolve, reject) => {
    const request = indexedDB.open('photoranker.views', 1);
    request.onupgradeneeded = () => {
      request.result.createObjectStore('photos', { keyPath: ['shoot', 'id'] }).createIndex('shoot', 'shoot');
    };
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error);
  });
  return store;
}

export async function markViewed(shoot, id) {
  if (!shoot || !id) return;
  try {
    const db = await database();
    db.transaction('photos', 'readwrite').objectStore('photos').put({ shoot, id });
  } catch { /* Хранилище браузера отключено. Решения по-прежнему пишутся на сервер. */ }
}

export async function showViewed(element, shoot, photos) {
  try {
    const db = await database();
    const request = db.transaction('photos').objectStore('photos').index('shoot').count(shoot);
    request.onsuccess = () => {
      const n = Math.min(photos, request.result);
      if (n) {
        element.hidden = false;
        element.querySelector('b').textContent = String(n);
      }
    };
  } catch { /* Локальная статистика недоступна. */ }
}
