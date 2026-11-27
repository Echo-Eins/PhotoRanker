"""События сервера (docs/SERVER.md, раздел 8): шина с номерами и кольцевым буфером, SSE.

Публикуют потоки (задания, наблюдатель ревизий, загрузка), читают — подписчики SSE в цикле
asyncio. У каждого события — номер; переподключение с Last-Event-ID получает пропущенное
из буфера, а если пропущено больше, чем в нём помещается, — событие reset: клиент берёт
состояние заново (манифест по since). События — уведомления, не источник истины: всё, что в
них, можно получить запросом.

Тексты в событиях (ход и ошибки заданий, ошибки исправлений) публикуются по-русски — их пишут
фоновые потоки без языка; поток SSE переводит их на язык своего клиента (docs/I18N.md).
"""

import asyncio
import json
import logging
import threading
import time
from collections import deque
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field, replace
from typing import Any

from photoranker.domain.photo import ShootId
from photoranker.i18n import lang, stored
from photoranker.server.db import Database
from photoranker.server.jobs import localized

log = logging.getLogger(__name__)
BUFFER = 1000
HEARTBEAT_S = 15.0
WATCH_S = 0.5


@dataclass(frozen=True, slots=True)
class Event:
    id: int
    type: str  # job, revision, object, device, reset
    data: dict[str, Any]
    audience: str | None = None  # None — всем; иначе — только этому устройству

    def sse(self) -> str:
        payload = json.dumps(self.data, ensure_ascii=False, separators=(",", ":"))
        return f"id: {self.id}\nevent: {self.type}\ndata: {payload}\n\n"

    def shown(self) -> str:
        """SSE на языке запроса подписчика: сообщения заданий и ошибки — через i18n.stored."""
        if lang() == "ru":
            return self.sse()
        if self.type == "job":
            return replace(self, data=localized(self.data)).sse()
        if self.type == "restore" and isinstance(self.data.get("error"), str):
            return replace(self, data={**self.data, "error": stored(self.data["error"])}).sse()
        return self.sse()


@dataclass
class _Subscriber:
    loop: asyncio.AbstractEventLoop
    queue: asyncio.Queue[Event | None]
    device_id: str | None
    closed: bool = False
    pending: deque[Event | None] = field(default_factory=lambda: deque(maxlen=BUFFER))
    lock: threading.Lock = field(default_factory=threading.Lock)
    scheduled: bool = False

    def post(self, event: Event | None) -> None:
        # Ограничить также callbacks в event loop, а не только asyncio.Queue:
        # один отложенный drain на подписчика и не больше BUFFER уведомлений.
        with self.lock:
            if self.closed and event is not None:
                return
            if len(self.pending) == BUFFER:
                self.pending.clear()
                if event is not None:
                    event = Event(event.id, "reset", {"reason": "клиент отстал"})
            self.pending.append(event)
            if not self.scheduled:
                self.scheduled = True
                try:
                    self.loop.call_soon_threadsafe(self.drain)
                except RuntimeError:
                    self.pending.clear()
                    self.scheduled = False
                    self.closed = True

    def drain(self) -> None:
        with self.lock:
            items = list(self.pending)
            self.pending.clear()
            self.scheduled = False
        for event in items:
            self.offer(event)

    def offer(self, event: Event | None) -> None:
        """Вызывается в цикле подписчика; медленный клиент не накапливает память."""
        if self.closed and event is not None:
            return
        if self.queue.full():
            while not self.queue.empty():
                self.queue.get_nowait()
            if event is not None:
                event = Event(event.id, "reset", {"reason": "клиент отстал от потока событий"})
        self.queue.put_nowait(event)


@dataclass
class EventBus:
    _buffer: deque[Event] = field(default_factory=lambda: deque(maxlen=BUFFER))
    # Номера между запусками не переиспользуются: старый Last-Event-ID никогда не
    # попадает в новый буфер случайно. В пределах запуска номера последовательные.
    _next: int = field(default_factory=time.time_ns)
    _subscribers: list[_Subscriber] = field(default_factory=list)
    _lock: threading.Lock = field(default_factory=threading.Lock)
    _closing: bool = False

    def publish(self, type: str, data: dict[str, Any], *, audience: str | None = None) -> Event:
        """Из любого потока."""
        with self._lock:
            event = Event(self._next, type, data, audience)
            self._next += 1
            self._buffer.append(event)
            for sub in self._subscribers:
                if not sub.closed and (audience is None or audience == sub.device_id):
                    sub.post(event)  # под замком: порядок callback совпадает с порядком id
        return event

    def close(self) -> None:
        """Сервер останавливается: все потоки событий завершаются (иначе слушатель ждал бы
        вечно — поток SSE сам не кончается), новые сразу закрываются."""
        with self._lock:
            self._closing = True
            subscribers = list(self._subscribers)
        for sub in subscribers:
            sub.closed = True
            sub.post(None)

    def disconnect(self, device_id: str) -> None:
        """Устройство отозвано — его потоки событий закрываются."""
        with self._lock:
            subscribers = [s for s in self._subscribers if s.device_id == device_id]
        for sub in subscribers:
            sub.closed = True
            sub.post(None)

    @property
    def last_id(self) -> int:
        with self._lock:
            return self._next - 1

    async def stream(self, last_id: int | None, device_id: str | None) -> AsyncIterator[str]:
        """Поток SSE: пропущенное с last_id (или reset), затем новое и пульс каждые 15 с."""
        sub = _Subscriber(asyncio.get_running_loop(), asyncio.Queue(maxsize=BUFFER), device_id)
        with self._lock:
            if self._closing:
                return
            reset, missed = False, []
            if last_id is not None:
                oldest = self._buffer[0].id if self._buffer else self._next
                reset = last_id + 1 < oldest or last_id >= self._next
                missed = [] if reset else [e for e in self._buffer if e.id > last_id]
            self._subscribers.append(sub)
            current = self._next - 1
        try:
            yield "retry: 3000\n\n"
            if reset:
                yield Event(current, "reset", {"reason": "пропущено больше буфера событий"}).sse()
            for event in missed:
                if event.audience in (None, device_id):
                    yield event.shown()
            while not sub.closed:
                try:
                    item = await asyncio.wait_for(sub.queue.get(), HEARTBEAT_S)
                except TimeoutError:
                    yield ": пульс\n\n"
                    continue
                if item is None:  # устройство отозвано или сервер останавливается
                    break
                yield item.shown()
        finally:
            sub.closed = True
            with self._lock:
                if sub in self._subscribers:
                    self._subscribers.remove(sub)


class RevisionWatcher:
    """Опрос ревизий съёмок: изменение из любого места — задания, запроса, другого процесса
    (команды photoranker) — становится событием revision."""

    def __init__(self, db: Database, bus: EventBus, interval: float = WATCH_S) -> None:
        self._db = db
        self._bus = bus
        self._interval = interval
        self._stop = threading.Event()
        self._known: dict[ShootId, int] = {}
        self._thread = threading.Thread(target=self._loop, name="revisions", daemon=True)
        self.on_change: Callable[[ShootId, int], None] | None = None

    def start(self) -> RevisionWatcher:
        self._known = dict(self._db.catalog().revisions())
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        self._thread.join()

    def poll(self) -> None:
        current = self._db.catalog().revisions()
        for shoot, revision in current.items():
            if self._known.get(shoot) != revision:
                self._bus.publish("revision", {"shoot_id": shoot, "revision": revision})
                if self.on_change is not None:
                    self.on_change(shoot, revision)
        for shoot in set(self._known) - set(current):
            self._bus.publish("revision", {"shoot_id": shoot, "revision": None, "deleted": True})
        self._known = dict(current)

    def _loop(self) -> None:
        while not self._stop.wait(self._interval):
            try:
                self.poll()
            except Exception:  # каталог занят или закрывается — следующий опрос повторит
                log.debug("опрос ревизий не удался", exc_info=True)
