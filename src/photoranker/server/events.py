"""События сервера (docs/SERVER.md, раздел 8): шина с номерами и кольцевым буфером, SSE.

Публикуют потоки (задания, наблюдатель ревизий, загрузка), читают — подписчики SSE в цикле
asyncio. У каждого события — номер; переподключение с Last-Event-ID получает пропущенное
из буфера, а если пропущено больше, чем в нём помещается, — событие reset: клиент берёт
состояние заново (манифест по since). События — уведомления, не источник истины: всё, что в
них, можно получить запросом.
"""

import asyncio
import contextlib
import json
import logging
import threading
from collections import deque
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from typing import Any

from photoranker.domain.photo import ShootId
from photoranker.server.db import Database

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


@dataclass
class _Subscriber:
    loop: asyncio.AbstractEventLoop
    queue: asyncio.Queue[Event | None]
    device_id: str | None
    closed: bool = False


@dataclass
class EventBus:
    _buffer: deque[Event] = field(default_factory=lambda: deque(maxlen=BUFFER))
    _next: int = 1
    _subscribers: list[_Subscriber] = field(default_factory=list)
    _lock: threading.Lock = field(default_factory=threading.Lock)
    _closing: bool = False

    def publish(self, type: str, data: dict[str, Any], *, audience: str | None = None) -> Event:
        """Из любого потока."""
        with self._lock:
            event = Event(self._next, type, data, audience)
            self._next += 1
            self._buffer.append(event)
            subscribers = list(self._subscribers)
        for sub in subscribers:
            if not sub.closed and (audience is None or audience == sub.device_id):
                sub.loop.call_soon_threadsafe(sub.queue.put_nowait, event)
        return event

    def close(self) -> None:
        """Сервер останавливается: все потоки событий завершаются (иначе слушатель ждал бы
        вечно — поток SSE сам не кончается), новые сразу закрываются."""
        with self._lock:
            self._closing = True
            subscribers = list(self._subscribers)
        for sub in subscribers:
            sub.closed = True
            with contextlib.suppress(RuntimeError):  # цикл уже закрыт
                sub.loop.call_soon_threadsafe(sub.queue.put_nowait, None)

    def disconnect(self, device_id: str) -> None:
        """Устройство отозвано — его потоки событий закрываются."""
        with self._lock:
            subscribers = [s for s in self._subscribers if s.device_id == device_id]
        for sub in subscribers:
            sub.closed = True
            sub.loop.call_soon_threadsafe(sub.queue.put_nowait, None)

    @property
    def last_id(self) -> int:
        with self._lock:
            return self._next - 1

    async def stream(self, last_id: int | None, device_id: str | None) -> AsyncIterator[str]:
        """Поток SSE: пропущенное с last_id (или reset), затем новое и пульс каждые 15 с."""
        sub = _Subscriber(asyncio.get_running_loop(), asyncio.Queue(), device_id)
        if self._closing:
            return
        with self._lock:
            reset, missed = False, []
            if last_id is not None:
                oldest = self._buffer[0].id if self._buffer else self._next
                reset = last_id + 1 < oldest  # пропущено больше, чем помнит буфер
                missed = [] if reset else [e for e in self._buffer if e.id > last_id]
            self._subscribers.append(sub)
            current = self._next - 1
        try:
            yield "retry: 3000\n\n"
            if reset:
                yield Event(current, "reset", {"reason": "пропущено больше буфера событий"}).sse()
            for event in missed:
                if event.audience in (None, device_id):
                    yield event.sse()
            while not sub.closed:
                try:
                    item = await asyncio.wait_for(sub.queue.get(), HEARTBEAT_S)
                except TimeoutError:
                    yield ": пульс\n\n"
                    continue
                if item is None:  # устройство отозвано или сервер останавливается
                    break
                yield item.sse()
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
        self._thread.join(5)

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
