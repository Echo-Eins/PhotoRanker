"""Превью заранее: страница говорит, какие кадры скоро понадобятся (группа, в которую
вошли, соседи выбранного по порядку), и сервер готовит их фоном, пока человек смотрит.

Очередь — только последнего запроса: новый заменяет прежний (человек ушёл к другой
группе — её кадры важнее). Один поток с пониженным приоритетом: анализу и ответам на
запросы он не мешает; кадр, который уже есть в кэше, — мгновенный пропуск.
"""

import contextlib
import logging
import os
import threading
from collections import deque
from collections.abc import Callable, Sequence
from pathlib import Path

from photoranker.domain.photo import PhotoRecord
from photoranker.web.previews import PreviewCache, snap_size

log = logging.getLogger(__name__)

MAX_PHOTOS = 600
"""Кадров в одном запросе (группа больше — ближние к началу порядка)."""
MAX_SIZES = 3


class PreviewWarmer:
    def __init__(
        self,
        previews: PreviewCache,
        source: Callable[[str], tuple[PhotoRecord, Path]],
        *,
        nice: int = 10,
    ) -> None:
        self.previews = previews
        self.source = source
        self.nice = nice
        self._cond = threading.Condition()
        self._queue: deque[tuple[str, int]] = deque()
        self._stopped = False
        self.done = 0  # готово за всё время (замер и тесты)
        self._thread = threading.Thread(target=self._run, name="preview-warm", daemon=True)
        self._thread.start()

    def submit(self, ids: Sequence[str], sizes: Sequence[int]) -> int:
        """Новая очередь: по кадрам — каждый размер (первые кадры — раньше). Прежняя —
        отменяется. Возвращает, сколько поставлено."""
        wanted = sorted({snap_size(s) for s in sizes})[:MAX_SIZES]
        seen: set[str] = set()
        queue: deque[tuple[str, int]] = deque()
        for pid in ids:
            if pid in seen or len(seen) >= MAX_PHOTOS:
                continue
            seen.add(pid)
            queue.extend((pid, size) for size in wanted)
        with self._cond:
            if self._stopped:
                return 0
            self._queue = queue
            self._cond.notify()
        return len(queue)

    def pending(self) -> int:
        with self._cond:
            return len(self._queue)

    def _run(self) -> None:
        with contextlib.suppress(AttributeError, OSError):  # Linux: приоритет — у потока
            os.setpriority(os.PRIO_PROCESS, threading.get_native_id(), self.nice)
        while True:
            with self._cond:
                while not self._queue and not self._stopped:
                    self._cond.wait()
                if self._stopped:
                    return
                pid, size = self._queue.popleft()
            try:
                record, path = self.source(pid)
                self.previews.get(record, path, size, via_base=True)
                self.done += 1
            except Exception as e:  # нет кадра или файла — следующий
                log.debug("превью заранее %s@%d: %s", pid, size, e)

    def close(self) -> None:
        with self._cond:
            self._stopped = True
            self._queue = deque()
            self._cond.notify()
        self._thread.join()
