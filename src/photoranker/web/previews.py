"""Превью для страницы: миниатюры и снимки под размер экрана.

JPEG декодируется сразу в уменьшенном масштабе (Pillow draft: libjpeg-turbo уменьшает в
1/2–1/8 при декодировании), затем уменьшается фильтром Ланцоша до нужного размера.
Резкость не добавляется: разметчик должен видеть мягкость кадра такой, какая она есть.
Ориентация — из записи каталога, как во всём конвейере. Кадры с ICC-профилем не sRGB,
CMYK и 16-битные PNG идут через общий декодер (photoranker.imaging.decode).

Кэш — на диске, по содержимому файла (PhotoId) и размеру: повторное открытие съёмки
ничего не пересчитывает, копия файла под другим именем берёт тот же кэш.

Меньший размер, когда готов больший, уменьшается из него (JPEG 1920 px — миллисекунды, а
исходник на 60 Мп и 30 МБ — четверть секунды на каждый размер, RAW и HEIC — секунды). У
дорогих исходников (больше 15 Мп, не JPEG) первый запрос заодно ставит фоном основу
BASE px: все следующие размеры кадра — из неё. Один кадр готовится одним потоком за раз.
"""

import contextlib
import os
import shutil
import threading
import time
import weakref
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

from photoranker.domain.photo import Orientation, PhotoRecord
from photoranker.imaging.decode import has_foreign_profile, load_rgb
from photoranker.imaging.sniff import Kind, kind_of

PREVIEW_SIZES = (128, 256, 320, 640, 1280, 1920, 2560, 3840)
"""Размеры по длинной стороне. Запрос округляется вверх до ближайшего: так кэш не
плодит десятки вариантов под каждое окно браузера."""

BASE = 1920
"""Основа дорогого исходника: из неё — все меньшие размеры."""
EXPENSIVE_PIXELS = 4 * BASE * BASE
"""Исходник больше (≈ 15 Мп) — дорогой: декодирование даже в 1/8 читает весь файл."""
BASE_QUALITY = 95  # основа — источник других размеров: сжатие мягче
HEAVY_AT_ONCE = 2
"""Дорогих исходников декодируется разом не больше: быстрое листание (каждый шаг — запрос)
иначе занимает все ядра, и вместе с сервером встаёт страница на той же машине."""

_TRANSPOSE = {
    Orientation.MIRROR_HORIZONTAL: Image.Transpose.FLIP_LEFT_RIGHT,
    Orientation.ROTATE_180: Image.Transpose.ROTATE_180,
    Orientation.MIRROR_VERTICAL: Image.Transpose.FLIP_TOP_BOTTOM,
    Orientation.TRANSPOSE: Image.Transpose.TRANSPOSE,
    Orientation.ROTATE_90_CW: Image.Transpose.ROTATE_270,
    Orientation.TRANSVERSE: Image.Transpose.TRANSVERSE,
    Orientation.ROTATE_270_CW: Image.Transpose.ROTATE_90,
}


def default_cache_dir() -> Path:
    base = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return Path(base) / "photoranker" / "previews"


def snap_size(requested: int) -> int:
    for size in PREVIEW_SIZES:
        if size >= requested:
            return size
    return PREVIEW_SIZES[-1]


def derive_preview(larger: Path, max_side: int) -> Image.Image:
    """Меньшее превью из готового большего (уже в каноническом кадре: ориентация учтена)."""
    with Image.open(larger) as img:
        img.draft("RGB", (max_side, max_side))
        out = img.convert("RGB")
    out.thumbnail((max_side, max_side), Image.Resampling.LANCZOS, reducing_gap=3.0)
    return out


def render_preview(source: Path, orientation: Orientation, max_side: int) -> Image.Image:
    """Превью в каноническом кадре, длинная сторона не больше max_side (не увеличивает)."""
    if kind_of(source) is not Kind.JPEG:  # HEIC, RAW, PNG — через канонический кадр
        out = Image.fromarray(load_rgb(source, orientation))
        out.thumbnail((max_side, max_side), Image.Resampling.LANCZOS, reducing_gap=3.0)
        return out
    with Image.open(source) as img:
        fast = img.format in ("JPEG", "MPO") and img.mode in ("RGB", "L")
        if fast and not has_foreign_profile(img):
            img.draft("RGB", (max_side, max_side))  # декодирование сразу в 1/2…1/8
            out = img.convert("RGB")
            out.thumbnail((max_side, max_side), Image.Resampling.LANCZOS, reducing_gap=3.0)
            transpose = _TRANSPOSE.get(orientation)
            return out if transpose is None else out.transpose(transpose)
    out = Image.fromarray(load_rgb(source, orientation))
    out.thumbnail((max_side, max_side), Image.Resampling.LANCZOS, reducing_gap=3.0)
    return out


class PreviewCache:
    def __init__(
        self,
        root: Path,
        *,
        quality: int = 90,
        background: bool = True,
        max_bytes: int = 4 << 30,
        reserve_bytes: int = 1 << 30,
    ) -> None:
        self.root = root
        self.quality = quality
        self.max_bytes = max(0, max_bytes)
        self.reserve_bytes = max(0, reserve_bytes)
        self._maintenance = (
            ThreadPoolExecutor(1, thread_name_prefix="preview-prune") if background else None
        )
        self._maintenance_due = 0.0
        self._maintenance_pending = False
        self._added_bytes = 0
        self._closed = False
        # замки по кадру (живут, пока ими пользуются) и один поток основ фоном
        self._locks: weakref.WeakValueDictionary[str, threading.Lock] = (
            weakref.WeakValueDictionary()
        )
        self._locks_guard = threading.Lock()
        self._bases: ThreadPoolExecutor | None = (
            ThreadPoolExecutor(1, thread_name_prefix="preview-base") if background else None
        )
        self._pending: set[str] = set()
        self._heavy = threading.BoundedSemaphore(HEAVY_AT_ONCE)

    def _lock(self, photo: str) -> threading.Lock:
        with self._locks_guard:
            found = self._locks.get(photo)
            if found is None:
                found = threading.Lock()
                self._locks[photo] = found
            return found

    @staticmethod
    def expensive(record: PhotoRecord, source: Path) -> bool:
        return (
            record.stored_size.width * record.stored_size.height > EXPENSIVE_PIXELS
            or kind_of(source) is not Kind.JPEG
        )

    def larger_cached(self, record: PhotoRecord, size: int) -> Path | None:
        """Наименьшее готовое превью крупнее size."""
        for bigger in PREVIEW_SIZES:
            if bigger > size:
                path = self.path_for(record, bigger)
                if self._hit(path):
                    return path
        return None

    def path_for(self, record: PhotoRecord, size: int | str) -> Path:
        return self.root / record.id[:2] / f"{record.id}-{size}.jpg"

    def full(self, record: PhotoRecord, source: Path) -> Path:
        """Кадр целиком в JPEG — «оригинал» для браузера, когда сам файл он не покажет (HEIC,
        RAW): канонический кадр, то есть ровно то, что анализировалось."""
        target = self.path_for(record, "full")
        if self._hit(target):
            return target
        with self._lock(record.id):
            if not self._hit(target):
                with self._heavy:
                    image = Image.fromarray(load_rgb(source, record.orientation))
                    self._save(image, target, 92)
        return target

    def _hit(self, target: Path) -> bool:
        try:
            touched = target.stat().st_mtime
            if time.time() - touched > 60:
                os.utime(target, None)
        except FileNotFoundError:
            return False
        self._maintain()
        return True

    def _maintain(self) -> None:
        with self._locks_guard:
            if self._closed or self._maintenance_pending:
                return
            if time.monotonic() < self._maintenance_due and self._added_bytes < 128 << 20:
                return
            self._maintenance_due = time.monotonic() + 300
            self._added_bytes = 0
            self._maintenance_pending = True
            executor = self._maintenance

            def run() -> None:
                try:
                    self.prune()
                except OSError:
                    pass  # кэш восстанавливаемый; следующая проверка повторит уборку
                finally:
                    with self._locks_guard:
                        self._maintenance_pending = False

            if executor is not None:
                executor.submit(run)
                return
        run()

    def prune(self, *, grace_seconds: float = 60) -> int:
        """LRU на диске; свежие файлы оставляются для ответов HTTP в полёте.

        Предел мягкий на время grace_seconds и между проверками (5 минут или
        128 МиБ новых превью). Оригиналы и посторонние каталоги не затрагиваются.
        """
        if not self.root.exists():
            return 0
        now = time.time()
        entries = []
        total = 0
        for target in self.root.glob("*/*.jpg"):
            if target.is_symlink() or target.parent.is_symlink():
                continue
            try:
                meta = target.stat()
            except FileNotFoundError:
                continue
            entries.append((meta.st_mtime, target, meta.st_size))
            total += meta.st_size
        need = max(total - self.max_bytes, self.reserve_bytes - shutil.disk_usage(self.root).free)
        removed = 0
        for touched, target, size in sorted(entries):
            if removed >= need:
                break
            if now - touched < grace_seconds:
                continue
            lock = self._lock(target.name.split("-", 1)[0])
            if not lock.acquire(blocking=False):
                continue  # другой размер этого кадра сейчас читается или готовится
            try:
                if target.stat().st_mtime != touched:
                    continue  # кадр открыли после обхода
                target.unlink()
                removed += size
            except OSError:
                # нет — уже убран; в Windows файл, который сейчас отдаётся ответом, удалить
                # нельзя (PermissionError) — пропустить его, а не бросать уборку целиком
                pass
            finally:
                lock.release()
        for target in self.root.glob("*/.*.tmp"):
            with contextlib.suppress(OSError):
                if now - target.stat().st_mtime > 3600:
                    target.unlink()
        return removed

    def get(
        self, record: PhotoRecord, source: Path, max_side: int, *, via_base: bool = False
    ) -> Path:
        """Путь к готовому превью: из кэша, из готового большего или из исходника. Запись —
        во временный файл и атомарное переименование (и другим процессам безопасно).
        via_base — у дорогого исходника сначала основа, затем из неё (фон: одно
        декодирование исходника на все размеры; ответу на запрос это дольше)."""
        size = snap_size(max_side)
        target = self.path_for(record, size)
        if self._hit(target):
            return target
        with self._lock(record.id):
            if self._hit(target):  # пока ждали — сделал другой поток
                return target
            larger = self.larger_cached(record, size)
            heavy = larger is None and self.expensive(record, source)
            if heavy and via_base and size < BASE:
                base = self.path_for(record, BASE)
                with self._heavy:
                    self._save(render_preview(source, record.orientation, BASE), base, BASE_QUALITY)
                larger = base
            if larger is not None:
                image = derive_preview(larger, size)
            elif heavy:
                with self._heavy:
                    image = render_preview(source, record.orientation, size)
                if size < BASE:
                    self._base_later(record, source)
            else:
                image = render_preview(source, record.orientation, size)
            self._save(image, target, BASE_QUALITY if size == BASE else self.quality)
        return target

    def _save(self, image: Image.Image, target: Path, quality: int) -> None:
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(f".{target.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        try:
            image.save(tmp, format="JPEG", quality=quality, subsampling=0)
            os.replace(tmp, target)
            with self._locks_guard:
                self._added_bytes += target.stat().st_size
            self._maintain()
        finally:
            image.close()
            with contextlib.suppress(FileNotFoundError):
                tmp.unlink()

    def _base_later(self, record: PhotoRecord, source: Path) -> None:
        """Основа дорогого исходника — фоном (ответ на этот запрос её не ждёт)."""

        def run() -> None:
            try:
                self.get(record, source, BASE)
            except Exception:  # исходник пропал или испорчен — запрос кадра скажет сам
                pass
            finally:
                with self._locks_guard:
                    self._pending.discard(record.id)

        with self._locks_guard:
            if (
                self._bases is None
                or self._closed
                or record.id in self._pending
                or len(self._pending) >= 32
            ):
                return
            self._pending.add(record.id)

            self._bases.submit(run)

    def close(self) -> None:
        with self._locks_guard:
            self._closed = True
        for executor in (self._bases, self._maintenance):
            if executor is not None:
                executor.shutdown(wait=True, cancel_futures=True)
        self._pending.clear()
