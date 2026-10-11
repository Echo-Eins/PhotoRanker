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

import os
import threading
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
    def __init__(self, root: Path, *, quality: int = 90, background: bool = True) -> None:
        self.root = root
        self.quality = quality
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
                if path.exists():
                    return path
        return None

    def path_for(self, record: PhotoRecord, size: int | str) -> Path:
        return self.root / record.id[:2] / f"{record.id}-{size}.jpg"

    def full(self, record: PhotoRecord, source: Path) -> Path:
        """Кадр целиком в JPEG — «оригинал» для браузера, когда сам файл он не покажет (HEIC,
        RAW): канонический кадр, то есть ровно то, что анализировалось."""
        target = self.path_for(record, "full")
        if target.exists():
            return target
        target.parent.mkdir(parents=True, exist_ok=True)
        image = Image.fromarray(load_rgb(source, record.orientation))
        tmp = target.with_name(f".{target.name}.{os.getpid()}.{id(image)}.tmp")
        image.save(tmp, format="JPEG", quality=92, subsampling=0)
        os.replace(tmp, target)
        return target

    def get(
        self, record: PhotoRecord, source: Path, max_side: int, *, via_base: bool = False
    ) -> Path:
        """Путь к готовому превью: из кэша, из готового большего или из исходника. Запись —
        во временный файл и атомарное переименование (и другим процессам безопасно).
        via_base — у дорогого исходника сначала основа, затем из неё (фон: одно
        декодирование исходника на все размеры; ответу на запрос это дольше)."""
        size = snap_size(max_side)
        target = self.path_for(record, size)
        if target.exists():
            return target
        with self._lock(record.id):
            if target.exists():  # пока ждали — сделал другой поток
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
        image.save(tmp, format="JPEG", quality=quality, subsampling=0)
        os.replace(tmp, target)

    def _base_later(self, record: PhotoRecord, source: Path) -> None:
        """Основа дорогого исходника — фоном (ответ на этот запрос её не ждёт)."""
        if self._bases is None or record.id in self._pending:
            return
        self._pending.add(record.id)

        def run() -> None:
            try:
                self.get(record, source, BASE)
            except Exception:  # исходник пропал или испорчен — запрос кадра скажет сам
                pass
            finally:
                self._pending.discard(record.id)

        self._bases.submit(run)

    def close(self) -> None:
        if self._bases is not None:
            self._bases.shutdown(wait=False, cancel_futures=True)
