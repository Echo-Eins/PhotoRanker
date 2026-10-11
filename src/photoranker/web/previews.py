"""Превью для страницы: миниатюры и снимки под размер экрана.

JPEG декодируется сразу в уменьшенном масштабе (Pillow draft: libjpeg-turbo уменьшает в
1/2–1/8 при декодировании), затем уменьшается фильтром Ланцоша до нужного размера.
Резкость не добавляется: разметчик должен видеть мягкость кадра такой, какая она есть.
Ориентация — из записи каталога, как во всём конвейере. Кадры с ICC-профилем не sRGB,
CMYK и 16-битные PNG идут через общий декодер (photoranker.imaging.decode).

Кэш — на диске, по содержимому файла (PhotoId) и размеру: повторное открытие съёмки
ничего не пересчитывает, копия файла под другим именем берёт тот же кэш.
"""

import os
from pathlib import Path

from PIL import Image

from photoranker.domain.photo import Orientation, PhotoRecord
from photoranker.imaging.decode import has_foreign_profile, load_rgb
from photoranker.imaging.sniff import Kind, kind_of

PREVIEW_SIZES = (128, 256, 320, 640, 1280, 1920, 2560, 3840)
"""Размеры по длинной стороне. Запрос округляется вверх до ближайшего: так кэш не
плодит десятки вариантов под каждое окно браузера."""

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
    def __init__(self, root: Path, *, quality: int = 90) -> None:
        self.root = root
        self.quality = quality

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

    def get(self, record: PhotoRecord, source: Path, max_side: int) -> Path:
        """Путь к готовому превью. Одновременная генерация одного превью двумя потоками
        безопасна: каждый пишет во временный файл, переименование атомарно."""
        size = snap_size(max_side)
        target = self.path_for(record, size)
        if target.exists():
            return target
        target.parent.mkdir(parents=True, exist_ok=True)
        image = render_preview(source, record.orientation, size)
        tmp = target.with_name(f".{target.name}.{os.getpid()}.{id(image)}.tmp")
        image.save(tmp, format="JPEG", quality=self.quality, subsampling=0)
        os.replace(tmp, target)
        return target
