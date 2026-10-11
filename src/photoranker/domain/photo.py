"""Фотография как запись каталога: идентичность, формат, ориентация, данные съёмки."""

from dataclasses import dataclass
from datetime import datetime
from enum import IntEnum, StrEnum
from pathlib import Path
from typing import NewType

from photoranker.domain.geometry import Size

PhotoId = NewType("PhotoId", str)
"""BLAKE2b-128 содержимого файла, 32 шестнадцатеричных символа. Один и тот же файл
под разными путями или в разных съёмках — одна фотография, анализ не повторяется."""

ShootId = NewType("ShootId", str)


class ImageFormat(StrEnum):
    JPEG = "jpeg"
    PNG = "png"
    HEIF = "heif"  # HEIC, HEIF, HIF
    AVIF = "avif"
    RAW = "raw"  # анализируется встроенное превью или проявка в половину (imaging/raw.py)


class Orientation(IntEnum):
    """EXIF Orientation: как преобразовать хранимое изображение, чтобы увидеть его правильно."""

    NORMAL = 1
    MIRROR_HORIZONTAL = 2
    ROTATE_180 = 3
    MIRROR_VERTICAL = 4
    TRANSPOSE = 5  # отражение относительно главной диагонали
    ROTATE_90_CW = 6
    TRANSVERSE = 7  # отражение относительно побочной диагонали
    ROTATE_270_CW = 8

    @property
    def swaps_axes(self) -> bool:
        return self.value >= 5

    def oriented_size(self, stored: Size) -> Size:
        return stored.transposed() if self.swaps_axes else stored


class TimeSource(StrEnum):
    """Откуда взято время съёмки: от этого зависит, насколько ему верить при разбиении на серии."""

    EXIF_ORIGINAL = "exif_original"  # DateTimeOriginal (+ SubSecTimeOriginal)
    EXIF_DIGITIZED = "exif_digitized"  # DateTimeDigitized
    EXIF_MODIFIED = "exif_modified"  # IFD0 DateTime: его переписывают редакторы
    FILE_MTIME = "file_mtime"  # время изменения файла: часто это время копирования
    UNKNOWN = "unknown"


@dataclass(frozen=True, slots=True)
class CameraId:
    make: str | None = None
    model: str | None = None
    serial: str | None = None

    @property
    def key(self) -> str:
        """Ключ камеры для поправок часов: две одинаковые камеры различаются серийным номером."""
        return "|".join(part or "" for part in (self.make, self.model, self.serial))


@dataclass(frozen=True, slots=True)
class GeoPoint:
    """Где снято: GPS из EXIF (WGS 84)."""

    lat: float  # широта, градусы, север +
    lon: float  # долгота, градусы, восток +
    altitude_m: float | None = None  # над уровнем моря
    direction_deg: float | None = None  # куда смотрела камера (GPSImgDirection), 0 — север

    def __post_init__(self) -> None:
        if not (-90.0 <= self.lat <= 90.0 and -180.0 <= self.lon <= 180.0):
            raise ValueError(f"координаты вне диапазона: {self.lat}, {self.lon}")


@dataclass(frozen=True, slots=True)
class CaptureInfo:
    """Данные съёмки из EXIF. Всё необязательно: у PNG и пересланных фото EXIF часто нет."""

    captured_at: datetime | None  # время по часам камеры; с поясом, если он записан в EXIF
    time_source: TimeSource
    camera: CameraId
    lens: str | None = None
    exposure_time_s: float | None = None
    f_number: float | None = None
    iso: int | None = None
    focal_length_mm: float | None = None
    focal_length_35mm_mm: float | None = None
    flash_fired: bool | None = None
    gps: GeoPoint | None = None


@dataclass(frozen=True, slots=True)
class PhotoRecord:
    id: PhotoId
    format: ImageFormat
    byte_size: int
    stored_size: Size  # как записано в файле, до ориентации
    orientation: Orientation
    capture: CaptureInfo

    @property
    def size(self) -> Size:
        """Размер в каноническом кадре (после ориентации)."""
        return self.orientation.oriented_size(self.stored_size)


class ShootKind(StrEnum):
    PATH = "path"  # папка на диске сервера: файлы — root / rel_path
    UPLOAD = "upload"  # загружена по сети: root — хранилище объектов, rel_path — адрес объекта


@dataclass(frozen=True, slots=True)
class Shoot:
    """Съёмка — кадры, которые отбирают за один раз. Разметку и проверку качества делим по
    целым съёмкам. Ревизия растёт при любом изменении того, что видно в манифесте
    (docs/SERVER.md, раздел 4)."""

    id: ShootId
    name: str
    root: Path
    created_at: datetime
    kind: ShootKind = ShootKind.PATH
    revision: int = 0


@dataclass(frozen=True, slots=True)
class PhotoLocation:
    """Где лежит фотография внутри съёмки. Размер и mtime позволяют не хэшировать файл заново."""

    shoot: ShootId
    rel_path: str  # относительно корня съёмки, разделитель «/»
    photo: PhotoId
    byte_size: int
    mtime_ns: int
