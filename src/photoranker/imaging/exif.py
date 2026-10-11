"""Заголовок изображения: формат, размер, ориентация, данные съёмки — без декодирования."""

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from PIL import ExifTags, Image

from photoranker.domain.geometry import Size
from photoranker.domain.photo import (
    CameraId,
    CaptureInfo,
    GeoPoint,
    ImageFormat,
    Orientation,
    TimeSource,
)
from photoranker.imaging.sniff import RAW_KINDS, kind_of

_FORMATS = {
    "JPEG": ImageFormat.JPEG,
    "MPO": ImageFormat.JPEG,
    "PNG": ImageFormat.PNG,
    "HEIF": ImageFormat.HEIF,
    "AVIF": ImageFormat.AVIF,
}

# IFD0
_ORIENTATION = 0x0112
_MAKE = 0x010F
_MODEL = 0x0110
_DATETIME = 0x0132
# Exif IFD
_EXPOSURE_TIME = 0x829A
_F_NUMBER = 0x829D
_ISO = 0x8827
_DATETIME_ORIGINAL = 0x9003
_DATETIME_DIGITIZED = 0x9004
_OFFSET_TIME = 0x9010
_OFFSET_TIME_ORIGINAL = 0x9011
_OFFSET_TIME_DIGITIZED = 0x9012
_FLASH = 0x9209
_FOCAL_LENGTH = 0x920A
_SUBSEC_TIME = 0x9290
_SUBSEC_TIME_ORIGINAL = 0x9291
_SUBSEC_TIME_DIGITIZED = 0x9292
_FOCAL_LENGTH_35MM = 0xA405
_BODY_SERIAL = 0xA431
_LENS_MODEL = 0xA434

_TIME_SOURCES = (
    (_DATETIME_ORIGINAL, _SUBSEC_TIME_ORIGINAL, _OFFSET_TIME_ORIGINAL, TimeSource.EXIF_ORIGINAL),
    (
        _DATETIME_DIGITIZED,
        _SUBSEC_TIME_DIGITIZED,
        _OFFSET_TIME_DIGITIZED,
        TimeSource.EXIF_DIGITIZED,
    ),
    (_DATETIME, _SUBSEC_TIME, _OFFSET_TIME, TimeSource.EXIF_MODIFIED),
)
_OFFSET_RE = re.compile(r"^([+-])(\d{2}):?(\d{2})$")


# Версия чтения заголовка: растёт, когда читается больше (2 — GPS). Кадры, прочитанные
# прежней версией, перечитываются (импорт, пересчёт групп) без хэширования заново.
HEADER_VERSION = 2


class UnsupportedImageError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class ImageHeader:
    format: ImageFormat
    stored_size: Size
    orientation: Orientation
    capture: CaptureInfo


def read_header(path: Path, *, mtime: float | None = None) -> ImageHeader:
    """Прочитать заголовок. mtime — время изменения файла: запасное время съёмки, если в EXIF
    времени нет (источник помечается FILE_MTIME). Формат — по первым байтам: RAW читается
    через exiv2 и LibRaw (imaging/raw.py), остальное — Pillow (HEIC — через pillow-heif)."""
    kind = kind_of(path)
    if kind in RAW_KINDS:
        from photoranker.imaging.raw import read_raw_header

        return read_raw_header(path, mtime=mtime)
    if kind is None:
        raise UnsupportedImageError("не снимок: JPEG, PNG, HEIC, AVIF или RAW")
    with Image.open(path) as img:
        fmt = _FORMATS.get(img.format or "")
        if fmt is None:
            raise UnsupportedImageError(f"формат {img.format!r} не поддерживается")
        stored = Size(*img.size)
        exif = img.getexif()
        ifd0: dict[int, Any] = dict(exif)
        sub: dict[int, Any] = dict(exif.get_ifd(ExifTags.IFD.Exif)) if exif else {}
        gps_ifd: dict[int, Any] = dict(exif.get_ifd(ExifTags.IFD.GPSInfo)) if exif else {}
    info = replace(capture(ifd0, sub, mtime), gps=gps_point(gps_ifd))
    return ImageHeader(fmt, stored, _orientation(ifd0.get(_ORIENTATION)), info)


def capture(
    ifd0: Mapping[int, Any], sub: Mapping[int, Any], mtime: float | None = None
) -> CaptureInfo:
    """Данные съёмки из тегов IFD0 и Exif IFD (номер тега → значение) — общее для Pillow и
    exiv2."""
    captured_at, source = _capture_time(ifd0, sub)
    if captured_at is None and mtime is not None:
        captured_at, source = datetime.fromtimestamp(mtime), TimeSource.FILE_MTIME

    iso = sub.get(_ISO)
    if isinstance(iso, (tuple, list)):
        iso = iso[0] if iso else None
    flash = sub.get(_FLASH)
    return CaptureInfo(
        captured_at=captured_at,
        time_source=source,
        camera=CameraId(
            _text(ifd0.get(_MAKE)), _text(ifd0.get(_MODEL)), _text(sub.get(_BODY_SERIAL))
        ),
        lens=_text(sub.get(_LENS_MODEL)),
        exposure_time_s=_number(sub.get(_EXPOSURE_TIME)),
        f_number=_number(sub.get(_F_NUMBER)),
        iso=int(iso) if isinstance(iso, int) and iso > 0 else None,
        focal_length_mm=_number(sub.get(_FOCAL_LENGTH)),
        focal_length_35mm_mm=_number(sub.get(_FOCAL_LENGTH_35MM)),
        flash_fired=bool(flash & 1) if isinstance(flash, int) else None,
    )


def _orientation(value: Any) -> Orientation:
    try:
        return Orientation(int(value))
    except TypeError, ValueError:
        return Orientation.NORMAL


def _text(value: Any) -> str | None:
    if isinstance(value, bytes):
        value = value.decode("utf-8", errors="replace")
    if not isinstance(value, str):
        return None
    value = value.strip("\x00 \t\r\n")
    return value or None


def _number(value: Any) -> float | None:
    """Число из EXIF: IFDRational, int, float или пара (числитель, знаменатель)."""
    try:
        if isinstance(value, tuple) and len(value) == 2:
            result = value[0] / value[1]
        else:
            result = float(value)
    except TypeError, ValueError, ZeroDivisionError:
        return None
    return result if math.isfinite(result) and result > 0 else None


def _capture_time(
    ifd0: Mapping[int, Any], sub: Mapping[int, Any]
) -> tuple[datetime | None, TimeSource]:
    for dt_tag, subsec_tag, offset_tag, source in _TIME_SOURCES:
        tags = ifd0 if dt_tag == _DATETIME else sub
        parsed = _parse_datetime(
            _text(tags.get(dt_tag)), _text(sub.get(subsec_tag)), _text(sub.get(offset_tag))
        )
        if parsed is not None:
            return parsed, source
    return None, TimeSource.UNKNOWN


def _parse_datetime(value: str | None, subsec: str | None, offset: str | None) -> datetime | None:
    if value is None:
        return None
    date_part, _, time_part = value.partition(" ")
    normalized = f"{re.sub(r'[-/.]', ':', date_part)} {time_part}"
    try:
        dt = datetime.strptime(normalized, "%Y:%m:%d %H:%M:%S")
    except ValueError:
        return None
    if subsec is not None:
        digits = "".join(ch for ch in subsec if ch.isdigit())
        if digits:
            dt = dt.replace(microsecond=int(digits[:6].ljust(6, "0")))
    if offset is not None and (m := _OFFSET_RE.match(offset)):
        sign = 1 if m.group(1) == "+" else -1
        delta = timedelta(hours=int(m.group(2)), minutes=int(m.group(3)))
        if delta <= timedelta(hours=14):
            dt = dt.replace(tzinfo=timezone(sign * delta))
    return dt


# GPS IFD
_GPS_LAT_REF, _GPS_LAT, _GPS_LON_REF, _GPS_LON = 1, 2, 3, 4
_GPS_ALT_REF, _GPS_ALT, _GPS_DIR = 5, 6, 17


def _dms(value: Any) -> float | None:
    """Градусы, минуты, секунды (три рациональных) → градусы."""
    if not isinstance(value, (tuple, list)) or not value:
        return None
    parts = [_rational(v) for v in value]
    if any(p is None for p in parts):
        return None
    deg = parts[0] or 0.0
    minutes = parts[1] if len(parts) > 1 and parts[1] is not None else 0.0
    seconds = parts[2] if len(parts) > 2 and parts[2] is not None else 0.0
    return deg + minutes / 60 + seconds / 3600


def _rational(value: Any) -> float | None:
    """Рациональное из EXIF (IFDRational, пара, число) — без отсечения нуля, в отличие от
    _number: нулевые минуты и секунды координат — обычное дело."""
    try:
        if isinstance(value, (tuple, list)) and len(value) == 2:
            result = value[0] / value[1]
        else:
            result = float(value)
    except TypeError, ValueError, ZeroDivisionError:
        return None
    return result if math.isfinite(result) else None


def gps_point(gps: Mapping[int, Any]) -> GeoPoint | None:
    """Точка из GPS IFD (номера тегов, как у Pillow; значения — строки и рациональные).
    Нулевая точка (0, 0) — не координаты, а пустые поля камеры без спутников."""
    lat, lon = _dms(gps.get(_GPS_LAT)), _dms(gps.get(_GPS_LON))
    if lat is None or lon is None:
        return None
    if _text(gps.get(_GPS_LAT_REF)) == "S":
        lat = -lat
    if _text(gps.get(_GPS_LON_REF)) == "W":
        lon = -lon
    if not (-90 <= lat <= 90 and -180 <= lon <= 180) or (abs(lat) < 1e-9 and abs(lon) < 1e-9):
        return None
    alt = _rational(gps.get(_GPS_ALT))
    ref = gps.get(_GPS_ALT_REF)
    if alt is not None and (ref == 1 or ref == b"\x01"):
        alt = -alt
    direction = _rational(gps.get(_GPS_DIR))
    if direction is not None and not 0 <= direction <= 360:
        direction = None
    return GeoPoint(round(lat, 7), round(lon, 7), alt, direction)
