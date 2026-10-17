"""RAW: что анализировать и данные съёмки (docs/F0.md, раздел е; PLATFORM, раздел 3.2).

Кадр RAW анализируется по встроенному превью камеры, если оно не меньше PREVIEW_MIN_SIDE
по длинной стороне и не меньше половины сенсора (у Canon, Nikon, Sony A7 IV, Ricoh,
iPhone — полноразмерное JPEG); иначе — по проявке LibRaw в половину разрешения (Sony A7
III, Panasonic S5, Olympus, Pixel: их превью 1–3 Мп). Правило зависит только от файла,
поэтому заголовок и декодирование всегда приходят к одному и тому же кадру, а все кадры
серии с одной камеры идут одним путём — сравнение резкости внутри серии честное.

Пиксели — в ориентации сенсора: превью камеры хранит их так же (проверено на образцах Ф0:
iPhone с поворотом 6, Pixel с 3), проявка — с user_flip=0. Поворот — из Orientation RAW,
как у JPEG: его применяет apply_orientation.

Метаданные — exiv2: из самих RAW он читает всё (время с поясом, объектив по таблицам
производителей, в том числе Nikon HE, которую LibRaw не проявляет). Привязка exiv2 и
LibRaw разбирают чужие байты в C++ — вызывать это можно только в рабочем процессе (песочница
сервера, пул импорта, процессы анализа). exiv2.lensName падает на файлах без объектива
(Pixel 7 Pro, Ricoh GR III) — поэтому объектив берётся по списку ключей.
"""

import io
import sys
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np

from photoranker.domain.geometry import Size
from photoranker.domain.photo import ImageFormat, Orientation
from photoranker.imaging.exif import ImageHeader, capture, gps_point

PREVIEW_MIN_SIDE = 3000
PREVIEW_MIN_FRACTION = 0.5

# LibRaw sizes.flip → EXIF Orientation (если в EXIF её нет)
_FLIP = {0: 1, 3: 3, 5: 8, 6: 6}

# номер тега (как у Pillow) → ключ exiv2; значения приводятся к виду, который понимает
# exif.capture: строки, целые, пары (числитель, знаменатель)
_IFD0 = {
    0x010F: "Exif.Image.Make",
    0x0110: "Exif.Image.Model",
    0x0112: "Exif.Image.Orientation",
    0x0132: "Exif.Image.DateTime",
}
_SUB = {
    0x829A: "Exif.Photo.ExposureTime",
    0x829D: "Exif.Photo.FNumber",
    0x8827: "Exif.Photo.ISOSpeedRatings",
    0x9003: "Exif.Photo.DateTimeOriginal",
    0x9004: "Exif.Photo.DateTimeDigitized",
    0x9010: "Exif.Photo.OffsetTime",
    0x9011: "Exif.Photo.OffsetTimeOriginal",
    0x9012: "Exif.Photo.OffsetTimeDigitized",
    0x9209: "Exif.Photo.Flash",
    0x920A: "Exif.Photo.FocalLength",
    0x9290: "Exif.Photo.SubSecTime",
    0x9291: "Exif.Photo.SubSecTimeOriginal",
    0x9292: "Exif.Photo.SubSecTimeDigitized",
    0xA405: "Exif.Photo.FocalLengthIn35mmFilm",
    0xA431: "Exif.Photo.BodySerialNumber",
    0xA434: "Exif.Photo.LensModel",
}
_GPS = {
    1: "Exif.GPSInfo.GPSLatitudeRef",
    2: "Exif.GPSInfo.GPSLatitude",
    3: "Exif.GPSInfo.GPSLongitudeRef",
    4: "Exif.GPSInfo.GPSLongitude",
    5: "Exif.GPSInfo.GPSAltitudeRef",
    6: "Exif.GPSInfo.GPSAltitude",
    17: "Exif.GPSInfo.GPSImgDirection",
}
# объектив, если камера не записала LensModel: таблицы производителей в makernote.
# Sony2.LensID не берётся: у автофокусных FE он даёт «Manual lens».
_LENS_KEYS = (
    "Exif.NikonLd4.LensID",
    "Exif.NikonLd3.LensIDNumber",
    "Exif.NikonLd2.LensIDNumber",
    "Exif.NikonLd1.LensIDNumber",
    "Exif.CanonCs.LensType",
    "Exif.OlympusEq.LensType",
    "Exif.Panasonic.LensType",
)


@dataclass(frozen=True, slots=True)
class RawLayout:
    source: Literal["preview", "half"]
    size: Size  # в ориентации сенсора
    sensor: Size


def _preview(raw: Any) -> tuple[Any, Size] | None:
    """Встроенное превью и его размер; None — нет или формат, которого не разобрать."""
    import rawpy
    from PIL import Image

    try:
        thumb = raw.extract_thumb()
    except rawpy.LibRawNoThumbnailError, rawpy.LibRawUnsupportedThumbnailError:
        return None
    if thumb.format == rawpy.ThumbFormat.JPEG:
        with Image.open(io.BytesIO(thumb.data)) as img:
            return thumb, Size(*img.size)
    if thumb.format == rawpy.ThumbFormat.BITMAP:
        h, w = thumb.data.shape[:2]
        return thumb, Size(w, h)
    return None


def layout(raw: Any) -> tuple[RawLayout, Any]:
    """Что анализировать: превью (и оно само) или проявку в половину."""
    import rawpy

    s = raw.sizes
    sensor = Size(int(s.width), int(s.height))
    found = _preview(raw)
    if found is not None:
        thumb, size = found
        same_way = (size.width >= size.height) == (sensor.width >= sensor.height)
        if (
            same_way  # превью, уже повёрнутое камерой, с поворотом из EXIF не сложить
            and size.long_side >= PREVIEW_MIN_SIDE
            and size.long_side >= PREVIEW_MIN_FRACTION * sensor.long_side
        ):
            return RawLayout("preview", size, sensor), thumb
    # «Линейные» DNG (iPhone ProRAW) уже собраны из трёх каналов — half_size их не уменьшает
    flat = raw.raw_type == rawpy.RawType.Flat
    half = Size(sensor.width // 2, sensor.height // 2) if flat else sensor
    return RawLayout("half", half, sensor), None


def _value(datum: Any) -> Any:
    import exiv2

    t = datum.typeId()
    if t in (exiv2.TypeId.unsignedRational, exiv2.TypeId.signedRational):
        if datum.count() > 1:  # координаты: градусы, минуты, секунды
            return tuple(datum.toRational(i) for i in range(datum.count()))
        num, den = datum.toRational(0)
        return (num, den) if den else None
    if t in (
        exiv2.TypeId.unsignedShort,
        exiv2.TypeId.unsignedLong,
        exiv2.TypeId.signedShort,
        exiv2.TypeId.signedLong,
        exiv2.TypeId.unsignedByte,
    ):
        return int(datum.toInt64(0))
    return datum.toString()


def _tags(exif: Any, keys: Mapping[int, str]) -> dict[int, Any]:
    import exiv2

    out: dict[int, Any] = {}
    for tag, key in keys.items():
        datum = exif.findKey(exiv2.ExifKey(key))
        if datum != exif.end():
            out[tag] = _value(datum)
    return out


def _lens(exif: Any) -> str | None:
    import exiv2

    for key in _LENS_KEYS:
        datum = exif.findKey(exiv2.ExifKey(key))
        if datum == exif.end():
            continue
        text = str(datum.print(exif)).strip()
        if text and not text.startswith(("Unknown", "(")) and text != "0":
            return text
    return None


def narrow_path_ok(path: Path) -> bool:
    """Можно ли отдать путь файловому API LibRaw и Exiv2. В Windows эти библиотеки открывают
    файл по «узкому» пути в кодировке ANSI: кириллица, иероглифы и прочее вне её теряются
    («D:\\Для проекта\\…» у пользователя «Татьяна»). Тогда файл читает Python, а библиотеки
    получают байты."""
    return sys.platform != "win32" or str(path).isascii()


def open_rawpy(path: Path) -> Any:
    import rawpy

    if narrow_path_ok(path):
        return rawpy.imread(str(path))
    with path.open("rb") as f:  # LibRaw читает файл целиком в память (open_buffer)
        return rawpy.imread(f)


def open_exiv2(path: Path) -> Any:
    import exiv2

    if narrow_path_ok(path):
        return exiv2.ImageFactory.open(str(path))
    # python-exiv2 держит ссылку на буфер, пока жив объект изображения
    return exiv2.ImageFactory.open(path.read_bytes())


def read_raw_header(path: Path, *, mtime: float | None = None) -> ImageHeader:
    import exiv2

    exiv2.LogMsg.setLevel(exiv2.LogMsg.Level.mute)  # предупреждения о странных IFD — не ошибки
    image = open_exiv2(path)
    image.readMetadata()
    exif = image.exifData()
    ifd0, sub = _tags(exif, _IFD0), _tags(exif, _SUB)
    if not sub.get(0xA434):
        lens = _lens(exif)
        if lens is not None:
            sub[0xA434] = lens
    with open_rawpy(path) as raw:
        plan, _ = layout(raw)
        flip = int(raw.sizes.flip)
    orientation = ifd0.get(0x0112)
    if not isinstance(orientation, int) or orientation not in range(1, 9):
        orientation = _FLIP.get(flip, 1)
    return ImageHeader(
        ImageFormat.RAW,
        plan.size,
        Orientation(orientation),
        replace(capture(ifd0, sub, mtime), gps=gps_point(_tags(exif, _GPS))),
    )


def load_raw(path: Path) -> np.ndarray:
    """Кадр RAW в ориентации сенсора, RGB uint8, размер — layout(raw).size."""
    import rawpy

    with open_rawpy(path) as raw:
        plan, thumb = layout(raw)
        if plan.source == "preview":
            if thumb.format == rawpy.ThumbFormat.JPEG:
                buf = np.frombuffer(thumb.data, np.uint8)
                rgb = cv2.imdecode(buf, cv2.IMREAD_COLOR_RGB | cv2.IMREAD_IGNORE_ORIENTATION)
                if rgb is None:
                    raise OSError(f"{path}: не удалось декодировать превью RAW")
            else:
                rgb = np.asarray(thumb.data)
                if rgb.dtype == np.uint16:
                    rgb = (rgb.astype(np.uint32) >> 8).astype(np.uint8)
                if rgb.ndim == 2:
                    rgb = np.repeat(rgb[:, :, None], 3, axis=2)
        else:
            rgb = raw.postprocess(half_size=True, user_flip=0, output_bps=8, use_camera_wb=True)
    rgb = np.ascontiguousarray(rgb[:, :, :3], dtype=np.uint8)
    if (rgb.shape[1], rgb.shape[0]) != (plan.size.width, plan.size.height):
        # камера, у которой проявка в половину дала иной размер, — кадр приводится к тому,
        # что записано в каталоге: геометрия всех стадий держится на нём
        rgb = cv2.resize(rgb, (plan.size.width, plan.size.height), interpolation=cv2.INTER_AREA)
    return rgb
