"""Декодирование в канонический кадр: ориентация из записи каталога, цвет в sRGB, RGB uint8."""

import io
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import numpy.typing as npt
from PIL import Image, ImageCms

from photoranker.domain.geometry import Size
from photoranker.domain.photo import Orientation
from photoranker.imaging.sniff import RAW_KINDS, Kind, kind_of

_SRGB = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB"))

# Коэффициенты яркости Rec. 709: основные цвета sRGB совпадают с Rec. 709.
_LUMA = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32) / 255.0
_LUMA_MATRIX = _LUMA[None, :]

type RGB8 = npt.NDArray[np.uint8]
type Gray32 = npt.NDArray[np.float32]


def apply_orientation(arr: npt.NDArray[Any], orientation: Orientation) -> npt.NDArray[Any]:
    """Хранимое изображение (H, W) или (H, W, ≤4) → изображение в каноническом кадре.

    Повороты и транспонирование — средствами OpenCV: для 68-Мп кадра это в разы быстрее
    np.rot90 с последующей копией. Результат сверяется с ImageOps.exif_transpose
    (test_orientation_matches_pillow_exif_transpose)."""
    match orientation:
        case Orientation.NORMAL:
            out = arr
        case Orientation.MIRROR_HORIZONTAL:
            out = cv2.flip(arr, 1)
        case Orientation.ROTATE_180:
            out = cv2.rotate(arr, cv2.ROTATE_180)
        case Orientation.MIRROR_VERTICAL:
            out = cv2.flip(arr, 0)
        case Orientation.TRANSPOSE:
            out = cv2.transpose(arr)
        case Orientation.ROTATE_90_CW:
            out = cv2.rotate(arr, cv2.ROTATE_90_CLOCKWISE)
        case Orientation.TRANSVERSE:
            out = cv2.transpose(cv2.flip(arr, -1))
        case Orientation.ROTATE_270_CW:
            out = cv2.rotate(arr, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return np.ascontiguousarray(out, dtype=arr.dtype)


def load_rgb(path: Path, orientation: Orientation, *, to_srgb: bool = True) -> RGB8:
    """Полное изображение в каноническом кадре, RGB uint8.

    Ориентация берётся из записи каталога (её прочитали при импорте), а не из файла
    повторно: так геометрия всех стадий гарантированно согласована.

    Обычный путь — OpenCV: он декодирует прямо в массив, и пик памяти на 68-Мп кадре
    ~390 МБ против ~660 МБ у Pillow (свой буфер плюс копия в numpy); пиксели совпадают
    бит в бит (оба — libjpeg-turbo). Pillow остаётся там, где он нужен по существу:
    встроенный ICC-профиль не sRGB (например, Adobe RGB) переводится в sRGB — OpenCV цветом
    не управляет; CMYK и 16-битные PNG в оттенках серого.
    """
    kind = kind_of(path)
    if kind in RAW_KINDS:
        from photoranker.imaging.raw import load_raw

        return apply_orientation(load_raw(path), orientation)
    with Image.open(path) as header:  # только заголовок: пиксели не читаются
        mode = header.mode
        needs_color_management = to_srgb and has_foreign_profile(header)
    pillow_only = kind in (Kind.HEIF, Kind.AVIF)  # OpenCV их не читает
    if pillow_only or needs_color_management or mode == "CMYK" or mode.startswith("I"):
        return apply_orientation(_load_with_pillow(path, to_srgb=to_srgb), orientation)
    rgb = cv2.imread(str(path), cv2.IMREAD_COLOR_RGB | cv2.IMREAD_IGNORE_ORIENTATION)
    if rgb is None:
        raise OSError(f"{path}: не удалось декодировать изображение")
    return apply_orientation(np.asarray(rgb, dtype=np.uint8), orientation)


def has_foreign_profile(img: Image.Image) -> bool:
    """Есть ли встроенный ICC-профиль, отличный от sRGB (повреждённый считается отсутствующим)."""
    icc = img.info.get("icc_profile")
    if not icc:
        return False
    try:
        description = ImageCms.getProfileDescription(ImageCms.ImageCmsProfile(io.BytesIO(icc)))
    except ImageCms.PyCMSError, OSError, ValueError:
        return False
    return "srgb" not in description.lower()


def _load_with_pillow(path: Path, *, to_srgb: bool) -> RGB8:
    with Image.open(path) as img:
        img.load()
        if img.mode.startswith("I"):
            # 16-битный PNG в оттенках серого: Pillow при convert("RGB") обрезал бы значения.
            raw = np.asarray(img).astype(np.float32)
            gray = np.clip(np.rint(raw / 257.0), 0, 255).astype(np.uint8)
            return np.repeat(gray[:, :, None], 3, axis=2)
        converted: Image.Image = _to_srgb(img) if to_srgb else img
        if converted.mode != "RGB":
            converted = converted.convert("RGB")
        return np.asarray(converted, dtype=np.uint8)


def _to_srgb(img: Image.Image) -> Image.Image:
    icc = img.info.get("icc_profile")
    if not icc:
        return img
    try:
        src = ImageCms.ImageCmsProfile(io.BytesIO(icc))
        if "srgb" in ImageCms.getProfileDescription(src).lower():
            return img
        converted = ImageCms.profileToProfile(img, src, _SRGB, outputMode="RGB")
    except ImageCms.PyCMSError, OSError, ValueError:
        return img
    return converted if converted is not None else img


def luminance(rgb: RGB8, *, strip_rows: int = 1024) -> Gray32:
    """Яркость Y′ (Rec. 709 по гамма-кодированным значениям) в float32, шкала 0..1.

    Считается полосами, чтобы не создавать float-копию всего RGB-изображения
    (для 24 Мп это 288 МБ)."""
    h, w = rgb.shape[:2]
    out = np.empty((h, w), dtype=np.float32)
    for y in range(0, h, strip_rows):
        strip = rgb[y : y + strip_rows].astype(np.float32)
        out[y : y + strip_rows] = cv2.transform(strip, _LUMA_MATRIX).reshape(strip.shape[:2])
    return out


_REDUCED_FLAGS = {
    1: cv2.IMREAD_COLOR,
    2: cv2.IMREAD_REDUCED_COLOR_2,
    4: cv2.IMREAD_REDUCED_COLOR_4,
    8: cv2.IMREAD_REDUCED_COLOR_8,
}


def load_working(path: Path, orientation: Orientation, stored: Size, max_side: int) -> RGB8:
    """Рабочая копия для моделей: канонический кадр, длинная сторона не больше max_side.

    JPEG декодируется сразу уменьшенным в 2, 4 или 8 раз (масштабирование в libjpeg-turbo
    при обратном DCT): для копии 1280 px из 24-Мп кадра полный кадр не нужен, это в разы
    быстрее и в разы меньше памяти. Остаток уменьшения — усреднением по площади. Кадры с
    ICC-профилем не sRGB, CMYK, PNG, HEIC и RAW идут полным путём load_rgb."""
    target = orientation.oriented_size(stored).fit_within(max_side)
    fast = False
    if kind_of(path) is Kind.JPEG:  # RAW Pillow открыл бы как TIFF и дал бы миниатюру
        with Image.open(path) as header:
            fast = (
                header.format in ("JPEG", "MPO")
                and header.mode in ("RGB", "L")
                and not has_foreign_profile(header)
            )
    if not fast:
        return resize_area(load_rgb(path, orientation), target)
    factor = 1
    for k in (8, 4, 2):
        if stored.long_side / k >= target.long_side:
            factor = k
            break
    bgr = cv2.imread(str(path), _REDUCED_FLAGS[factor] | cv2.IMREAD_IGNORE_ORIENTATION)
    if bgr is None:
        raise OSError(f"{path}: не удалось декодировать изображение")
    rgb = np.asarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB, dst=bgr), dtype=np.uint8)
    return resize_area(apply_orientation(rgb, orientation), target)


def reduced_luminance(rgb: RGB8, size: Size, *, strip_rows: int = 512) -> Gray32:
    """Яркость сразу в размере size (уменьшение усреднением по площади).

    Полосами считается Y′ и сжимается по ширине, затем результат сжимается по высоте.
    Усреднение по площади в OpenCV разделимо, поэтому это то же, что
    cv2.resize(luminance(rgb), size, INTER_AREA), но без float-копии всего кадра (для 68 Мп —
    272 МБ). При обычных коэффициентах совпадение бит в бит; при уменьшении в десятки раз
    порядок сложения другой, расхождение — на уровне округления float32 (~10⁻⁶).
    Проверено тестом test_reduced_luminance_matches_full."""
    h, w = rgb.shape[:2]
    if (size.width, size.height) == (w, h):
        return luminance(rgb)
    if size.width > w or size.height > h:
        raise ValueError(
            f"reduced_luminance только уменьшает: {w}×{h} → {size.width}×{size.height}"
        )
    narrow = np.empty((h, size.width), dtype=np.float32)
    for y in range(0, h, strip_rows):
        strip = luminance(rgb[y : y + strip_rows])
        narrow[y : y + strip_rows] = cv2.resize(
            strip, (size.width, strip.shape[0]), interpolation=cv2.INTER_AREA
        )
    return np.asarray(
        cv2.resize(narrow, (size.width, size.height), interpolation=cv2.INTER_AREA),
        dtype=np.float32,
    )


def resize_area(rgb: RGB8, size: Size) -> RGB8:
    """Уменьшение усреднением по площади: без муара и согласовано с Rescale."""
    if (rgb.shape[1], rgb.shape[0]) == (size.width, size.height):
        return rgb
    resized = cv2.resize(rgb, (size.width, size.height), interpolation=cv2.INTER_AREA)
    return np.asarray(resized, dtype=np.uint8)
