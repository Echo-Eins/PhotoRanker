"""Общие данные тестов.

Реальные фотографии — из skimage.data (CC0 и общественное достояние). Синтетика
допускается только для калибровки измерительных приборов (ступенька с известной σ,
белый шум с известной σ); свойства алгоритмов проверяются на реальных снимках.
"""

import math
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import numpy.typing as npt
import pytest
from PIL import ExifTags, Image, TiffImagePlugin
from skimage import data

from photoranker.assets import Asset, missing
from photoranker.imaging.decode import luminance
from photoranker.pipeline.models import default_models_dir

REAL_PHOTOS = ("astronaut", "camera", "chelsea", "coffee", "rocket")


def real_rgb(name: str) -> npt.NDArray[np.uint8]:
    img = getattr(data, name)()
    if img.ndim == 2:
        img = np.repeat(img[:, :, None], 3, axis=2)
    return np.ascontiguousarray(img)


def real_luminance(name: str) -> npt.NDArray[np.float32]:
    return luminance(real_rgb(name))


def blur(lum: npt.NDArray[np.float32], kernel: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
    out: npt.NDArray[np.float32] = cv2.filter2D(lum, -1, kernel, borderType=cv2.BORDER_REFLECT)
    return out


def disk_kernel(radius: int) -> npt.NDArray[np.float32]:
    """Расфокус: равномерный диск."""
    k = np.zeros((2 * radius + 1, 2 * radius + 1), np.float32)
    cv2.circle(k, (radius, radius), radius, 1.0, -1)
    return k / k.sum()


def motion_kernel(length: int, angle_deg: float) -> npt.NDArray[np.float32]:
    """Смаз движением: отрезок длины length под углом angle_deg (ось x — 0°, y вниз),
    с билинейной раскладкой по пикселям."""
    k = np.zeros((length + 2, length + 2), np.float32)
    c = (length + 1) / 2
    dx, dy = math.cos(math.radians(angle_deg)), math.sin(math.radians(angle_deg))
    for t in np.linspace(-(length - 1) / 2, (length - 1) / 2, length * 8):
        x, y = c + t * dx, c + t * dy
        x0, y0 = math.floor(x), math.floor(y)
        fx, fy = x - x0, y - y0
        k[y0, x0] += (1 - fx) * (1 - fy)
        k[y0, x0 + 1] += fx * (1 - fy)
        k[y0 + 1, x0] += (1 - fx) * fy
        k[y0 + 1, x0 + 1] += fx * fy
    return k / k.sum()


def angle_error_deg(measured_rad: float, expected_deg: float) -> float:
    """Разность направлений (не векторов): по модулю 180°, в [0, 90]."""
    return abs((math.degrees(measured_rad) - expected_deg + 90.0) % 180.0 - 90.0)


def write_jpeg(
    path: Path,
    rgb: npt.NDArray[np.uint8],
    *,
    orientation: int | None = None,
    taken: datetime | None = None,
    subsec: str | None = None,
    offset: str | None = None,
    camera: tuple[str, str] | None = None,
    exposure: tuple[int, int] | None = None,
    fmt: str = "JPEG",
) -> Path:
    """Снимок с EXIF, как от камеры."""
    exif = Image.Exif()
    if orientation is not None:
        exif[0x0112] = orientation
    if camera is not None:
        exif[0x010F], exif[0x0110] = camera
    sub = exif.get_ifd(ExifTags.IFD.Exif)
    if taken is not None:
        sub[0x9003] = taken.strftime("%Y:%m:%d %H:%M:%S")
    if subsec is not None:
        sub[0x9291] = subsec
    if offset is not None:
        sub[0x9011] = offset
    if exposure is not None:
        sub[0x829A] = TiffImagePlugin.IFDRational(*exposure)
    path.parent.mkdir(parents=True, exist_ok=True)
    kwargs = {"quality": 95} if fmt == "JPEG" else {}
    Image.fromarray(rgb).save(path, format=fmt, exif=exif, **kwargs)
    return path


@pytest.fixture
def photo_factory(tmp_path: Path) -> Callable[..., Path]:
    def make(rel: str, name: str = "astronaut", **kwargs: object) -> Path:
        return write_jpeg(tmp_path / "shoot" / rel, real_rgb(name), **kwargs)  # type: ignore[arg-type]

    return make


def models_ready(*assets: Asset) -> bool:
    """Можно ли считать настоящие модели: есть onnxruntime и нужные файлы (fetch-models);
    fp16 — необязателен, как и у приложения (assets.optional)."""
    from importlib.util import find_spec

    from photoranker.assets import required

    return find_spec("onnxruntime") is not None and not missing(
        required(assets), default_models_dir()
    )
