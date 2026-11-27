"""Восстановление резкости и шума нейросетью (docs/RESTORE.md): плитки, склейка, вклейка.

Сеть (Restormer, процесс моделей) считает плитки одного размера (TILE, сторона кратна 8):
форма входа не меняется — свёртки на видеокарте подбираются один раз. Область кадра режется
на плитки с перекрытием OVERLAP, края плиток при склейке гаснут косинусом — швов нет;
вокруг области берётся поле CONTEXT: сеть видит, что за краем, и край области не хуже
середины. Плитка у края кадра дополняется отражением.

Вклейка в полный кадр — со степенью (strength: 0 — исходник, 1 — результат сети) и мягкой
границей FEATHER внутри области (у края самого кадра граница не нужна): исправленное
переходит в исходное без ступеньки. Исходник не меняется никогда — результат пишется новым
файлом (JPEG q95, EXIF исходника с ориентацией 1: пиксели уже повёрнуты).

Модуль не зависит от сервера и моделей: сеть — функция run(плитки) → плитки.
"""

import io
import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import numpy.typing as npt
from PIL import Image

from photoranker.i18n import tr

TILE = 512
OVERLAP = 48
CONTEXT = 32
FEATHER = 24
MAX_SIDE = 4096  # сторона области за один раз (16 Мп — минута на видеокарте)
QUALITY = 95

Image8 = npt.NDArray[np.uint8]


@dataclass(frozen=True, slots=True)
class Mode:
    key: str
    model: str  # основа имени файла ONNX (или папка модели torch) в каталоге моделей
    half: bool  # fp16 на видеокарте (у шума — нет: расходится, docs/RESTORE.md)
    title: str
    hint: str
    engine: str = "onnx"  # onnx — процесс моделей ONNX Runtime; torch — среда с torch (OSEDiff)
    overlap: int = OVERLAP
    generative: bool = False  # дорисовывает детали (лица и мелкий текст могут измениться)
    max_out: int = MAX_SIDE  # сторона итога (после увеличения) за один раз


# название и подсказка вида — ключи словаря (docs/I18N.md): переводит server.restore.status
MODES: dict[str, Mode] = {
    m.key: m
    for m in (
        Mode(
            "defocus",
            "restormer-defocus",
            True,
            "Промах фокуса",
            "резкость ушла мимо: размыто равномерно, без направления (DPDD)",
        ),
        Mode(
            "motion",
            "restormer-motion",
            True,
            "Смаз, шевелёнка",
            "движение объекта или камеры: края размыты вдоль направления (GoPro)",
        ),
        Mode(
            "denoise",
            "restormer-denoise",
            False,
            "Шум",
            "зерно высокой светочувствительности (SIDD, настоящий шум камер)",
        ),
        Mode(
            "enhance",
            "osediff",
            True,
            "Улучшить детали (ИИ)",
            "OSEDiff: один шаг диффузии — резкость, мягкость, увеличение до ×4; детали"
            " дорисовываются",
            engine="torch",
            overlap=64,
            generative=True,
            max_out=3072,
        ),
    )
}
# увеличение у «Улучшить детали»; ×4 — родной режим OSEDiff (обучена и проверена на ×4)
SCALES = (1, 2, 4)
CHAINS = ("motion", "defocus", "denoise")  # что убрать перед улучшением (Restormer)
DAPE_SIZE = 384  # вход тегера подсказки OSEDiff

# находки анализа → вид исправления, который стоит предложить первым
SUGGEST = {
    "blur.subject_motion": "motion",
    "blur.camera_shake": "motion",
    "focus.missed": "defocus",
    "focus.soft_overall": "defocus",
}


@dataclass(frozen=True, slots=True)
class Box:
    """Область кадра в пикселях канонического кадра: [x0, x1) × [y0, y1)."""

    x0: int
    y0: int
    x1: int
    y1: int

    @property
    def w(self) -> int:
        return self.x1 - self.x0

    @property
    def h(self) -> int:
        return self.y1 - self.y0

    @classmethod
    def fit(
        cls,
        box: tuple[float, float, float, float],
        width: int,
        height: int,
        max_side: int = MAX_SIDE,
    ) -> Box:
        """Область внутри кадра, не больше max_side по каждой стороне (лишнее — поровну с
        краёв) и не меньше 16 px."""
        x0, y0, x1, y1 = (float(v) for v in box)
        if not all(math.isfinite(v) for v in (x0, y0, x1, y1)):
            raise ValueError(tr("область — четыре числа"))
        x0, x1 = sorted((x0, x1))
        y0, y1 = sorted((y0, y1))

        def side(a: float, b: float, limit: int) -> tuple[int, int]:
            a, b = max(0.0, a), min(float(limit), b)
            if b <= a:
                raise ValueError(tr("область вне кадра"))
            if b - a > max_side:
                c = (a + b) / 2
                a, b = c - max_side / 2, c + max_side / 2
            lo, hi = math.floor(a), math.ceil(b)
            if hi - lo < 16:  # слишком мала — 16 px вокруг её середины, внутри кадра
                lo = max(0, min(limit - 16, (lo + hi) // 2 - 8))
                hi = min(limit, lo + 16)
            return lo, hi

        x0i, x1i = side(x0, x1, width)
        y0i, y1i = side(y0, y1, height)
        if x1i <= x0i or y1i <= y0i:
            raise ValueError(tr("область вне кадра"))
        return cls(x0i, y0i, x1i, y1i)


def tile_origins(length: int, tile: int = TILE, overlap: int = OVERLAP) -> list[int]:
    """Начала плиток вдоль стороны length ≥ tile: шаг tile − overlap, последняя — у конца."""
    if length <= tile:
        return [0]
    step = tile - min(overlap, tile // 2)  # перекрытие — не больше половины плитки
    out = list(range(0, length - tile, step))
    out.append(length - tile)
    return sorted(set(out))


def _ramp(tile: int, overlap: int) -> npt.NDArray[np.float32]:
    """Вес вдоль стороны плитки: края (overlap) гаснут половиной косинуса, середина — 1."""
    w = np.ones(tile, np.float32)
    if overlap > 0:
        t = (np.arange(overlap, dtype=np.float32) + 0.5) / overlap
        edge = 0.5 - 0.5 * np.cos(np.pi * t)
        w[:overlap] = edge
        w[-overlap:] = edge[::-1]
    return w


def plan(box: Box, width: int, height: int, *, context: int = CONTEXT) -> Box:
    """Что вырезать из кадра: область с полем контекста, обрезанным краями кадра."""
    return Box(
        max(0, box.x0 - context),
        max(0, box.y0 - context),
        min(width, box.x1 + context),
        min(height, box.y1 + context),
    )


def tiles_for(h: int, w: int, tile: int = TILE, overlap: int = OVERLAP) -> int:
    hh, ww = max(h, tile), max(w, tile)
    return len(tile_origins(hh, tile, overlap)) * len(tile_origins(ww, tile, overlap))


def restore_image(
    image: Image8,
    run: Callable[[Image8], Image8],
    *,
    tile: int = TILE,
    overlap: int = OVERLAP,
    batch: int = 1,
    progress: Callable[[int, int], None] | None = None,
    cancelled: Callable[[], bool] | None = None,
) -> Image8:
    """Изображение целиком — плитками tile × tile с перекрытием overlap; меньше плитки —
    дополняется отражением. run — сеть: (N, tile, tile, 3) uint8 → то же. Отмена — между
    пачками (InterruptedError)."""
    if tile % 8:
        raise ValueError("плитка — кратная 8")  # i18n: нет — ошибка программы
    overlap = min(overlap, tile // 2)
    h, w = image.shape[:2]
    padded = image
    if h < tile or w < tile:
        ph, pw = max(0, tile - h), max(0, tile - w)
        mode: Literal["reflect", "symmetric", "edge"] = "reflect"
        if h < 2 or w < 2:
            mode = "edge"
        elif ph >= h or pw >= w:
            mode = "symmetric"  # отражение не длиннее самой картинки
        padded = np.pad(image, ((0, ph), (0, pw), (0, 0)), mode=mode)
    hh, ww = padded.shape[:2]
    ys, xs = tile_origins(hh, tile, overlap), tile_origins(ww, tile, overlap)
    ramp = _ramp(tile, overlap)
    acc = np.zeros((hh, ww, 3), np.float32)
    weight = np.zeros((hh, ww), np.float32)
    jobs = [(y, x) for y in ys for x in xs]
    total = len(jobs)
    done = 0
    for start in range(0, total, max(1, batch)):
        if cancelled is not None and cancelled():
            raise InterruptedError("отменено")  # i18n: нет — задача просто отменена
        part = jobs[start : start + max(1, batch)]
        tiles = np.stack([padded[y : y + tile, x : x + tile] for y, x in part])
        out = run(np.ascontiguousarray(tiles))
        for (y, x), t in zip(part, out, strict=True):
            # у края изображения плитка не гаснет: там её не с чем смешивать
            wy = ramp.copy()
            wx = ramp.copy()
            if y == 0:
                wy[:overlap] = 1
            if y + tile >= hh:
                wy[-overlap:] = 1
            if x == 0:
                wx[:overlap] = 1
            if x + tile >= ww:
                wx[-overlap:] = 1
            wgt = np.outer(wy, wx)
            acc[y : y + tile, x : x + tile] += t.astype(np.float32) * wgt[..., None]
            weight[y : y + tile, x : x + tile] += wgt
        done += len(part)
        if progress is not None:
            progress(done, total)
    result = acc / np.maximum(weight, 1e-6)[..., None]
    return np.clip(np.floor(result[:h, :w] + 0.5), 0, 255).astype(np.uint8)


def restore_region(
    frame: Image8,
    box: Box,
    run: Callable[[Image8], Image8],
    **kwargs: object,
) -> Image8:
    """Восстановленная область box кадра frame (с полем контекста вокруг) — её размера."""
    h, w = frame.shape[:2]
    outer = plan(box, w, h)
    crop = np.ascontiguousarray(frame[outer.y0 : outer.y1, outer.x0 : outer.x1])
    restored = restore_image(crop, run, **kwargs)  # type: ignore[arg-type]
    dy, dx = box.y0 - outer.y0, box.x0 - outer.x0
    return restored[dy : dy + box.h, dx : dx + box.w]


def blend_mask(
    box: Box, width: int, height: int, feather: int = FEATHER
) -> npt.NDArray[np.float32]:
    """Доля результата внутри области: 1 в середине, к краю области (не кадра) гаснет
    косинусом на feather px — исправленное переходит в исходное без ступеньки."""

    def axis(lo: int, hi: int, limit: int) -> npt.NDArray[np.float32]:
        n = hi - lo
        a = np.ones(n, np.float32)
        f = min(feather, n // 2)
        if f > 0:
            t = (np.arange(f, dtype=np.float32) + 0.5) / f
            edge = 0.5 - 0.5 * np.cos(np.pi * t)
            if lo > 0:
                a[:f] = np.minimum(a[:f], edge)
            if hi < limit:
                a[-f:] = np.minimum(a[-f:], edge[::-1])
        return a

    return np.outer(axis(box.y0, box.y1, height), axis(box.x0, box.x1, width))


def composite(
    frame: Image8, box: Box, restored: Image8, strength: float, feather: int = FEATHER
) -> Image8:
    """Кадр с вклеенной областью: результат сети со степенью strength и мягкой границей."""
    if restored.shape[:2] != (box.h, box.w):
        raise ValueError("размер результата не совпадает с областью")  # i18n: нет
    s = float(min(1.0, max(0.0, strength)))
    h, w = frame.shape[:2]
    out = frame.copy()
    alpha = (blend_mask(box, w, h, feather) * s)[..., None]
    region = frame[box.y0 : box.y1, box.x0 : box.x1].astype(np.float32)
    mixed = region * (1 - alpha) + restored.astype(np.float32) * alpha
    out[box.y0 : box.y1, box.x0 : box.x1] = np.clip(np.floor(mixed + 0.5), 0, 255).astype(np.uint8)
    return out


def upscale(image: Image8, scale: int) -> Image8:
    """Увеличение в scale раз (бикубически — как OSEDiff перед сетью); 1 — как есть."""
    if scale == 1:
        return image
    h, w = image.shape[:2]
    out = Image.fromarray(image).resize((w * scale, h * scale), Image.Resampling.BICUBIC)
    return np.ascontiguousarray(np.asarray(out, np.uint8))


def adain(target: Image8, source: Image8) -> Image8:
    """Цвет итога — по исходнику (AdaIN OSEDiff: среднее и разброс каждого канала): диффузия
    сдвигает тон, а менять его — не её дело."""
    t = target.astype(np.float32)
    s = source.astype(np.float32)
    tm, ts = t.mean(axis=(0, 1)), t.std(axis=(0, 1)) + 1e-5
    sm, ss = s.mean(axis=(0, 1)), s.std(axis=(0, 1)) + 1e-5
    out: npt.NDArray[np.float32] = (t - tm) / ts * ss + sm
    result: Image8 = np.clip(np.floor(out + 0.5), 0, 255).astype(np.uint8)
    return result


def dape_input(image: Image8) -> Image8:
    """Вход тегера подсказки: область DAPE_SIZE × DAPE_SIZE (билинейно со сглаживанием — как
    torchvision Resize у OSEDiff)."""
    out = Image.fromarray(image).resize((DAPE_SIZE, DAPE_SIZE), Image.Resampling.BILINEAR)
    return np.ascontiguousarray(np.asarray(out, np.uint8))


def source_exif(source: Path) -> bytes | None:
    """EXIF исходного файла с ориентацией 1 (пиксели результата уже повёрнуты) — или None."""
    try:
        with Image.open(source) as img:
            exif = img.getexif()
            if not exif:
                return None
            exif[0x0112] = 1  # Orientation
            return bytes(exif.tobytes())
    except OSError, ValueError:
        return None


def encode_jpeg(image: Image8, exif: bytes | None = None, quality: int = QUALITY) -> bytes:
    buf = io.BytesIO()
    kwargs: dict[str, object] = {"format": "JPEG", "quality": quality, "subsampling": 0}
    if exif:
        kwargs["exif"] = exif
    Image.fromarray(image).save(buf, **kwargs)  # type: ignore[arg-type]
    return buf.getvalue()
