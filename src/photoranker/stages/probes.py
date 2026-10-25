"""Пробы лиц: карта резкости рамки каждого лица в полном разрешении.

Карта кадра считается в 8 Мп: на 24–68-Мп кадре глаз занимает в ней долю плитки, и
«чуть мягкий глаз», видимый только на 100 %, она не различит. Проба — тот же алгоритм
на кропе лица в полном разрешении с мелкими плитками.

Стадия идёт в одной задаче с картой кадра и лицами: всем нужен кадр в полном
разрешении, и он декодируется один раз. Цели фокуса собираются позже (после моделей на
GPU), но лица известны уже здесь, а тела и предметы крупные — им хватает карты кадра.

- Рамка пробы — рамка лица плюс margin с каждой стороны (лоб, волосы, уши — тоже края).
- Плитка — так, чтобы поперёк лица было около tiles_across плиток (16–64 px): глаз
  (≈ 0,2–0,25 ширины лица) накрывают 2–3 плитки.
- Шум — по всему кадру в полном разрешении, полосами (estimate_noise_sigma_rgb): у кропа
  лица своя оценка ненадёжна — текстура кожи похожа на шум.
- Проба крупнее max_megapixels (лицо во весь кадр 68 Мп) считается уменьшенной.
"""

import math
from dataclasses import dataclass, replace
from typing import Any, ClassVar

from photoranker.analysis.sharpness import SharpnessParams
from photoranker.analysis.sharpness.maps import probe_map
from photoranker.analysis.sharpness.noise import estimate_noise_sigma_rgb
from photoranker.domain.geometry import Box, Size
from photoranker.domain.sharpness import FaceProbes, SharpnessMap
from photoranker.imaging.decode import RGB8
from photoranker.pipeline.roles import FACE_PROBES, FACES, Role
from photoranker.pipeline.stage import PhotoContext, PhotoStage

MIN_TILE, MAX_TILE = 16, 64


@dataclass(frozen=True)
class FaceProbeStage(PhotoStage[FaceProbes]):
    implementation: ClassVar[str] = "probes.faces"
    version: ClassVar[int] = 2  # 2: карта резкости с гистерезисом по всему кадру
    provides: ClassVar[Role[Any]] = FACE_PROBES
    requires: ClassVar[tuple[Role[Any], ...]] = (FACES,)

    settings: SharpnessParams = SharpnessParams()  # плитка подбирается под лицо
    margin: float = 0.25  # к рамке лица с каждой стороны, доля её размера
    min_face: float = 32.0  # px канонического кадра; мельче — без пробы
    tiles_across: int = 12
    max_megapixels: float = 4.0

    def tile_for(self, face_px: float) -> int:
        """Плитка для лица face_px пикселей карты пробы."""
        return min(MAX_TILE, max(MIN_TILE, round(face_px / self.tiles_across)))

    def probe(self, rgb: RGB8, box: Box, frame: Size, noise: float) -> SharpnessMap:
        """Проба рамки box (лица или головы животного): рамка с полями, плитка — под неё."""
        size = max(box.width, box.height)
        window = box.expanded(1 + 2 * self.margin).clip(frame)
        scale = min(1.0, math.sqrt(self.max_megapixels * 1e6 / max(window.area, 1.0)))
        params = replace(self.settings, tile=self.tile_for(size * scale))
        return probe_map(rgb, window, params, noise_sigma=noise, max_megapixels=self.max_megapixels)

    def run(self, ctx: PhotoContext) -> FaceProbes:
        faces = ctx.require(FACES)
        frame = ctx.record.size
        noise: float | None = None
        items: list[SharpnessMap | None] = []
        for face in faces.items:
            if max(face.box.width, face.box.height) < self.min_face:
                items.append(None)
                continue
            rgb = ctx.rgb()
            if noise is None:
                noise = estimate_noise_sigma_rgb(rgb)
            items.append(self.probe(rgb, face.box, frame, noise))
        return FaceProbes(noise, tuple(items))
