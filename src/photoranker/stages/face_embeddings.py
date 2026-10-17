"""Эмбеддинги лиц SFace (OpenCV Zoo, Apache-2.0) — для узнавания людей, только при включённом
узнавании библиотеки (PLATFORM, решение 3; docs/GROUPS.md, раздел 5).

Лицо выравнивается по пяти точкам YuNet (глаза, нос, углы рта) в квадрат 112×112 —
cv2.FaceRecognizerSF.alignCrop, — и MobileFaceNet даёт вектор 128. Точки — именно
детектора, а не уточнённые сеткой FaceMesh, которые хранятся у лица: SFace учили на
выравнивании YuNet, а точки сетки на трудных лицах (подмигивание, поворот) «плавают» на
десятки пикселей — замер 2026-10-11: один и тот же снимок, уменьшенный на 15 %, по точкам
сетки — сходство 0,19, по точкам YuNet — 0,89. Поэтому лица находятся заново (YuNet на
рабочей копии ≤ 1280 px) и сопоставляются с лицами кадра по перекрытию рамок.
Мелкие (короче min_side px) и неуверенные лица не берутся: по ним узнавание ошибается
чаще, чем помогает.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

import cv2
import numpy as np

from photoranker.assets import SFACE, verify
from photoranker.domain.geometry import Box, Size
from photoranker.domain.people import FaceEmbeddings, FaceVector
from photoranker.domain.subjects import Face
from photoranker.imaging.decode import RGB8, resize_area
from photoranker.imaging.opencv_io import read_buffer
from photoranker.pipeline.models import default_models_dir
from photoranker.pipeline.roles import FACE_EMBEDDINGS, FACES, Role
from photoranker.pipeline.stage import PhotoContext, PhotoStage

_RECOGNIZERS: dict[Path, Any] = {}


def recognizer(models_dir: Path) -> Any:
    key = models_dir.resolve()
    if key not in _RECOGNIZERS:
        verify(SFACE, models_dir)
        level = cv2.utils.logging.getLogLevel()
        # «Targets are not supported by the new graph engine» — SFace всё равно на CPU
        cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)
        try:
            _RECOGNIZERS[key] = cv2.FaceRecognizerSF.create(
                "onnx", read_buffer(SFACE.path(models_dir)), np.empty(0, np.uint8)
            )
        finally:
            cv2.utils.logging.setLogLevel(level)
    return _RECOGNIZERS[key]


def detector_rows(rgb: RGB8, side: int) -> np.ndarray:
    """Лица YuNet на копии ≤ side px: (N, 15) — рамка, пять точек, уверенность — в пикселях
    исходного кадра."""
    from photoranker.stages.faces import face_models

    h, w = rgb.shape[:2]
    k = min(1.0, side / max(h, w))
    small = rgb if k == 1.0 else resize_area(rgb, Size(round(w * k), round(h * k)))
    rows = face_models(default_models_dir()).detect(small, 0.6, 0.3).copy()
    rows[:, :14] /= k
    return rows


def match_row(face: Face, rows: np.ndarray) -> np.ndarray | None:
    """Строка YuNet того же лица — с наибольшим перекрытием рамок (не меньше 0,3)."""
    best, best_iou = None, 0.3
    for row in rows:
        x, y, w, h = (float(v) for v in row[:4])
        iou = face.box.iou(Box(x, y, x + w, y + h))
        if iou >= best_iou:
            best, best_iou = row, iou
    return None if best is None else best[None].astype(np.float32)


@dataclass(frozen=True)
class FaceEmbeddingStage(PhotoStage[FaceEmbeddings]):
    implementation: ClassVar[str] = "faces.sface"
    version: ClassVar[int] = 1
    provides: ClassVar[Role[Any]] = FACE_EMBEDDINGS
    requires: ClassVar[tuple[Role[Any], ...]] = (FACES,)

    min_side: float = 40.0
    min_score: float = 0.6
    detect_side: int = 1280

    def params(self) -> dict[str, object]:
        return {**super().params(), "model": f"{SFACE.name}@{SFACE.sha256[:16]}"}

    def run(self, ctx: PhotoContext) -> FaceEmbeddings:
        faces = ctx.require(FACES)
        if not faces.items:
            return FaceEmbeddings(f"{SFACE.name}@{SFACE.sha256[:16]}", ())
        model = recognizer(default_models_dir())
        rgb = ctx.rgb()
        rows = detector_rows(rgb, self.detect_side)
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        out: list[FaceVector | None] = []
        for face in faces.items:
            row = match_row(face, rows)
            small = min(face.box.width, face.box.height) < self.min_side
            if row is None or small or face.score < self.min_score:
                out.append(None)
                continue
            aligned = model.alignCrop(bgr, row)
            v = np.asarray(model.feature(aligned), np.float32).reshape(-1)
            unit = (v / max(float(np.linalg.norm(v)), 1e-12)).astype(np.float32)
            out.append(FaceVector(unit))
        return FaceEmbeddings(f"{SFACE.name}@{SFACE.sha256[:16]}", tuple(out))
