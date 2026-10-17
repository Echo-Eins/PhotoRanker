"""Лица и глаза: YuNet (детектор, 5 точек) и MediaPipe FaceMesh V2 + Blendshape V2 (478
точек, моргание) — на CPU через OpenCV DNN, без пакета mediapipe.

Стадия идёт в одной задаче с картой резкости: обеим нужен кадр в полном разрешении, и он
декодируется один раз. Полное разрешение нужно сетке: лицо в групповом снимке 24 Мп —
150–250 px, а на рабочей копии 1280 px от него осталось бы 30–50.

Ход (замеры и проверки — 2026-10-07, снимки CC0/PD с Wikimedia Commons):
1. YuNet на 640 и 1280 px по длинной стороне, находки сливаются (analysis.multiscale).
   Пределы YuNet: уверенно от ~13 px на входе, сверху до ~640 px (960 — уже теряется);
   два масштаба покрывают лица от ~60 px в кадре 6000 px до крупного плана.
2. Сетка — на кропе 256×256 из полного кадра, повёрнутом по глазам YuNet. Если модель не
   уверена, пробуются остальные три поворота кропа (FaceStage._mesh): у лица вверх
   ногами или на боку YuNet ставит глаза «как у стоящего» — на щёки, на нос.
3. Уточняющие проходы: кроп по точкам предыдущего, как у MediaPipe при сопровождении
   лица, пока растёт уверенность (FaceStage._converge). Они исправляют кроп, когда YuNet
   ошибся с рамкой или глазами (астронавт за стеклом шлема: 37 % → 2 % межзрачкового
   расстояния от эталона MediaPipe).
4. Blendshapes → моргание каждого глаза; по точкам век — просвет (EAR). Хранятся оба.

Совпадение с эталоном (пакет mediapipe на тех же лицах): точки — 0,6–3 % межзрачкового
расстояния, моргание — в пределах ~0,1; расхождения больше — на очках, сильных
поворотах и закрытых волосами лицах, где кроп эталона строит его собственный детектор.

Лицо, которое сетка не признала, остаётся, только если YuNet уверен (≥ confirmed_score):
у слабых находок без подтверждения это чаще шея или профиль без видимых глаз. Признание
сеткой тоже не безусловно: на затылке обе модели «видят» лицо, но неуверенно — см.
sure_logit и backed_score. Лица мельче
mesh_min_face сетку не проходят — остаются по детектору, глаза без оценки открытости.
"""

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

import cv2
import numpy as np
import numpy.typing as npt

from photoranker.analysis.facemesh import (
    BLENDSHAPE_SUBSET,
    BLINK_LEFT,
    BLINK_RIGHT,
    EYE_LEFT,
    EYE_RIGHT,
    MESH_INPUT,
    MESH_POINTS,
    MOUTH_LEFT,
    MOUTH_RIGHT,
    NOSE_TIP,
    ROI_SCALE,
    SMILE,
    EyeIndices,
    Roi,
    apply,
    crop_roi,
    eye_aperture,
    eye_width,
    head_pose,
    iris_height,
    roi_from_landmarks,
)
from photoranker.analysis.multiscale import Candidate, merge_multiscale, model_size
from photoranker.assets import FACE_ASSETS, FACE_LANDMARKER, YUNET, AssetError, verify
from photoranker.domain.geometry import Box, Point, Rescale, Size
from photoranker.domain.subjects import FACE5, EyeObservation, Face, Faces, Keypoints
from photoranker.imaging.decode import RGB8, resize_area
from photoranker.imaging.opencv_io import read_buffer, read_tflite
from photoranker.pipeline.models import default_models_dir
from photoranker.pipeline.roles import FACES, Role
from photoranker.pipeline.stage import PhotoContext, PhotoStage

EYE_RADIUS_PER_IOD = 0.24  # ширина глаза ≈ 0,48 межзрачкового расстояния — для глаз без сетки


@dataclass(frozen=True, slots=True)
class FaceDetection:
    """Находка YuNet в каноническом кадре; points — FACE5."""

    box: Box
    score: float
    points: npt.NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class MeshResult:
    xy: npt.NDArray[np.float64]  # (478, 2), канонический кадр
    logit: float  # логит присутствия лица в кропе

    @property
    def presence(self) -> float:
        return 1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, self.logit))))


class FaceModels:
    """Модели лиц одного процесса: файлы сверены с реестром (assets), сети созданы один раз.
    Не потокобезопасны — стадия исполняется в одном потоке процесса."""

    def __init__(self, models_dir: Path) -> None:
        for asset in FACE_ASSETS:
            verify(asset, models_dir)
        level = cv2.utils.logging.getLogLevel()
        # «Targets are not supported by the new graph engine» — YuNet всё равно на CPU.
        cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)
        try:
            self._yunet = cv2.FaceDetectorYN.create(
                "onnx",
                read_buffer(YUNET.path(models_dir)),
                np.empty(0, np.uint8),
                (320, 320),
                0.6,
                0.3,
                5000,
            )
            # Новый движок OpenCV 5 отдаёт у этих моделей только один выход из трёх.
            self._mesh = read_tflite(
                FACE_LANDMARKER.member(models_dir, "face_landmarks_detector.tflite")
            )
            self._blend = read_tflite(FACE_LANDMARKER.member(models_dir, "face_blendshapes.tflite"))
        finally:
            cv2.utils.logging.setLogLevel(level)
        outputs = set(self._mesh.getUnconnectedOutLayersNames())
        if not {"Identity", "Identity_1"} <= outputs:
            raise AssetError(f"у модели точек лица неожиданные выходы: {sorted(outputs)}")
        self.model_id = (
            f"{YUNET.name}@{YUNET.sha256[:16]}+{FACE_LANDMARKER.name}@{FACE_LANDMARKER.sha256[:16]}"
        )

    def detect(
        self, rgb: RGB8, score_threshold: float, nms_threshold: float
    ) -> npt.NDArray[np.float32]:
        """(N, 15): x, y, w, h, пять точек (x, y), уверенность — в пикселях входа."""
        h, w = rgb.shape[:2]
        self._yunet.setInputSize((w, h))
        self._yunet.setScoreThreshold(score_threshold)
        self._yunet.setNMSThreshold(nms_threshold)
        _, faces = self._yunet.detect(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        return np.zeros((0, 15), np.float32) if faces is None else np.asarray(faces, np.float32)

    def mesh(self, rgb: RGB8, roi: Roi) -> MeshResult:
        crop, affine = crop_roi(rgb, roi, MESH_INPUT)
        self._mesh.setInput((crop.astype(np.float32) / 255.0).transpose(2, 0, 1)[None])
        landmarks, presence = self._mesh.forward(["Identity", "Identity_1"])
        xy = apply(affine, np.asarray(landmarks).reshape(MESH_POINTS, 3)[:, :2])
        return MeshResult(xy, float(np.asarray(presence).reshape(-1)[0]))

    def expression(self, xy: npt.NDArray[np.float64]) -> Expression:
        """Моргание каждого глаза самого человека и улыбка (среднее углов рта), всё 0..1."""
        self._blend.setInput(xy[list(BLENDSHAPE_SUBSET)].astype(np.float32)[None])
        scores = np.clip(np.asarray(self._blend.forward()).reshape(-1), 0.0, 1.0)
        return Expression(
            blink_right=float(scores[BLINK_RIGHT]),
            blink_left=float(scores[BLINK_LEFT]),
            smile=float(scores[list(SMILE)].mean()),
        )


@dataclass(frozen=True, slots=True)
class Expression:
    blink_right: float
    blink_left: float
    smile: float


_MODELS: dict[Path, FaceModels] = {}


def face_models(models_dir: Path) -> FaceModels:
    key = models_dir.resolve()
    if key not in _MODELS:
        _MODELS[key] = FaceModels(models_dir)
    return _MODELS[key]


def to_detection(
    row: npt.NDArray[np.float32], to_canonical: Rescale, frame: Size
) -> FaceDetection | None:
    x, y, w, h = (float(v) for v in row[:4])
    box = to_canonical.box(Box(x, y, x + max(w, 0.0), y + max(h, 0.0))).clip(frame)
    if box.is_empty:
        return None
    points = to_canonical.xy(row[4:14].reshape(5, 2)).astype(np.float64)
    return FaceDetection(box, float(np.clip(row[14], 0.0, 1.0)), points)


def mesh_eye(
    xy: npt.NDArray[np.float64], eye: EyeIndices, blink: float, presence: float, rgb: RGB8
) -> EyeObservation:
    center = xy[eye.iris]
    return EyeObservation(
        center=Point(float(center[0]), float(center[1])),
        radius=max(0.5, eye_width(xy, eye) / 2),
        openness=1.0 - blink,
        confidence=presence,
        aperture=eye_aperture(xy, eye),
        iris=iris_height(rgb, xy, eye),
    )


def detector_face(det: FaceDetection) -> Face:
    """Лицо только по детектору: точки YuNet, глаза без оценки открытости."""
    iod = float(np.linalg.norm(det.points[0] - det.points[1]))
    radius = max(
        0.5, EYE_RADIUS_PER_IOD * iod if iod > 0 else 0.1 * max(det.box.width, det.box.height)
    )

    def eye(i: int) -> EyeObservation:
        return EyeObservation(
            Point(float(det.points[i, 0]), float(det.points[i, 1])), radius, None, det.score
        )

    landmarks = Keypoints(FACE5, det.points.astype(np.float32), np.full(5, det.score, np.float32))
    return Face(det.box, det.score, landmarks, eye_left=eye(1), eye_right=eye(0))


@dataclass(frozen=True)
class FaceStage(PhotoStage[Faces]):
    implementation: ClassVar[str] = "faces.yunet-facemesh"
    # 2: улыбка (Blendshape); 3: поза головы; 4: поза мелких лиц; 5: видна ли радужка
    version: ClassVar[int] = 5
    provides: ClassVar[Role[Any]] = FACES

    scales: tuple[int, ...] = (640, 1280)
    score_threshold: float = 0.6
    nms_threshold: float = 0.3
    confirmed_score: float = 0.9  # без подтверждения сеткой лицо остаётся только с такой
    mesh_min_face: float = 40.0  # px канонического кадра; мельче — без сетки
    presence: float = 0.5  # порог присутствия лица по сетке (как min_face_presence в MediaPipe)
    quick_logit: float = 8.0  # первый проход настолько уверен — другие повороты не нужны
    # Лицо принимается, если сетка уверена (логит ≥ sure_logit) или детектор уверен хотя бы
    # на backed_score. Затылок ребёнка: YuNet 0,61–0,62 и логит 4,0–4,9 — обе модели «видят»
    # лицо; настоящие лица в листве и в ладонях — 0,87 / 6,3 и 0,77 / 3,7; остальные
    # настоящие — логит 11,9–23,6 (замер 2026-10-07, ~25 лиц; уточнить по разметке).
    sure_logit: float = 8.0
    backed_score: float = 0.75
    max_refine: int = 4  # уточняющих проходов не больше
    converged_shift: float = 0.01  # сдвиг точек за проход, доля межзрачкового: сошлось

    def run(self, ctx: PhotoContext) -> Faces:
        models = face_models(default_models_dir())
        rgb = ctx.rgb()
        frame = ctx.record.size
        merged = merge_multiscale(self._candidates(models, rgb, frame))
        faces = [self._face(models, rgb, c.value) for c in merged]
        return Faces(models.model_id, tuple(f for f in faces if f is not None))

    def _candidates(
        self, models: FaceModels, rgb: RGB8, frame: Size
    ) -> list[Candidate[FaceDetection]]:
        base_size = frame.fit_within(max(self.scales))
        base = resize_area(rgb, base_size)
        out = []
        for scale in self.scales:
            size = frame.fit_within(scale)
            image = base if size == base_size else resize_area(base, size)
            to_canonical = Rescale(size, frame)
            for row in models.detect(image, self.score_threshold, self.nms_threshold):
                det = to_detection(row, to_canonical, frame)
                if det is None:
                    continue
                keypoints = Keypoints(
                    FACE5, det.points.astype(np.float32), np.full(5, det.score, np.float32)
                )
                side = model_size(det.box, frame, size.long_side)
                out.append(Candidate("face", det.box, det.score, scale, side, None, keypoints, det))
        return out

    def _mesh(self, models: FaceModels, rgb: RGB8, roi: Roi) -> MeshResult | None:
        """Сетка в лучшей ориентации или None, если лица в кропе нет.

        Ориентация по глазам YuNet верна для лиц, близких к вертикали; при логите ≥
        quick_logit она принимается сразу (ни разу не ошиблась на проверочных лицах). Иначе
        пробуются все четыре поворота кропа, каждый уточняется, и выбирается максимум
        уточнённого логита: у неверной ориентации он доходил до 7,4, но ни разу не превысил
        логит верной. Лежащее лицо YuNet находит с глазами «как у стоящего», и сетка на
        таком кропе даёт присутствие ~0,8 — порогом его не отсеять, только сравнением."""
        first = models.mesh(rgb, roi)
        raw = (
            [first]
            if first.logit >= self.quick_logit
            else [first, *(models.mesh(rgb, roi.turned(k * math.pi / 2)) for k in (1, 2, 3))]
        )
        refined = [models.mesh(rgb, roi_from_landmarks(m.xy)) for m in raw]
        best = max(refined, key=lambda m: m.logit)
        if best.presence < self.presence:
            fallback = max(raw, key=lambda m: m.logit)
            return fallback if fallback.presence >= self.presence else None
        return self._converge(models, rgb, best)

    def _converge(self, models: FaceModels, rgb: RGB8, mesh: MeshResult) -> MeshResult:
        """Уточнять дальше, пока логит растёт: из рыхлого кропа (рамка детектора шире лица,
        лицо за бликами) сетка выходит на уверенное решение за 2–4 прохода (астронавт за
        стеклом шлема: 2,1 → 4,0 → 12,2 → 15,1 — и только тогда подмигивание видно верно).
        У хороших лиц точки сходятся сразу (замер — сдвиг 0,1–0,5 % межзрачкового за
        проход; остановка — при сдвиге < converged_shift), а у некоторых логит после пика
        падает — поэтому остаётся лучший проход, а не последний."""
        for _ in range(self.max_refine - 1):
            nxt = models.mesh(rgb, roi_from_landmarks(mesh.xy))
            if nxt.logit <= mesh.logit:
                break
            iod = float(np.linalg.norm(mesh.xy[EYE_RIGHT.iris] - mesh.xy[EYE_LEFT.iris]))
            shift = float(np.linalg.norm(nxt.xy - mesh.xy, axis=1).mean()) / max(iod, 1e-6)
            mesh = nxt
            if shift < self.converged_shift:
                break
        return mesh

    def _face(self, models: FaceModels, rgb: RGB8, det: FaceDetection) -> Face | None:
        size = max(det.box.width, det.box.height)
        if size < self.mesh_min_face:
            return detector_face(det)
        right, left = det.points[0], det.points[1]
        roi = Roi(
            det.box.center, ROI_SCALE * size, math.atan2(left[1] - right[1], left[0] - right[0])
        )
        mesh = self._mesh(models, rgb, roi)
        if mesh is None or (mesh.logit < self.sure_logit and det.score < self.backed_score):
            return detector_face(det) if det.score >= self.confirmed_score else None
        ex = models.expression(mesh.xy)
        xy = mesh.xy
        points = xy[[EYE_RIGHT.iris, EYE_LEFT.iris, NOSE_TIP, MOUTH_RIGHT, MOUTH_LEFT]]
        landmarks = Keypoints(
            FACE5, points.astype(np.float32), np.full(5, mesh.presence, np.float32)
        )
        return Face(
            det.box,
            det.score,
            landmarks,
            eye_left=mesh_eye(xy, EYE_LEFT, ex.blink_left, mesh.presence, rgb),
            eye_right=mesh_eye(xy, EYE_RIGHT, ex.blink_right, mesh.presence, rgb),
            head_pose=head_pose(xy, Size(rgb.shape[1], rgb.shape[0])),
            smile=ex.smile,
        )
