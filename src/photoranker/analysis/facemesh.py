"""Геометрия сетки лица MediaPipe FaceMesh V2 (478 точек): кроп, рамка по точкам, веки.

Чистые функции без моделей; модели исполняет stages/faces.py. Пред- и постобработка
повторяют графы MediaPipe (face_landmarks_detector_graph.cc, face_blendshapes_graph.cc):
- вход модели точек — квадрат 256×256 вокруг лица, повёрнутый так, чтобы линия глаз была
  горизонтальной (карточка модели: крен не больше 8°), со стороной 1,5 размера лица;
  значения — RGB в [0, 1];
- выход — 478 точек в пикселях входа и логит присутствия лица;
- рамка для уточняющего прохода строится по самим точкам: рамка всех точек по осям
  кадра, крен — по линии 33 → 263, сторона — 1,5 большей стороны;
- вход модели blendshapes — 146 точек (x, y) в пикселях кадра.

Координаты — непрерывные, как во всём проекте: пиксель i занимает [i, i + 1).
«Правый», «левый» — стороны самого человека; проверено на снимках: точки 33/133/468 у
человека анфас лежат на снимке слева — это его правый глаз; eyeBlinkLeft закрывается при
подмигивании левым глазом.
"""

import math
from dataclasses import dataclass

import cv2
import numpy as np
import numpy.typing as npt

from photoranker.domain.geometry import Point, Size
from photoranker.domain.subjects import HeadPose
from photoranker.imaging.decode import RGB8, luminance, resize_area

MESH_POINTS = 478
MESH_INPUT = 256
ROI_SCALE = 1.5
IRIS_RIGHT, IRIS_LEFT = 468, 473
NOSE_TIP = 1
MOUTH_RIGHT, MOUTH_LEFT = 61, 291
ROLL_LINE = (33, 263)  # по ним MediaPipe выравнивает лицо


# Жёсткие точки канонической модели лица MediaPipe (face_geometry/data/canonical_face_model.obj,
# Apache-2.0; сантиметры, y вверх, z к зрителю): лоб, переносица, нос, уголки глаз, скулы.
# Рта и подбородка нет: смех и речь двигают челюсть, и наклон головы «уезжал» бы.
POSE_MODEL: dict[int, tuple[float, float, float]] = {
    10: (0.0, 8.261778, 4.481535),
    151: (0.0, 6.54539, 5.027311),
    9: (0.0, 4.885979, 5.385258),
    168: (0.0, 3.271027, 5.236015),
    6: (0.0, 2.473255, 5.788627),
    197: (0.0, 1.728369, 6.31675),
    195: (0.0, 1.059413, 6.774605),
    5: (0.0, 0.365669, 7.24287),
    4: (0.0, -0.46317, 7.58658),
    1: (0.0, -1.126865, 7.475604),
    33: (-4.445859, 2.663991, 3.173422),
    133: (-1.856432, 2.585245, 3.757904),
    362: (1.856432, 2.585245, 3.757904),
    263: (4.445859, 2.663991, 3.173422),
    234: (-7.664182, 0.673132, -2.435867),
    454: (7.664182, 0.673132, -2.435867),
    127: (-7.743095, 2.364999, -2.005167),
    356: (7.743095, 2.364999, -2.005167),
    98: (-1.405627, -1.714196, 5.241087),
    327: (1.405627, -1.714196, 5.241087),
}


@dataclass(frozen=True, slots=True)
class EyeIndices:
    corners: tuple[int, int]
    lids: tuple[tuple[int, int], tuple[int, int]]  # пары «верхнее веко — нижнее»
    iris: int
    upper: tuple[int, ...]  # край верхнего века от наружного уголка к внутреннему
    lower: tuple[int, ...]  # край нижнего века, так же


EYE_RIGHT = EyeIndices(
    corners=(33, 133),
    lids=((160, 144), (158, 153)),
    iris=IRIS_RIGHT,
    upper=(246, 161, 160, 159, 158, 157, 173),
    lower=(7, 163, 144, 145, 153, 154, 155),
)
EYE_LEFT = EyeIndices(
    corners=(263, 362),
    lids=((385, 380), (387, 373)),
    iris=IRIS_LEFT,
    upper=(466, 388, 387, 386, 385, 384, 398),
    lower=(249, 390, 373, 374, 380, 381, 382),
)

BLENDSHAPE_SUBSET = (
    0, 1, 4, 5, 6, 7, 8, 10, 13, 14, 17, 21, 33, 37, 39, 40, 46, 52, 53, 54, 55, 58, 61, 63,
    65, 66, 67, 70, 78, 80, 81, 82, 84, 87, 88, 91, 93, 95, 103, 105, 107, 109, 127, 132, 133,
    136, 144, 145, 146, 148, 149, 150, 152, 153, 154, 155, 157, 158, 159, 160, 161, 162, 163,
    168, 172, 173, 176, 178, 181, 185, 191, 195, 197, 234, 246, 249, 251, 263, 267, 269, 270,
    276, 282, 283, 284, 285, 288, 291, 293, 295, 296, 297, 300, 308, 310, 311, 312, 314, 317,
    318, 321, 323, 324, 332, 334, 336, 338, 356, 361, 362, 365, 373, 374, 375, 377, 378, 379,
    380, 381, 382, 384, 385, 386, 387, 388, 389, 390, 397, 398, 400, 402, 405, 409, 415, 454,
    466, 468, 469, 470, 471, 472, 473, 474, 475, 476, 477,
)  # fmt: skip
BLENDSHAPE_NAMES = (
    "_neutral", "browDownLeft", "browDownRight", "browInnerUp", "browOuterUpLeft",
    "browOuterUpRight", "cheekPuff", "cheekSquintLeft", "cheekSquintRight", "eyeBlinkLeft",
    "eyeBlinkRight", "eyeLookDownLeft", "eyeLookDownRight", "eyeLookInLeft", "eyeLookInRight",
    "eyeLookOutLeft", "eyeLookOutRight", "eyeLookUpLeft", "eyeLookUpRight", "eyeSquintLeft",
    "eyeSquintRight", "eyeWideLeft", "eyeWideRight", "jawForward", "jawLeft", "jawOpen",
    "jawRight", "mouthClose", "mouthDimpleLeft", "mouthDimpleRight", "mouthFrownLeft",
    "mouthFrownRight", "mouthFunnel", "mouthLeft", "mouthLowerDownLeft", "mouthLowerDownRight",
    "mouthPressLeft", "mouthPressRight", "mouthPucker", "mouthRight", "mouthRollLower",
    "mouthRollUpper", "mouthShrugLower", "mouthShrugUpper", "mouthSmileLeft", "mouthSmileRight",
    "mouthStretchLeft", "mouthStretchRight", "mouthUpperDownLeft", "mouthUpperDownRight",
    "noseSneerLeft", "noseSneerRight",
)  # fmt: skip
BLINK_RIGHT = BLENDSHAPE_NAMES.index("eyeBlinkRight")
BLINK_LEFT = BLENDSHAPE_NAMES.index("eyeBlinkLeft")
SMILE = (BLENDSHAPE_NAMES.index("mouthSmileLeft"), BLENDSHAPE_NAMES.index("mouthSmileRight"))

Affine = npt.NDArray[np.float64]  # (2, 3): непрерывные координаты кропа → кадра


@dataclass(frozen=True, slots=True)
class Roi:
    """Повёрнутый квадрат в кадре: центр, сторона, угол (рад) оси x кропа к оси x кадра."""

    center: Point
    side: float
    angle: float

    def turned(self, radians: float) -> Roi:
        return Roi(self.center, self.side, self.angle + radians)


def roi_affine(roi: Roi, size: int) -> Affine:
    """p = c + A·(u − size/2), A = (side/size)·R(angle)."""
    ca, sa = math.cos(roi.angle), math.sin(roi.angle)
    a = np.array([[ca, -sa], [sa, ca]]) * (roi.side / size)
    t = np.array([roi.center.x, roi.center.y]) - a @ np.array([size / 2, size / 2])
    return np.hstack([a, t[:, None]])


def apply(affine: Affine, xy: npt.ArrayLike) -> npt.NDArray[np.float64]:
    pts = np.asarray(xy, np.float64).reshape(-1, 2)
    out: npt.NDArray[np.float64] = pts @ affine[:, :2].T + affine[:, 2]
    return out


def crop_roi(rgb: RGB8, roi: Roi, size: int = MESH_INPUT) -> tuple[RGB8, Affine]:
    """Повёрнутый квадрат roi → изображение size×size и карта «кроп → кадр».

    Сильное уменьшение (лицо в тысячи пикселей) сначала делается по площади — без
    алиасинга; поворот и остаток масштаба — билинейно, как в MediaPipe. За краем кадра —
    чёрное."""
    affine = roi_affine(roi, size)
    half = roi.side * math.sqrt(2) / 2 + 2
    x0 = math.floor(roi.center.x - half)
    y0 = math.floor(roi.center.y - half)
    n = math.ceil(2 * half) + 1
    window = np.zeros((n, n, 3), np.uint8)
    h, w = rgb.shape[:2]
    sx0, sy0, sx1, sy1 = max(0, x0), max(0, y0), min(w, x0 + n), min(h, y0 + n)
    if sx1 > sx0 and sy1 > sy0:
        window[sy0 - y0 : sy1 - y0, sx0 - x0 : sx1 - x0] = rgb[sy0:sy1, sx0:sx1]
    m = max(1, min(n, round(n * size / roi.side)))
    small = resize_area(window, Size(m, m))
    k = m / n
    # индекс выходного пикселя j → непрерывная u = j + 0.5 → кадр p → окно (p − x0)·k → индекс − 0.5
    a = affine[:, :2] * k
    t = (affine[:, 2] - np.array([x0, y0])) * k + a @ np.array([0.5, 0.5]) - 0.5
    crop = cv2.warpAffine(
        small,
        np.hstack([a, t[:, None]]),
        (size, size),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_CONSTANT,
    )
    return np.asarray(crop, np.uint8), affine


def roi_from_landmarks(xy: npt.ArrayLike) -> Roi:
    """Рамка для уточняющего прохода — как у MediaPipe при сопровождении лица: рамка
    точек по осям кадра, крен по линии глаз 33 → 263, сторона — 1,5 большей стороны."""
    pts = np.asarray(xy, np.float64).reshape(-1, 2)
    lo, hi = pts.min(0), pts.max(0)
    a, b = pts[ROLL_LINE[0]], pts[ROLL_LINE[1]]
    angle = math.atan2(b[1] - a[1], b[0] - a[0])
    center = (lo + hi) / 2
    return Roi(Point(float(center[0]), float(center[1])), ROI_SCALE * float(max(hi - lo)), angle)


def eye_width(xy: npt.ArrayLike, eye: EyeIndices) -> float:
    pts = np.asarray(xy, np.float64).reshape(-1, 2)
    return float(np.linalg.norm(pts[eye.corners[0]] - pts[eye.corners[1]]))


def eye_aperture(xy: npt.ArrayLike, eye: EyeIndices) -> float:
    """Просвет век / ширина глаза по двум парам точек век (EAR)."""
    pts = np.asarray(xy, np.float64).reshape(-1, 2)
    gaps = [float(np.linalg.norm(pts[u] - pts[d])) for u, d in eye.lids]
    width = eye_width(pts, eye)
    return 0.0 if width == 0 else sum(gaps) / (2 * width)


def head_pose(xy: npt.ArrayLike, frame: Size) -> HeadPose | None:
    """Поворот головы по точкам сетки: solvePnP канонической модели, фокусное расстояние —
    длинная сторона кадра (угол зрения ~53°; на углы поворота он влияет слабо). None —
    решатель не справился: тогда о повороте ничего не известно, но кадр не падает.

    Решатель — SQPnP (глобальный оптимум), а у мелкого лица — итеративный: SQPnP требует
    заметного разброса точек в долях поля зрения и у лица ~23 px на кадре 18 Мп падает
    (оригиналы NRW: из-за одного мелкого лица кадр оставался без анализа); итеративный на
    тех же точках даёт тот же ответ (синтетика: лица 7–1200 px, рыскание 30,0°).

    Углы — относительно луча из камеры на голову, а не оси камеры: у человека у края кадра,
    который смотрит в камеру, рыскание и тангаж ≈ 0, а видимость дальнего глаза зависит
    именно от этого угла. В градусах и в осях кадра:
    рыскание > 0 — нос к правому краю кадра, тангаж > 0 — нос вверх (< 0 — голова
    опущена), крен > 0 — по часовой стрелке. Разложение R = Rz(крен)·Ry(рыскание)·Rx(тангаж):
    кивок — вокруг оси самой головы, поэтому у лица вверх ногами (крен 180°) тангаж
    по-прежнему «к груди или от неё»."""
    pts = np.asarray(xy, np.float64).reshape(-1, 2)
    ids = list(POSE_MODEL)
    image = pts[ids]
    model = np.array([POSE_MODEL[i] for i in ids]) * (1.0, -1.0, -1.0)  # оси камеры OpenCV
    f = float(max(frame.width, frame.height))
    camera = np.array([[f, 0.0, frame.width / 2], [0.0, f, frame.height / 2], [0.0, 0.0, 1.0]])
    solved = _solve_pnp(model, image, camera)
    if solved is None:
        return None
    rvec, tvec = solved
    r, _ = cv2.Rodrigues(rvec)
    # оси луча: z — из камеры на голову, x — горизонталь кадра (без крена)
    z = np.asarray(tvec, np.float64).reshape(3) / float(np.linalg.norm(tvec))
    x = np.cross((0.0, 1.0, 0.0), z)
    x /= float(np.linalg.norm(x))
    r = np.vstack([x, np.cross(z, x), z]) @ r
    pitch = math.degrees(math.atan2(r[2, 1], r[2, 2]))
    yaw = math.degrees(math.asin(float(np.clip(-r[2, 0], -1.0, 1.0))))
    roll = math.degrees(math.atan2(r[1, 0], r[0, 0]))
    return HeadPose(yaw=-yaw, pitch=-pitch, roll=roll)


def _solve_pnp(
    model: npt.NDArray[np.float64], image: npt.NDArray[np.float64], camera: npt.NDArray[np.float64]
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]] | None:
    for flag in (cv2.SOLVEPNP_SQPNP, cv2.SOLVEPNP_ITERATIVE):
        try:
            ok, rvec, tvec = cv2.solvePnP(model, image, camera, None, flags=flag)
        except cv2.error:
            continue
        if (
            ok
            and np.all(np.isfinite(rvec))
            and np.all(np.isfinite(tvec))
            and float(np.linalg.norm(tvec)) > 0
        ):
            return np.asarray(rvec, np.float64), np.asarray(tvec, np.float64)
    return None


# Видна ли радужка: глаз выпрямляется по уголкам, ширина глаза — IRIS_SCALE пикселей.
IRIS_SCALE = 100
IRIS_MIN_EYE = 20.0  # px кадра: у глаза уже не по чему судить
IRIS_MARGIN = 3  # px: отступ внутрь от края век — там лежат ресницы
IRIS_DARK = 0.6  # темнее этой доли кожи под глазом — зрачок и радужка (и ресницы)


def iris_height(rgb: RGB8, xy: npt.ArrayLike, eye: EyeIndices) -> float | None:
    """Высота видимой тёмной части глаза в ширинах глаза: самый длинный вертикальный отрезок
    пикселей темнее кожи под глазом внутри просвета век, отступив от края век. При взгляде
    вниз веко опускается вслед за глазом, и просвет век с «морганием» модели — как у
    закрытого, но между веками остаётся тёмная полоска радужки; у закрытого глаза тёмное —
    только линия ресниц. None — глаз слишком мелкий или кожу под ним не измерить.

    Замер 2026-10-09 (оригиналы NRW и тестовые лица, сверено при 100 %): закрытые — 0–0,05
    (ресницы), взгляд вниз и прищур с видимой радужкой — 0,07–0,11, открытые — 0,15–0,30."""
    pts = np.asarray(xy, np.float64).reshape(-1, 2)
    a, b = pts[eye.corners[0]], pts[eye.corners[1]]
    width = float(np.linalg.norm(b - a))
    if width < IRIS_MIN_EYE:
        return None
    size = int(1.6 * IRIS_SCALE)
    center = (a + b) / 2
    roi = Roi(
        Point(float(center[0]), float(center[1])), 1.6 * width, math.atan2(b[1] - a[1], b[0] - a[0])
    )
    crop, affine = crop_roi(rgb, roi, size)
    inverse = np.linalg.inv(affine[:, :2])

    def to_crop(p: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        uv: npt.NDArray[np.float64] = (p - affine[:, 2]) @ inverse.T - 0.5  # центры пикселей
        return uv

    lum = luminance(crop)
    contour = to_crop(pts[[*eye.upper, *reversed(eye.lower)]])
    if to_crop(pts[NOSE_TIP])[1] < size / 2:  # низ кропа — к носу: под глазом щека, не бровь
        lum = lum[::-1]
        contour[:, 1] = size - 1 - contour[:, 1]
    half = size // 2
    s = IRIS_SCALE
    skin = float(
        np.median(lum[half + s // 4 : half + s * 45 // 100, half - s // 4 : half + s // 4])
    )
    if skin <= 0:
        return None
    mask = np.zeros((size, size), np.uint8)
    cv2.fillPoly(mask, [np.round(contour).astype(np.int32)], 1)
    interior = cv2.erode(mask, np.ones((3, 3), np.uint8), iterations=IRIS_MARGIN).astype(bool)
    dark = interior & (lum < IRIS_DARK * skin)
    return _longest_vertical_run(dark) / IRIS_SCALE


def _longest_vertical_run(mask: npt.NDArray[np.bool_]) -> int:
    best = 0
    for column in mask.T:
        edges = np.flatnonzero(np.diff(np.r_[0, column.astype(np.int8), 0]))
        if edges.size:
            best = max(best, int((edges[1::2] - edges[::2]).max()))
    return best
