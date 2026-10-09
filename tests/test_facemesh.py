"""Геометрия сетки лица (кроп, рамка по точкам, веки) и реестр файлов моделей."""

import hashlib
import math
import zipfile
from pathlib import Path

import numpy as np
import pytest

from photoranker.analysis.facemesh import (
    EYE_LEFT,
    EYE_RIGHT,
    MESH_POINTS,
    NOSE_TIP,
    POSE_MODEL,
    ROI_SCALE,
    Roi,
    apply,
    crop_roi,
    eye_aperture,
    head_pose,
    roi_affine,
    roi_from_landmarks,
)
from photoranker.assets import Asset, AssetError, fetch, missing, verify
from photoranker.domain.geometry import Point, Size


def blob(shape: tuple[int, int], at: tuple[float, float], sigma: float) -> np.ndarray:
    """Яркое гауссово пятно с центром в непрерывной точке at (пиксель i — [i, i + 1))."""
    ys, xs = np.mgrid[: shape[0], : shape[1]] + 0.5
    g = np.exp(-((xs - at[0]) ** 2 + (ys - at[1]) ** 2) / (2 * sigma**2))
    return np.repeat((255 * g).astype(np.uint8)[..., None], 3, axis=2)


def centroid(img: np.ndarray) -> tuple[float, float]:
    w = img[..., 0].astype(np.float64)
    w = np.where(w > 0.2 * w.max(), w, 0)
    ys, xs = np.mgrid[: img.shape[0], : img.shape[1]] + 0.5
    return float((xs * w).sum() / w.sum()), float((ys * w).sum() / w.sum())


@pytest.mark.parametrize(
    ("side", "angle"),
    [(100.0, 0.3), (1500.0, -2.0), (256.0, math.pi), (700.0, math.pi / 2)],
)
def test_crop_roi_maps_back_to_frame(side: float, angle: float) -> None:
    """Точка, найденная в кропе, переводится картой «кроп → кадр» обратно туда, где она
    была: с увеличением (side < 256), сильным уменьшением, поворотом на 180° и 90°."""
    at = (713.3, 402.7)
    rgb = blob((900, 1200), at, sigma=max(2.0, 3 * side / 256))
    roi = Roi(Point(690.0, 430.0), side, angle)
    crop, affine = crop_roi(rgb, roi, 256)
    assert crop.shape == (256, 256, 3) and crop.dtype == np.uint8
    back = apply(affine, centroid(crop))[0]
    assert np.hypot(back[0] - at[0], back[1] - at[1]) < 0.6 * max(1.0, side / 256), back


def test_roi_affine_geometry() -> None:
    roi = Roi(Point(100.0, 50.0), 300.0, 0.7)
    a = roi_affine(roi, 256)
    center, corner = apply(a, [(128, 128), (0, 0)])
    assert center == pytest.approx((100.0, 50.0))
    assert np.hypot(*(corner - center)) == pytest.approx(300 * math.sqrt(2) / 2)
    # ось x кропа повёрнута на angle
    step = apply(a, [(129, 128)])[0] - center
    assert math.atan2(step[1], step[0]) == pytest.approx(0.7)


def test_crop_outside_frame_is_black() -> None:
    rgb = np.full((200, 300, 3), 200, np.uint8)
    crop, _ = crop_roi(rgb, Roi(Point(0.0, 0.0), 200.0, 0.0), 256)
    assert crop[:100, :100].max() == 0  # левый верхний угол — за кадром
    assert crop[160:, 160:].min() == 200  # правый нижний — внутри


def test_roi_from_landmarks_as_mediapipe() -> None:
    """Рамка по осям кадра, крен по 33 → 263, сторона — 1,5 большей стороны рамки."""
    rng = np.random.default_rng(0)
    xy = rng.uniform((100, 200), (300, 260), size=(MESH_POINTS, 2))
    xy[33], xy[263] = (150, 230), (150 + 80 * math.cos(0.4), 230 + 80 * math.sin(0.4))
    roi = roi_from_landmarks(xy)
    lo, hi = xy.min(0), xy.max(0)
    assert (roi.center.x, roi.center.y) == pytest.approx(tuple((lo + hi) / 2))
    assert roi.side == pytest.approx(ROI_SCALE * max(hi - lo))
    assert roi.angle == pytest.approx(0.4)


def test_eye_aperture() -> None:
    xy = np.zeros((MESH_POINTS, 2))
    xy[33], xy[133] = (0, 0), (10, 0)
    xy[160], xy[144] = (3, -1.5), (3, 1.5)
    xy[158], xy[153] = (7, -1.0), (7, 1.0)
    assert eye_aperture(xy, EYE_RIGHT) == pytest.approx((3 + 2) / 20)
    assert eye_aperture(np.zeros((MESH_POINTS, 2)), EYE_LEFT) == 0.0  # вырожденный глаз


def remote(tmp_path: Path, name: str, data: bytes, **kw: object) -> Asset:
    src = tmp_path / "remote" / name
    src.parent.mkdir(exist_ok=True)
    src.write_bytes(data)
    sha = kw.pop("sha256", hashlib.sha256(data).hexdigest())
    return Asset(name, src.as_uri(), str(sha), "MIT", "тест", **kw)  # type: ignore[arg-type]


def posed_face(
    yaw: float, pitch: float, roll: float, frame: Size, at: tuple[float, float, float] = (0, 0, 60)
) -> np.ndarray:
    """Точки канонической модели, повёрнутой на заданные углы (соглашение head_pose) и
    поставленной в точку at (см, оси камеры), для камеры с фокусным расстоянием — длинная
    сторона кадра и главной точкой в центре кадра."""
    a, b, c = (math.radians(v) for v in (-pitch, -yaw, roll))
    rx = np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])
    ry = np.array([[math.cos(b), 0, math.sin(b)], [0, 1, 0], [-math.sin(b), 0, math.cos(b)]])
    rz = np.array([[math.cos(c), -math.sin(c), 0], [math.sin(c), math.cos(c), 0], [0, 0, 1]])
    ids = list(POSE_MODEL)
    model = np.array([POSE_MODEL[i] for i in ids]) * (1.0, -1.0, -1.0)
    cam = model @ (rz @ ry @ rx).T + at
    f = max(frame.width, frame.height)
    xy = np.zeros((MESH_POINTS, 2))
    xy[ids] = f * cam[:, :2] / cam[:, 2:] + (frame.width / 2, frame.height / 2)
    return xy


@pytest.mark.parametrize(
    ("yaw", "pitch", "roll"),
    [(0, 0, 0), (30, 0, 0), (0, -35, 0), (0, 20, 0), (-25, 10, 15), (10, -30, 180)],
)
def test_head_pose_recovers_rotation(yaw: float, pitch: float, roll: float) -> None:
    frame = Size(4000, 3000)
    pose = head_pose(posed_face(yaw, pitch, roll, frame), frame)
    assert (pose.yaw, pose.pitch) == (pytest.approx(yaw, abs=0.5), pytest.approx(pitch, abs=0.5))
    assert (pose.roll - roll + 180) % 360 - 180 == pytest.approx(0, abs=0.5)


def test_head_pose_of_tiny_face() -> None:
    """У мелкого лица (~10 px на кадре 18 Мп) SQPnP падает на проверке разброса точек;
    поза всё равно находится (итеративным решателем), а не роняет кадр."""
    frame = Size(5184, 3456)
    xy = posed_face(30, -10, 0, frame, (0, 0, 8000))
    span = np.ptp(xy[list(POSE_MODEL)][:, 0])
    assert span < 15
    pose = head_pose(xy, frame)
    assert pose is not None
    assert (pose.yaw, pose.pitch) == (pytest.approx(30, abs=1), pytest.approx(-10, abs=1))


def test_head_pose_relative_to_line_of_sight() -> None:
    """Человек у края кадра смотрит в камеру: относительно оси камеры голова повёрнута на
    угол луча (~22°), относительно луча — нет. Видимость дальнего глаза зависит от второго."""
    frame = Size(4000, 3000)
    x, y, z = 24.0, -9.0, 60.0
    toward = math.degrees(math.atan2(x, z))  # нос — на камеру: к левому краю кадра
    tilt = math.degrees(math.atan2(-y, math.hypot(x, z)))
    pose = head_pose(posed_face(-toward, -tilt, 0, frame, (x, y, z)), frame)
    assert abs(toward) > 20
    assert (pose.yaw, pose.pitch) == (pytest.approx(0, abs=1.5), pytest.approx(0, abs=1.5))


def test_head_pose_signs_in_frame() -> None:
    """Знаки — в осях кадра, проверка без формул поворота: голова опущена — кончик носа ниже
    уголков глаз, чем анфас; рыскание > 0 — нос правее середины глаз."""
    frame = Size(4000, 3000)

    def nose_offset(xy: np.ndarray) -> np.ndarray:
        return xy[NOSE_TIP] - (xy[33] + xy[263]) / 2

    front = nose_offset(posed_face(0, 0, 0, frame))
    assert nose_offset(posed_face(0, -30, 0, frame))[1] > front[1] + 20
    assert nose_offset(posed_face(30, 0, 0, frame))[0] > front[0] + 20


def test_fetch_verifies_and_extracts(tmp_path: Path) -> None:
    archive = tmp_path / "bundle.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("a.tflite", b"model-a")
        z.writestr("b.tflite", b"model-b")
        z.writestr("unused.bin", b"x")
    plain = remote(tmp_path, "plain.onnx", b"weights")
    bundle = remote(tmp_path, "bundle.task", archive.read_bytes(), members=("a.tflite", "b.tflite"))
    models = tmp_path / "models"
    assert missing([plain, bundle], models) == [plain, bundle]
    log: list[str] = []
    fetch([plain, bundle], models, log=log.append)
    assert missing([plain, bundle], models) == []
    assert bundle.member(models, "a.tflite").read_bytes() == b"model-a"
    assert not (models / "bundle" / "unused.bin").exists()
    verify(bundle, models)
    # испорченная распакованная часть обнаруживается и чинится повторным fetch без скачивания
    bundle.member(models, "b.tflite").write_bytes(b"tampered")
    with pytest.raises(AssetError):
        verify(bundle, models)
    log.clear()
    fetch([bundle], models, log=log.append)
    verify(bundle, models)
    assert not any("скачиваю" in line for line in log)


def test_fetch_rejects_wrong_hash(tmp_path: Path) -> None:
    bad = remote(tmp_path, "bad.onnx", b"weights", sha256="0" * 64)
    models = tmp_path / "models"
    with pytest.raises(AssetError, match="хэш"):
        fetch([bad], models, log=lambda _: None)
    assert list(models.iterdir()) == []  # ни файла, ни .part


def test_verify_rejects_other_version(tmp_path: Path) -> None:
    asset = remote(tmp_path, "m.onnx", b"v1")
    models = tmp_path / "models"
    fetch([asset], models, log=lambda _: None)
    asset.path(models).write_bytes(b"v2")
    with pytest.raises(AssetError, match="другой"):
        verify(asset, models)


def synthetic_eye(opening: tuple[float, float], width: float = 120.0, *, kind: str,
                  left: bool = False, turn: int = 0) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
    """Кожа 170, над глазом тёмная бровь. kind: "down" — в просвете век белок 235 и полоска
    радужки 40; "shut" — в просвете линия ресниц; "lid" — сетка дала просвет шире, чем есть:
    в нём кожа века 165 и ресницы. opening — (над, под) линией уголков, доли ширины; left —
    левый глаз (наружный уголок справа); turn — поворот снимка на 90° (±1)."""
    import cv2

    from photoranker.analysis.facemesh import EYE_LEFT, EYE_RIGHT, NOSE_TIP

    eye = EYE_LEFT if left else EYE_RIGHT
    img = np.full((400, 600, 3), 170, np.uint8)
    xy = np.zeros((MESH_POINTS, 2))
    cx, cy = 300.0, 200.0
    img[
        int(cy - 0.45 * width) : int(cy - 0.2 * width),
        int(cx - 0.5 * width) : int(cx + 0.5 * width),
    ] = 50
    sign = -1.0 if left else 1.0  # от наружного уголка к внутреннему
    xy[eye.corners[0]] = (cx - sign * width / 2, cy)
    xy[eye.corners[1]] = (cx + sign * width / 2, cy)
    t = (np.arange(7) + 1) / 8
    xs = cx - sign * width / 2 + sign * width * t
    xy[list(eye.upper)] = np.c_[xs, cy - opening[0] * width * np.sin(np.pi * t)]
    xy[list(eye.lower)] = np.c_[xs, cy + opening[1] * width * np.sin(np.pi * t)]
    xy[NOSE_TIP] = (cx, cy + 1.2 * width)
    contour = np.vstack([xy[list(eye.upper)], xy[list(eye.lower)][::-1]])
    mask = np.zeros((400, 600), np.uint8)
    cv2.fillPoly(mask, [np.round(contour).astype(np.int32)], 1)
    img[mask > 0] = 235 if kind == "down" else 165
    if kind == "down":
        disk = np.zeros_like(mask)
        cv2.circle(disk, (int(cx), int(cy + 0.08 * width)), int(0.2 * width), 1, -1)
        img[(disk > 0) & (mask > 0)] = 40
    else:  # ресницы по линии смыкания
        line = np.c_[xs, cy + 0.01 * width + np.zeros(7)]
        cv2.polylines(img, [np.round(line).astype(np.int32)], False, (30, 30, 30), 3)
    if kind == "lid":  # и тёмные края век по контуру сетки — ресницы там, где их ищет сетка
        for lid in (eye.upper, eye.lower):
            rim = np.round(xy[list(lid)]).astype(np.int32)
            cv2.polylines(img, [rim], False, (30, 30, 30), 6)
    if turn == 1:  # снимок повёрнут на 90° по часовой: (x, y) → (H − y, x)
        img = np.ascontiguousarray(np.rot90(img, k=-1))
        xy = np.c_[400 - xy[:, 1], xy[:, 0]]
    elif turn == -1:  # против часовой: (x, y) → (y, W − x)
        img = np.ascontiguousarray(np.rot90(img, k=1))
        xy = np.c_[xy[:, 1], 600 - xy[:, 0]]
    return img, xy


def test_iris_height_tells_looking_down_from_closed() -> None:
    """Взгляд вниз: веки почти сомкнуты, но тёмная полоска радужки видна; закрытый глаз —
    только линия ресниц, даже если сетка дала просвет шире; ответ не зависит от глаза
    (у левого кроп перевёрнут: кожа под глазом — со стороны носа, не брови) и поворота
    снимка; мелкий глаз не меряется."""
    from photoranker.analysis.facemesh import EYE_LEFT, EYE_RIGHT, iris_height
    from photoranker.analysis.findings import FindingParams

    down, xy = synthetic_eye((0.05, 0.13), kind="down")
    seen = iris_height(down, xy, EYE_RIGHT)
    assert seen is not None and seen >= 0.08
    for left in (False, True):
        eye = EYE_LEFT if left else EYE_RIGHT
        for turn in (0, 1, -1):
            img, pts = synthetic_eye((0.05, 0.13), kind="down", left=left, turn=turn)
            assert iris_height(img, pts, eye) == pytest.approx(seen, abs=0.02), (left, turn)
            img, pts = synthetic_eye((0.03, 0.05), kind="shut", left=left, turn=turn)
            shut = iris_height(img, pts, eye)  # край ресниц при растеризации — до 0,03
            assert shut is not None and shut <= 0.04, (left, turn)
    img, pts = synthetic_eye((0.05, 0.10), kind="lid")  # просвет по сетке шире, в нём веко
    lid = iris_height(img, pts, EYE_RIGHT)  # ресницы у уголков сходятся — 0,05, но не 0,06
    assert lid is not None and lid < FindingParams().eye_iris_visible
    tiny, xy_tiny = synthetic_eye((0.05, 0.13), width=15, kind="down")
    assert iris_height(tiny, xy_tiny, EYE_RIGHT) is None
