"""Контракт моделей ONNX: процесс моделей против эталона torch (tools/export_onnx.py).

Эталон — то, что считал конвейер до перехода на ONNX Runtime: ultralytics 8.4 (nms=None) и
DINOv2 из transformers, на входах tests/onnx_reference_inputs.py — тех же, что подаёт
конвейер. Сравнивается одна и та же точность: видеокарта (fp16) — с эталоном fp16 на CUDA,
процессор (fp32) — с эталоном fp32 на процессоре. Между собой fp32 и fp16 у трудных кадров
расходятся сильнее, чем ONNX и torch: человек вниз головой (upside_down, 1280) — точки
позы на 2–4 px. Допуски — по шуму точности из Ф0 (docs/F0.md, раздел д): уверенность до
0,13 у единичных находок, IoU рамок не ниже 0,8, точки позы — до 3 px.

Маски сравниваются по внешней форме: эталон — внешний контур ultralytics (RETR_EXTERNAL),
и дыры в нём залиты: стол, на котором стоит чашка, у ultralytics накрывает и чашку. Сетка из
прототипов дыру сохраняет — это точнее, поэтому с эталоном сравнивается сетка с залитыми
дырами, а сама дыра проверяется отдельно на снимке coffee.

Пропускается, если моделей нет (photoranker fetch-models) или нет onnxruntime.
"""

import json
from importlib.util import find_spec
from pathlib import Path

import cv2
import numpy as np
import pytest

from photoranker.assets import MODEL_ASSETS, missing, required
from photoranker.pipeline.models import (
    LoadedModel,
    ModelRuntime,
    ModelWorker,
    RawPrediction,
    default_models_dir,
)
from photoranker.stages.detection import YoloDetectionStage
from photoranker.stages.embedding import EmbeddingStage
from photoranker.stages.pose import YoloPoseStage
from tests.onnx_reference_inputs import (
    REFERENCE,
    SCALES,
    SKIMAGE_IMAGES,
    reference_inputs,
    skimage_digest,
)

MODELS = default_models_dir()
pytestmark = pytest.mark.skipif(
    find_spec("onnxruntime") is None or bool(missing(required(MODEL_ASSETS), MODELS)),
    reason="нет onnxruntime или моделей ONNX (photoranker fetch-models)",
)


def _cuda() -> bool:
    if find_spec("onnxruntime") is None:
        return False
    import onnxruntime as ort

    return "CUDAExecutionProvider" in ort.get_available_providers()


DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not _cuda(), reason="нет CUDA"))]


@pytest.fixture(scope="module")
def inputs(tmp_path_factory: pytest.TempPathFactory) -> dict[str, np.ndarray]:
    return reference_inputs(tmp_path_factory.mktemp("images"))


@pytest.fixture(scope="module")
def reference() -> dict:  # type: ignore[type-arg]
    return json.loads((REFERENCE / "reference.json").read_text(encoding="utf-8"))  # type: ignore[no-any-return]


def iou(a: np.ndarray, b: np.ndarray) -> float:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    return float(inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter))


def polygon_grid(polygon: np.ndarray, box: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Контур эталона → сетка той же формы над той же рамкой (клетка — ≥ ½ площади)."""
    gh, gw = shape
    k = 4
    scale = np.array([gw * k / (box[2] - box[0]), gh * k / (box[3] - box[1])])
    points = (polygon.astype(np.float64) - box[:2]) * scale
    canvas = np.zeros((gh * k, gw * k), np.uint8)
    if len(polygon) >= 3:
        cv2.fillPoly(canvas, [np.rint(points * 16).astype(np.int32)], 255, shift=4)
    return np.asarray(cv2.resize(canvas, (gw, gh), interpolation=cv2.INTER_AREA) >= 128)


def filled(grid: np.ndarray) -> np.ndarray:
    """Сетка с залитыми дырами — внешний контур, как у эталона."""
    contours, _ = cv2.findContours(grid.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    out = np.zeros(grid.shape, np.uint8)
    cv2.drawContours(out, contours, -1, 1, thickness=cv2.FILLED)
    return out.astype(bool)


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    union = (a | b).sum()
    return float((a & b).sum() / union) if union else 1.0


def match(ref: dict, got: RawPrediction) -> list[tuple[int, int, float]]:  # type: ignore[type-arg]
    """Жадно по уверенности эталона: тот же класс, IoU ≥ 0,5 → (эталон, наша, IoU)."""
    boxes = np.asarray(ref["boxes"], np.float64).reshape(-1, 4)
    taken: set[int] = set()
    pairs = []
    for i in np.argsort(-np.asarray(ref["scores"])):
        best, best_iou = None, 0.5
        for j in range(len(got.boxes)):
            if j in taken or int(got.classes[j]) != ref["classes"][i]:
                continue
            v = iou(boxes[i], got.boxes[j])
            if v >= best_iou:
                best, best_iou = j, v
        if best is not None:
            taken.add(best)
            pairs.append((int(i), best, best_iou))
    return pairs


def check_detections(ref: dict, got: RawPrediction, *, masks: bool, keypoints: bool) -> None:  # type: ignore[type-arg]
    pairs = match(ref, got)
    matched_ref = {i for i, _, _ in pairs}
    matched_got = {j for _, j, _ in pairs}
    sure = 0.30  # у порога 0,25 находка может появиться или пропасть от шума точности
    lost = [i for i, s in enumerate(ref["scores"]) if s >= sure and i not in matched_ref]
    extra = [j for j, s in enumerate(got.scores) if s >= sure and j not in matched_got]
    assert not lost, f"пропали уверенные находки эталона: {lost}"
    assert not extra, f"лишние уверенные находки: {extra}"
    for i, j, box_iou in pairs:
        assert box_iou >= 0.8, f"рамка {i}: IoU {box_iou:.3f}"
        assert abs(ref["scores"][i] - float(got.scores[j])) <= 0.13, f"уверенность {i}"
        if masks:
            grid = got.masks[j]
            assert grid is not None, f"нет маски у находки {i}"
            ref_grid = polygon_grid(np.asarray(ref["polygons"][i]), got.boxes[j], grid.shape)
            outer = mask_iou(filled(grid), ref_grid)
            assert outer >= 0.9, f"маска {i}: IoU внешней формы {outer:.3f}"
        if keypoints:
            ref_k = np.asarray(ref["keypoints"][i], np.float64)
            visible = ref_k[:, 2] > 0.5
            shift = np.linalg.norm(ref_k[visible, :2] - got.keypoints[j][visible, :2], axis=1)
            assert shift.size == 0 or shift.max() <= 3.0, f"точки {i}: сдвиг {shift.max():.2f} px"
            assert np.abs(ref_k[:, 2] - got.keypoints[j][:, 2]).max() <= 0.05


@pytest.mark.parametrize("device", DEVICES)
def test_yolo26_matches_torch_reference(
    device: str,
    inputs: dict[str, np.ndarray],
    reference: dict,  # type: ignore[type-arg]
) -> None:
    precision = "fp32" if device == "cpu" else "fp16"
    with ModelWorker(ModelRuntime(models_dir=MODELS, device=device)) as worker:
        for stage, task in ((YoloDetectionStage(), "segment"), (YoloPoseStage(), "pose")):
            model: LoadedModel = worker.load(stage.model_spec())
            assert model.device.startswith("cpu" if device == "cpu" else "cuda")
            for name, entry in reference["images"].items():
                for scale in SCALES:
                    (got,) = model.predict(
                        [inputs[f"{name}/work_{scale}"]],
                        imgsz=scale,
                        conf=stage.conf,
                        iou=stage.iou,
                        max_det=stage.max_det,
                    )
                    check_detections(
                        entry[task][precision][str(scale)],
                        got,
                        masks=task == "segment",
                        keypoints=task == "pose",
                    )


@pytest.mark.parametrize("device", DEVICES)
def test_dinov2_matches_torch_reference(
    device: str,
    inputs: dict[str, np.ndarray],
    reference: dict,  # type: ignore[type-arg]
) -> None:
    stage = EmbeddingStage()
    expected = np.load(REFERENCE / "dinov2_grid3.npy").astype(np.float32)
    names = list(reference["images"])
    with ModelWorker(ModelRuntime(models_dir=MODELS, device=device)) as worker:
        model = worker.load(stage.model_spec())
        vectors = model.embed([inputs[f"{n}/embed"] for n in names], pool=stage.pool)
    expected /= np.linalg.norm(expected, axis=1, keepdims=True)  # хранится в fp16
    cosine = (vectors * expected).sum(axis=1)
    assert cosine.min() >= 0.9995, dict(zip(names, cosine.round(5).tolist(), strict=True))


@pytest.mark.parametrize("device", DEVICES)
def test_siglip2_matches_torch_reference(
    device: str,
    inputs: dict[str, np.ndarray],
    reference: dict,  # type: ignore[type-arg]
) -> None:
    from photoranker.stages.semantic import SemanticStage

    path = REFERENCE / "siglip2.npy"
    if not (MODELS / f"{SemanticStage().weights}-fp32.onnx").is_file():
        pytest.skip("нет модели SigLIP 2 (photoranker fetch-models --from)")
    expected = np.load(path).astype(np.float32)
    names = sorted(reference["images"])
    with ModelWorker(ModelRuntime(models_dir=MODELS, device=device)) as worker:
        model = worker.load(SemanticStage().model_spec())
        vectors = model.embed([inputs[f"{n}/semantic"] for n in names], pool="")
    expected /= np.linalg.norm(expected, axis=1, keepdims=True)  # хранится в fp16
    cosine = (vectors * expected).sum(axis=1)
    assert cosine.min() >= 0.999, dict(zip(names, cosine.round(5).tolist(), strict=True))


def test_reference_inputs_are_what_the_reference_saw(
    inputs: dict[str, np.ndarray],
    reference: dict,  # type: ignore[type-arg]
) -> None:
    """Эталон снят на тех же снимках: иначе сравнение ничего не доказывает. Файлы
    репозитория — те же байты; картинки scikit-image выкладываются в PNG при прогоне, и их
    байты зависят от сборки zlib (в Windows — другие), поэтому у них сверяются пиксели."""
    for name, entry in reference["images"].items():
        if name in SKIMAGE_IMAGES:
            assert str(inputs[f"{name}/pixels"]) == skimage_digest(name), name
            continue
        assert str(inputs[f"{name}/id"]) == entry["id"], name
    assert Path(REFERENCE / "dinov2_grid3.npy").is_file()


def test_mask_keeps_the_hole_the_contour_filled(inputs: dict[str, np.ndarray]) -> None:
    """coffee, 640: стол под чашкой. У ultralytics внешний контур стола накрывал чашку; в
    сетке из прототипов на месте чашки — дыра, и чашка — отдельная находка."""
    stage = YoloDetectionStage()
    with ModelWorker(ModelRuntime(models_dir=MODELS, device="cpu")) as worker:
        model = worker.load(stage.model_spec())
        (got,) = model.predict(
            [inputs["coffee/work_640"]], imgsz=640, conf=stage.conf, iou=stage.iou, max_det=100
        )
    names = [model.names[int(c)] for c in got.classes]
    table = got.masks[names.index("dining table")]
    assert table is not None
    hole = filled(table) & ~table
    assert hole.mean() > 0.15, f"дыра под чашкой: {hole.mean():.3f} рамки"
    cup = got.boxes[names.index("cup")]
    gh, gw = table.shape
    tx0, ty0, tx1, ty1 = got.boxes[names.index("dining table")]
    cx, cy = (cup[0] + cup[2]) / 2, (cup[1] + cup[3]) / 2
    row, col = int((cy - ty0) / (ty1 - ty0) * gh), int((cx - tx0) / (tx1 - tx0) * gw)
    assert hole[row, col], "центр чашки должен приходиться на дыру в маске стола"
