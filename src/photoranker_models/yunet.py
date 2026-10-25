"""YuNet (детектор лиц OpenCV Zoo) в ONNX Runtime — на видеокарте, тем же разбором выходов,
что cv2.FaceDetectorYN (objdetect/src/face_detect.cpp), чтобы находки совпадали с
процессорным исполнением стадии лиц (photoranker.stages.faces) до шума сети.

Как в OpenCV: вход — BGR, дополненный нулями справа и снизу до кратного 32, без нормировки;
выходы трёх шагов сетки (8, 16, 32) — уверенность класса и «объектности», рамка (сдвиг
центра и log размеров) и пять точек; уверенность — √(cls·obj) после прижатия к [0, 1];
отсев дублей — cv::dnn::NMSBoxes по целочисленным рамкам.

Модуль не зависит от photoranker.
"""

from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

STRIDES = (8, 16, 32)
DIVISOR = 32


def pad_size(w: int, h: int) -> tuple[int, int]:
    return ((w - 1) // DIVISOR + 1) * DIVISOR, ((h - 1) // DIVISOR + 1) * DIVISOR


def decode(
    outputs: dict[str, np.ndarray], pad_w: int, pad_h: int, score_threshold: float
) -> npt.NDArray[np.float32]:
    """(N, 15): x, y, w, h, пять точек (x, y), уверенность — до отсева дублей."""
    rows = []
    for s in STRIDES:
        cols_n, rows_n = pad_w // s, pad_h // s
        cls = np.clip(outputs[f"cls_{s}"].reshape(-1).astype(np.float32), 0.0, 1.0)
        obj = np.clip(outputs[f"obj_{s}"].reshape(-1).astype(np.float32), 0.0, 1.0)
        score = np.sqrt(cls * obj)
        idx = np.flatnonzero(score >= score_threshold)
        if idx.size == 0:
            continue
        r = (idx // cols_n).astype(np.float32)
        c = (idx % cols_n).astype(np.float32)
        assert cols_n * rows_n == cls.size
        bbox = outputs[f"bbox_{s}"].reshape(-1, 4)[idx].astype(np.float32)
        kps = outputs[f"kps_{s}"].reshape(-1, 10)[idx].astype(np.float32)
        stride = np.float32(s)
        cx = (c + bbox[:, 0]) * stride
        cy = (r + bbox[:, 1]) * stride
        w = np.exp(bbox[:, 2]) * stride
        h = np.exp(bbox[:, 3]) * stride
        face = np.empty((idx.size, 15), np.float32)
        face[:, 0] = cx - w / np.float32(2.0)
        face[:, 1] = cy - h / np.float32(2.0)
        face[:, 2] = w
        face[:, 3] = h
        face[:, 4:14:2] = (kps[:, 0::2] + c[:, None]) * stride
        face[:, 5:14:2] = (kps[:, 1::2] + r[:, None]) * stride
        face[:, 14] = score[idx]
        rows.append(face)
    return np.concatenate(rows) if rows else np.zeros((0, 15), np.float32)


def nms_boxes(
    boxes: np.ndarray, scores: np.ndarray, threshold: float, nms: float, top_k: int
) -> list[int]:
    """cv::dnn::NMSBoxes для Rect2i: уверенность строго выше порога, устойчивая сортировка по
    убыванию, top_k, затем жадно — пересечение по объединению целочисленных рамок ≤ nms."""
    thr, nms32 = np.float32(threshold), np.float32(nms)  # сравнения — во float, как в OpenCV
    order = [i for i in range(len(scores)) if np.float32(scores[i]) > thr]
    order.sort(key=lambda i: -scores[i])  # sort в Python устойчив, как std::stable_sort
    if 0 < top_k < len(order):
        order = order[:top_k]
    kept: list[int] = []
    for i in order:
        x, y, w, h = (int(v) for v in boxes[i])
        area = w * h
        keep = True
        for k in kept:
            kx, ky, kw, kh = (int(v) for v in boxes[k])
            karea = kw * kh
            if area + karea <= 0:
                overlap = 1.0  # jaccardDistance = 0
            else:
                ix0, iy0 = max(x, kx), max(y, ky)
                iw, ih = min(x + w, kx + kw) - ix0, min(y + h, ky + kh) - iy0
                inter = float(iw * ih) if iw > 0 and ih > 0 else 0.0
                overlap = 1.0 - (1.0 - inter / (area + karea - inter))
            if not np.float32(overlap) <= nms32:
                keep = False
                break
        if keep:
            kept.append(i)
    return kept


def detect_one(
    run: Any, bgr: np.ndarray, score_threshold: float, nms: float, top_k: int
) -> npt.NDArray[np.float32]:
    """Находки на одном изображении BGR uint8; run(blob) → словарь выходов сети."""
    h, w = bgr.shape[:2]
    pw, ph = pad_size(w, h)
    padded = np.zeros((ph, pw, 3), np.uint8)
    padded[:h, :w] = bgr
    blob = np.ascontiguousarray(padded.transpose(2, 0, 1)[None].astype(np.float32))
    faces = decode(run(blob), pw, ph, score_threshold)
    if len(faces) > 1:
        # Rect2i(int(x), int(y), int(w), int(h)): int() в C++ отбрасывает дробную часть
        boxes = np.trunc(faces[:, :4]).astype(np.int64)
        faces = faces[nms_boxes(boxes, faces[:, 14], score_threshold, nms, top_k)]
    return faces


class YunetModel:
    """Бэкенд yunet процесса моделей: файл ONNX из каталога моделей (вход с переменными
    размерами; пачка — один кадр, так выгружена модель)."""

    def __init__(self, options: dict[str, Any]) -> None:
        from photoranker_models.runtime import resolve_device, session, sha256_of

        self.dev = resolve_device(str(options.get("device", "auto")))
        self.device = self.dev.name
        path = Path(options["weights"])
        self.session = session(path, self.dev, cpu_threads=int(options.get("cpu_threads", 0)))
        self.outputs = [o.name for o in self.session.get_outputs()]
        self.input = self.session.get_inputs()[0].name
        self.model_id = f"{path.name}@{sha256_of(path)[:16]}"
        self.names: dict[int, str] = {}

    def _run(self, blob: np.ndarray) -> dict[str, np.ndarray]:
        return dict(
            zip(self.outputs, self.session.run(self.outputs, {self.input: blob}), strict=True)
        )

    def detect(self, images: list[np.ndarray], options: dict[str, Any]) -> list[np.ndarray]:
        score = float(options["score"])
        nms = float(options["nms"])
        top_k = int(options.get("top_k", 5000))
        return [detect_one(self._run, img, score, nms, top_k) for img in images]
