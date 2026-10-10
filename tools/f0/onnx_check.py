"""Ф0 (д), шаг 3 из 3: ONNX Runtime на 3.14 против нынешнего torch.

Подготовка кадра и разбор выхода YOLO26 перенесены сюда без ultralytics — так их будет
делать продукт: сырая голова (-raw, в fp16 — -raw16) + NMS, как ultralytics по умолчанию
(так работает нынешний конвейер), и голова без NMS (-e2e) против torch с nms=False.
Сравнение с эталоном onnx_reference.py: находки сопоставляются жадно по уверенности
(тот же класс, IoU ≥ 0,5); доля найденных, лишние, разница уверенности, IoU рамок, сдвиг
точек позы. Для меры шума так же сравниваются torch fp32 и fp16. DINOv2 —
косинус вектора grid3 с эмбеддингом из каталога (его считал конвейер). Замер, не продукт.

    ~/.cache/photoranker/f0/venv/bin/python tools/f0/onnx_check.py [--breakdown]

--breakdown: время YOLO26-seg fp16 по частям (подготовка, модель, разбор с NMS) при разных
способах выбора алгоритмов свёрток cuDNN.
"""

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

OUT = Path.home() / ".cache/photoranker/f0/onnx"
MODELS = Path.home() / ".cache/photoranker/models"
SCALES = (640, 1280)
STRIDE = 32


def letterbox(rgb: np.ndarray, size: int, auto: bool) -> tuple[np.ndarray, float, int, int]:
    """Как ultralytics LetterBox(center=True, scaleup=True, padding 114)."""
    h, w = rgb.shape[:2]
    r = min(size / h, size / w)
    new_w, new_h = round(w * r), round(h * r)
    dw, dh = size - new_w, size - new_h
    if auto:  # наименьший прямоугольник, кратный шагу сети
        dw, dh = dw % STRIDE, dh % STRIDE
    dw, dh = dw / 2, dh / 2
    img = (
        rgb
        if (w, h) == (new_w, new_h)
        else cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    )
    top, bottom, left, right = round(dh - 0.1), round(dh + 0.1), round(dw - 0.1), round(dw + 0.1)
    img = cv2.copyMakeBorder(
        img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114)
    )
    return img, r, left, top


def nms(boxes: np.ndarray, scores: np.ndarray, iou_thres: float) -> list[int]:
    """Жадный NMS, как torchvision.ops.nms."""
    order, keep = np.argsort(-scores, kind="stable"), []
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    while len(order):
        i, rest = order[0], order[1:]
        keep.append(int(i))
        w = (
            np.minimum(boxes[i, 2], boxes[rest, 2]) - np.maximum(boxes[i, 0], boxes[rest, 0])
        ).clip(0)
        h = (
            np.minimum(boxes[i, 3], boxes[rest, 3]) - np.maximum(boxes[i, 1], boxes[rest, 1])
        ).clip(0)
        inter = w * h
        order = rest[inter / (area[i] + area[rest] - inter) <= iou_thres]
    return keep


def decode_raw(out: np.ndarray, nc: int) -> np.ndarray:
    """Сырой выход (C, A) → строки [x0, y0, x1, y1, conf, cls, …] после NMS, как
    ultralytics non_max_suppression (conf > 0,25, IoU 0,7, по классам, max_det 100)."""
    rows = out.T
    scores = rows[:, 4 : 4 + nc]
    conf, cls = scores.max(1), scores.argmax(1)
    keep = conf > 0.25
    rows, conf, cls = rows[keep], conf[keep], cls[keep]
    xy, wh = rows[:, :2], rows[:, 2:4] / 2
    box = np.concatenate([xy - wh, xy + wh], axis=1)
    order = np.argsort(-conf, kind="stable")[:30000]
    box, conf, cls, extra = box[order], conf[order], cls[order], rows[order, 4 + nc :]
    keep = nms(box + cls[:, None] * 7680.0, conf, 0.7)[:100]  # классы разносятся сдвигом
    return np.concatenate(
        [box[keep], conf[keep, None], cls[keep, None].astype(np.float32), extra[keep]], axis=1
    )


def yolo_run(
    session: ort.InferenceSession, rgbs: list[np.ndarray], size: int, kpts: bool, raw: bool
):  # type: ignore[no-untyped-def]
    auto = (
        len({x.shape for x in rgbs}) == 1
    )  # как predictor.pre_transform: прямоугольник, если формы равны
    boxes = [letterbox(x, size, auto) for x in rgbs]
    half = session.get_inputs()[0].type == "tensor(float16)"
    batch = np.stack([b[0] for b in boxes]).transpose(0, 3, 1, 2).astype(np.float32) / 255.0
    out = session.run(None, {"images": batch.astype(np.float16) if half else batch})[0]
    out = out.astype(np.float32)
    results = []
    for rgb, (_, r, left, top), rows in zip(rgbs, boxes, out, strict=True):
        if raw:
            rows = decode_raw(rows, 1 if kpts else 80)
        else:
            rows = rows[rows[:, 4] > 0.25]
            rows = rows[np.argsort(-rows[:, 4], kind="stable")][:100]
        h, w = rgb.shape[:2]
        box = rows[:, :4].copy()
        box[:, [0, 2]] = ((box[:, [0, 2]] - left) / r).clip(0, w)
        box[:, [1, 3]] = ((box[:, [1, 3]] - top) / r).clip(0, h)
        item = {"box": box, "conf": rows[:, 4], "cls": rows[:, 5].astype(np.int32)}
        if kpts:
            k = rows[:, 6:].reshape(len(rows), 17, 3).copy()
            k[..., 0] = (k[..., 0] - left) / r
            k[..., 1] = (k[..., 1] - top) / r
            item["kpt"] = k
        results.append(item)
    return results


def iou(a: np.ndarray, b: np.ndarray) -> float:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    return float(inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter))


class Tally:
    def __init__(self) -> None:
        self.ref = self.hit = self.extra = 0
        self.dconf: list[float] = []
        self.ious: list[float] = []
        self.dkpt: list[float] = []

    def add(self, ref: dict, got: dict) -> None:  # type: ignore[type-arg]
        taken: set[int] = set()
        self.ref += len(ref["conf"])
        for i in np.argsort(-ref["conf"]):
            best, best_iou = None, 0.5
            for j in range(len(got["conf"])):
                if j in taken or got["cls"][j] != ref["cls"][i]:
                    continue
                v = iou(ref["box"][i], got["box"][j])
                if v >= best_iou:
                    best, best_iou = j, v
            if best is None:
                continue
            taken.add(best)
            self.hit += 1
            self.dconf.append(abs(float(ref["conf"][i] - got["conf"][best])))
            self.ious.append(best_iou)
            if "kpt" in ref and "kpt" in got:
                vis = ref["kpt"][i][:, 2] > 0.5
                d = np.linalg.norm(ref["kpt"][i][vis, :2] - got["kpt"][best][vis, :2], axis=1)
                self.dkpt.extend(d.tolist())
        self.extra += len(got["conf"]) - len(taken)

    def line(self) -> str:
        share = self.hit / max(self.ref, 1)
        s = (f"найдено {self.hit}/{self.ref} ({share:.1%}), лишних {self.extra};"
             f" Δуверенности медиана {np.median(self.dconf):.4f}, макс {np.max(self.dconf):.3f};"
             f" IoU медиана {np.median(self.ious):.4f}, мин {np.min(self.ious):.3f}")  # fmt: skip
        if self.dkpt:
            p99 = np.percentile(self.dkpt, 99)
            s += f"; точки: сдвиг медиана {np.median(self.dkpt):.2f} px, 99 % {p99:.1f} px"
        return s


def ref_item(ref, key: str) -> dict:  # type: ignore[no-untyped-def,type-arg]
    item = {"box": ref[key + "_box"], "conf": ref[key + "_conf"], "cls": ref[key + "_cls"]}
    if key + "_kpt" in ref:
        item["kpt"] = ref[key + "_kpt"]
    return item


def grid3(hidden: np.ndarray, rows: int, cols: int) -> np.ndarray:
    """Как adaptive_avg_pool2d(…, 3) в worker: клетка i — от floor(i·n/3) до ceil((i+1)·n/3)."""
    patches = hidden[-rows * cols :].reshape(rows, cols, -1)
    cells = []
    for i in range(3):
        r0, r1 = (i * rows) // 3, -((-(i + 1) * rows) // 3)
        for j in range(3):
            c0, c1 = (j * cols) // 3, -((-(j + 1) * cols) // 3)
            v = patches[r0:r1, c0:c1].mean(axis=(0, 1))
            cells.append(v / np.linalg.norm(v))
    return (np.stack(cells, axis=1).reshape(-1) / 3).astype(np.float32)  # (768, 9) построчно


def breakdown(work: list[np.ndarray]) -> None:
    n = len(work)
    for search in ("EXHAUSTIVE", "HEURISTIC", "DEFAULT"):
        cuda = ("CUDAExecutionProvider", {"cudnn_conv_algo_search": search})
        s = ort.InferenceSession(str(OUT / "yolo26m-seg-raw16.onnx"), providers=[cuda])
        for size in SCALES:
            tl = tr = tp = 0.0
            for k in range(0, n, 4):
                rg = work[k : k + 4]
                t0 = time.perf_counter()
                lb = [letterbox(x, size, len({x.shape for x in rg}) == 1) for x in rg]
                b = np.stack([q[0] for q in lb]).transpose(0, 3, 1, 2).astype(np.float16) / 255
                t1 = time.perf_counter()
                out = s.run(None, {"images": b.astype(np.float16)})[0]
                t2 = time.perf_counter()
                for o in out:
                    decode_raw(o.astype(np.float32), 80)
                t3 = time.perf_counter()
                tl, tr, tp = tl + t1 - t0, tr + t2 - t1, tp + t3 - t2
            print(f"{search:<10} {size}: мс на кадр — подготовка {1000 * tl / n:.1f},"
                  f" модель {1000 * tr / n:.1f}, разбор и NMS {1000 * tp / n:.1f}")  # fmt: skip


def main() -> int:
    ort.preload_dlls()
    data, ref = np.load(OUT / "inputs.npz"), np.load(OUT / "reference.npz")
    n = len(data["names"])
    work = [data[f"work_{i}"] for i in range(n)]
    if "--breakdown" in sys.argv:
        breakdown(work)
        return 0
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    timing = json.loads((OUT / "torch_timing.json").read_text())
    for task, kpts in (("segment", False), ("pose", True)):
        stem = "yolo26m-seg" if task == "segment" else "yolo26m-pose"
        for head, base_variant in (("raw", "fp16"), ("raw16", "fp16"), ("e2e", "e2e16")):
            session = ort.InferenceSession(str(OUT / f"{stem}-{head}.onnx"), providers=providers)
            assert session.get_providers()[0] == "CUDAExecutionProvider", session.get_providers()
            raw = head.startswith("raw")
            yolo_run(session, work[:4], 640, kpts, raw)  # прогрев
            for scale in SCALES:
                onnx_vs_torch = Tally()
                t = time.perf_counter()
                for k in range(0, n, 4):
                    got = yolo_run(session, work[k : k + 4], scale, kpts, raw)
                    for j, g in enumerate(got):
                        onnx_vs_torch.add(
                            ref_item(ref, f"{task}_{base_variant}_{scale}_{k + j}"), g
                        )
                ms = 1000 * (time.perf_counter() - t) / n
                label = f"{task} {scale} {head}"
                print(f"{label}: ONNX против torch {base_variant}: {onnx_vs_torch.line()}")
                torch_ms = timing[f"{task}_{base_variant}_{scale}"]
                print(f"{label}: мс на кадр — ONNX {ms:.1f}, torch {base_variant} {torch_ms:.1f}")
        for scale in SCALES:
            noise = Tally()
            for i in range(n):
                noise.add(
                    ref_item(ref, f"{task}_fp16_{scale}_{i}"),
                    ref_item(ref, f"{task}_fp32_{scale}_{i}"),
                )
            print(f"{task} {scale}: torch fp32 против fp16 (шум точности): {noise.line()}")

    config = json.loads((MODELS / "dinov2-base/preprocessor_config.json").read_text())
    mean, std = (
        np.array(config["image_mean"], np.float32),
        np.array(config["image_std"], np.float32),
    )
    session = ort.InferenceSession(str(OUT / "dinov2-base.onnx"), providers=providers)
    cos_store, cos_fp32, cos_fp16 = [], [], []
    t = time.perf_counter()
    for i in range(n):
        x = (data[f"embed_{i}"].astype(np.float32) / 255.0 - mean) / std
        px = x.transpose(2, 0, 1)[None].copy()
        hidden = session.run(["last_hidden_state"], {"pixel_values": px})[0][0]
        v = grid3(hidden, px.shape[2] // 14, px.shape[3] // 14)
        cos_store.append(float(v @ data[f"vector_{i}"]))
        cos_fp32.append(float(v @ ref[f"dino_fp32_{i}"]))
        cos_fp16.append(float(ref[f"dino_fp32_{i}"] @ data[f"vector_{i}"]))
    ms = 1000 * (time.perf_counter() - t) / n
    print(f"DINOv2: косинус ONNX fp32 — каталог (torch fp16): мин {min(cos_store):.5f},"
          f" медиана {np.median(cos_store):.5f}; ONNX — torch fp32: мин {min(cos_fp32):.6f};"
          f" torch fp32 — каталог (шум fp16): мин {min(cos_fp16):.5f}")  # fmt: skip
    print(
        f"DINOv2: мс на кадр — ONNX fp32 {ms:.1f}, torch fp16 {timing['dino_fp16']:.1f},"
        f" torch fp32 {timing['dino_fp32']:.1f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
