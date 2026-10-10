"""Ф0 (д), шаг 2 из 3: эталон torch и экспорт в ONNX — в среде моделей (3.12, torch).

На входах onnx_inputs.py считает то же, что нынешний процесс моделей: YOLO26-seg и -pose
через ultralytics на 640 и 1280 — fp16 как в конвейере (ultralytics 8.4.174 по умолчанию,
nms=None: голова «один ко многим» и внешний NMS), fp32 — мера шума точности, e2e16 —
голова «один к одному» без NMS (nms=False); DINOv2-B (grid3, fp16 и fp32). Экспортирует
модели в ONNX с переменным размером входа: YOLO26 — обе головы (-raw: сырой выход для
NMS, -e2e: без NMS). Пишет в ~/.cache/photoranker/f0/onnx: reference.npz, *.onnx. Замер, не продукт.
photoranker здесь не импортируется: он на 3.14.

    .venv-models/bin/python tools/f0/onnx_reference.py
"""

import json
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel
from ultralytics import YOLO

MODELS = Path.home() / ".cache/photoranker/models"
OUT = Path.home() / ".cache/photoranker/f0/onnx"
SCALES = (640, 1280)


def yolo_reference(data, n: int, out: dict, timing: dict) -> None:  # type: ignore[no-untyped-def]
    bgr = [np.ascontiguousarray(data[f"work_{i}"][:, :, ::-1]) for i in range(n)]
    for task, weights in (("segment", "yolo26m-seg.pt"), ("pose", "yolo26m-pose.pt")):
        for variant, half, nms in (
            ("fp16", True, None),
            ("fp32", False, None),
            ("e2e16", True, False),
        ):
            model = YOLO(str(MODELS / weights), task=task)
            model.predict(bgr[:1], imgsz=640, half=half, nms=nms, device="cuda:0", verbose=False)
            for scale in SCALES:
                t = time.perf_counter()
                for k in range(0, n, 4):  # пачки по 4, как в стадиях
                    results = model.predict(
                        bgr[k : k + 4], imgsz=scale, conf=0.25, iou=0.7, max_det=100,
                        half=half, nms=nms, device="cuda:0", batch=4, verbose=False,
                    )  # fmt: skip
                    for j, r in enumerate(results):
                        key = f"{task}_{variant}_{scale}_{k + j}"
                        out[key + "_box"] = r.boxes.xyxy.float().cpu().numpy()
                        out[key + "_conf"] = r.boxes.conf.float().cpu().numpy()
                        out[key + "_cls"] = r.boxes.cls.cpu().numpy().astype(np.int32)
                        if r.keypoints is not None:
                            out[key + "_kpt"] = r.keypoints.data.float().cpu().numpy()
                torch.cuda.synchronize()
                timing[f"{task}_{variant}_{scale}"] = 1000 * (time.perf_counter() - t) / n
        for head, nms in (("raw", None), ("e2e", False)):
            exported = Path(YOLO(str(MODELS / weights), task=task).export(
                format="onnx", dynamic=True, simplify=True, imgsz=1280, device="cpu", nms=nms
            ))  # fmt: skip
            shutil.move(exported, OUT / f"{exported.stem}-{head}.onnx")  # не в каталоге весов


def grid3(hidden: torch.Tensor, rows: int, cols: int) -> np.ndarray:
    """Как photoranker_models.worker.HFEmbedBackend._pool("grid3")."""
    normalize = torch.nn.functional.normalize
    patches = hidden[:, -rows * cols :].float()
    x = patches.reshape(len(patches), rows, cols, -1).permute(0, 3, 1, 2)
    cells = torch.nn.functional.adaptive_avg_pool2d(x, 3).flatten(2)
    return (normalize(cells, dim=1).flatten(1) / 3).cpu().numpy()


def dinov2_reference(data, n: int, out: dict, timing: dict) -> None:  # type: ignore[no-untyped-def]
    path = MODELS / "dinov2-base"
    config = json.loads((path / "preprocessor_config.json").read_text())
    mean = np.array(config["image_mean"], np.float32)
    std = np.array(config["image_std"], np.float32)
    model = AutoModel.from_pretrained(path).eval().to("cuda:0")
    for half in (True, False):
        m = model.half() if half else model.float()
        t = time.perf_counter()
        for i in range(n):
            x = (data[f"embed_{i}"].astype(np.float32) / 255.0 - mean) / std
            px = torch.from_numpy(x.transpose(2, 0, 1)[None].copy()).to("cuda:0")
            with torch.no_grad():
                hidden = m(pixel_values=px.half() if half else px).last_hidden_state
            out[f"dino_{'fp16' if half else 'fp32'}_{i}"] = grid3(
                hidden, px.shape[2] // 14, px.shape[3] // 14
            )[0]
        torch.cuda.synchronize()
        timing[f"dino_{'fp16' if half else 'fp32'}"] = 1000 * (time.perf_counter() - t) / n
    model = model.float().cpu()
    dummy = torch.zeros(1, 3, 224, 294)
    torch.onnx.export(
        model, (dummy,), OUT / "dinov2-base.onnx", input_names=["pixel_values"],
        output_names=["last_hidden_state"], opset_version=17, dynamo=False,
        dynamic_axes={
            "pixel_values": {0: "b", 2: "h", 3: "w"}, "last_hidden_state": {0: "b", 1: "t"}
        },
    )  # fmt: skip


def main() -> int:
    data = np.load(OUT / "inputs.npz")
    n = len(data["names"])
    out: dict[str, np.ndarray] = {}
    timing: dict[str, float] = {}
    yolo_reference(data, n, out, timing)
    dinov2_reference(data, n, out, timing)
    np.savez(OUT / "reference.npz", **out)
    (OUT / "torch_timing.json").write_text(json.dumps(timing, indent=1))
    print(json.dumps({k: round(v, 1) for k, v in timing.items()}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
