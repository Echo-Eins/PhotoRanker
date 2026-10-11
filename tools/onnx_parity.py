"""Процесс моделей (ONNX Runtime) против прежнего пути torch на 200 кадрах COCO.

Входы и эталон — из разведки Ф0 (tools/f0/onnx_inputs.py, tools/f0/onnx_reference.py):
~/.cache/photoranker/f0/onnx/inputs.npz и reference.npz — ultralytics 8.4 в fp16 на CUDA
пачками по 4, как работал конвейер. Сравнение — как в tests/test_models_onnx_real.py:
находки сопоставляются по классу и IoU ≥ 0,5. Печатает долю найденных, лишние, разницу
уверенности, IoU рамок и сдвиг точек позы, отдельно для 640 и 1280 px.

    .venv/bin/python tools/onnx_parity.py [--device cuda|cpu]
"""

import argparse
from pathlib import Path

import numpy as np

from photoranker.domain.geometry import Size
from photoranker.imaging.decode import resize_area
from photoranker.pipeline.models import ModelRuntime, ModelWorker, RawPrediction
from photoranker.stages.detection import YoloDetectionStage
from photoranker.stages.pose import YoloPoseStage

F0 = Path.home() / ".cache/photoranker/f0/onnx"


def iou(a: np.ndarray, b: np.ndarray) -> float:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    return float(inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter))


def compare(ref: dict[str, np.ndarray], got: RawPrediction, tally: dict[str, list[float]]) -> None:
    taken: set[int] = set()
    tally["ref"].append(len(ref["conf"]))
    for i in np.argsort(-ref["conf"]):
        best, best_iou = None, 0.5
        for j in range(len(got.boxes)):
            if j in taken or int(got.classes[j]) != int(ref["cls"][i]):
                continue
            v = iou(ref["box"][i], got.boxes[j])
            if v >= best_iou:
                best, best_iou = j, v
        if best is None:
            continue
        taken.add(best)
        tally["hit"].append(1)
        tally["dconf"].append(abs(float(ref["conf"][i] - got.scores[best])))
        tally["iou"].append(best_iou)
        if "kpt" in ref:
            vis = ref["kpt"][i][:, 2] > 0.5
            d = np.linalg.norm(ref["kpt"][i][vis, :2] - got.keypoints[best][vis, :2], axis=1)
            tally["kpt"].extend(d.tolist())
    tally["extra"].append(len(got.boxes) - len(taken))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    data, ref = np.load(F0 / "inputs.npz"), np.load(F0 / "reference.npz")
    n = len(data["names"])
    with ModelWorker(ModelRuntime(device=args.device)) as worker:
        for stage, task in ((YoloDetectionStage(), "segment"), (YoloPoseStage(), "pose")):
            model = worker.load(stage.model_spec())
            for scale in stage.scales:
                tally: dict[str, list[float]] = {
                    k: [] for k in ("ref", "hit", "dconf", "iou", "kpt", "extra")
                }
                for k in range(0, n, 4):
                    images = []
                    for i in range(k, min(n, k + 4)):
                        work = data[f"work_{i}"]
                        size = Size(work.shape[1], work.shape[0]).fit_within(scale)
                        images.append(resize_area(work, size))
                    got = model.predict(
                        images, imgsz=scale, conf=stage.conf, iou=stage.iou, max_det=stage.max_det
                    )
                    for i, g in zip(range(k, k + len(images)), got, strict=True):
                        key = f"{task}_fp16_{scale}_{i}"
                        entry = {
                            "box": ref[key + "_box"],
                            "conf": ref[key + "_conf"],
                            "cls": ref[key + "_cls"],
                        }
                        if key + "_kpt" in ref:
                            entry["kpt"] = ref[key + "_kpt"]
                        compare(entry, g, tally)
                total, hit = int(sum(tally["ref"])), len(tally["hit"])
                line = (
                    f"{task} {scale}: найдено {hit}/{total} ({hit / max(total, 1):.1%}), "
                    f"лишних {int(sum(tally['extra']))}; Δуверенности медиана "
                    f"{np.median(tally['dconf']):.4f}, макс {np.max(tally['dconf']):.3f}; "
                    f"IoU медиана {np.median(tally['iou']):.4f}, мин {np.min(tally['iou']):.3f}"
                )
                if tally["kpt"]:
                    line += (
                        f"; точки: медиана {np.median(tally['kpt']):.2f} px, 99 % "
                        f"{np.percentile(tally['kpt'], 99):.1f} px"
                    )
                print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
