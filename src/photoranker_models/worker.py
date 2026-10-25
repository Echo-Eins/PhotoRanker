"""Процесс моделей: держит модели загруженными и считает пачки изображений.

Модели — файлы ONNX (tools/export_onnx.py), исполнитель — ONNX Runtime на видеокарте или
процессоре (photoranker_models.runtime). Процесс отдельный не из-за среды — она та же, что у
приложения, — а ради изоляции: падение драйвера или нехватка памяти не роняет приложение,
а процесс перезапускается (photoranker.pipeline.models). Сеть не нужна и не используется.

Канал: команды приходят в stdin, ответы уходят в исходный stdout. Сам stdout процесса
перенаправлен в stderr, чтобы печать библиотек не испортила протокол.

Команды (поле "op"):
    hello                                     версии и исполнители ONNX Runtime
    device {device}                           → {device}: каким будет исполнитель моделей (cuda:0,
                                              dml:0, cpu) — планировщику до загрузки моделей
    load {backend, weights, task, device, half, cpu_threads}  → {model_id, device, names}
    predict {key, imgsz, conf, iou, max_det, mask_grid} + изображения RGB uint8 → находки
    embed {key, pool} + изображения RGB uint8 (уже нужного размера) → векторы (N, D)
    restore {key} + плитки RGB uint8 одного размера → восстановленные плитки (N, H, W, 3)
    prompt {key} + кадр 384×384 RGB uint8 → {prompt} (теги DAPE, OSEDiff)
    enhance {key, prompt} + плитки RGB uint8 → плитки OSEDiff того же размера
    sharpness {key, sizes} + кадры RGB uint8 в полном разрешении (обычно через общую память)
                                              → по кадру пять массивов карты резкости и noise
    faces {key, score, nms, top_k} + изображения BGR uint8 → по изображению находки YuNet (N, 15)
Бэкенд osediff (photoranker_models.osediff) — в среде с torch; импортируется при загрузке.
    shutdown
Находки кадра — шесть массивов: рамки (N, 4), уверенности (N,), классы (N,), сетки масок
подряд (uint8), их формы (N, 2) — (0, 0) у находки без маски, точки (N, K, 3) или
(0, 0, 3). Всё — в пикселях присланного изображения.
Ошибка — {"ok": false, "error": текст, "oom": нехватка памяти}.

Модуль не зависит от photoranker.
"""

import faulthandler
import os
import signal
import sys
import traceback
from typing import Any

import numpy as np

from photoranker_models.protocol import read_message, write_message
from photoranker_models.runtime import (
    EmbedModel,
    RestoreModel,
    SiglipModel,
    YoloModel,
    is_oom,
    onnxruntime_info,
)
from photoranker_models.sharpness import SharpnessKernel
from photoranker_models.yunet import YunetModel


class FakeBackend:
    """Модель без файлов — для тестов исполнителя: находит «человека» в центральной четверти
    кадра (маска — ромб в его рамке). Управление поведением — через параметры загрузки:
    fail_marker — изображение, у которого первый пиксель равен этому значению, вызывает
    ошибку; oom_above — пачка больше этого размера изображает нехватку видеопамяти;
    die_on_call — процесс завершается на этом по счёту вызове; oom_flag — путь к файлу:
    пока он есть, любая пачка изображает нехватку видеопамяти (её держит «чужой процесс»)."""

    def __init__(self, options: dict[str, Any]) -> None:
        self.names = {0: "person", 15: "cat", 41: "cup"}
        self.fail_marker = options.get("fail_marker")
        self.oom_above = options.get("oom_above")
        self.die_on_call = options.get("die_on_call")  # имитация падения процесса
        self.oom_flag = options.get("oom_flag")
        self.model_id = "fake@0"
        self.device = "cpu"
        self.calls: list[int] = []

    def embed(self, images: list[np.ndarray], options: dict[str, Any]) -> np.ndarray:
        """Вектор — уменьшенная яркость 8×8: похожие кадры дают близкие векторы."""
        self.calls.append(len(images))
        out = []
        for img in images:
            h, w = img.shape[:2]
            gray = img.astype(np.float32).mean(axis=2)
            ys, xs = np.linspace(0, h, 9).astype(int), np.linspace(0, w, 9).astype(int)
            v = np.array([gray[ys[i]:ys[i + 1], xs[j]:xs[j + 1]].mean()
                          for i in range(8) for j in range(8)], np.float32)  # fmt: skip
            v = v - v.mean() + 1e-3
            out.append(v / np.linalg.norm(v))
        return np.stack(out)

    def predict(self, images: list[np.ndarray], options: dict[str, Any]) -> list[list[np.ndarray]]:
        self.calls.append(len(images))
        if self.die_on_call is not None and len(self.calls) == self.die_on_call:
            os._exit(3)
        if self.oom_above is not None and len(images) > self.oom_above:
            raise MemoryError("CUDA out of memory (имитация)")
        if self.oom_flag is not None and os.path.exists(self.oom_flag):
            raise MemoryError("CUDA out of memory (имитация: память держит другой процесс)")
        out: list[list[np.ndarray]] = []
        for img in images:
            if self.fail_marker is not None and int(img[0, 0, 0]) == self.fail_marker:
                raise ValueError("имитация ошибки модели")
            h, w = img.shape[:2]
            box = np.array([[w / 4, h / 4, 3 * w / 4, 3 * h / 4]], np.float32)
            cells = int(options.get("mask_grid", 64)) or 8
            u = (np.arange(cells) + 0.5) / cells - 0.5
            diamond = np.abs(u)[None, :] + np.abs(u)[:, None] <= 0.5  # ромб в рамке
            keypoints = np.zeros((1, 17, 3), np.float32)
            keypoints[0, :, 0], keypoints[0, :, 1], keypoints[0, :, 2] = w / 2, h / 2, 0.9
            out.append(
                [
                    box,
                    np.array([0.9], np.float32),
                    np.array([0], np.int32),
                    diamond.reshape(-1).astype(np.uint8),
                    np.array([diamond.shape], np.int32),
                    keypoints,
                ]
            )
        return out


def serve(inp: Any, out: Any) -> None:
    models: dict[str, Any] = {}
    while True:
        try:
            request, arrays = read_message(inp)
        except EOFError:
            return
        op = request.get("op")
        try:
            if op == "hello":
                info: dict[str, Any] = {"ok": True, "python": sys.version.split()[0]}
                info.update(onnxruntime_info())
                write_message(out, info)
            elif op == "device":
                from photoranker_models.runtime import resolve_device

                write_message(
                    out, {"ok": True, "device": resolve_device(str(request["device"])).name}
                )
            elif op == "load":
                backend = request["backend"]
                key = request["key"]
                if key not in models:
                    factory = {
                        "fake": FakeBackend,
                        "yolo": YoloModel,
                        "embed": EmbedModel,
                        "siglip": SiglipModel,
                        "restore": RestoreModel,
                        "sharpness": SharpnessKernel,
                        "yunet": YunetModel,
                    }
                    if backend == "osediff":  # torch — только в этой среде и только здесь
                        from photoranker_models.osediff import OsediffModel

                        models[key] = OsediffModel(request)
                    elif backend not in factory:
                        raise ValueError(f"неизвестный бэкенд {backend!r}")
                    else:
                        models[key] = factory[backend](request)
                m = models[key]
                write_message(
                    out,
                    {
                        "ok": True,
                        "model_id": m.model_id,
                        "device": m.device,
                        "names": {str(k): v for k, v in m.names.items()},
                    },
                )
            elif op == "predict":
                m = models[request["key"]]
                results = m.predict(arrays, request)
                flat: list[np.ndarray] = [a for per_image in results for a in per_image]
                write_message(out, {"ok": True, "count": len(results), "per_image": 6}, flat)
            elif op == "embed":
                m = models[request["key"]]
                vectors = np.ascontiguousarray(m.embed(arrays, request), dtype=np.float32)
                write_message(out, {"ok": True}, [vectors])
            elif op == "restore":
                m = models[request["key"]]
                restored = np.ascontiguousarray(m.restore(arrays, request), dtype=np.uint8)
                write_message(out, {"ok": True}, [restored])
            elif op == "prompt":
                m = models[request["key"]]
                write_message(out, {"ok": True, "prompt": m.prompt(arrays, request)})
            elif op == "enhance":
                m = models[request["key"]]
                enhanced = np.ascontiguousarray(m.enhance(arrays, request), dtype=np.uint8)
                write_message(out, {"ok": True}, [enhanced])
            elif op == "sharpness":
                m = models[request["key"]]
                sizes = [(int(w), int(h)) for w, h in request["sizes"]]
                maps = m.sharpness_batch(
                    [(a, w, h) for a, (w, h) in zip(arrays, sizes, strict=True)]
                )
                fields = ("e1", "e2", "edge_sigma", "sigma_by_angle", "count_by_angle")
                write_message(
                    out,
                    {"ok": True, "noise": [r["noise"] for r in maps], "per_image": len(fields)},
                    [np.ascontiguousarray(r[f]) for r in maps for f in fields],
                )
                del arrays  # виды на общую память отправителя
            elif op == "faces":
                m = models[request["key"]]
                found = m.detect(arrays, request)
                write_message(out, {"ok": True}, found)
            elif op == "stats":
                write_message(
                    out,
                    {"ok": True, "calls": {k: getattr(m, "calls", []) for k, m in models.items()}},
                )
            elif op == "shutdown":
                write_message(out, {"ok": True})
                return
            else:
                write_message(
                    out, {"ok": False, "error": f"неизвестная команда {op!r}", "oom": False}
                )
        except Exception as exc:  # ошибка одной команды не роняет процесс
            write_message(
                out,
                {
                    "ok": False,
                    "error": f"{type(exc).__name__}: {exc}",
                    "oom": is_oom(exc),
                    "trace": traceback.format_exc(limit=4),
                },
            )


def main() -> None:
    # Диагностика зависаний: kill -USR1 <pid> — стеки всех потоков в журнал процесса.
    if hasattr(signal, "SIGUSR1"):  # в Windows сигнала нет
        faulthandler.register(signal.SIGUSR1, file=sys.stderr, all_threads=True)
    protocol_out = os.fdopen(os.dup(sys.stdout.fileno()), "wb", buffering=0)
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())  # печать библиотек — в stderr
    protocol_in = os.fdopen(os.dup(sys.stdin.fileno()), "rb", buffering=0)
    serve(protocol_in, protocol_out)


if __name__ == "__main__":
    main()
