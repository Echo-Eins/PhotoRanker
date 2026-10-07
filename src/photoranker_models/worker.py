"""Процесс моделей: держит модели загруженными и считает пачки изображений.

Запускается приложением в отдельном интерпретаторе со своей средой (torch, ultralytics,
transformers), см. photoranker.pipeline.models. Сеть не нужна и не используется:
YOLO_OFFLINE=1 (заодно выключает аналитику ultralytics), YOLO_AUTOINSTALL=false — никаких
установок пакетов на лету; HF_HUB_OFFLINE=1 и HF_HUB_DISABLE_TELEMETRY=1 — то же для
transformers; веса — только из локальных файлов.

Канал: команды приходят в stdin, ответы уходят в исходный stdout. Сам stdout процесса
перенаправлен в stderr, чтобы печать библиотек не испортила протокол.

Команды (поле "op"):
    hello                      версии и устройство
    load {backend, weights, task, device, half}      → {model, model_id, device, names}
    predict {model, imgsz, conf, iou, max_det} + изображения RGB uint8 → результаты
    embed {model, pool} + изображения RGB uint8 (уже нужного размера) → векторы (N, D)
    shutdown
Ошибка — {"ok": false, "error": текст, "oom": нехватка видеопамяти}.

Модуль совместим с Python 3.12 и не зависит от photoranker.
"""

import faulthandler
import hashlib
import os
import signal
import sys
import traceback
from pathlib import Path
from typing import Any

import numpy as np

from photoranker_models.protocol import read_message, write_message


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def _empty_result() -> list[np.ndarray]:
    return [
        np.zeros((0, 4), np.float32),
        np.zeros(0, np.float32),
        np.zeros(0, np.int32),
        np.zeros((0, 2), np.float32),
        np.zeros(1, np.int32),
        np.zeros((0, 0, 3), np.float32),
    ]


class FakeBackend:
    """Модель без torch — для тестов исполнителя: находит «человека» в центральной четверти
    кадра. Управление поведением — через параметры загрузки: fail_marker — изображение,
    у которого первый пиксель равен этому значению, вызывает ошибку; oom_above — пачка
    больше этого размера изображает нехватку видеопамяти; die_on_call — процесс
    завершается на этом по счёту вызове."""

    def __init__(self, options: dict[str, Any]) -> None:
        self.names = {0: "person", 15: "cat", 41: "cup"}
        self.fail_marker = options.get("fail_marker")
        self.oom_above = options.get("oom_above")
        self.die_on_call = options.get("die_on_call")  # имитация падения процесса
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
        out = []
        for img in images:
            if self.fail_marker is not None and int(img[0, 0, 0]) == self.fail_marker:
                raise ValueError("имитация ошибки модели")
            h, w = img.shape[:2]
            box = np.array([[w / 4, h / 4, 3 * w / 4, 3 * h / 4]], np.float32)
            poly = np.array(
                [[w / 2, h / 4], [3 * w / 4, h / 2], [w / 2, 3 * h / 4], [w / 4, h / 2]], np.float32
            )
            keypoints = np.zeros((1, 17, 3), np.float32)
            keypoints[0, :, 0], keypoints[0, :, 1], keypoints[0, :, 2] = w / 2, h / 2, 0.9
            out.append(
                [
                    box,
                    np.array([0.9], np.float32),
                    np.array([0], np.int32),
                    poly,
                    np.array([0, 4], np.int32),
                    keypoints,
                ]
            )
        return out


class HFEmbedBackend:
    """Эмбеддер изображений из transformers (DINOv2): веса — локальная папка с config.json,
    model.safetensors и preprocessor_config.json; сеть не нужна. Изображения приходят уже
    нужного размера (стороны кратны патчу) — здесь только нормировка и проход модели.
    pool — свёртка выхода в вектор (он всегда нормирован):
      cls        вектор класса — смысл кадра;
      mean       среднее патчей;
      gridG      патчи, усреднённые по сетке G×G клеток кадра: каждая клетка нормирована,
                 сходство векторов = среднее сходство клеток — чувствительно к компоновке,
                 крупности и ракурсу;
      cls+gridG  оба поровну: сходство = (сходство cls + сходство gridG) / 2."""

    def __init__(self, options: dict[str, Any]) -> None:
        import json

        import torch
        from transformers import AutoModel

        path = Path(options["weights"])
        weights = path / "model.safetensors"
        if not weights.is_file():
            raise FileNotFoundError(f"нет весов {weights}")
        requested = options.get("device", "auto")
        self.device = (
            ("cuda:0" if torch.cuda.is_available() else "cpu") if requested == "auto" else requested
        )
        self.half = bool(options.get("half", True)) and self.device.startswith("cuda")
        model = AutoModel.from_pretrained(path, local_files_only=True).to(self.device).eval()
        self.model = model.half() if self.half else model
        prep = json.loads((path / "preprocessor_config.json").read_text(encoding="utf-8"))
        self.mean = np.array(prep.get("image_mean", [0.485, 0.456, 0.406]), np.float32)
        self.std = np.array(prep.get("image_std", [0.229, 0.224, 0.225]), np.float32)
        self.patch = int(model.config.patch_size)
        self.names: dict[int, str] = {}
        self.model_id = f"{path.name}@{_sha256(weights)[:16]}"
        self.torch = torch

    def embed(self, images: list[np.ndarray], options: dict[str, Any]) -> np.ndarray:
        torch = self.torch
        pool = str(options.get("pool", "cls"))
        parts = pool.split("+")
        for part in parts:
            if part not in ("cls", "mean") and not (part.startswith("grid") and part[4:].isdigit()):
                raise ValueError(f"неизвестная свёртка {pool!r}")
        out: list[np.ndarray | None] = [None] * len(images)
        by_shape: dict[tuple[int, ...], list[int]] = {}
        for i, img in enumerate(images):
            by_shape.setdefault(img.shape, []).append(i)
        for idx in by_shape.values():
            x = np.stack([images[i] for i in idx]).astype(np.float32) / 255.0
            x = (x - self.mean) / self.std
            t = torch.from_numpy(x.transpose(0, 3, 1, 2).copy()).to(self.device)
            with torch.no_grad():
                hidden = self.model(pixel_values=t.half() if self.half else t).last_hidden_state
            hidden = hidden.float()
            rows, cols = t.shape[2] // self.patch, t.shape[3] // self.patch
            patches = hidden[:, -rows * cols :]  # без вектора класса и регистров
            vectors = [self._pool(part, hidden[:, 0], patches, rows, cols) for part in parts]
            vec = (torch.cat(vectors, dim=1) / len(vectors) ** 0.5).cpu().numpy()
            for k, i in enumerate(idx):
                out[i] = vec[k]
        return np.stack([v for v in out if v is not None])

    def _pool(self, part: str, cls: Any, patches: Any, rows: int, cols: int) -> Any:
        """Нормированный вектор одной свёртки (B, D′)."""
        normalize = self.torch.nn.functional.normalize
        if part == "cls":
            return normalize(cls, dim=1)
        if part == "mean":
            return normalize(patches.mean(dim=1), dim=1)
        g = int(part[4:])
        x = patches.reshape(len(patches), rows, cols, -1).permute(0, 3, 1, 2)
        cells = self.torch.nn.functional.adaptive_avg_pool2d(x, g).flatten(2)  # (B, D, g²)
        return normalize(cells, dim=1).flatten(1) / g  # клетки нормированы, вектор — тоже


class UltralyticsBackend:
    def __init__(self, options: dict[str, Any]) -> None:
        import torch
        from ultralytics import YOLO

        weights = Path(options["weights"])
        if not weights.is_file():
            raise FileNotFoundError(f"нет файла весов {weights}")
        requested = options.get("device", "auto")
        self.device = (
            ("cuda:0" if torch.cuda.is_available() else "cpu") if requested == "auto" else requested
        )
        self.half = bool(options.get("half", True)) and self.device.startswith("cuda")
        self.task = options.get("task")
        self.model = YOLO(str(weights), task=self.task)
        self.names = {int(k): str(v) for k, v in self.model.names.items()}
        self.model_id = f"{weights.name}@{_sha256(weights)[:16]}"
        # Первый вызов ultralytics настраивает предсказатель (слияние слоёв, fp16, прогрев
        # CUDA) — около 2 с. Он делается здесь: загруженная модель готова считать, и это
        # время не ложится на первую пачку кадров.
        blank = np.zeros((640, 640, 3), np.uint8)
        self.predict([blank], {"imgsz": 640, "conf": 0.25, "iou": 0.7, "max_det": 1})

    def predict(self, images: list[np.ndarray], options: dict[str, Any]) -> list[list[np.ndarray]]:
        # Ultralytics считает numpy-изображения BGR (соглашение OpenCV); приходят RGB.
        bgr = [np.ascontiguousarray(img[:, :, ::-1]) for img in images]
        results = self.model.predict(
            bgr,
            imgsz=int(options["imgsz"]),
            conf=float(options["conf"]),
            iou=float(options["iou"]),
            max_det=int(options["max_det"]),
            device=self.device,
            half=self.half,
            batch=len(bgr),
            verbose=False,
            save=False,
        )
        out = []
        for r in results:
            n = 0 if r.boxes is None else len(r.boxes)
            if n == 0:
                out.append(_empty_result())
                continue
            boxes = r.boxes.xyxy.float().cpu().numpy().astype(np.float32)
            conf = r.boxes.conf.float().cpu().numpy().astype(np.float32)
            cls = r.boxes.cls.cpu().numpy().astype(np.int32)
            polygons = (
                list(r.masks.xy) if r.masks is not None else [np.zeros((0, 2), np.float32)] * n
            )
            offsets = np.zeros(n + 1, np.int32)
            offsets[1:] = np.cumsum([len(p) for p in polygons])
            flat = (
                np.concatenate([np.asarray(p, np.float32).reshape(-1, 2) for p in polygons])
                if offsets[-1]
                else np.zeros((0, 2), np.float32)
            )
            keypoints = (
                r.keypoints.data.float().cpu().numpy().astype(np.float32)
                if r.keypoints is not None
                else np.zeros((0, 0, 3), np.float32)
            )
            out.append([boxes, conf, cls, flat, offsets, keypoints])
        return out


def _is_oom(exc: BaseException) -> bool:
    text = f"{type(exc).__name__}: {exc}".lower()
    return "out of memory" in text or isinstance(exc, MemoryError)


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
                info: dict[str, Any] = {
                    "ok": True,
                    "python": sys.version.split()[0],
                    "pid": os.getpid(),
                }
                try:
                    import torch

                    info.update(
                        torch=torch.__version__,
                        cuda=torch.cuda.is_available(),
                        gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                    )
                except ImportError:
                    info.update(torch=None, cuda=False, gpu=None)
                write_message(out, info)
            elif op == "load":
                backend = request["backend"]
                key = request["key"]
                if key not in models:
                    factory = {"fake": FakeBackend, "hf-embed": HFEmbedBackend}
                    models[key] = factory.get(backend, UltralyticsBackend)(request)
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
            oom = _is_oom(exc)
            if oom:
                try:
                    import torch

                    torch.cuda.empty_cache()
                except Exception:
                    pass
            write_message(
                out,
                {
                    "ok": False,
                    "error": f"{type(exc).__name__}: {exc}",
                    "oom": oom,
                    "trace": traceback.format_exc(limit=4),
                },
            )


def main() -> None:
    # Диагностика зависаний: kill -USR1 <pid> — стеки всех потоков в журнал процесса.
    faulthandler.register(signal.SIGUSR1, file=sys.stderr, all_threads=True)
    os.environ.setdefault("YOLO_OFFLINE", "1")
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    os.environ.setdefault("YOLO_VERBOSE", "false")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")  # transformers: только локальные файлы
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    protocol_out = os.fdopen(os.dup(sys.stdout.fileno()), "wb", buffering=0)
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())  # печать библиотек — в stderr
    protocol_in = os.fdopen(os.dup(sys.stdin.fileno()), "rb", buffering=0)
    serve(protocol_in, protocol_out)


if __name__ == "__main__":
    main()
