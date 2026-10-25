"""ONNX Runtime в процессе моделей: выбор исполнителя, сессии, модели YOLO26, DINOv2, SigLIP 2
и Restormer (восстановление резкости).

Файлы моделей собирает tools/export_onnx.py: вход — RGB uint8 NHWC с переменными размерами,
перевод в float и нормировка — внутри графа. Имя файла — <модель>-<точность>.onnx; fp16
берётся на видеокарте (если разрешено), fp32 — на процессоре и как запасной.

Устройство: auto — CUDA, если есть, затем DirectML (Windows), иначе процессор; cuda, cuda:N,
dml, dml:N, cpu — явно. Явно заказанное недоступное устройство — ошибка, а не тихий
переход на процессор: тихий переход превратил бы час работы в десять.

Модуль не зависит от photoranker.
"""

import ast
import base64
import hashlib
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import numpy.typing as npt

from photoranker_models import yolo


class DeviceUnavailableError(RuntimeError):
    pass


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True, slots=True)
class Device:
    kind: str  # cuda, dml, cpu
    index: int = 0

    @property
    def name(self) -> str:
        return "cpu" if self.kind == "cpu" else f"{self.kind}:{self.index}"

    @property
    def gpu(self) -> bool:
        return self.kind != "cpu"


def _ort() -> Any:
    try:
        import onnxruntime as ort
    except ImportError as e:  # пакет — по устройству: photoranker[gpu], [cpu] или [directml]
        raise DeviceUnavailableError(
            "нет onnxruntime: установите photoranker[gpu] (NVIDIA), [directml] (Windows) или [cpu]"
        ) from e
    return ort


# Модель-проба из одного узла Identity (opset 13, 88 байт): поднимается ли исполнитель
# видеокарты на самом деле. Пакет DirectML объявляет DmlExecutionProvider и там, где у
# видеокарты нет DirectX 12 для вычислений (виртуальные, «базовый адаптер»), — сессия
# тогда молча уходит на процессор.
_PROBE = base64.b64decode(
    "CAcSEXBob3RvcmFua2VyLXByb2JlOjsKEAoBeBIBeSIISWRlbnRpdHkSBXByb2JlWg8KAXgSCgoICAESBAoCCAFi"
    "DwoBeRIKCggIARIECgIIAUIECgAQDQ=="
)
_WORKS: dict[str, bool] = {}  # исполнитель → поднялся ли (одна проба на процесс)
_REASON = {
    "CUDAExecutionProvider": "нет библиотек CUDA/cuDNN или драйвер NVIDIA старее нужного",
    "DmlExecutionProvider": "у видеокарты нет DirectX 12 для вычислений (виртуальная, базовый "
    "адаптер) или драйвер старый",
}


def provider_works(provider: str, options: dict[str, Any] | None = None) -> bool:
    """Поднимается ли исполнитель: сессия пробы, первым — он."""
    if provider not in _WORKS:
        ort = _ort()
        if provider == "CUDAExecutionProvider" and hasattr(ort, "preload_dlls"):
            ort.preload_dlls()  # CUDA и cuDNN из пакетов nvidia-* — как у настоящей сессии
        so = ort.SessionOptions()
        so.log_severity_level = 3
        try:
            s = ort.InferenceSession(
                _PROBE,
                sess_options=so,
                providers=[(provider, options or {}), "CPUExecutionProvider"],
            )
            _WORKS[provider] = s.get_providers()[0] == provider
        except Exception:  # исполнитель упал при создании — тоже «не поднялся»
            _WORKS[provider] = False
    return _WORKS[provider]


def resolve_device(requested: str) -> Device:
    """auto — лучшее, что действительно работает: CUDA, DirectML, процессор (не поднялся
    исполнитель видеокарты — процессор и предупреждение в журнал процесса); явно заданное
    устройство — строго: не поднялось — ошибка, а не тихий процессор."""
    ort = _ort()
    available = set(ort.get_available_providers())
    kind, _, index = requested.partition(":")
    if kind == "auto":
        for gpu, name in (("CUDAExecutionProvider", "cuda"), ("DmlExecutionProvider", "dml")):
            if gpu not in available:
                continue
            if provider_works(gpu):
                return Device(name)
            print(
                f"photoranker: {gpu} не поднялся ({_REASON[gpu]}) — считаю на процессоре",
                file=sys.stderr,
            )
        return Device("cpu")
    if kind == "cpu":
        return Device("cpu")
    provider = {"cuda": "CUDAExecutionProvider", "dml": "DmlExecutionProvider"}.get(kind)
    if provider is None:
        raise DeviceUnavailableError(
            f"неизвестное устройство {requested!r}: auto, cpu, cuda[:N], dml[:N]"
        )
    if provider not in available:
        raise DeviceUnavailableError(
            f"{requested}: в этой сборке onnxruntime нет {provider} (есть: {sorted(available)})"
        )
    return Device(kind, int(index or 0))


def session(
    path: Path | bytes,
    device: Device,
    *,
    cpu_threads: int = 0,
    cuda: dict[str, str] | None = None,
) -> Any:
    """Сессия на устройстве; path — файл модели или граф байтами (ядра анализа строятся в
    коде, photoranker_models.sharpness). Если исполнитель видеокарты не поднялся (нет
    библиотек CUDA, драйвер старый), ONNX Runtime сам перешёл бы на процессор — это ошибка.
    cuda — свои параметры исполнителя CUDA поверх общих."""
    ort = _ort()
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    options.log_severity_level = 3  # только ошибки: предупреждения о свёртках — в журнал не надо
    if cpu_threads > 0:
        options.intra_op_num_threads = cpu_threads
    providers: list[Any]
    if device.kind == "cuda":
        if hasattr(ort, "preload_dlls"):  # CUDA и cuDNN из пакетов nvidia-* рядом с onnxruntime
            ort.preload_dlls()
        # HEURISTIC: перебор алгоритмов свёрток (EXHAUSTIVE) повторялся на каждой новой форме
        # входа, а DEFAULT втрое медленнее (замер Ф0, docs/F0.md, раздел д).
        cuda_options = {
            "device_id": device.index,
            "cudnn_conv_algo_search": "HEURISTIC",
            "arena_extend_strategy": "kSameAsRequested",
            **(cuda or {}),
        }
        providers = [("CUDAExecutionProvider", cuda_options), "CPUExecutionProvider"]
    elif device.kind == "dml":
        providers = [("DmlExecutionProvider", {"device_id": device.index}), "CPUExecutionProvider"]
    else:
        providers = ["CPUExecutionProvider"]
    model = path if isinstance(path, bytes) else str(path)
    s = ort.InferenceSession(model, sess_options=options, providers=providers)
    wanted = providers[0][0] if isinstance(providers[0], tuple) else providers[0]
    if s.get_providers()[0] != wanted:
        raise DeviceUnavailableError(
            f"{device.name}: {wanted} не поднялся ({_REASON.get(wanted, 'исполнитель не создан')})"
            f", ONNX Runtime перешёл бы на {s.get_providers()[0]}"
        )
    return s


def model_file(stem: Path, device: Device, half: bool) -> Path:
    """<модель>-fp16.onnx на видеокарте (если разрешено и есть), иначе <модель>-fp32.onnx."""
    fp16 = stem.with_name(f"{stem.name}-fp16.onnx")
    fp32 = stem.with_name(f"{stem.name}-fp32.onnx")
    if half and device.gpu and fp16.is_file():
        return fp16
    if fp32.is_file():
        return fp32
    raise FileNotFoundError(f"нет файла модели {fp32}; photoranker fetch-models")


def is_oom(exc: BaseException) -> bool:
    text = f"{type(exc).__name__}: {exc}".lower()
    markers = (
        "out of memory",
        "failed to allocate memory",
        "alloc_failed",
        "cudaerrormemoryallocation",
        # cuDNN не смог создать дескриптор (CUDNN_STATUS_INTERNAL_ERROR у cudnnCreate) — так
        # выглядит нехватка видеопамяти при создании сессии или потока ONNX Runtime
        "expr=cudnncreate(",
    )
    return isinstance(exc, MemoryError) or any(m in text for m in markers)


class OnnxModel:
    CUDA: ClassVar[dict[str, str] | None] = None  # свои параметры исполнителя CUDA у вида модели

    def __init__(self, options: dict[str, Any]) -> None:
        self.dev = resolve_device(str(options.get("device", "auto")))
        self.path = model_file(Path(options["weights"]), self.dev, bool(options.get("half", True)))
        self.session = session(
            self.path, self.dev, cpu_threads=int(options.get("cpu_threads", 0)), cuda=self.CUDA
        )
        self.meta: dict[str, str] = dict(self.session.get_modelmeta().custom_metadata_map)
        self.model_id = f"{self.path.name}@{sha256_of(self.path)[:16]}"
        self.device = self.dev.name
        self.input = self.session.get_inputs()[0].name
        self.outputs = [o.name for o in self.session.get_outputs()]


def batch_class(n: int) -> int:
    """Размер пачки, до которого она добивается пустыми кадрами, — степень двойки: форма
    входа почти не меняется (обычно идут полные пачки), а пачка, поделённая при нехватке
    памяти, действительно становится меньше."""
    return 1 << max(0, n - 1).bit_length()


class YoloModel(OnnxModel):
    """YOLO26 с сырой головой (сегментация или поза); разбор — photoranker_models.yolo.

    На каждый масштаб входа — своя сессия, и вход каждой — всегда квадрат масштаба и пачка
    степени двойки: ONNX Runtime на CUDA не перестраивает свёртки между вызовами (раздел о
    входе в photoranker_models.yolo)."""

    def __init__(self, options: dict[str, Any]) -> None:
        super().__init__(options)
        if self.meta.get("photoranker.head") != "candidates":
            raise ValueError(f"{self.path.name}: нужна сборка tools/export_onnx.py (кандидаты)")
        self.names = {int(k): str(v) for k, v in ast.literal_eval(self.meta["names"]).items()}
        self.task = self.meta.get("task", "detect")
        kpt = self.meta.get("kpt_shape")
        self.kpt_shape = tuple(ast.literal_eval(kpt)) if kpt and kpt != "None" else None
        self.cpu_threads = int(options.get("cpu_threads", 0))
        self.by_scale: dict[int, Any] = {}
        self.input = next(i.name for i in self.session.get_inputs() if i.name != "conf")
        self.conf_type = next(i.type for i in self.session.get_inputs() if i.name == "conf")

    def predict(self, images: list[np.ndarray], options: dict[str, Any]) -> list[list[np.ndarray]]:
        size = int(options["imgsz"])
        conf, iou = float(options["conf"]), float(options["iou"])
        max_det, cells = int(options["max_det"]), int(options.get("mask_grid", 64))
        prepared = [yolo.letterbox(np.ascontiguousarray(img), size) for img in images]
        batch = np.zeros((batch_class(len(images)), size, size, 3), np.uint8)
        for k, (x, _) in enumerate(prepared):
            batch[k] = x
        s = self._session(size)
        threshold = np.array(
            conf, np.float16 if self.conf_type == "tensor(float16)" else np.float32
        )
        outs = s.run(self.outputs, {self.input: batch, "conf": threshold})
        rows, image = outs[0], outs[1]
        return [
            self._decode(
                rows[image == k], outs[2][k] if len(outs) > 2 else None, lb, iou, max_det, cells
            )
            for k, (_, lb) in enumerate(prepared)
        ]

    def _session(self, size: int) -> Any:
        """Сессия масштаба: первая — созданная при загрузке, дальше — новая на масштаб. Новая
        сразу считает пустую пачку из четырёх кадров: построение свёрток под форму входа
        не ложится на первую настоящую пачку."""
        if size not in self.by_scale:
            s = (
                session(self.path, self.dev, cpu_threads=self.cpu_threads)
                if self.by_scale
                else self.session
            )
            blank = np.zeros((4, size, size, 3), np.uint8)
            s.run(self.outputs, {self.input: blank, "conf": self._threshold(0.25)})
            self.by_scale[size] = s
        return self.by_scale[size]

    def _threshold(self, conf: float) -> np.ndarray:
        return np.array(conf, np.float16 if self.conf_type == "tensor(float16)" else np.float32)

    def _decode(
        self,
        rows: np.ndarray,
        proto: np.ndarray | None,
        lb: yolo.Letterbox,
        iou: float,
        max_det: int,
        cells: int,
    ) -> list[np.ndarray]:
        sel = yolo.select(rows, len(self.names), iou=iou, max_det=max_det)
        boxes = yolo.to_image_boxes(sel.boxes, lb)
        keep = np.arange(len(boxes))
        grids: list[npt.NDArray[np.bool_]] = []
        if proto is not None:  # сегментация: находки без маски отбрасываются, как у ultralytics
            kept = []
            for i in range(len(boxes)):
                grid = yolo.mask_grid(proto, sel.extra[i], boxes[i], lb, cells)
                if grid is not None:
                    kept.append(i)
                    grids.append(grid)
            keep = np.asarray(kept, np.int64)
        keypoints = (
            yolo.to_image_keypoints(sel.extra[keep], lb)
            if self.kpt_shape is not None
            else np.zeros((0, 0, 3), np.float32)
        )
        shapes = np.array([g.shape for g in grids], np.int32).reshape(-1, 2)
        flat = (
            np.concatenate([g.reshape(-1) for g in grids]).astype(np.uint8)
            if grids
            else np.zeros(0, np.uint8)
        )
        return [
            boxes[keep].astype(np.float32),
            sel.scores[keep].astype(np.float32),
            sel.classes[keep].astype(np.int32),
            flat,
            shapes,
            keypoints.astype(np.float32),
        ]


class EmbedModel(OnnxModel):
    """DINOv2 (ViT): выход — все токены; свёртка в вектор здесь. pool:
      cls        вектор класса — смысл кадра;
      mean       среднее патчей;
      gridG      патчи, усреднённые по сетке G×G клеток кадра (клетка i по строке — от
                 floor(i·n/G) до ceil((i+1)·n/G), как adaptive_avg_pool2d); каждая клетка
                 нормирована, сходство векторов = среднее сходство клеток — чувствительно к
                 компоновке, крупности и ракурсу;
      cls+gridG  оба поровну: сходство = (сходство cls + сходство gridG) / 2.
    Вектор всегда нормирован."""

    def __init__(self, options: dict[str, Any]) -> None:
        super().__init__(options)
        self.patch = int(self.meta.get("photoranker.patch_size", "14"))
        self.names: dict[int, str] = {}

    def embed(self, images: list[np.ndarray], options: dict[str, Any]) -> np.ndarray:
        parts = str(options.get("pool", "cls")).split("+")
        for part in parts:
            if part not in ("cls", "mean") and not (part.startswith("grid") and part[4:].isdigit()):
                raise ValueError(f"неизвестная свёртка {options.get('pool')!r}")
        out: list[np.ndarray | None] = [None] * len(images)
        groups: dict[tuple[int, ...], list[int]] = {}
        for i, img in enumerate(images):
            groups.setdefault(img.shape, []).append(i)
        for idx in groups.values():
            batch = np.stack([np.ascontiguousarray(images[i]) for i in idx])
            (hidden,) = self.session.run(["last_hidden_state"], {self.input: batch})
            rows, cols = batch.shape[1] // self.patch, batch.shape[2] // self.patch
            for k, i in enumerate(idx):
                vectors = [
                    self._pool(part, hidden[k].astype(np.float32), rows, cols) for part in parts
                ]
                out[i] = np.concatenate(vectors) / len(vectors) ** 0.5
        return np.stack([v for v in out if v is not None]).astype(np.float32)

    @staticmethod
    def _pool(part: str, hidden: np.ndarray, rows: int, cols: int) -> np.ndarray:
        def unit(v: np.ndarray) -> np.ndarray:
            return v / max(float(np.linalg.norm(v)), 1e-12)

        patches = hidden[-rows * cols :]  # без вектора класса и регистров
        if part == "cls":
            return unit(hidden[0])
        if part == "mean":
            return unit(patches.mean(axis=0))
        g = int(part[4:])
        grid = patches.reshape(rows, cols, -1)
        cells = []
        for i in range(g):
            r0, r1 = (i * rows) // g, -((-(i + 1) * rows) // g)
            for j in range(g):
                c0, c1 = (j * cols) // g, -((-(j + 1) * cols) // g)
                cells.append(unit(grid[r0:r1, c0:c1].mean(axis=(0, 1))))
        # как flatten (B, D, g²): канал за каналом, внутри — клетки по строкам
        return np.stack(cells, axis=1).reshape(-1) / g


class SiglipModel(OnnxModel):
    """SigLIP 2, визуальная часть: вход — кадры side×side RGB uint8 (сжатие делает стадия),
    выход — нормированный смысловой вектор кадра. Пачка добивается нулями до степени двойки:
    смена формы входа заставляет ORT на CUDA заново подбирать свёртки (docs/F0.md, д)."""

    max_batch = 16

    def __init__(self, options: dict[str, Any]) -> None:
        super().__init__(options)
        self.side = int(self.meta.get("photoranker.input_size", "256"))
        self.names: dict[int, str] = {}

    def embed(self, images: list[np.ndarray], options: dict[str, Any]) -> np.ndarray:
        for img in images:
            if img.shape != (self.side, self.side, 3) or img.dtype != np.uint8:
                raise ValueError(
                    f"вход SigLIP — {self.side}×{self.side} RGB uint8, а не {img.shape}"
                )
        out: list[np.ndarray] = []
        for start in range(0, len(images), self.max_batch):
            chunk = images[start : start + self.max_batch]
            n = len(chunk)
            batch = np.zeros((1 << (n - 1).bit_length(), self.side, self.side, 3), np.uint8)
            batch[:n] = np.stack(chunk)
            (vectors,) = self.session.run(["image_embeds"], {self.input: batch})
            out.append(vectors[:n])
        return np.concatenate(out).astype(np.float32)


class RestoreModel(OnnxModel):
    """Restormer (tools/restormer_arch.py): плитки RGB uint8 (N, S, S, 3) одного размера, сторона
    кратна 8 → восстановленные плитки того же размера. Размер плитки у вызывающего постоянный:
    свёртки подбираются один раз (EXHAUSTIVE — плитка всегда та же, перебор окупается), TF32
    выключен — с ним модель шума расходится с fp32 до 43 уровней (docs/RESTORE.md)."""

    CUDA: ClassVar[dict[str, str] | None] = {
        "cudnn_conv_algo_search": "EXHAUSTIVE",
        "use_tf32": "0",
    }

    def __init__(self, options: dict[str, Any]) -> None:
        super().__init__(options)
        self.names: dict[int, str] = {}
        self.calls: list[int] = []

    def restore(self, tiles: list[np.ndarray], options: dict[str, Any]) -> np.ndarray:
        # массивы протокола — пачки (N, S, S, 3) или отдельные плитки (S, S, 3)
        batch = np.ascontiguousarray(np.concatenate([t if t.ndim == 4 else t[None] for t in tiles]))
        if batch.ndim != 4 or batch.shape[3] != 3 or batch.shape[1] % 8 or batch.shape[2] % 8:
            raise ValueError(f"плитки — (N, H, W, 3) со сторонами, кратными 8, а не {batch.shape}")
        self.calls.append(len(batch))
        out: np.ndarray = self.session.run(self.outputs, {self.input: batch})[0]
        return out


def onnxruntime_info() -> dict[str, Any]:
    try:
        ort = _ort()
    except DeviceUnavailableError as e:
        return {"onnxruntime": None, "providers": [], "error": str(e)}
    return {"onnxruntime": ort.__version__, "providers": ort.get_available_providers(),
            "pid": os.getpid()}  # fmt: skip
