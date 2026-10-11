"""Сборка моделей ONNX для PhotoRanker и эталон для их проверки — в среде с torch.

Приложение исполняет модели через ONNX Runtime и torch не требует. Файлы ONNX собираются
отсюда, в среде сборки (Python 3.12: torch, ultralytics, transformers, onnx, onnxslim —
tools/models_env.py), из закреплённых исходных весов:

    YOLO26m-seg, YOLO26m-pose  (ultralytics, AGPL-3.0)  → <имя>-fp16.onnx, <имя>-fp32.onnx
    DINOv2 ViT-B/14            (Meta, Apache-2.0)        → dinov2-base-fp32.onnx
    SigLIP 2 base-patch16-256  (Google, Apache-2.0)      → siglip2-base-patch16-256-vision-fp32.onnx
                                                           и siglip2-vocab-ru.npz (векторы
                                                           подсказок tools/siglip_vocabulary.tsv)
    Restormer                  (Zamir и др., MIT)        → restormer-{defocus,motion}-fp16.onnx,
                                                           restormer-{defocus,motion}-fp32.onnx,
                                                           restormer-denoise-fp32.onnx
                               промах фокуса (DPDD), смаз (GoPro), шум (SIDD); вход и выход —
                               RGB uint8 NHWC того же размера (кратного 8), архитектура —
                               tools/restormer_arch.py

Вход всех моделей — RGB uint8 NHWC (пачка × высота × ширина × 3) с переменными размерами:
перевод в float, деление на 255 (у DINOv2 ещё нормировка среднего и разброса) — первые узлы
графа. Так на видеокарту идёт вчетверо меньше данных, а процессор не считает. У YOLO26 —
сырая голова «один ко многим» (NMS делает приложение) — так, как работал конвейер на
ultralytics 8.4 (nms=None, docs/F0.md, раздел д). В метаданных файла — источник (sha256
исходных весов), версии инструментов, классы и шаг сети.

    .venv-models/bin/python tools/export_onnx.py [--out КАТАЛОГ]
        собрать модели; печатает sha256 для photoranker/assets.py

    .venv-models/bin/python tools/export_onnx.py --reference ВХОДЫ.npz [--only siglip]
        эталон torch на входах tests/onnx_reference_inputs.py (вход сети — квадрат масштаба,
        rect=False, как у приложения): находки YOLO26 с контурами
        масок и точками позы — в fp16 на CUDA (как работал конвейер) и в fp32 на процессоре
        (на CUDA torch считает свёртки в TF32 — это уже не fp32); векторы DINOv2 grid3.
        Сравнивать с ONNX нужно ту же точность: у трудных кадров (человек вниз головой)
        точки позы fp32 и fp16 расходятся на 2–4 px. По умолчанию — в tests/data/onnx_reference.

Модуль совместим с Python 3.12 и не импортирует photoranker.
"""

import argparse
import ast
import hashlib
import itertools
import json
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODELS = Path.home() / ".cache" / "photoranker" / "models"
YOLO_MODELS = (("yolo26m-seg", "segment"), ("yolo26m-pose", "pose"))
DINOV2 = "dinov2-base"
SIGLIP = "siglip2-base-patch16-256"
VOCABULARY = ROOT / "tools" / "siglip_vocabulary.tsv"
PROMPT = "a photo of {}."
TEXT_LENGTH = 64  # SigLIP 2 обучена на текстах, дополненных до 64 токенов
SCALES = (640, 1280)
CONF, IOU, MAX_DET = 0.25, 0.7, 100  # как в стадиях детекции и позы
# восстановление: имя файла ← веса релиза Restormer v1.0 (папка restormer), нормировка слоя
# fp16 (для видеокарты) — у промаха фокуса и смаза: от fp32 не дальше 1 уровня, вдвое быстрее;
# у шума fp16 расходится до 31 уровня на 0,4 % точек (нормировка без центрирования) — только fp32
RESTORMER_MODELS = (
    ("restormer-defocus", "single_image_defocus_deblurring.pth", "WithBias", True),
    ("restormer-motion", "motion_deblurring.pth", "WithBias", True),
    ("restormer-denoise", "real_denoising.pth", "BiasFree", False),
)


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def tool_versions() -> dict[str, str]:
    import onnx
    import torch
    import transformers
    import ultralytics

    return {
        "torch": torch.__version__,
        "ultralytics": ultralytics.__version__,
        "transformers": transformers.__version__,
        "onnx": onnx.__version__,
    }


def set_metadata(model: Any, values: dict[str, str]) -> None:
    present = {p.key: p for p in model.metadata_props}
    for key, value in values.items():
        if key in present:
            present[key].value = value
        else:
            entry = model.metadata_props.add()
            entry.key, entry.value = key, value


def with_uint8_input(model: Any, input_name: str) -> Any:
    """Приклеить к графу вход RGB uint8 NHWC: Transpose → Cast → Div 255 (деление, а не
    умножение на 1/255 — как ultralytics: в fp16 это разные числа)."""
    import onnx
    from onnx import TensorProto, compose, helper, numpy_helper

    graph_input = next(i for i in model.graph.input if i.name == input_name)
    elem = graph_input.type.tensor_type.elem_type
    dtype = np.float16 if elem == TensorProto.FLOAT16 else np.float32
    opset = next(o.version for o in model.opset_import if o.domain in ("", "ai.onnx"))
    pre = helper.make_graph(
        [
            helper.make_node("Transpose", ["image"], ["pre_nchw"], perm=[0, 3, 1, 2]),
            helper.make_node("Cast", ["pre_nchw"], ["pre_float"], to=elem),
            helper.make_node("Div", ["pre_float", "pre_255"], ["pre_out"]),
        ],
        "photoranker_preprocess",
        [
            helper.make_tensor_value_info(
                "image", TensorProto.UINT8, ["batch", "height", "width", 3]
            )
        ],
        [helper.make_tensor_value_info("pre_out", elem, ["batch", 3, "height", "width"])],
        initializer=[numpy_helper.from_array(np.array(255, dtype=dtype), "pre_255")],
    )
    pre_model = helper.make_model(
        pre, opset_imports=[helper.make_opsetid("", opset)], ir_version=model.ir_version
    )
    merged = compose.merge_models(pre_model, model, io_map=[("pre_out", input_name)])
    for prop in model.metadata_props:
        set_metadata(merged, {prop.key: prop.value})
    # Формы промежуточных тензоров (value_info) упрощение onnxslim выводит каждый раз
    # по-разному — с ними файл не воспроизводится бит в бит. ONNX Runtime выводит их сам.
    del merged.graph.value_info[:]
    onnx.checker.check_model(merged)
    return merged


def with_candidates(model: Any, classes: int) -> Any:
    """Отбор кандидатов прямо в графе: из сырого выхода (B, 4 + классы + доп., якоря)
    остаются только якоря, у которых лучший класс уверенней порога conf (вход графа, как
    xc в non_max_suppression ultralytics), — строки (N, C) в float32 и номер кадра пачки
    (N,). Иначе на процессор шёл бы весь выход — при 1280 px 116 × 33 600 чисел на кадр —
    и его перевод из fp16 в numpy стоил дороже самой сети (замер 2026-10-11). Прототипы масок
    тоже переводятся в float32 в графе: numpy переводит fp16 медленно. NMS и маски — у
    приложения (photoranker_models.yolo)."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    graph = model.graph
    raw = graph.output[0]
    elem = raw.type.tensor_type.elem_type
    opset = next(o.version for o in model.opset_import if o.domain in ("", "ai.onnx"))
    consts = [
        numpy_helper.from_array(np.array([4], np.int64), "cand_from"),
        numpy_helper.from_array(np.array([4 + classes], np.int64), "cand_to"),
        numpy_helper.from_array(np.array([2], np.int64), "cand_axis"),
        numpy_helper.from_array(np.array([0], np.int64), "cand_row"),
        numpy_helper.from_array(np.array([1], np.int64), "cand_one"),
    ]
    reduce = (
        helper.make_node("ReduceMax", ["cand_scores", "cand_axis"], ["cand_best"], keepdims=0)
        if opset >= 18
        else helper.make_node("ReduceMax", ["cand_scores"], ["cand_best"], axes=[2], keepdims=0)
    )
    nodes = [
        helper.make_node("Transpose", [raw.name], ["cand_t"], perm=[0, 2, 1]),  # (B, A, C)
        helper.make_node("Slice", ["cand_t", "cand_from", "cand_to", "cand_axis"], ["cand_scores"]),
        reduce,  # (B, A)
        helper.make_node("Greater", ["cand_best", "conf"], ["cand_mask"]),
        helper.make_node("NonZero", ["cand_mask"], ["cand_idx"]),  # (2, N): кадр, якорь
        helper.make_node("Transpose", ["cand_idx"], ["cand_idx_t"], perm=[1, 0]),
        helper.make_node("GatherND", ["cand_t", "cand_idx_t"], ["cand_rows"]),  # (N, C)
        helper.make_node("Cast", ["cand_rows"], ["candidates"], to=TensorProto.FLOAT),
        helper.make_node("Slice", ["cand_idx", "cand_row", "cand_one"], ["cand_image_2d"]),
        helper.make_node("Squeeze", ["cand_image_2d", "cand_row"], ["candidate_image"]),
    ]
    protos = [o.name for o in graph.output[1:]]  # прототипы масок — в float32 тоже в графе
    nodes += [helper.make_node("Cast", [name], ["protos"], to=TensorProto.FLOAT) for name in protos]
    graph.node.extend(nodes)
    graph.initializer.extend(consts)
    graph.input.append(helper.make_tensor_value_info("conf", elem, []))
    del graph.output[:]
    graph.output.extend(
        [
            helper.make_tensor_value_info("candidates", TensorProto.FLOAT, ["n", "c"]),
            helper.make_tensor_value_info("candidate_image", TensorProto.INT64, ["n"]),
            *[
                helper.make_tensor_value_info("protos", TensorProto.FLOAT, ["b", 32, "mh", "mw"])
                for _ in protos
            ],
        ]
    )
    onnx.checker.check_model(model)
    return model


def export_yolo(name: str, task: str, source: Path, out: Path, half: bool) -> Path:
    import onnx
    from ultralytics import YOLO

    precision = "fp16" if half else "fp32"
    target = out / f"{name}-{precision}.onnx"
    with tempfile.TemporaryDirectory() as tmp:
        weights = Path(tmp) / source.name  # ultralytics пишет файл рядом с весами
        shutil.copy(source, weights)
        exported = YOLO(str(weights), task=task).export(
            format="onnx", dynamic=True, simplify=True, imgsz=1280, half=half,
            device=0 if half else "cpu", verbose=False,
        )  # fmt: skip
        model = onnx.load(exported)
    classes = len(ast.literal_eval(next(p.value for p in model.metadata_props if p.key == "names")))
    model = with_candidates(with_uint8_input(model, "images"), classes)
    head = [o.name for o in model.graph.output]
    set_metadata(
        model,
        {
            "date": "",  # время экспорта ultralytics: без него сборка воспроизводима бит в бит
            "photoranker.input": "image: RGB uint8 NHWC",
            # сырая голова с отбором по conf в графе; NMS — у приложения
            "photoranker.head": "candidates",
            "photoranker.outputs": ",".join(head),
            "photoranker.precision": precision,
            "photoranker.source": f"{source.name} sha256 {sha256_of(source)}",
            "photoranker.tools": json.dumps(tool_versions()),
        },
    )
    onnx.save(model, target)
    return target


def export_dinov2(source: Path, out: Path) -> Path:
    import onnx
    import torch
    from transformers import AutoModel

    config = json.loads((source / "preprocessor_config.json").read_text(encoding="utf-8"))
    model = AutoModel.from_pretrained(source, local_files_only=True).eval()

    class Wrapped(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = model
            self.register_buffer("mean", torch.tensor(config["image_mean"]).view(1, 3, 1, 1))
            self.register_buffer("std", torch.tensor(config["image_std"]).view(1, 3, 1, 1))

        def forward(self, image: torch.Tensor) -> torch.Tensor:
            x = image.permute(0, 3, 1, 2).float() / 255.0
            return self.model(pixel_values=(x - self.mean) / self.std).last_hidden_state

    target = out / f"{DINOV2}-fp32.onnx"
    dummy = torch.zeros(1, 224, 294, 3, dtype=torch.uint8)
    torch.onnx.export(
        Wrapped(), (dummy,), str(target), input_names=["image"],
        output_names=["last_hidden_state"], opset_version=17, dynamo=False,
        dynamic_axes={"image": {0: "batch", 1: "height", 2: "width"},
                      "last_hidden_state": {0: "batch", 1: "tokens"}},
    )  # fmt: skip
    exported = onnx.load(str(target))
    weights = source / "model.safetensors"
    set_metadata(
        exported,
        {
            "photoranker.input": "image: RGB uint8 NHWC",
            "photoranker.patch_size": str(model.config.patch_size),
            "photoranker.precision": "fp32",
            "photoranker.source": f"{source.name}/model.safetensors sha256 {sha256_of(weights)}",
            "photoranker.tools": json.dumps(tool_versions()),
        },
    )
    onnx.save(exported, str(target))
    return target


def export_restormer(name: str, weights: Path, layer_norm: str, out: Path, half: bool) -> Path:
    """Restormer: вход — RGB uint8 NHWC (стороны кратны 8: три понижения вдвое), выход —
    восстановленное RGB uint8 NHWC того же размера (обрезка 0…1 и округление — в графе).
    half — веса и свёртки в fp16 (собирается на видеокарте), нормировки — в fp32."""
    import onnx
    import torch

    sys.path.insert(0, str(ROOT / "tools"))
    from restormer_arch import Restormer

    net = Restormer(LayerNorm_type=layer_norm).eval()
    net.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True)["params"])
    device = torch.device("cuda" if half else "cpu")
    net = (net.half() if half else net).to(device)

    class Wrapped(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.net = net

        def forward(self, image: torch.Tensor) -> torch.Tensor:
            x = image.permute(0, 3, 1, 2).float() / 255.0
            y = self.net(x.half() if half else x).float().clamp(0.0, 1.0)
            return torch.floor(y * 255.0 + 0.5).to(torch.uint8).permute(0, 2, 3, 1)

    precision = "fp16" if half else "fp32"
    target = out / f"{name}-{precision}.onnx"
    dummy = torch.zeros(1, 256, 256, 3, dtype=torch.uint8, device=device)
    with torch.no_grad():
        torch.onnx.export(
            Wrapped(), (dummy,), str(target), input_names=["image"], output_names=["restored"],
            opset_version=17, dynamo=False,
            dynamic_axes={"image": {0: "batch", 1: "height", 2: "width"},
                          "restored": {0: "batch", 1: "height", 2: "width"}},
        )  # fmt: skip
    exported = onnx.load(str(target))
    set_metadata(
        exported,
        {
            "photoranker.input": "image: RGB uint8 NHWC, стороны кратны 8",
            "photoranker.output": "restored: RGB uint8 NHWC того же размера",
            "photoranker.precision": precision,
            "photoranker.source": f"Restormer v1.0 {weights.name} sha256 {sha256_of(weights)}",
            "photoranker.license": "MIT (Restormer, Syed Waqas Zamir and contributors)",
            "photoranker.tools": json.dumps(tool_versions()),
        },
    )
    del exported.graph.value_info[:]  # формы промежуточных — выводит ONNX Runtime
    onnx.checker.check_model(exported)
    onnx.save(exported, str(target))
    return target


def read_vocabulary(path: Path = VOCABULARY) -> list[tuple[str, str]]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        ru, en = line.split("\t")
        if (ru, en) != ("ru", "en"):
            rows.append((ru.strip(), en.strip()))
    return rows


def save_npz(path: Path, arrays: dict[str, np.ndarray]) -> None:
    """npz побайтно воспроизводимо: у np.savez в zip попадает текущее время."""
    import io
    import zipfile

    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED) as z:
        for name, value in arrays.items():
            buf = io.BytesIO()
            np.lib.format.write_array(buf, np.asarray(value), allow_pickle=False)
            info = zipfile.ZipInfo(f"{name}.npy", date_time=(1980, 1, 1, 0, 0, 0))
            z.writestr(info, buf.getvalue())


def export_siglip2(source: Path, out: Path) -> list[Path]:
    """Визуальная часть SigLIP 2 (вход — RGB uint8 NHWC 256×256, выход — нормированный
    вектор кадра) и векторы подсказок словаря тем: имена сгустков подбираются сравнением с
    ними, текстовая часть модели (и её токенизатор) приложению для этого не нужны."""
    import onnx
    import torch
    from transformers import AutoModel, AutoTokenizer

    config = json.loads((source / "preprocessor_config.json").read_text(encoding="utf-8"))
    side = int(config["size"]["height"])
    model = AutoModel.from_pretrained(source, local_files_only=True).eval()

    class Vision(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.vision = model.vision_model
            self.register_buffer("mean", torch.tensor(config["image_mean"]).view(1, 3, 1, 1))
            self.register_buffer("std", torch.tensor(config["image_std"]).view(1, 3, 1, 1))

        def forward(self, image: torch.Tensor) -> torch.Tensor:
            x = image.permute(0, 3, 1, 2).float() / 255.0
            pooled = self.vision(pixel_values=(x - self.mean) / self.std).pooler_output
            return pooled / pooled.norm(dim=-1, keepdim=True)

    target = out / f"{SIGLIP}-vision-fp32.onnx"
    dummy = torch.zeros(1, side, side, 3, dtype=torch.uint8)
    torch.onnx.export(
        Vision(), (dummy,), str(target), input_names=["image"], output_names=["image_embeds"],
        opset_version=17, dynamo=False,
        dynamic_axes={"image": {0: "batch"}, "image_embeds": {0: "batch"}},
    )  # fmt: skip
    exported = onnx.load(str(target))
    weights = source / "model.safetensors"
    set_metadata(
        exported,
        {
            "photoranker.input": f"image: RGB uint8 NHWC {side}x{side}",
            "photoranker.input_size": str(side),
            "photoranker.precision": "fp32",
            "photoranker.source": f"{source.name}/model.safetensors sha256 {sha256_of(weights)}",
            "photoranker.tools": json.dumps(tool_versions()),
        },
    )
    onnx.save(exported, str(target))

    vocab = read_vocabulary()
    tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True)
    texts = [PROMPT.format(en) for _, en in vocab]
    tokens = tokenizer(texts, padding="max_length", max_length=TEXT_LENGTH, return_tensors="pt")
    with torch.no_grad():
        text = model.get_text_features(**tokens)
        text = text / text.norm(dim=-1, keepdim=True)
    vocab_path = out / "siglip2-vocab-ru.npz"
    save_npz(
        vocab_path,
        {
            "labels": np.array([ru for ru, _ in vocab]),
            "prompts": np.array(texts),
            "embeds": text.numpy().astype(np.float32),
            "logit_scale": np.array(float(model.logit_scale.exp()), dtype=np.float32),
            "logit_bias": np.array(float(model.logit_bias), dtype=np.float32),
        },
    )
    return [target, vocab_path]


def build(out: Path, sources: Path, only: set[str] | None = None) -> None:
    """only — какие модели собрать (yolo, dinov2, siglip, restormer); None — все."""
    out.mkdir(parents=True, exist_ok=True)
    built: list[Path] = []
    if only is None or "yolo" in only:
        built += [
            export_yolo(name, task, sources / f"{name}.pt", out, half)
            for name, task in YOLO_MODELS
            for half in (True, False)
        ]
    if only is None or "dinov2" in only:
        built.append(export_dinov2(sources / DINOV2, out))
    if only is None or "siglip" in only:
        built += export_siglip2(sources / SIGLIP, out)
    if only is None or "restormer" in only:
        built += [
            export_restormer(name, sources / "restormer" / weights, norm, out, half)
            for name, weights, norm, fp16 in RESTORMER_MODELS
            for half in ((True, False) if fp16 else (False,))
        ]
    print("закреплённые хэши (photoranker/assets.py):")
    for path in built:
        print(f'    ("{path.name}", "{sha256_of(path)}"),  # {path.stat().st_size / 2**20:.1f} МБ')


def grid3(hidden: Any, rows: int, cols: int) -> np.ndarray:
    """Как HFEmbedBackend._pool("grid3") до перехода на ONNX."""
    import torch

    normalize = torch.nn.functional.normalize
    patches = hidden[:, -rows * cols :].float()
    x = patches.reshape(len(patches), rows, cols, -1).permute(0, 3, 1, 2)
    cells = torch.nn.functional.adaptive_avg_pool2d(x, 3).flatten(2)
    return (normalize(cells, dim=1).flatten(1) / 3).cpu().numpy()


def reference(inputs: Path, out: Path, sources: Path) -> None:
    import torch
    from transformers import AutoModel
    from ultralytics import YOLO

    data = np.load(inputs)
    names = sorted({k.split("/")[0] for k in data.files})
    report: dict[str, Any] = {"tools": tool_versions(), "conf": CONF, "iou": IOU, "images": {}}
    for name in names:
        report["images"][name] = {"id": str(data[f"{name}/id"])}
    for (model_name, task), (precision, half, device) in itertools.product(
        YOLO_MODELS, (("fp16", True, 0), ("fp32", False, "cpu"))
    ):
        model = YOLO(str(sources / f"{model_name}.pt"), task=task)
        for name in names:
            entry: dict[str, Any] = {}
            for scale in SCALES:
                bgr = np.ascontiguousarray(data[f"{name}/work_{scale}"][:, :, ::-1])
                (r,) = model.predict(
                    [bgr], imgsz=scale, conf=CONF, iou=IOU, max_det=MAX_DET, half=half,
                    device=device, batch=1, rect=False, verbose=False,
                )  # fmt: skip
                found: dict[str, Any] = {
                    "boxes": np.round(r.boxes.xyxy.float().cpu().numpy(), 2).tolist(),
                    "scores": np.round(r.boxes.conf.float().cpu().numpy(), 4).tolist(),
                    "classes": r.boxes.cls.cpu().numpy().astype(int).tolist(),
                }
                if r.masks is not None:
                    found["polygons"] = [np.round(p, 1).tolist() for p in r.masks.xy]
                if r.keypoints is not None:
                    found["keypoints"] = np.round(
                        r.keypoints.data.float().cpu().numpy(), 2
                    ).tolist()
                entry[str(scale)] = found
            report["images"][name].setdefault(task, {})[precision] = entry
    model = AutoModel.from_pretrained(sources / DINOV2, local_files_only=True).eval()
    model = model.half().to("cuda:0")
    config = json.loads((sources / DINOV2 / "preprocessor_config.json").read_text(encoding="utf-8"))
    mean, std = (
        np.array(config["image_mean"], np.float32),
        np.array(config["image_std"], np.float32),
    )
    vectors = []
    for name in names:
        x = (data[f"{name}/embed"].astype(np.float32) / 255.0 - mean) / std
        t = torch.from_numpy(x.transpose(2, 0, 1)[None].copy()).to("cuda:0").half()
        with torch.no_grad():
            hidden = model(pixel_values=t).last_hidden_state
        vectors.append(grid3(hidden, t.shape[2] // 14, t.shape[3] // 14)[0])
    out.mkdir(parents=True, exist_ok=True)
    (out / "reference.json").write_text(
        json.dumps(report, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8"
    )
    np.save(out / "dinov2_grid3.npy", np.stack(vectors).astype(np.float16))
    print(f"эталон: {len(names)} снимков → {out}")


def reference_siglip(inputs: Path, out: Path, sources: Path) -> None:
    """Эталон SigLIP 2: векторы torch fp32 на процессоре для входов «<имя>/semantic»."""
    import torch
    from transformers import AutoModel

    data = np.load(inputs)
    names = sorted({k.split("/")[0] for k in data.files})
    config = json.loads((sources / SIGLIP / "preprocessor_config.json").read_text(encoding="utf-8"))
    mean = np.array(config["image_mean"], np.float32)
    std = np.array(config["image_std"], np.float32)
    model = AutoModel.from_pretrained(sources / SIGLIP, local_files_only=True).eval()
    vectors = []
    for name in names:
        x = (data[f"{name}/semantic"].astype(np.float32) / 255.0 - mean) / std
        t = torch.from_numpy(x.transpose(2, 0, 1)[None].copy())
        with torch.no_grad():
            v = model.vision_model(pixel_values=t).pooler_output[0].numpy()
        vectors.append(v / np.linalg.norm(v))
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "siglip2.npy", np.stack(vectors).astype(np.float16))
    print(f"эталон SigLIP 2: {len(names)} снимков → {out}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=Path, default=MODELS, help="куда положить ONNX")
    parser.add_argument("--sources", type=Path, default=MODELS, help="исходные веса")
    parser.add_argument("--reference", type=Path, help="снять эталон на этих входах")
    parser.add_argument("--reference-out", type=Path, default=ROOT / "tests/data/onnx_reference")
    parser.add_argument(
        "--only",
        action="append",
        choices=("yolo", "dinov2", "siglip", "restormer"),
        help="собрать только эти",
    )
    args = parser.parse_args()
    if args.reference and args.only == ["siglip"]:
        reference_siglip(args.reference, args.reference_out, args.sources)
    elif args.reference:
        reference(args.reference, args.reference_out, args.sources)
    else:
        build(args.out, args.sources, set(args.only) if args.only else None)
    return 0


if __name__ == "__main__":
    sys.exit(main())
