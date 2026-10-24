"""Файлы моделей: закреплённые версии и их установка.

Модели лиц и поз животных исполняет OpenCV DNN на процессоре; детекцию, позу людей и
эмбеддинг кадров — ONNX Runtime в процессе моделей. Сеть нужна один раз, чтобы получить
файлы (`photoranker fetch-models`); при анализе они берутся из каталога моделей
(~/.cache/photoranker/models или $PHOTORANKER_MODELS_DIR) и сверяются с закреплённым
хэшем: другая версия файла — другие пред- и постобработка, и такой файл не используется.

Модели ONNX собирает из исходных весов tools/export_onnx.py — воспроизводимо, бит в бит,
поэтому хэш закреплён за самим файлом сборки. Пока у проекта нет места публикации
(релиза), url у них пуст и они ставятся из каталога сборки: `fetch-models --from КАТАЛОГ`.

Своя сборка (`fetch-models --from КАТАЛОГ --own-build`). Бит в бит сборка повторяется
только тем же torch: у авторов — 2.6 с CUDA 12.4, а на видеокартах RTX 50xx он не
работает, и torch для процессора даёт другие байты при тех же весах и инструментах (замер
2026-10-24: YOLO26 и DINOv2 своей сборки на бенчмарке серий — те же 0,841). Такой файл
принимается по происхождению: в его метаданных (tools/export_onnx.py) — закреплённые
исходные веса (built_from) и закреплённые версии ultralytics, transformers и onnx. Принятый
хэш записывается в own-builds.json каталога моделей; после этого файл проверяется по нему,
как по закреплённому, — подмена или порча видна так же.

Архив (.task MediaPipe — это zip) распаковывается рядом, в папку с именем архива без
расширения; распакованное сверяется с контрольной суммой из архива.
"""

import hashlib
import json
import mmap
import os
import shutil
import urllib.request
import zipfile
import zlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path


@dataclass(frozen=True, slots=True)
class Asset:
    name: str  # файл в каталоге моделей
    url: str | None  # закреплённая версия; None — только из каталога сборки (fetch --from)
    sha256: str
    license: str
    source: str
    members: tuple[str, ...] = ()  # что распаковать из архива
    # sha256 исходных весов, из которых файл собирают (только у моделей сборки): по нему
    # принимается своя сборка (fetch-models --own-build)
    built_from: str | None = None

    def path(self, models_dir: Path) -> Path:
        return models_dir / self.name

    def member(self, models_dir: Path, name: str) -> Path:
        if name not in self.members:
            raise KeyError(f"{name} нет среди распаковываемых файлов {self.name}")
        return models_dir / Path(self.name).stem / name


YUNET = Asset(
    name="face_detection_yunet_2026may.onnx",
    url=(
        "https://media.githubusercontent.com/media/opencv/opencv_zoo/"
        "26cc381e4d2594bb9f47a26eb8fd96c94a13660d/models/face_detection_yunet/"
        "face_detection_yunet_2026may.onnx"
    ),
    sha256="ebafce4e3c118d6554634be5c27ab333b4c047a9a8c3faf1d7cf93101c22f0f0",
    license="MIT",
    source="YuNet (Shiqi Yu), OpenCV Zoo: детектор лиц с пятью точками",
)
FACE_LANDMARKER = Asset(
    name="face_landmarker.task",
    url=(
        "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
        "face_landmarker/float16/1/face_landmarker.task"
    ),
    sha256="64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff",
    license="Apache-2.0",
    source="MediaPipe Face Landmarker: FaceMesh V2 (478 точек) и Blendshape V2",
    members=("face_landmarks_detector.tflite", "face_blendshapes.tflite"),
)
FACE_ASSETS: tuple[Asset, ...] = (YUNET, FACE_LANDMARKER)

# Поза животных: RTMPose-m (MMPose, Apache-2.0), обучена на AP-10K (CC BY 4.0) после
# предобучения на COCO и AI Challenger (по неофициальному зеркалу AIC — «только для
# исследований»; лицензии проверены 2026-10-10, docs/ROADMAP.md, п. 7а). ONNX из SDK
# MMDeploy; вход 256×256 (в pipeline.json архива — 192×256 по шаблону, модель его не
# принимает), выходы simcc_x и simcc_y (17 × 512).
_RTMPOSE_DIR = (
    "20230831/rtmpose_onnx/rtmpose-m_simcc-ap10k_pt-aic-coco_210e-256x256-7a041aa1_20230206"
)
RTMPOSE_AP10K = Asset(
    name="rtmpose-m_simcc-ap10k_pt-aic-coco_210e-256x256-7a041aa1_20230206.zip",
    url=(
        "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/"
        "rtmpose-m_simcc-ap10k_pt-aic-coco_210e-256x256-7a041aa1_20230206.zip"
    ),
    sha256="2d75445331cf2f21d6e164430f96ffa765cd874872965ae1736932dda03987f0",
    license="Apache-2.0 (данные: AP-10K CC BY 4.0; предобучение COCO и AI Challenger)",
    source="RTMPose-m (OpenMMLab MMPose) на AP-10K: 17 точек четвероногих",
    members=(f"{_RTMPOSE_DIR}/end2end.onnx",),
)
ANIMAL_ASSETS: tuple[Asset, ...] = (RTMPOSE_AP10K,)

SFACE = Asset(
    name="face_recognition_sface_2021dec.onnx",
    url=(
        "https://media.githubusercontent.com/media/opencv/opencv_zoo/"
        "26cc381e4d2594bb9f47a26eb8fd96c94a13660d/models/face_recognition_sface/"
        "face_recognition_sface_2021dec.onnx"
    ),
    sha256="0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79",
    license="Apache-2.0",
    source="SFace (MobileFaceNet), OpenCV Zoo: эмбеддинги лиц для узнавания людей — только "
    "при включённом узнавании; веса учены на CASIA-WebFace, VGGFace2, MS-Celeb-1M "
    "(условия наборов — «для исследований», docs/F0.md, раздел г)",
)
PEOPLE_ASSETS: tuple[Asset, ...] = (SFACE,)

# Место публикации моделей сборки: релиз GitHub и какие файлы в нём есть. Пишет
# tools/publish_models.py; пока None — модели сборки ставятся из каталога (fetch --from).
_RELEASE: str | None = None
_PUBLISHED: frozenset[str] = frozenset()


def _release_url(name: str) -> str | None:
    return f"{_RELEASE}/{name}" if _RELEASE is not None and name in _PUBLISHED else None


# Модели процесса моделей (ONNX Runtime), собраны tools/export_onnx.py. YOLO26 — fp16 для
# видеокарты и fp32 для процессора; DINOv2 — fp32 везде (на видеокарте fp32 не медленнее
# прежнего fp16 torch: 11,6 мс против 12,9, docs/F0.md). Эмбеддер — базовый, а не малый
# (ViT-S/14): на bench/series среднее Pairwise F1 0,83 против 0,79, и порог держится на плато
# 0,725–0,775, а у малой — острый пик (замер 2026-10-07).
_YOLO = "Ultralytics YOLO26m ({}): сырая голова, вход RGB uint8; ONNX — tools/export_onnx.py"
DINOV2 = "dinov2-base"
_SEG, _POSE = "сегментация, классы COCO", "поза, 17 точек COCO"
# исходные веса (tools/models_env.py): YOLO26 — .pt ultralytics/assets v8.4.0, DINOv2 и
# SigLIP 2 — model.safetensors Hugging Face, Restormer — .pth релиза v1.0
_SEG_PT = "16b636f04e8fb6a325b3370f22dc5e5535ff473e384f4d041fd28d788f6ee9f5"
_POSE_PT = "2fbf16367022256a226035695c5c389384c6706e8bb8ab8fcd0e7976f05443c4"
_DINOV2_WEIGHTS = "d73036b56966966d07975d696bde331762f37297e2f095de8cea0040c3aa0841"
_SIGLIP_WEIGHTS = "6125cacc01fa93bdc98a0c5101cefcd69b2ed1f8ab4f38d86f4ad5984f5dc863"
_PINS = (
    ("yolo26m-seg-fp16.onnx", _SEG, _SEG_PT,
     "6d924af42eb6638ffbbc9b301d7157b29a8b25e3884528c9c4e2637f37c9ca73"),
    ("yolo26m-seg-fp32.onnx", _SEG, _SEG_PT,
     "9c24baf6ec7d1d1f4f2d15661a7969bf65d9b940bcdfb67c66745ec3047145df"),
    ("yolo26m-pose-fp16.onnx", _POSE, _POSE_PT,
     "8c394b50ab5b88673252f9c89bcee23444a2d8e788cc843ff4ba3833dcbb14a6"),
    ("yolo26m-pose-fp32.onnx", _POSE, _POSE_PT,
     "2234b4cb197438baa6b3b5c220d4526e809e2d62311042f3cd586d7f6f3121a9"),
)  # fmt: skip
DETECTION_ASSETS: tuple[Asset, ...] = tuple(
    Asset(name, _release_url(name), digest, "AGPL-3.0", _YOLO.format(task), built_from=source)
    for name, task, source, digest in _PINS
)
EMBED_ASSETS: tuple[Asset, ...] = (
    Asset(
        name=f"{DINOV2}-fp32.onnx",
        url=_release_url(f"{DINOV2}-fp32.onnx"),
        sha256="25c2170526105da78c032941c4d1d6b537554e7081cc5ac93a753de04e48b048",
        license="Apache-2.0",
        source="DINOv2 ViT-B/14 (Meta AI): эмбеддинги кадров для серий; ONNX — export_onnx.py",
        built_from=_DINOV2_WEIGHTS,
    ),
)
SIGLIP = "siglip2-base-patch16-256"
SIGLIP_VISION = f"{SIGLIP}-vision"  # основа имени: файл — <основа>-fp32.onnx
SIGLIP_VOCABULARY = "siglip2-vocab-ru.npz"
SEMANTIC_ASSETS: tuple[Asset, ...] = (
    Asset(
        name=f"{SIGLIP_VISION}-fp32.onnx",
        url=_release_url(f"{SIGLIP_VISION}-fp32.onnx"),
        sha256="e3bf5367b7f57f64bf531be2cb5fe94844af66f54734b35668108bf7f5bb3aec",
        license="Apache-2.0",
        source="SigLIP 2 base-patch16-256 (Google): смысловой вектор кадра — сгустки по темам "
        "и (Ф5) поиск по смыслу; ONNX — export_onnx.py",
        built_from=_SIGLIP_WEIGHTS,
    ),
    Asset(
        name=SIGLIP_VOCABULARY,
        url=_release_url(SIGLIP_VOCABULARY),
        sha256="1836c03a6919a051ec277369ddfae335f7084750e8d0cc12bbb8f86702b92c8b",
        license="Apache-2.0",
        source="векторы подсказок SigLIP 2 для словаря тем tools/siglip_vocabulary.tsv: "
        "имена сгустков; export_onnx.py",
        built_from=_SIGLIP_WEIGHTS,
    ),
)
# Восстановление резкости и шума (docs/RESTORE.md): Restormer (Zamir и др., CVPR 2022, MIT),
# веса релиза v1.0, архитектура — tools/restormer_arch.py, ONNX — export_onnx.py. Промах фокуса
# и смаз — fp16 для видеокарты (от fp32 не дальше 1 уровня) и fp32; шум — только fp32.
_RESTORMER = "Restormer v1.0 (Zamir и др., CVPR 2022): {}; ONNX — tools/export_onnx.py"
_DEFOCUS = "7dce451f33f8f5e0faf7c4e3996e5dcc1bd425ecd1ada99b0f9750e490fd4c9e"
_MOTION = "194e38fb5b607c9dc5a5b3e08e65b2e79ee2bf0ef5048e0612f6b2ff2f79da31"
_DENOISE = "4cae18bed8a291b9a5deeeab48756bbe6f61fcf7f31a4cca0969b24608601387"
_RESTORE_PINS = (
    ("restormer-defocus-fp16.onnx", "промах фокуса, DPDD", _DEFOCUS,
     "6135ec72c3309352348a54aca6e5728d406c13cd0341f88a2cd2b6463b90c89f"),
    ("restormer-defocus-fp32.onnx", "промах фокуса, DPDD", _DEFOCUS,
     "8bed95ffff5dfd6e6040aa77bf4e857dc4c4c757b8160b6cd5a2659eacd66911"),
    ("restormer-motion-fp16.onnx", "смаз, GoPro", _MOTION,
     "5c395e72648f33d85a655217c062713aa8562b3a36bf9057abd16ed36aac2437"),
    ("restormer-motion-fp32.onnx", "смаз, GoPro", _MOTION,
     "c8d00ce73c9ba1a6bbbd6d619af2b9687d540cd3f176252513e8d3378471cc32"),
    ("restormer-denoise-fp32.onnx", "шум, SIDD", _DENOISE,
     "c97b156a9053afe8ce935cb899257434bc0dd8733d98b3504edc896cb994ecd2"),
)  # fmt: skip
RESTORE_ASSETS: tuple[Asset, ...] = tuple(
    Asset(name, _release_url(name), digest, "MIT", _RESTORMER.format(task), built_from=source)
    for name, task, source, digest in _RESTORE_PINS
)
MODEL_ASSETS: tuple[Asset, ...] = (*DETECTION_ASSETS, *EMBED_ASSETS, *SEMANTIC_ASSETS)
ALL_ASSETS: tuple[Asset, ...] = (
    *FACE_ASSETS,
    *ANIMAL_ASSETS,
    *PEOPLE_ASSETS,
    *MODEL_ASSETS,
    *RESTORE_ASSETS,
)


class AssetError(RuntimeError):
    pass


def optional(asset: Asset) -> bool:
    """fp16 — ускорение на видеокарте, а не условие работы: без него там берётся fp32
    (photoranker_models.runtime). Нужен fp32 той же модели."""
    return asset.name.endswith("-fp16.onnx")


def required(assets: Sequence[Asset]) -> list[Asset]:
    return [a for a in assets if not optional(a)]


# ---- своя сборка -------------------------------------------------------------------------

OWN_BUILDS = "own-builds.json"
# Инструменты сборки, которыми собраны закреплённые файлы (tools/models_env.py, PACKAGES):
# другая версия — другие пред- и постобработка. torch — любой: от него зависят байты, а не
# граф (у авторов — 2.6 + CUDA 12.4).
BUILD_TOOLS = {"ultralytics": "8.4.174", "transformers": "4.57.6", "onnx": "1.23.2"}


def _varint(buf: bytes | mmap.mmap, i: int) -> tuple[int, int]:
    shift = value = 0
    while True:
        b = buf[i]
        i += 1
        value |= (b & 0x7F) << shift
        if b < 0x80:
            return value, i
        shift += 7


def onnx_metadata(path: Path) -> dict[str, str]:
    """Метаданные модели ONNX (ModelProto.metadata_props, поле 14) без библиотеки onnx и
    без чтения графа: поля верхнего уровня пропускаются по длине, а граф — сотни мегабайт."""
    out: dict[str, str] = {}
    with path.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as m:
        i, end = 0, len(m)
        while i < end:
            key, i = _varint(m, i)
            field, wire = key >> 3, key & 7
            if wire == 0:
                _, i = _varint(m, i)
            elif wire == 1:
                i += 8
            elif wire == 5:
                i += 4
            elif wire == 2:
                size, i = _varint(m, i)
                if field == 14:
                    entry = m[i : i + size]
                    parts: dict[int, str] = {}
                    j = 0
                    while j < len(entry):
                        k, j = _varint(entry, j)
                        n, j = _varint(entry, j)
                        parts[k >> 3] = entry[j : j + n].decode("utf-8")
                        j += n
                    out[parts.get(1, "")] = parts.get(2, "")
                i += size
            else:
                raise AssetError(f"{path}: не модель ONNX (тип поля {wire})")
    return out


def own_builds(models_dir: Path) -> dict[str, dict[str, str]]:
    path = models_dir / OWN_BUILDS
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except ValueError as e:
        raise AssetError(f"{path}: повреждён ({e}); удалите и примите сборку заново") from e
    return {str(k): dict(v) for k, v in data.items()}


def check_own_build(asset: Asset, path: Path, models_dir: Path) -> dict[str, str]:
    """Происхождение своей сборки: исходные веса и инструменты — закреплённые. → запись для
    own-builds.json; AssetError — почему не принята. Словарь тем (npz) метаданных не несёт:
    он принимается вместе с визуальной моделью тех же весов, уже принятой."""
    if asset.built_from is None:
        raise AssetError(f"{asset.name}: не модель сборки — своя сборка не принимается")
    digest = sha256_of(path)
    if not asset.name.endswith(".onnx"):
        accepted = own_builds(models_dir)
        twin = next(
            (
                a
                for a in ALL_ASSETS
                if a.built_from == asset.built_from and a.name.endswith(".onnx")
                and (a.sha256 == _digest_of(a, models_dir) or a.name in accepted)
            ),
            None,
        )  # fmt: skip
        if twin is None:
            raise AssetError(f"{asset.name}: сначала нужна принятая модель тех же весов")
        return {"sha256": digest, "source": asset.built_from, "with": twin.name}
    meta = onnx_metadata(path)
    source = meta.get("photoranker.source", "")
    if f"sha256 {asset.built_from}" not in source:
        raise AssetError(
            f"{asset.name}: собран не из закреплённых весов ({source or 'источник не записан'})"
        )
    try:
        tools = json.loads(meta.get("photoranker.tools", "{}"))
    except ValueError:
        tools = {}
    wrong = {k: tools.get(k) for k, v in BUILD_TOOLS.items() if tools.get(k) != v}
    if wrong:
        raise AssetError(
            f"{asset.name}: инструменты сборки не те — {wrong}, нужны {BUILD_TOOLS} "
            "(tools/models_env.py)"
        )
    return {
        "sha256": digest,
        "source": asset.built_from,
        "torch": str(tools.get("torch", "?")),
        "precision": meta.get("photoranker.precision", ""),
        "accepted": datetime.now(UTC).isoformat(timespec="seconds"),
    }


def _digest_of(asset: Asset, models_dir: Path) -> str | None:
    path = asset.path(models_dir)
    return sha256_of(path) if path.is_file() else None


def _record_own_build(models_dir: Path, name: str, record: dict[str, str]) -> None:
    data = own_builds(models_dir)
    data[name] = record
    path = models_dir / OWN_BUILDS
    part = path.with_name(path.name + ".part")
    part.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(part, path)


def is_own_build(asset: Asset, models_dir: Path) -> bool:
    """Файл в каталоге моделей — своя сборка (принятая), а не закреплённая авторами."""
    record = own_builds(models_dir).get(asset.name)
    return record is not None and record.get("sha256") != asset.sha256


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def missing(assets: Sequence[Asset], models_dir: Path) -> list[Asset]:
    """Каких файлов (или распакованных частей) нет в каталоге."""
    return [
        a
        for a in assets
        if not a.path(models_dir).is_file()
        or any(not a.member(models_dir, m).is_file() for m in a.members)
    ]


_VERIFIED: dict[tuple[str, int, int], str] = {}


def verify_cached(asset: Asset, models_dir: Path) -> None:
    """verify без повторного хэширования, пока файл тот же (размер и mtime): модели ONNX —
    сотни мегабайт, а сверяются перед каждым анализом."""
    path = asset.path(models_dir)
    st = path.stat()
    key = (str(path), st.st_size, st.st_mtime_ns)
    if _VERIFIED.get(key) == asset.sha256:
        return
    verify(asset, models_dir)
    _VERIFIED[key] = asset.sha256


def verify(asset: Asset, models_dir: Path) -> None:
    """Файл — ровно закреплённой версии (или принятой своей сборки: хэш из
    own-builds.json), распакованное совпадает с архивом."""
    path = asset.path(models_dir)
    if not path.is_file():
        raise AssetError(f"нет файла {path}; скачайте: photoranker fetch-models")
    digest = sha256_of(path)
    own = own_builds(models_dir).get(asset.name) if asset.built_from else None
    if digest != asset.sha256 and (own is None or own.get("sha256") != digest):
        raise AssetError(
            f"{path}: хэш не совпадает с закреплённой версией (файл повреждён или другой "
            "версии); перекачайте: photoranker fetch-models --force"
        )
    if asset.members:
        with zipfile.ZipFile(path) as z:
            for name in asset.members:
                target = asset.member(models_dir, name)
                if not target.is_file() or zlib.crc32(target.read_bytes()) != z.getinfo(name).CRC:
                    raise AssetError(
                        f"{target}: нет или не совпадает с {asset.name}; "
                        "photoranker fetch-models --force"
                    )


def fetch(
    assets: Sequence[Asset],
    models_dir: Path,
    *,
    force: bool = False,
    source: Path | None = None,
    own_build: bool = False,
    log: Callable[[str], None] = print,
    timeout: float = 120.0,
) -> list[Asset]:
    """Получить недостающее (или всё при force) — скопировать из каталога source, если там
    есть файл, иначе скачать, — сверить хэш, распаковать архивы. В каталоге моделей файл
    появляется только целым и верным: запись идёт во временный .part рядом. own_build —
    принимать свою сборку по происхождению (check_own_build). → модели сборки, которых
    взять негде (нет ни места публикации, ни файла в source): их нет и после вызова."""
    models_dir.mkdir(parents=True, exist_ok=True)
    unavailable: list[Asset] = []
    for asset in assets:
        path = asset.path(models_dir)
        path.parent.mkdir(parents=True, exist_ok=True)
        local = source / asset.name if source is not None else None
        if asset.url is None and not (local is not None and local.is_file()):
            try:
                verify(asset, models_dir)
            except AssetError:
                unavailable.append(asset)
            continue
        if force or not _file_ok(asset, models_dir):
            part = path.with_name(path.name + ".part")
            if local is not None and local.is_file():
                log(f"копирую {asset.name} ({asset.license}) из {source} …")
                shutil.copyfile(local, part)
            elif asset.url is not None:
                log(f"скачиваю {asset.name} ({asset.license}) …")
                request = urllib.request.Request(asset.url, headers={"User-Agent": "photoranker"})
                with (
                    urllib.request.urlopen(request, timeout=timeout) as response,
                    part.open("wb") as f,
                ):
                    while chunk := response.read(1 << 20):
                        f.write(chunk)
            else:
                raise AssetError(
                    f"{asset.name}: места публикации нет — соберите модели "
                    "(tools/export_onnx.py) и укажите каталог: photoranker fetch-models --from "
                    "КАТАЛОГ"
                )
            if sha256_of(part) != asset.sha256:
                if (
                    not own_build
                    or asset.built_from is None
                    or local is None
                    or not local.is_file()
                ):
                    part.unlink()
                    hint = " (своя сборка — с --own-build)" if asset.built_from else ""
                    raise AssetError(f"{asset.name}: файл не совпал с закреплённым хэшем{hint}")
                try:
                    record = check_own_build(asset, part, models_dir)
                except AssetError:
                    part.unlink()
                    raise
                _record_own_build(models_dir, asset.name, record)
                torch = record.get("torch")
                how = f"torch {torch}" if torch else f"вместе с {record.get('with')}"
                log(f"{asset.name}: своя сборка принята ({how})")
            os.replace(part, path)
        if asset.members:
            with zipfile.ZipFile(path) as z:
                for name in asset.members:
                    target = asset.member(models_dir, name)
                    target.parent.mkdir(parents=True, exist_ok=True)  # в архиве бывают папки
                    target.write_bytes(z.read(name))
        verify(asset, models_dir)
        log(f"{path}  {path.stat().st_size / 2**20:.1f} МБ  sha256 {sha256_of(path)[:16]}…")
    return unavailable


def _file_ok(asset: Asset, models_dir: Path) -> bool:
    """Сам файл на месте и верный (закреплённый или принятой своей сборки); распакованное из
    архива проверяет verify — его чинит повторная распаковка, без скачивания."""
    path = asset.path(models_dir)
    if not path.is_file():
        return False
    digest = sha256_of(path)
    own = own_builds(models_dir).get(asset.name) if asset.built_from else None
    return digest == asset.sha256 or (own is not None and own.get("sha256") == digest)
