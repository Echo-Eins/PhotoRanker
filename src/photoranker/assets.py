"""Файлы моделей: закреплённые версии и их установка.

Модели лиц и поз животных исполняет OpenCV DNN на процессоре; детекцию, позу людей и
эмбеддинг кадров — ONNX Runtime в процессе моделей. Сеть нужна один раз, чтобы получить
файлы (`photoranker fetch-models`); при анализе они берутся из каталога моделей
(~/.cache/photoranker/models или $PHOTORANKER_MODELS_DIR) и сверяются с закреплённым
хэшем: другая версия файла — другие пред- и постобработка, и такой файл не используется.

Модели ONNX собирает из исходных весов tools/export_onnx.py — воспроизводимо, бит в бит,
поэтому хэш закреплён за самим файлом сборки. Пока у проекта нет места публикации
(релиза), url у них пуст и они ставятся из каталога сборки: `fetch-models --from КАТАЛОГ`.

Архив (.task MediaPipe — это zip) распаковывается рядом, в папку с именем архива без
расширения; распакованное сверяется с контрольной суммой из архива.
"""

import hashlib
import os
import shutil
import urllib.request
import zipfile
import zlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class Asset:
    name: str  # файл в каталоге моделей
    url: str | None  # закреплённая версия; None — только из каталога сборки (fetch --from)
    sha256: str
    license: str
    source: str
    members: tuple[str, ...] = ()  # что распаковать из архива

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

# Модели процесса моделей (ONNX Runtime), собраны tools/export_onnx.py. YOLO26 — fp16 для
# видеокарты и fp32 для процессора; DINOv2 — fp32 везде (на видеокарте fp32 не медленнее
# прежнего fp16 torch: 11,6 мс против 12,9, docs/F0.md). Эмбеддер — базовый, а не малый
# (ViT-S/14): на bench/series среднее Pairwise F1 0,83 против 0,79, и порог держится на плато
# 0,725–0,775, а у малой — острый пик (замер 2026-10-07).
_YOLO = "Ultralytics YOLO26m ({}): сырая голова, вход RGB uint8; ONNX — tools/export_onnx.py"
DINOV2 = "dinov2-base"
_SEG, _POSE = "сегментация, классы COCO", "поза, 17 точек COCO"
_PINS = (
    ("yolo26m-seg-fp16.onnx", _SEG,
     "6d924af42eb6638ffbbc9b301d7157b29a8b25e3884528c9c4e2637f37c9ca73"),
    ("yolo26m-seg-fp32.onnx", _SEG,
     "9c24baf6ec7d1d1f4f2d15661a7969bf65d9b940bcdfb67c66745ec3047145df"),
    ("yolo26m-pose-fp16.onnx", _POSE,
     "8c394b50ab5b88673252f9c89bcee23444a2d8e788cc843ff4ba3833dcbb14a6"),
    ("yolo26m-pose-fp32.onnx", _POSE,
     "2234b4cb197438baa6b3b5c220d4526e809e2d62311042f3cd586d7f6f3121a9"),
)  # fmt: skip
DETECTION_ASSETS: tuple[Asset, ...] = tuple(
    Asset(name, None, digest, "AGPL-3.0", _YOLO.format(task)) for name, task, digest in _PINS
)
EMBED_ASSETS: tuple[Asset, ...] = (
    Asset(
        name=f"{DINOV2}-fp32.onnx",
        url=None,
        sha256="25c2170526105da78c032941c4d1d6b537554e7081cc5ac93a753de04e48b048",
        license="Apache-2.0",
        source="DINOv2 ViT-B/14 (Meta AI): эмбеддинги кадров для серий; ONNX — export_onnx.py",
    ),
)
SIGLIP = "siglip2-base-patch16-256"
SIGLIP_VISION = f"{SIGLIP}-vision"  # основа имени: файл — <основа>-fp32.onnx
SIGLIP_VOCABULARY = "siglip2-vocab-ru.npz"
SEMANTIC_ASSETS: tuple[Asset, ...] = (
    Asset(
        name=f"{SIGLIP_VISION}-fp32.onnx",
        url=None,
        sha256="e3bf5367b7f57f64bf531be2cb5fe94844af66f54734b35668108bf7f5bb3aec",
        license="Apache-2.0",
        source="SigLIP 2 base-patch16-256 (Google): смысловой вектор кадра — сгустки по темам "
        "и (Ф5) поиск по смыслу; ONNX — export_onnx.py",
    ),
    Asset(
        name=SIGLIP_VOCABULARY,
        url=None,
        sha256="1836c03a6919a051ec277369ddfae335f7084750e8d0cc12bbb8f86702b92c8b",
        license="Apache-2.0",
        source="векторы подсказок SigLIP 2 для словаря тем tools/siglip_vocabulary.tsv: "
        "имена сгустков; export_onnx.py",
    ),
)
# Восстановление резкости и шума (docs/RESTORE.md): Restormer (Zamir и др., CVPR 2022, MIT),
# веса релиза v1.0, архитектура — tools/restormer_arch.py, ONNX — export_onnx.py. Промах фокуса
# и смаз — fp16 для видеокарты (от fp32 не дальше 1 уровня) и fp32; шум — только fp32.
_RESTORMER = "Restormer v1.0 (Zamir и др., CVPR 2022): {}; ONNX — tools/export_onnx.py"
_RESTORE_PINS = (
    ("restormer-defocus-fp16.onnx", "промах фокуса, DPDD",
     "6135ec72c3309352348a54aca6e5728d406c13cd0341f88a2cd2b6463b90c89f"),
    ("restormer-defocus-fp32.onnx", "промах фокуса, DPDD",
     "8bed95ffff5dfd6e6040aa77bf4e857dc4c4c757b8160b6cd5a2659eacd66911"),
    ("restormer-motion-fp16.onnx", "смаз, GoPro",
     "5c395e72648f33d85a655217c062713aa8562b3a36bf9057abd16ed36aac2437"),
    ("restormer-motion-fp32.onnx", "смаз, GoPro",
     "c8d00ce73c9ba1a6bbbd6d619af2b9687d540cd3f176252513e8d3378471cc32"),
    ("restormer-denoise-fp32.onnx", "шум, SIDD",
     "c97b156a9053afe8ce935cb899257434bc0dd8733d98b3504edc896cb994ecd2"),
)  # fmt: skip
RESTORE_ASSETS: tuple[Asset, ...] = tuple(
    Asset(name, None, digest, "MIT", _RESTORMER.format(task))
    for name, task, digest in _RESTORE_PINS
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
    """Файл — ровно закреплённой версии, распакованное совпадает с архивом."""
    path = asset.path(models_dir)
    if not path.is_file():
        raise AssetError(f"нет файла {path}; скачайте: photoranker fetch-models")
    if sha256_of(path) != asset.sha256:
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
    log: Callable[[str], None] = print,
    timeout: float = 120.0,
) -> None:
    """Получить недостающее (или всё при force) — скопировать из каталога source, если там
    есть файл, иначе скачать, — сверить хэш, распаковать архивы. В каталоге моделей файл
    появляется только целым и верным: запись идёт во временный .part рядом."""
    models_dir.mkdir(parents=True, exist_ok=True)
    for asset in assets:
        path = asset.path(models_dir)
        path.parent.mkdir(parents=True, exist_ok=True)
        if force or not path.is_file() or sha256_of(path) != asset.sha256:
            part = path.with_name(path.name + ".part")
            local = source / asset.name if source is not None else None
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
                part.unlink()
                raise AssetError(f"{asset.name}: файл не совпал с закреплённым хэшем")
            os.replace(part, path)
        if asset.members:
            with zipfile.ZipFile(path) as z:
                for name in asset.members:
                    target = asset.member(models_dir, name)
                    target.parent.mkdir(parents=True, exist_ok=True)  # в архиве бывают папки
                    target.write_bytes(z.read(name))
        verify(asset, models_dir)
        log(f"{path}  {path.stat().st_size / 2**20:.1f} МБ  sha256 {asset.sha256[:16]}…")
