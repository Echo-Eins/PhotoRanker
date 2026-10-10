"""Файлы моделей, которые приложение исполняет само — на CPU, через OpenCV DNN.

Сеть нужна один раз, чтобы их скачать (`photoranker fetch-models`); при анализе файлы
берутся из каталога моделей (~/.cache/photoranker/models или $PHOTORANKER_MODELS_DIR) и
сверяются с закреплённым хэшем: другая версия файла — другие пред- и постобработка, и
такой файл не используется.

Архив (.task MediaPipe — это zip) распаковывается рядом, в папку с именем архива без
расширения; распакованное сверяется с контрольной суммой из архива.
"""

import hashlib
import os
import urllib.request
import zipfile
import zlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class Asset:
    name: str  # файл в каталоге моделей
    url: str  # закреплённая версия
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

# Эмбеддер кадров для серий — DINOv2 ViT-B/14 (Meta, Apache-2.0); исполняется в процессе
# моделей (transformers), здесь — только закреплённые файлы. Папка — веса EmbeddingStage.
# Базовая, а не малая (ViT-S/14, 88 МБ): на bench/series среднее Pairwise F1 0,83 против
# 0,79, и порог держится на плато 0,725–0,775, а у малой — острый пик (замер 2026-10-07).
DINOV2_DIR = "dinov2-base"
_DINOV2_REV = (
    "https://huggingface.co/facebook/dinov2-base/resolve/f9e44c814b77203eaa57a6bdbbd535f21ede1415"
)
EMBED_ASSETS: tuple[Asset, ...] = tuple(
    Asset(
        name=f"{DINOV2_DIR}/{file}",
        url=f"{_DINOV2_REV}/{file}",
        sha256=digest,
        license="Apache-2.0",
        source="DINOv2 ViT-B/14 (Meta AI): эмбеддинги кадров для серий",
    )
    for file, digest in (
        ("config.json", "f7ff4cfa73d2f70647dbf6950541ad25d73082d54c2e7e9bded160c7656b2a70"),
        (
            "preprocessor_config.json",
            "14e780d86fa1861f8751f868d7f45425b5feb55c38ca26f152ca5097ab30f828",
        ),
        ("model.safetensors", "d73036b56966966d07975d696bde331762f37297e2f095de8cea0040c3aa0841"),
    )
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
    log: Callable[[str], None] = print,
    timeout: float = 120.0,
) -> None:
    """Скачать недостающее (или всё при force), сверить хэш, распаковать архивы."""
    models_dir.mkdir(parents=True, exist_ok=True)
    for asset in assets:
        path = asset.path(models_dir)
        path.parent.mkdir(parents=True, exist_ok=True)
        if force or not path.is_file() or sha256_of(path) != asset.sha256:
            log(f"скачиваю {asset.name} ({asset.license}) …")
            part = path.with_name(path.name + ".part")
            request = urllib.request.Request(asset.url, headers={"User-Agent": "photoranker"})
            with urllib.request.urlopen(request, timeout=timeout) as response, part.open("wb") as f:
                while chunk := response.read(1 << 20):
                    f.write(chunk)
            if sha256_of(part) != asset.sha256:
                part.unlink()
                raise AssetError(f"{asset.name}: скачанный файл не совпал с закреплённым хэшем")
            os.replace(part, path)
        if asset.members:
            with zipfile.ZipFile(path) as z:
                for name in asset.members:
                    target = asset.member(models_dir, name)
                    target.parent.mkdir(parents=True, exist_ok=True)  # в архиве бывают папки
                    target.write_bytes(z.read(name))
        verify(asset, models_dir)
        log(f"{path}  {path.stat().st_size / 2**20:.1f} МБ  sha256 {asset.sha256[:16]}…")
