"""Стадии эмбеддинга и серий в конвейере: поддельный эмбеддер в процессе моделей и
поддельные объекты кадра."""

import io
import sys
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, ClassVar

import numpy as np

from photoranker.domain.geometry import Box, Size
from photoranker.domain.series import Embedding, SeriesSet
from photoranker.domain.subjects import (
    Detections,
    Face,
    Poses,
    Subject,
    SubjectCategory,
    Subjects,
)
from photoranker.ingest import ingest_directory
from photoranker.pipeline.models import ModelRuntime, ModelSpec
from photoranker.pipeline.pipeline import Pipeline
from photoranker.pipeline.roles import DETECTIONS, EMBEDDING, POSES, SERIES, SUBJECTS, Role
from photoranker.pipeline.runner import Runner
from photoranker.pipeline.stage import PhotoContext, PhotoStage
from photoranker.stages.embedding import EmbeddingStage, embed_size
from photoranker.stages.series import SeriesStage
from photoranker.storage.catalog import Catalog, photo_scope, shoot_scope
from photoranker.storage.codec import decode
from tests.conftest import write_jpeg


@dataclass(frozen=True)
class FakeEmbedding(EmbeddingStage):
    def model_spec(self) -> ModelSpec:
        return ModelSpec("fake", "fake-embed", "embed")


@dataclass(frozen=True)
class NoSubjects(PhotoStage[Subjects]):
    """Объектов нет: серии решаются сходством и ориентацией."""

    implementation: ClassVar[str] = "subjects.none"
    version: ClassVar[int] = 1
    provides: ClassVar[Role[Any]] = SUBJECTS

    def run(self, ctx: PhotoContext) -> Subjects:
        return Subjects(())


@dataclass(frozen=True)
class NoDetections(PhotoStage[Detections]):
    """Детектор ничего не нашёл: люди — только по лицам (SubjectsStage)."""

    implementation: ClassVar[str] = "detections.none"
    version: ClassVar[int] = 1
    provides: ClassVar[Role[Any]] = DETECTIONS

    def run(self, ctx: PhotoContext) -> Detections:
        return Detections("none", ())


@dataclass(frozen=True)
class NoPoses(PhotoStage[Poses]):
    implementation: ClassVar[str] = "poses.none"
    version: ClassVar[int] = 1
    provides: ClassVar[Role[Any]] = POSES

    def run(self, ctx: PhotoContext) -> Poses:
        return Poses("none", ())


@dataclass(frozen=True)
class SquareFace(PhotoStage[Subjects]):
    """Один человек, его лицо — светлый квадрат на тёмном кадре (нет квадрата — лица нет):
    размер квадрата задаёт крупность."""

    implementation: ClassVar[str] = "subjects.square-face"
    version: ClassVar[int] = 1
    provides: ClassVar[Role[Any]] = SUBJECTS

    def run(self, ctx: PhotoContext) -> Subjects:
        ys, xs = np.nonzero(ctx.luminance() > 0.6)
        size = ctx.record.size
        face = None
        if len(xs):
            box = Box(float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1))
            face = Face(box, 0.9, None, None, None)
        person = Subject(
            0, SubjectCategory.PERSON, "person", Box(0, 0, size.width, size.height), 0.9,
            None, face, None, (), 0.5,
        )  # fmt: skip
        return Subjects((person,))


@dataclass(frozen=True)
class ConstEmbedding(PhotoStage[Embedding]):
    """Все кадры одинаковы для эмбеддинга: серии решают ориентация и крупность."""

    implementation: ClassVar[str] = "embed.const"
    version: ClassVar[int] = 1
    provides: ClassVar[Role[Any]] = EMBEDDING

    def run(self, ctx: PhotoContext) -> Embedding:
        return Embedding("const", np.ones(4, np.float32) / 2)


def test_embed_size_keeps_aspect_and_patch() -> None:
    assert embed_size(Size(1280, 853), 224, 14) == Size(336, 224)
    assert embed_size(Size(853, 1280), 224, 14) == Size(224, 336)
    assert embed_size(Size(1280, 1280), 224, 14) == Size(224, 224)
    s = embed_size(Size(1280, 300), 224, 14)
    assert s.height == 224 and s.width % 14 == 0


def test_series_from_embeddings(tmp_path: Path, photo_factory: Callable[..., Path]) -> None:
    """Два кадра одного сюжета, два другого, затем снова первый — три серии (правило 1).
    Два ровных серых кадра поддельный эмбеддер считает одинаковыми (сходство 1), но второй
    повёрнут тегом ориентации в портрет — новая серия (правило 4): ориентация берётся из
    канонического кадра, а не из записанного в файле."""
    for i, name in enumerate(["astronaut", "astronaut", "coffee", "coffee", "astronaut"]):
        photo_factory(f"{i}.jpg", name, taken=datetime(2026, 10, 7, 12, 0, i))
    for i, (level, orientation) in enumerate([(120, None), (121, 6)], start=5):
        gray = np.full((300, 400, 3), level, np.uint8)
        write_jpeg(tmp_path / "shoot" / f"{i}.jpg", gray, orientation=orientation,
                   taken=datetime(2026, 10, 7, 12, 0, i))  # fmt: skip
    pipeline = Pipeline((FakeEmbedding(), NoSubjects(), SeriesStage()))
    runtime = ModelRuntime(python=Path(sys.executable), models_dir=tmp_path / "models")
    with Catalog(tmp_path / "lib.db") as catalog:
        shoot, _ = ingest_directory(catalog, tmp_path / "shoot", "s")
        report = Runner(catalog, pipeline, workers=0, models=runtime).run(shoot)
        assert (report.computed, report.failed) == (7 + 7 + 1, 0)
        names = {rec.id: loc.rel_path for loc, rec in catalog.shoot_photos(shoot.id)}
        vectors = {}
        for pid, name in names.items():
            a = catalog.artifact(photo_scope(pid), "embedding", pipeline.fingerprint(EMBEDDING))
            assert a is not None and a.payload is not None and a.payload.arrays is not None
            with np.load(io.BytesIO(a.payload.arrays)) as stored:  # в каталоге — float16
                assert {str(stored[k].dtype) for k in stored.files} == {"float16"}
            e = decode(Embedding, a.payload)  # норму проверяет домен; в памяти — float32
            assert e.model == "fake@0" and e.vector.dtype == np.float32
            vectors[name] = e.vector
        assert float(vectors["5.jpg"] @ vectors["6.jpg"]) > 0.999
        a = catalog.artifact(shoot_scope(shoot.id), "series", pipeline.fingerprint(SERIES))
        assert a is not None and a.payload is not None
        ss = decode(SeriesSet, a.payload)
        got = [[names[p] for p in s.photos] for s in ss.items]
        assert got == [["0.jpg", "1.jpg"], ["2.jpg", "3.jpg"], ["4.jpg"], ["5.jpg"], ["6.jpg"]]
        assert [s.index for s in ss.items] == [0, 1, 2, 3, 4]
        assert ss.items[0].cohesion > 0.99


def test_series_split_by_people_scale(tmp_path: Path) -> None:
    """Правило 3 в конвейере: эмбеддинг у всех кадров один, крупность — размер «лица» того
    же человека. 60 → 66 px (×1,1) — та же серия; → 90 (×1,36) — новая; кадр без
    лица крупность не меняет, следующий сравнивается с последним измеренным (90 → 92);
    → 60 (×1,53) — новая; 60 → без лица → 84: сравнение с 60 (×1,4) — новая серия, хотя
    сосед без лица."""
    for i, side in enumerate([60, 66, 90, None, 92, 60, None, 84]):
        img = np.full((300, 400, 3), 40, np.uint8)
        if side is not None:
            img[100 : 100 + side, 150 : 150 + side] = 255
        write_jpeg(tmp_path / "shoot" / f"{i}.jpg", img, taken=datetime(2026, 10, 7, 12, 0, i))
    pipeline = Pipeline((ConstEmbedding(), SquareFace(), SeriesStage()))
    with Catalog(tmp_path / "lib.db") as catalog:
        shoot, _ = ingest_directory(catalog, tmp_path / "shoot", "s")
        report = Runner(catalog, pipeline, workers=0).run(shoot)
        assert report.failed == 0, report.failures
        names = {rec.id: loc.rel_path for loc, rec in catalog.shoot_photos(shoot.id)}
        a = catalog.artifact(shoot_scope(shoot.id), "series", pipeline.fingerprint(SERIES))
        assert a is not None and a.payload is not None
        got = [[names[p] for p in s.photos] for s in decode(SeriesSet, a.payload).items]
        assert got == [
            ["0.jpg", "1.jpg"],
            ["2.jpg", "3.jpg", "4.jpg"],
            ["5.jpg", "6.jpg"],
            ["7.jpg"],
        ]
