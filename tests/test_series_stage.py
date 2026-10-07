"""Стадии эмбеддинга и серий в конвейере: поддельный эмбеддер в процессе моделей."""

import sys
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

from photoranker.domain.geometry import Size
from photoranker.domain.series import Embedding, SeriesSet
from photoranker.ingest import ingest_directory
from photoranker.pipeline.models import ModelRuntime, ModelSpec
from photoranker.pipeline.pipeline import Pipeline
from photoranker.pipeline.roles import EMBEDDING, SERIES
from photoranker.pipeline.runner import Runner
from photoranker.stages.embedding import EmbeddingStage, embed_size
from photoranker.stages.series import SeriesStage
from photoranker.storage.catalog import Catalog, photo_scope, shoot_scope
from photoranker.storage.codec import decode
from tests.conftest import write_jpeg


@dataclass(frozen=True)
class FakeEmbedding(EmbeddingStage):
    def model_spec(self) -> ModelSpec:
        return ModelSpec("fake", "fake-embed", "embed")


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
    pipeline = Pipeline((FakeEmbedding(), SeriesStage()))
    runtime = ModelRuntime(python=Path(sys.executable), models_dir=tmp_path / "models")
    with Catalog(tmp_path / "lib.db") as catalog:
        shoot, _ = ingest_directory(catalog, tmp_path / "shoot", "s")
        report = Runner(catalog, pipeline, workers=0, models=runtime).run(shoot)
        assert (report.computed, report.failed) == (7 + 1, 0)
        names = {rec.id: loc.rel_path for loc, rec in catalog.shoot_photos(shoot.id)}
        vectors = {}
        for pid, name in names.items():
            a = catalog.artifact(photo_scope(pid), "embedding", pipeline.fingerprint(EMBEDDING))
            assert a is not None and a.payload is not None
            e = decode(Embedding, a.payload)  # норму проверяет домен
            assert e.model == "fake@0"
            vectors[name] = e.vector
        assert float(vectors["5.jpg"] @ vectors["6.jpg"]) > 0.999
        a = catalog.artifact(shoot_scope(shoot.id), "series", pipeline.fingerprint(SERIES))
        assert a is not None and a.payload is not None
        ss = decode(SeriesSet, a.payload)
        got = [[names[p] for p in s.photos] for s in ss.items]
        assert got == [["0.jpg", "1.jpg"], ["2.jpg", "3.jpg"], ["4.jpg"], ["5.jpg"], ["6.jpg"]]
        assert [s.index for s in ss.items] == [0, 1, 2, 3, 4]
        assert ss.items[0].cohesion > 0.99
