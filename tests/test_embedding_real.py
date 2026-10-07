"""Настоящий DINOv2 в процессе моделей. Медленный: pytest -m slow; пропускается, если нет
среды моделей или файлов эмбеддера (photoranker fetch-models)."""

from collections.abc import Callable
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pytest

from photoranker.assets import EMBED_ASSETS, missing
from photoranker.domain.series import Embedding, SeriesSet
from photoranker.ingest import ingest_directory
from photoranker.pipeline.models import ModelRuntime, default_model_python, default_models_dir
from photoranker.pipeline.pipeline import Pipeline
from photoranker.pipeline.roles import EMBEDDING, SERIES
from photoranker.pipeline.runner import Runner
from photoranker.stages.embedding import EmbeddingStage
from photoranker.stages.series import SeriesStage
from photoranker.storage.catalog import Catalog, photo_scope, shoot_scope
from photoranker.storage.codec import decode
from tests.conftest import real_rgb, write_jpeg

pytestmark = pytest.mark.slow

PYTHON = default_model_python()
needs_models = pytest.mark.skipif(
    PYTHON is None or bool(missing(EMBED_ASSETS, default_models_dir())),
    reason="нет среды моделей или файлов эмбеддера (photoranker fetch-models)",
)


@needs_models
def test_dinov2_series(tmp_path: Path, photo_factory: Callable[..., Path]) -> None:
    """Тот же сюжет со сдвигом кадра и другой яркостью — одна серия; другие сюжеты — свои.
    Повёрнутый кадр идёт в модель отдельной пачкой (другой размер входа)."""
    astro = real_rgb("astronaut")
    shifted = cv2.convertScaleAbs(np.roll(astro, 24, axis=1), alpha=0.85, beta=10)
    write_jpeg(tmp_path / "shoot" / "0.jpg", astro, taken=datetime(2026, 10, 7, 12, 0, 0))
    write_jpeg(tmp_path / "shoot" / "1.jpg", shifted, taken=datetime(2026, 10, 7, 12, 0, 1))
    photo_factory("2.jpg", "coffee", taken=datetime(2026, 10, 7, 12, 0, 2))
    photo_factory("3.jpg", "chelsea", taken=datetime(2026, 10, 7, 12, 0, 3), orientation=6)
    assert PYTHON is not None
    pipeline = Pipeline((EmbeddingStage(), SeriesStage()))
    with Catalog(tmp_path / "lib.db") as catalog:
        shoot, _ = ingest_directory(catalog, tmp_path / "shoot", "s")
        report = Runner(catalog, pipeline, workers=0, models=ModelRuntime(python=PYTHON)).run(shoot)
        assert report.failed == 0, report.failures
        names = {rec.id: loc.rel_path for loc, rec in catalog.shoot_photos(shoot.id)}
        vec = {}
        for pid, name in names.items():
            a = catalog.artifact(photo_scope(pid), "embedding", pipeline.fingerprint(EMBEDDING))
            assert a is not None and a.payload is not None
            e = decode(Embedding, a.payload)
            assert e.model.startswith("dinov2-base@d73036b56966966d")
            assert e.vector.shape == (768 * 9,)  # grid3: 9 клеток по 768
            vec[name] = e.vector
        # клетки нормированы, и сходство векторов — среднее сходство клеток
        a, b = vec["0.jpg"].reshape(768, 9), vec["1.jpg"].reshape(768, 9)
        assert np.linalg.norm(a, axis=0) == pytest.approx(np.full(9, 1 / 3), abs=1e-3)
        cells = (a * b).sum(axis=0) * 9
        assert float(vec["0.jpg"] @ vec["1.jpg"]) == pytest.approx(float(cells.mean()), abs=1e-5)
        same = float(vec["0.jpg"] @ vec["1.jpg"])
        other = max(float(vec["0.jpg"] @ vec["2.jpg"]), float(vec["0.jpg"] @ vec["3.jpg"]))
        assert same > 0.8 and other < 0.5, (same, other)
        a = catalog.artifact(shoot_scope(shoot.id), "series", pipeline.fingerprint(SERIES))
        assert a is not None and a.payload is not None
        got = [[names[p] for p in s.photos] for s in decode(SeriesSet, a.payload).items]
        assert got == [["0.jpg", "1.jpg"], ["2.jpg"], ["3.jpg"]]
