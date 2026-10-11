"""Тематические сгустки (docs/GROUPS.md, раздел 5): HDBSCAN по смысловым векторам всей
библиотеки, имена по словарю SigLIP, шум без группы, стабильные id, правки."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pytest

from photoranker.domain.series import Embedding
from photoranker.ingest import ingest_directory
from photoranker.pipeline.pipeline import Pipeline
from photoranker.pipeline.roles import SEMANTIC, Role
from photoranker.pipeline.runner import Runner
from photoranker.pipeline.stage import PhotoContext, PhotoStage
from photoranker.server import groups as G
from photoranker.server.groups import GroupKind
from photoranker.server.regroup import Vocabulary, visual
from photoranker.storage.catalog import Catalog
from tests.conftest import write_jpeg

COLORS = {"red": (200, 30, 30), "green": (30, 190, 40), "blue": (30, 40, 200)}


@dataclass(frozen=True)
class ColorMeaning(PhotoStage[Embedding]):
    """Подделка смыслового вектора: ось — преобладающий цвет кадра, плюс немного шума."""

    implementation: ClassVar[str] = "semantic.color"
    version: ClassVar[int] = 1
    provides: ClassVar[Role[Any]] = SEMANTIC

    def run(self, ctx: PhotoContext) -> Embedding:
        mean = ctx.rgb().reshape(-1, 3).mean(axis=0)
        v = np.zeros(4, np.float32)
        v[int(np.argmax(mean))] = 1.0
        v[3] = float(mean.sum() % 7) / 100  # «оттенок»: различает кадры одного цвета
        return Embedding("color", v / np.linalg.norm(v))


VOCAB = Vocabulary(
    ("Красное", "Зелёное", "Синее"),
    np.eye(3, 4, dtype=np.float32),
    10.0,
    -5.0,
    "test",
)


def frames(folder: Path, color: str, n: int, start: int = 0) -> None:
    rng = np.random.default_rng(start + len(color))
    for i in range(start, start + n):
        img = np.full((64, 64, 3), COLORS[color], np.uint8)
        img = np.clip(img.astype(int) + rng.integers(-8, 8, img.shape), 0, 255).astype(np.uint8)
        write_jpeg(folder / f"{color}_{i}.jpg", img)


@pytest.fixture
def library(tmp_path: Path) -> tuple[Catalog, Path, Pipeline]:
    frames(tmp_path / "shoot", "red", 6)
    frames(tmp_path / "shoot", "green", 6)
    frames(tmp_path / "shoot", "blue", 2)
    catalog = Catalog(tmp_path / "lib.db")
    pipeline = Pipeline((ColorMeaning(),))
    shoot, _ = ingest_directory(catalog, tmp_path / "shoot", "s")
    Runner(catalog, pipeline, workers=0).run(shoot)
    return catalog, tmp_path, pipeline


def names(catalog: Catalog) -> dict[str, list[str]]:
    paths = {r.id: loc.rel_path for s in catalog.shoots() for loc, r in catalog.shoot_photos(s.id)}
    return {
        g.name: sorted(paths[p] for p in g.members)
        for g in G.groups(catalog, None, GroupKind.VISUAL)
    }


def test_clusters_named_noise_left_out_ids_stable(library: tuple[Catalog, Path, Pipeline]) -> None:
    catalog, root, pipeline = library
    assert visual(catalog, pipeline, VOCAB)
    got = names(catalog)
    assert sorted(got) == ["Зелёное", "Красное"]  # двух синих мало для сгустка — шум
    assert len(got["Красное"]) == 6 and all(p.startswith("red") for p in got["Красное"])
    red = next(g for g in G.groups(catalog, None, GroupKind.VISUAL) if g.name == "Красное")
    assert red.extra["label"] == "Красное" and red.extra["score"] > 0.9
    assert not visual(catalog, pipeline, VOCAB)  # то же — ничего
    frames(root / "shoot", "red", 1, start=50)
    shoot, _ = ingest_directory(catalog, root / "shoot", "s")
    Runner(catalog, pipeline, workers=0).run(shoot)
    assert visual(catalog, pipeline, VOCAB)
    again = next(g for g in G.groups(catalog, None, GroupKind.VISUAL) if g.name == "Красное")
    assert again.id == red.id and len(again.members) == 7
    # правка: синий кадр — «это к зелёным»
    green = next(g for g in G.groups(catalog, None, GroupKind.VISUAL) if g.name == "Зелёное")
    blue = next(r.id for loc, r in catalog.shoot_photos(shoot.id) if loc.rel_path == "blue_0.jpg")
    G.move_into(catalog, green, [blue])
    visual(catalog, pipeline, VOCAB)
    assert "blue_0.jpg" in names(catalog)["Зелёное"]
    # без словаря — без имён, но с теми же id
    assert visual(catalog, pipeline, None)
    plain = {g.id: g.name for g in G.groups(catalog, None, GroupKind.VISUAL)}
    assert set(plain) == {red.id, green.id}
    assert sorted(plain.values()) == ["Сгусток 1", "Сгусток 2"]
    catalog.close()


def test_too_few_frames_no_clusters(tmp_path: Path) -> None:
    frames(tmp_path / "shoot", "red", 3)
    with Catalog(tmp_path / "lib.db") as catalog:
        shoot, _ = ingest_directory(catalog, tmp_path / "shoot", "s")
        pipeline = Pipeline((ColorMeaning(),))
        Runner(catalog, pipeline, workers=0).run(shoot)
        visual(catalog, pipeline, VOCAB)
        assert G.groups(catalog, None, GroupKind.VISUAL) == []


def test_vocabulary_of_another_model_leaves_clusters_unnamed(
    library: tuple[Catalog, Path, Pipeline],
) -> None:
    """Словарь на 768 измерений при векторах на 4 (обновили модель без словаря) — сгустки
    есть, но без имён, а задание групп не падает."""
    catalog, _, pipeline = library
    wide = Vocabulary(("Закаты",), np.ones((1, 768), np.float32) / np.sqrt(768), 10.0, -5.0, "w")
    assert visual(catalog, pipeline, wide)
    assert sorted(names(catalog)) == ["Сгусток 1", "Сгусток 2"]
    catalog.close()


@dataclass(frozen=True)
class ColorMeaningV2(ColorMeaning):
    """Новая версия смысловой стадии: те же векторы, другой отпечаток — пересчёт всего."""

    version: ClassVar[int] = 2


def test_new_semantic_version_keeps_ids_names_and_edits(
    library: tuple[Catalog, Path, Pipeline],
) -> None:
    """Приёмка Ф2: пересчёт с новой версией конвейера не меняет id и имена групп с тем же
    составом; имя и правка пользователя переживают пересчёт."""
    catalog, _, pipeline = library
    visual(catalog, pipeline, VOCAB)
    green = next(g for g in G.groups(catalog, None, GroupKind.VISUAL) if g.name == "Зелёное")
    G.rename(catalog, green.id, "Трава")
    blue = next(
        r.id for s in catalog.shoots() for loc, r in catalog.shoot_photos(s.id)
        if loc.rel_path == "blue_0.jpg"
    )  # fmt: skip
    G.move_into(catalog, green, [blue])
    visual(catalog, pipeline, VOCAB)
    before = {g.id: (g.name, g.members) for g in G.groups(catalog, None, GroupKind.VISUAL)}
    v2 = Pipeline((ColorMeaningV2(),))
    assert v2.fingerprint("semantic") != pipeline.fingerprint("semantic")
    for shoot in catalog.shoots():
        Runner(catalog, v2, workers=0).run(shoot)
    marker = catalog.setting("groups.visual:library")
    visual(catalog, v2, VOCAB)
    assert catalog.setting("groups.visual:library") != marker  # новые отпечатки — пересчитано
    after = {g.id: (g.name, g.members) for g in G.groups(catalog, None, GroupKind.VISUAL)}
    assert after == before
    assert before[green.id][0] == "Трава" and blue in before[green.id][1]
    catalog.close()
