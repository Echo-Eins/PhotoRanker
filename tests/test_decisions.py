"""Решения отбора в каталоге: миграция схемы, запись пачкой, откат, жизнь вместе с файлом."""

import sqlite3
from collections.abc import Callable
from pathlib import Path

import pytest

from photoranker.domain.decisions import Decision, Flag
from photoranker.ingest import ingest_directory
from photoranker.storage.catalog import _MIGRATIONS, SCHEMA_VERSION, Catalog


@pytest.fixture
def shoot(tmp_path: Path, photo_factory: Callable[..., Path]) -> tuple[Catalog, object]:
    for i, name in enumerate(("astronaut", "coffee", "chelsea")):
        photo_factory(f"sub/{i}.jpg", name)
    catalog = Catalog(tmp_path / "lib.db")
    s, _ = ingest_directory(catalog, tmp_path / "shoot", "s")
    return catalog, s


def test_decision_validation() -> None:
    assert Decision().is_default and not Decision(Flag.PICK).is_default
    with pytest.raises(ValueError, match="звёзд"):
        Decision(Flag.NONE, 6)


def test_set_and_read_decisions(shoot: tuple[Catalog, object]) -> None:
    catalog, s = shoot
    catalog.set_decisions(
        s.id, [("sub/0.jpg", Decision(Flag.PICK, 4)), ("sub/1.jpg", Decision(Flag.REJECT))]
    )
    assert catalog.decisions(s.id) == {
        "sub/0.jpg": Decision(Flag.PICK, 4),
        "sub/1.jpg": Decision(Flag.REJECT, 0),
    }
    catalog.set_decisions(s.id, [("sub/0.jpg", Decision(Flag.NONE, 2)), ("sub/1.jpg", Decision())])
    assert catalog.decisions(s.id) == {"sub/0.jpg": Decision(Flag.NONE, 2)}  # «ничего» — без записи


def test_unknown_path_rolls_back_the_batch(shoot: tuple[Catalog, object]) -> None:
    catalog, s = shoot
    with pytest.raises(KeyError, match="нет файла"):
        catalog.set_decisions(
            s.id, [("sub/0.jpg", Decision(Flag.PICK)), ("nope.jpg", Decision(Flag.PICK))]
        )
    assert catalog.decisions(s.id) == {}


def test_decision_lives_and_dies_with_the_file(
    shoot: tuple[Catalog, object], tmp_path: Path
) -> None:
    catalog, s = shoot
    catalog.set_decisions(
        s.id, [("sub/0.jpg", Decision(Flag.PICK)), ("sub/2.jpg", Decision(Flag.REJECT))]
    )
    (tmp_path / "shoot" / "sub" / "2.jpg").unlink()
    ingest_directory(catalog, tmp_path / "shoot", "s")  # повторный импорт: файла 2 больше нет
    assert catalog.decisions(s.id) == {"sub/0.jpg": Decision(Flag.PICK)}


def test_old_catalog_is_migrated(tmp_path: Path) -> None:
    """Каталог первой схемы (до решений отбора и подписи входов) поднимается до текущей."""
    path = tmp_path / "old.db"
    with sqlite3.connect(path) as conn:
        conn.executescript(_MIGRATIONS[0])
        conn.execute("PRAGMA user_version = 1")
    with Catalog(path) as catalog:
        assert catalog._conn.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION == 3
        assert catalog.decisions(catalog.create_shoot("x", tmp_path).id) == {}
        columns = {r[1] for r in catalog._conn.execute("PRAGMA table_info(artifacts)")}
        assert "inputs" in columns


def test_lookups_for_the_interface(shoot: tuple[Catalog, object], tmp_path: Path) -> None:
    catalog, s = shoot
    loc, rec = catalog.shoot_photos(s.id)[0]
    found = catalog.shoot_photo(s.id, loc.rel_path)
    assert found is not None and found[1].id == rec.id
    assert catalog.shoot_photo(s.id, "nope.jpg") is None
    assert catalog.shoot_by_id(s.id) == s and catalog.shoot_by_id("nope") is None  # type: ignore[arg-type]
    assert catalog.paths_of(rec.id) == [tmp_path / "shoot" / loc.rel_path]
