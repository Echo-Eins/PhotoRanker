"""Решения отбора в каталоге: запись пачкой, откат, жизнь вместе с кадром, миграции схемы
с резервной копией, ревизии съёмки (docs/SERVER.md, разделы 3 и 4)."""

import shutil
import sqlite3
from collections.abc import Callable
from pathlib import Path

import pytest

from photoranker.domain.decisions import Choice, ColorLabel, Decision
from photoranker.domain.photo import PhotoId, Shoot
from photoranker.ingest import ingest_directory
from photoranker.storage import catalog as catalog_module
from photoranker.storage.catalog import _MIGRATIONS, SCHEMA_VERSION, Catalog, MigrationError


@pytest.fixture
def shoot(tmp_path: Path, photo_factory: Callable[..., Path]) -> tuple[Catalog, Shoot]:
    for i, name in enumerate(("astronaut", "coffee", "chelsea")):
        photo_factory(f"sub/{i}.jpg", name)
    catalog = Catalog(tmp_path / "lib.db")
    s, _ = ingest_directory(catalog, tmp_path / "shoot", "s")
    return catalog, s


def ids(catalog: Catalog, s: Shoot) -> dict[str, PhotoId]:
    return {loc.rel_path: loc.photo for loc in catalog.locations(s.id)}


def test_decision_validation() -> None:
    assert Decision().is_default and not Decision(Choice.KEEP).is_default
    assert not Decision(color=ColorLabel.RED).is_default
    with pytest.raises(ValueError, match="звёзд"):
        Decision(None, 6)


def test_set_and_read_decisions(shoot: tuple[Catalog, Shoot]) -> None:
    catalog, s = shoot
    p = ids(catalog, s)
    catalog.set_decisions(
        s.id,
        [
            (p["sub/0.jpg"], Decision(Choice.BEST, 5, ColorLabel.GREEN)),
            (p["sub/1.jpg"], Decision(Choice.REJECT)),
        ],
        device_id="dev1",
    )
    assert catalog.decisions(s.id) == {
        p["sub/0.jpg"]: Decision(Choice.BEST, 5, ColorLabel.GREEN),
        p["sub/1.jpg"]: Decision(Choice.REJECT, 0),
    }
    assert catalog.decision_times(s.id)[p["sub/0.jpg"]][1] == "dev1"
    catalog.set_decisions(s.id, [(p["sub/0.jpg"], Decision(None, 2)), (p["sub/1.jpg"], Decision())])
    assert catalog.decisions(s.id) == {p["sub/0.jpg"]: Decision(None, 2)}  # «ничего» — без записи


def test_unknown_photo_rolls_back_the_batch(shoot: tuple[Catalog, Shoot]) -> None:
    catalog, s = shoot
    p = ids(catalog, s)
    before = catalog.revision(s.id)
    with pytest.raises(KeyError, match="нет кадра"):
        catalog.set_decisions(
            s.id, [(p["sub/0.jpg"], Decision(Choice.KEEP)), (PhotoId("0" * 32), Decision())]
        )
    assert catalog.decisions(s.id) == {} and catalog.revision(s.id) == before


def test_decision_returns_with_the_photo(shoot: tuple[Catalog, Shoot], tmp_path: Path) -> None:
    catalog, s = shoot
    p = ids(catalog, s)
    catalog.set_decisions(
        s.id, [(p["sub/0.jpg"], Decision(Choice.KEEP)), (p["sub/2.jpg"], Decision(Choice.REJECT))]
    )
    catalog.set_keywords(s.id, p["sub/2.jpg"], ["кот", " кот ", ""])
    assert catalog.keywords(s.id) == {p["sub/2.jpg"]: ("кот",)}
    original = tmp_path / "shoot" / "sub" / "2.jpg"
    moved = tmp_path / "away.jpg"
    original.rename(moved)
    ingest_directory(catalog, tmp_path / "shoot", "s")  # повторный импорт: файла 2 больше нет
    assert catalog.decisions(s.id) == {p["sub/0.jpg"]: Decision(Choice.KEEP)}
    assert catalog.keywords(s.id) == {}
    removed = [c for c in catalog.changes(s.id) if c.deleted]
    assert [(c.entity, c.entity_id) for c in removed] == [("photo", p["sub/2.jpg"])]
    moved.rename(original.with_name("renamed.jpg"))
    ingest_directory(catalog, s.root, s.name)
    assert catalog.decisions(s.id)[p["sub/2.jpg"]] == Decision(Choice.REJECT)
    assert catalog.keywords(s.id)[p["sub/2.jpg"]] == ("кот",)


def test_byte_copies_share_one_decision(tmp_path: Path, photo_factory: Callable[..., Path]) -> None:
    """Два пути с одинаковым содержимым — один кадр и одно решение."""
    first = photo_factory("a.jpg", "coffee")
    shutil.copyfile(first, first.with_name("copy.jpg"))
    with Catalog(tmp_path / "lib.db") as catalog:
        s, _ = ingest_directory(catalog, tmp_path / "shoot", "s")
        (pid,) = {loc.photo for loc in catalog.locations(s.id)}
        catalog.set_decisions(s.id, [(pid, Decision(Choice.KEEP, 3))])
        assert catalog.decisions(s.id) == {pid: Decision(Choice.KEEP, 3)}
        catalog.remove_locations(s.id, ["a.jpg"])  # копия осталась — кадр в съёмке
        assert catalog.decisions(s.id) == {pid: Decision(Choice.KEEP, 3)}


def test_revisions_track_what_changed(shoot: tuple[Catalog, Shoot]) -> None:
    catalog, s = shoot
    p = ids(catalog, s)
    r0 = catalog.revision(s.id)
    assert r0 >= 1 and {c.entity_id for c in catalog.changes(s.id)} == set(p.values())
    r1 = catalog.set_decisions(s.id, [(p["sub/1.jpg"], Decision(Choice.KEEP))])
    assert r1 == r0 + 1 == catalog.revision(s.id)
    assert [(c.entity_id, c.revision) for c in catalog.changes(s.id, since=r0)] == [
        (p["sub/1.jpg"], r1)
    ]
    assert catalog.changes(s.id, since=r1) == []
    assert catalog.revisions()[s.id] == r1


def _decisions_v3(path: Path, root: Path) -> None:
    """Каталог схемы 3: решения по пути, у двух путей одного кадра — разные решения."""
    with sqlite3.connect(path) as conn:
        for script in _MIGRATIONS[:3]:
            conn.executescript(script)
        conn.execute("PRAGMA user_version = 3")
        conn.execute(
            "INSERT INTO shoots VALUES ('s1', 'съёмка', ?, '2026-10-01T00:00:00+00:00')",
            (str(root),),
        )
        conn.execute("INSERT INTO photos VALUES ('p1', 'jpeg', 10, 4, 3, 1, NULL, '{}')")
        for rel in ("a.jpg", "copy.jpg"):
            conn.execute("INSERT INTO photo_locations VALUES ('s1', ?, 'p1', 10, 0)", (rel,))
        conn.execute(
            "INSERT INTO decisions VALUES ('s1', 'a.jpg', 'reject', 0, '2026-10-01T10:00:00+00:00')"
        )
        conn.execute(
            "INSERT INTO decisions VALUES ('s1', 'copy.jpg', 'pick', 4, ?)",
            ("2026-10-02T10:00:00+00:00",),
        )


def test_schema_3_is_migrated_with_a_backup(tmp_path: Path) -> None:
    path = tmp_path / "lib.db"
    _decisions_v3(path, tmp_path)
    with Catalog(path) as catalog:
        assert catalog._conn.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION
        # у копий одного кадра — последнее по времени решение; pick стал «оставить»
        assert catalog.decisions(catalog.shoots()[0].id) == {
            PhotoId("p1"): Decision(Choice.KEEP, 4)
        }
        assert catalog.shoots()[0].kind.value == "path" and catalog.shoots()[0].revision == 0
    (backup,) = (tmp_path / "backups").glob("catalog-v3-*.db")
    with sqlite3.connect(backup) as old:
        assert old.execute("PRAGMA user_version").fetchone()[0] == 3
        assert old.execute("SELECT count(*) FROM decisions").fetchone()[0] == 2


def test_failed_migration_leaves_the_catalog_as_it_was(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Миграция, нарушившая внешний ключ, откатывается: схема прежняя, данные на месте."""
    path = tmp_path / "lib.db"
    _decisions_v3(path, tmp_path)
    broken = "INSERT INTO photo_locations VALUES ('нет-такой-съёмки', 'x.jpg', 'p1', 1, 0);"
    monkeypatch.setattr(catalog_module, "_MIGRATIONS", (*_MIGRATIONS[:3], broken))
    monkeypatch.setattr(catalog_module, "SCHEMA_VERSION", 4)
    with pytest.raises((MigrationError, sqlite3.IntegrityError)):
        Catalog(path)
    with sqlite3.connect(path) as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == 3
        assert conn.execute("SELECT count(*) FROM photo_locations").fetchone()[0] == 2


def test_new_catalog_needs_no_backup(tmp_path: Path) -> None:
    with Catalog(tmp_path / "new.db") as catalog:
        assert catalog._conn.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION
    assert not (tmp_path / "backups").exists()


COLUMNS = (
    "(scope, role, fingerprint, implementation, status, body, arrays, error, elapsed_s, created_at)"
)


def test_schema_8_and_9_forget_out_of_memory_errors(tmp_path: Path) -> None:
    """Нехватка видеопамяти, записанная прежней версией ошибкой кадра, удаляется: роль
    посчитается при следующем анализе. Настоящие ошибки (битый файл) и готовое — на месте."""
    path = tmp_path / "lib.db"
    with sqlite3.connect(path) as conn:
        for number in range(7):
            conn.executescript(_MIGRATIONS[number])
        conn.execute("PRAGMA user_version = 7")
        rows = [
            ("photo:a", "poses", "error", "модель: Fail: [ONNXRuntimeError] : 1 : FAIL : "
             "BFCArena::AllocateRawInternal Failed to allocate memory for requested buffer"),
            ("photo:a", "embedding", "error", "модель: OutOfMemoryError: CUDA out of memory."),
            ("photo:a", "faces", "error", "модель: Fail: CUDNN failure 4000: "
             "CUDNN_STATUS_INTERNAL_ERROR ; GPU=0 ; expr=cudnnCreate(&cudnn_handle_); "),
            ("photo:b", "poses", "error", "UnidentifiedImageError: cannot identify image file"),
        ]  # fmt: skip
        for scope, role, status, error in rows:
            conn.execute(
                f"INSERT INTO artifacts {COLUMNS} "
                "VALUES (?, ?, 'f', 'impl', ?, NULL, NULL, ?, 0.0, 'now')",
                (scope, role, status, error),
            )
        conn.execute(
            f"INSERT INTO artifacts {COLUMNS} VALUES ('photo:b', 'sharpness_map', 'f', "
            "'impl', 'ok', '{}', NULL, NULL, 0.1, 'now')"
        )
    with Catalog(path) as catalog:
        left = catalog._conn.execute(
            "SELECT scope, role, status FROM artifacts ORDER BY scope, role"
        ).fetchall()
    assert [tuple(r) for r in left] == [
        ("photo:b", "poses", "error"),
        ("photo:b", "sharpness_map", "ok"),
    ]
