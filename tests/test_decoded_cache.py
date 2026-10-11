"""Кэш раскодированных результатов (storage/catalog.py, DecodedCache): манифест съёмки во
время анализа строится при каждой порции результатов — раскодироваться должны только новые
записи, а перезаписанная запись — заново, не из кэша."""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from photoranker.ingest import ingest_directory
from photoranker.storage import catalog as C
from photoranker.storage.catalog import Catalog, DecodedCache, StoredArtifact, photo_scope
from photoranker.storage.codec import encode


@dataclass(frozen=True, slots=True)
class Score:
    value: float


def test_cache_budget_evicts_oldest() -> None:
    cache = DecodedCache(1000)
    cache.put(("db", "a", "r", "fp"), "t1", "A", 400)
    cache.put(("db", "b", "r", "fp"), "t1", "B", 400)
    assert cache.get(("db", "a", "r", "fp"), "t1") == "A"  # «a» — свежее «b»
    cache.put(("db", "c", "r", "fp"), "t1", "C", 400)
    assert cache.get(("db", "b", "r", "fp"), "t1") is None
    assert cache.get(("db", "a", "r", "fp"), "t1") == "A"
    assert cache.used <= cache.budget
    assert cache.get(("db", "a", "r", "fp"), "t2") is None  # другая запись — промах
    cache.put(("db", "big", "r", "fp"), "t1", "X", 5000)  # больше предела — не кладётся
    assert cache.get(("db", "big", "r", "fp"), "t1") is None


def test_results_decode_only_new_records(
    tmp_path: Path, photo_factory: Callable[..., Path], monkeypatch: object
) -> None:
    photo_factory("a.jpg")
    root = photo_factory("b.jpg", name="coffee").parent  # другой снимок — другой кадр
    catalog = Catalog(tmp_path / "lib.db")
    shoot, _ = ingest_directory(catalog, root, "s")
    ids = [rec.id for _, rec in catalog.shoot_photos(shoot.id)]

    def put(pid: str, value: float) -> None:
        art = StoredArtifact(
            photo_scope(pid),  # type: ignore[arg-type]
            "score", "fp", "i", "ok", encode(Score(value)), None, 0.0,
        )  # fmt: skip
        catalog.put_artifacts([art])

    put(ids[0], 1.0)
    put(ids[1], 2.0)
    calls: list[str] = []
    real = C.decode  # type: ignore[attr-defined]

    def counting(tp: type, payload: object) -> object:
        calls.append(tp.__name__)
        return real(tp, payload)  # type: ignore[arg-type]

    monkeypatch.setattr(C, "decode", counting)  # type: ignore[attr-defined]
    C.DECODED.clear()
    first = catalog.shoot_results(shoot.id, "score", "fp", Score)
    assert {k: v.value for k, v in first.items()} == {ids[0]: 1.0, ids[1]: 2.0}
    assert len(calls) == 2
    again = catalog.shoot_results(shoot.id, "score", "fp", Score)
    assert again == first and len(calls) == 2  # ничего нового — без раскодирования
    put(ids[1], 3.0)  # пересчёт кадра: новая запись
    third = catalog.shoot_results(shoot.id, "score", "fp", Score)
    assert third[ids[1]].value == 3.0 and third[ids[0]] is first[ids[0]]
    assert len(calls) == 3
    statuses = catalog.shoot_statuses(shoot.id, [("score", "fp"), ("other", "x")])
    assert set(statuses["score"]) == set(ids) and statuses["other"] == {}
    assert all(s.status == "ok" for s in statuses["score"].values())
