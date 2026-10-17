"""Места (docs/GROUPS.md, раздел 5): справочник GeoNames — сборка из выгрузок того же
формата, русские имена, ближайший населённый пункт и район; сгустки GPS 200 м, имена,
стабильные id, правки пользователя."""

import os
import zipfile
from datetime import datetime
from pathlib import Path

import pytest

from photoranker import geo
from photoranker.ingest import ingest_directory
from photoranker.server import groups as G
from photoranker.server.groups import GroupKind
from photoranker.server.regroup import places
from photoranker.storage.catalog import Catalog
from tests.test_gps import with_gps

# geonameid, имя, широта, долгота, код, страна, регион, население
CITIES = [
    (551487, "Kazan", 55.78874, 49.12214, "PPLA", "RU", "73", 1243500),
    (12345, "Staro-Tatarskaya Sloboda", 55.7815, 49.1095, "PPLX", "RU", "73", 5000),
    (524901, "Moscow", 55.75222, 37.61556, "PPLC", "RU", "48", 12500000),
    (498817, "Saint Petersburg", 59.93863, 30.31413, "PPLA", "RU", "66", 5351935),
    (2988507, "Paris", 48.85341, 2.3488, "PPLC", "FR", "11", 2138551),
]
RU = {
    551487: "Казань",
    12345: "Старо-Татарская слобода",
    524901: "Москва",
    498817: "Санкт-Петербург",
    2988507: "Париж",
    2017370: "Россия",
    3017382: "Франция",
    484048: "Татарстан",
}


def tsv(*fields: object) -> str:
    return "\t".join(str(f) for f in fields)


def city_row(
    gid: int, name: str, lat: float, lon: float, code: str, cc: str, a1: str, pop: int
) -> str:
    """Строка cities500.txt: 19 полей GeoNames."""
    return tsv(
        gid,
        name,
        name,
        "",
        lat,
        lon,
        "P",
        code,
        cc,
        "",
        a1,
        "",
        "",
        "",
        pop,
        "",
        "",
        "",
        "2026-01-01",
    )


def geonames_dump(folder: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    rows = [city_row(*c) for c in CITIES]
    lake = tsv(7777, "Some Lake", "Some Lake", "", 55.7, 49.1, "H", "LK", "RU", "", "73")
    rows.append(lake + "\t" * 8)  # не населённый пункт — мимо
    with zipfile.ZipFile(folder / "cities500.zip", "w") as z:
        z.writestr("cities500.txt", "\n".join(rows) + "\n")
    countries = [("RU", "Russia", 2017370), ("FR", "France", 3017382)]
    info = [tsv(code, "X", 0, "X", name, *[""] * 11, gid, "", "") for code, name, gid in countries]
    (folder / "countryInfo.txt").write_text(
        "#ISO\tISO3\n" + "\n".join(info) + "\n", encoding="utf-8"
    )
    (folder / "admin1CodesASCII.txt").write_text(
        "RU.73\tTatarstan Republic\tTatarstan Republic\t484048\nRU.48\tMoscow\tMoscow\t524894\n",
        encoding="utf-8",
    )
    alt = [
        tsv(i, gid, "ru", name, 1, "", "", "", "", "") for i, (gid, name) in enumerate(RU.items())
    ]
    alt.append(tsv(900, 551487, "ru", "Казань-старое", "", "", "", 1, "", ""))  # историческое
    alt.append(tsv(901, 551487, "en", "Kazan", 1, "", "", "", "", ""))
    with zipfile.ZipFile(folder / "alternateNamesV2.zip", "w") as z:
        z.writestr("alternateNamesV2.txt", "\n".join(alt) + "\n")
    return folder


@pytest.fixture
def gazetteer(tmp_path: Path) -> geo.Gazetteer:
    db = geo.fetch(
        tmp_path / "geo", source=str(geonames_dump(tmp_path / "dump")), say=lambda _: None
    )
    assert not (tmp_path / "geo" / "downloads" / "alternateNamesV2.zip").exists()  # 200 МБ — удалён
    return geo.Gazetteer(db)


def test_gazetteer_names(gazetteer: geo.Gazetteer) -> None:
    kremlin = gazetteer.name(55.7988, 49.1052)
    assert (kremlin.city, kremlin.region, kremlin.country, kremlin.country_code) == (
        "Казань", "Татарстан", "Россия", "RU",
    )  # fmt: skip
    assert kremlin.district is None and kremlin.short == "Казань"
    sloboda = gazetteer.name(55.7812, 49.1100)  # ближе к району, чем к центру города
    assert sloboda.short == "Казань, Старо-Татарская слобода"
    assert gazetteer.name(48.8584, 2.2945).short == "Париж"
    field = gazetteer.name(56.5, 50.5)  # дальше 30 км от пунктов — окрестности
    assert field.city is None and field.short == "Татарстан, окрестности"
    assert geo.coordinates_name(55.7963, -49.1088) == "55,796° с. ш., 49,109° з. д."
    assert geo.haversine_m(55.0, 49.0, 55.0, 49.0) == 0
    assert geo.haversine_m(0, 0, 0, 1) == pytest.approx(111_195, rel=1e-3)
    lat, lon = geo.centroid([(10.0, 179.9), (10.0, -179.9)])  # через линию перемены дат
    assert lat == pytest.approx(10, abs=0.01) and abs(lon) == pytest.approx(180, abs=0.01)


@pytest.mark.parametrize("folder", ["Program Files", "Фото #1", "Фото %20 test"])
def test_gazetteer_installation_path(tmp_path: Path, gazetteer: geo.Gazetteer, folder: str) -> None:
    installed = tmp_path / folder / "runtime" / "geo"
    installed.mkdir(parents=True)
    db = installed / "places.sqlite"
    original = gazetteer.db.read_bytes()
    db.write_bytes(original)
    paths = [db]
    if os.name == "nt":
        paths.append(Path("\\\\?\\" + str(db.resolve())))
    for path in paths:
        assert geo.Gazetteer(path).name(55.7988, 49.1052).city == "Казань"
    assert db.read_bytes() == original
    assert list(installed.iterdir()) == [db]  # ни журнала, ни ложной базы из части URI


def test_gazetteer_error_identifies_file_without_creating_it(tmp_path: Path) -> None:
    db = tmp_path / "missing.sqlite"
    with pytest.raises(RuntimeError, match="справочник мест") as error:
        geo.Gazetteer(db)
    assert str(db) in str(error.value) and "unable to open database file" in str(error.value)
    assert not db.exists()


def test_places_cluster_name_and_keep_ids(tmp_path: Path, gazetteer: geo.Gazetteer) -> None:
    shoot = tmp_path / "shoot"
    with_gps(shoot / "k1.jpg", 55.7988, 49.1052)
    with_gps(shoot / "k2.jpg", 55.7990, 49.1060)  # 60 м — то же место
    with_gps(shoot / "k3.jpg", 55.7812, 49.1100)  # слобода — 2 км, своё место
    with_gps(shoot / "m1.jpg", 55.7539, 37.6208)  # Москва, один кадр
    with Catalog(tmp_path / "lib.db") as catalog:
        s, _ = ingest_directory(catalog, shoot, "s")
        assert places(catalog, gazetteer)
        got = {
            g.name: sorted(p for p in g.members) for g in G.groups(catalog, None, GroupKind.PLACE)
        }
        ids = {r.id: loc.rel_path for loc, r in catalog.shoot_photos(s.id)}
        names = {name: sorted(ids[p] for p in ps) for name, ps in got.items()}
        assert names == {
            "Казань": ["k1.jpg", "k2.jpg"],
            "Казань, Старо-Татарская слобода": ["k3.jpg"],
            "Москва": ["m1.jpg"],
        }
        kazan = next(g for g in G.groups(catalog, None, GroupKind.PLACE) if g.name == "Казань")
        assert kazan.extra["radius_m"] < 100 and kazan.extra["country_code"] == "RU"
        assert not places(catalog, gazetteer)  # то же — ничего не меняется
        # ещё кадр у кремля — тот же id
        with_gps(shoot / "k4.jpg", 55.7991, 49.1055, alt=50)
        ingest_directory(catalog, shoot, "s")
        assert places(catalog, gazetteer)
        again = next(g for g in G.groups(catalog, None, GroupKind.PLACE) if g.name == "Казань")
        assert again.id == kazan.id and len(again.members) == 3
        # правка: кадр слободы — «это у кремля»
        sloboda = next(g for g in G.groups(catalog, None, GroupKind.PLACE) if "слобода" in g.name)
        G.move_into(catalog, again, list(sloboda.members))
        assert places(catalog, gazetteer)
        final = {g.name: len(g.members) for g in G.groups(catalog, None, GroupKind.PLACE)}
        assert final == {"Казань": 4, "Москва": 1}
        # без справочника — имена по координатам
        assert places(catalog, None)
        moscow = next(g for g in G.groups(catalog, None, GroupKind.PLACE) if len(g.members) == 1)
        assert moscow.name == "55,754° с. ш., 37,621° в. д."


def test_same_city_two_places_get_numbered(tmp_path: Path, gazetteer: geo.Gazetteer) -> None:
    shoot = tmp_path / "shoot"
    with_gps(shoot / "a1.jpg", 55.7900, 49.1300)
    with_gps(shoot / "a2.jpg", 55.7901, 49.1301)
    with_gps(shoot / "b1.jpg", 55.8000, 49.1500)  # 1,5 км — другое место в той же Казани
    with Catalog(tmp_path / "lib.db") as catalog:
        ingest_directory(catalog, shoot, "s")
        places(catalog, gazetteer)
        names = sorted((g.name, len(g.members)) for g in G.groups(catalog, None, GroupKind.PLACE))
    assert names == [("Казань", 2), ("Казань (2)", 1)]
    _ = datetime


def test_manifest_place_and_geo(tmp_path: Path, gazetteer: geo.Gazetteer) -> None:
    import time

    from photoranker.server import jobs
    from tests.server_env import server
    from tests.test_server_manifest import check

    shoot = tmp_path / "shoot"
    with_gps(shoot / "k1.jpg", 55.7988, 49.1052, alt=70)
    with_gps(shoot / "k2.jpg", 55.7990, 49.1060)
    with Catalog(tmp_path / "lib.db") as catalog:
        s, _ = ingest_directory(catalog, shoot, "s")
    with server(tmp_path, catalog=tmp_path / "lib.db", geo_dir=gazetteer.db.parent) as (
        services,
        client,
    ):
        jobs.submit(services.db.catalog(), jobs.JobKind.GROUPS, None, {})
        services.runner.wake()
        deadline = time.monotonic() + 30
        while any(
            j.state.value in ("queued", "running") for j in jobs.recent(services.db.catalog())
        ):
            assert time.monotonic() < deadline
            time.sleep(0.05)
        m = check(client.get(f"/api/v1/shoots/{s.id}/manifest").json())
    (place,) = [g for g in m["groups"] if g["kind"] == "place"]
    assert place["name"] == "Казань" and place["library_size"] == 2
    assert place["geo"]["radius_m"] < 100 and abs(place["geo"]["lat"] - 55.7989) < 0.001
    k1 = next(p for p in m["photos"] if p["client"]["files"][0]["path"] == "k1.jpg")
    assert k1["place"] == {"id": place["id"], "name": "Казань"}
    assert k1["capture"]["gps"]["altitude_m"] == 70.0 and place["id"] in k1["groups"]
