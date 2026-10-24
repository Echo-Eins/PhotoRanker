"""Офлайн-справочник мест (docs/GROUPS.md, раздел 5): имя места по координатам без
интернета.

Источник — GeoNames (CC BY 4.0): населённые пункты от 500 жителей (`cities500`), страны и
регионы, а русские названия — из `alternateNamesV2` (язык `ru`, предпочтительные, не
исторические). `photoranker fetch-geo` скачивает выгрузки один раз и собирает из них
компактную базу `~/.cache/photoranker/geo/places.sqlite`; большой архив названий после
сборки удаляется. Поиск ближайшего — BallTree по гаверсинусу.
"""

import csv
import io
import math
import shutil
import sqlite3
import urllib.request
import zipfile
from collections.abc import Callable, Iterable, Iterator
from contextlib import closing
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import cached_property
from pathlib import Path
from typing import Any

import numpy as np

EARTH_RADIUS_M = 6_371_008.8
SOURCE = "https://download.geonames.org/export/dump/"
FILES = ("cities500.zip", "countryInfo.txt", "admin1CodesASCII.txt", "alternateNamesV2.zip")

# населённый пункт, который годится в имя места: без исторических (PPLH), заброшенных (PPLQ),
# разрушенных (PPLW); часть города (PPLX) — для уточнения «Город, район»
CITY_CODES = frozenset(
    {
        "PPL",
        "PPLA",
        "PPLA2",
        "PPLA3",
        "PPLA4",
        "PPLA5",
        "PPLC",
        "PPLG",
        "PPLS",
        "PPLF",
        "PPLL",
        "PPLR",
    }
)
DISTRICT_CODES = frozenset({"PPLX"})
CITY_RADIUS_M = 30_000  # дальше ближайшего пункта — «окрестности», имя по региону
DISTRICT_RADIUS_M = 2_000


def default_geo_dir() -> Path:
    """$PHOTORANKER_GEO_DIR (приложение на ПК — справочник в своей установке), иначе geo в
    кэше (photoranker.paths: ~/.cache/photoranker/geo, Windows — %LOCALAPPDATA%)."""
    import os

    from photoranker import paths

    if env := os.environ.get("PHOTORANKER_GEO_DIR"):
        return Path(env)
    return paths.cache_dir("geo")


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * EARTH_RADIUS_M * math.asin(min(1.0, math.sqrt(a)))


def centroid(points: Iterable[tuple[float, float]]) -> tuple[float, float]:
    """Центр точек на сфере (среднее единичных векторов) — верно и у линии перемены дат."""
    v = np.zeros(3)
    n = 0
    for lat, lon in points:
        la, lo = math.radians(lat), math.radians(lon)
        v += (math.cos(la) * math.cos(lo), math.cos(la) * math.sin(lo), math.sin(la))
        n += 1
    if n == 0:
        raise ValueError("нет точек")
    x, y, z = v / n
    return math.degrees(math.atan2(z, math.hypot(x, y))), math.degrees(math.atan2(y, x))


@dataclass(frozen=True, slots=True)
class PlaceName:
    city: str | None  # ближайший населённый пункт (≤ 30 км)
    district: str | None  # часть города, если точка ближе к ней (≤ 2 км)
    region: str | None
    country: str | None
    country_code: str | None

    @property
    def short(self) -> str:
        """«Казань», «Казань, Старо-Татарская слобода»; без пункта — «Окрестности: регион»."""
        if self.city:
            return f"{self.city}, {self.district}" if self.district else self.city
        if self.region:
            return f"{self.region}, окрестности"
        return self.country or "Неизвестное место"


def coordinates_name(lat: float, lon: float) -> str:
    """Имя места без справочника: «55,796° с. ш., 49,109° в. д.»."""
    ns = "с. ш." if lat >= 0 else "ю. ш."
    ew = "в. д." if lon >= 0 else "з. д."
    a = f"{abs(lat):.3f}".replace(".", ",")
    b = f"{abs(lon):.3f}".replace(".", ",")
    return f"{a}° {ns}, {b}° {ew}"


class Gazetteer:
    """Ближайшие населённые пункты по базе fetch-geo."""

    def __init__(self, db: Path) -> None:
        self.db = db
        try:
            # Windows может передать путь с префиксом \\?\; # и % в имени тоже
            # нельзя подставлять в URI без экранирования. resolve снимает префикс,
            # as_uri кодирует имя, сохраняя настоящее read-only открытие.
            with closing(sqlite3.connect(f"{db.resolve().as_uri()}?mode=ro", uri=True)) as conn:
                rows = conn.execute(
                    "SELECT p.lat, p.lon, coalesce(p.ru, p.name), p.code, p.country,"
                    " coalesce(a.ru, a.name), coalesce(c.ru, c.name), p.population"
                    " FROM places AS p LEFT JOIN admin1 AS a"
                    " ON a.code = p.country || '.' || p.admin1"
                    " LEFT JOIN countries AS c ON c.code = p.country"
                ).fetchall()
                meta = dict(conn.execute("SELECT key, value FROM meta").fetchall())
        except (sqlite3.Error, OSError) as exc:
            raise RuntimeError(f"Не удалось прочитать справочник мест «{db}»: {exc}") from exc
        self.version = f"{meta.get('source_date', '?')}/{meta.get('built_at', '?')}"
        self._rows = rows
        self._coords = np.radians(np.array([(r[0], r[1]) for r in rows], dtype=np.float64))

    @cached_property
    def _tree(self) -> Any:
        from sklearn.neighbors import BallTree

        return BallTree(self._coords, metric="haversine")

    def name(self, lat: float, lon: float) -> PlaceName:
        """Город — крупнейший пункт, в «радиус» которого попала точка (радиус растёт с
        населением: Москва ≈ 25 км, Казань ≈ 8 км, посёлок ≈ 1 км); никого — ближайший
        пункт в 30 км. Уточнение — ближайший меньший пункт или часть города в 2 км, если
        точка ближе к нему, чем к центру города: «Париж, Пасси»."""
        if not self._rows:
            return PlaceName(None, None, None, None, None)
        k = min(64, len(self._rows))
        dist, idx = self._tree.query(np.radians([[lat, lon]]), k=k)
        found = [
            (self._rows[int(i)], float(d) * EARTH_RADIUS_M)
            for d, i in zip(dist[0], idx[0], strict=True)
        ]
        nearest = found[0][0]
        towns = [(r, d) for r, d in found if r[3] in CITY_CODES and d <= CITY_RADIUS_M]
        covering = [(r, d) for r, d in towns if d <= city_radius_m(r[7])]
        if covering:
            city = max(covering, key=lambda x: (x[0][7], -x[1]))
        elif towns:
            city = towns[0]
        else:
            return PlaceName(None, None, nearest[5], nearest[6], nearest[4])
        crow, cd = city
        district = next(
            (
                r[2]
                for r, d in found
                if (r[3] in DISTRICT_CODES or r[3] in CITY_CODES)
                and r[7] < crow[7]
                and d <= DISTRICT_RADIUS_M
                and d < cd
                and r[2] != crow[2]
            ),
            None,
        )
        return PlaceName(crow[2], district, crow[5], crow[6], crow[4])


def city_radius_m(population: int) -> float:
    """Примерный радиус застройки по числу жителей."""
    return max(1_000.0, 7.0 * math.sqrt(max(population, 0)))


def open_gazetteer(geo_dir: Path | None = None) -> Gazetteer | None:
    db = (geo_dir or default_geo_dir()) / "places.sqlite"
    return Gazetteer(db) if db.is_file() else None


# --- сборка базы ---------------------------------------------------------------------


def fetch(
    geo_dir: Path | None = None,
    *,
    source: str = SOURCE,
    say: Callable[[str], None] = print,
) -> Path:
    """Скачать выгрузки GeoNames и собрать базу. source — каталог выгрузок (адрес или путь
    к папке с теми же файлами: для тестов и машин без интернета)."""
    geo = geo_dir or default_geo_dir()
    geo.mkdir(parents=True, exist_ok=True)
    downloads = geo / "downloads"
    downloads.mkdir(exist_ok=True)
    source_date = None
    for name in FILES:
        target = downloads / name
        if source.startswith(("http://", "https://")):
            say(f"скачивание {name}…")
            with urllib.request.urlopen(source + name, timeout=120) as r:
                source_date = source_date or r.headers.get("Last-Modified")
                tmp = target.with_suffix(target.suffix + ".part")
                with tmp.open("wb") as f:
                    shutil.copyfileobj(r, f, length=1 << 20)
                tmp.replace(target)
        else:
            shutil.copyfile(Path(source) / name, target)
    say("сборка базы мест…")
    db = build(downloads, geo / "places.sqlite", source_date=source_date)
    (downloads / "alternateNamesV2.zip").unlink(missing_ok=True)  # 200 МБ — больше не нужен
    return db


def _zip_lines(path: Path, member: str) -> Iterator[list[str]]:
    with zipfile.ZipFile(path) as z, z.open(member) as raw:
        for line in io.TextIOWrapper(raw, encoding="utf-8"):
            yield line.rstrip("\n").split("\t")


def build(downloads: Path, db: Path, *, source_date: str | None = None) -> Path:
    places: dict[int, tuple[Any, ...]] = {}
    for f in _zip_lines(downloads / "cities500.zip", "cities500.txt"):
        if len(f) < 15 or f[6] != "P":
            continue
        gid = int(f[0])
        places[gid] = (gid, f[1], float(f[4]), float(f[5]), f[7], f[8], f[10], int(f[14] or 0))
    countries: dict[str, tuple[str, int]] = {}
    with (downloads / "countryInfo.txt").open(encoding="utf-8") as fh:
        for row in csv.reader((ln for ln in fh if not ln.startswith("#")), delimiter="\t"):
            if len(row) > 16 and row[16]:
                countries[row[0]] = (row[4], int(row[16]))
    admin1: dict[str, tuple[str, int]] = {}
    with (downloads / "admin1CodesASCII.txt").open(encoding="utf-8") as fh:
        for row in csv.reader(fh, delimiter="\t"):
            if len(row) >= 4:
                admin1[row[0]] = (row[1], int(row[3]))
    wanted = set(places) | {g for _, g in countries.values()} | {g for _, g in admin1.values()}
    ru: dict[int, tuple[int, str]] = {}  # geonameid → (ранг, название): меньше — лучше
    for f in _zip_lines(downloads / "alternateNamesV2.zip", "alternateNamesV2.txt"):
        if len(f) < 4 or f[2] != "ru":
            continue
        gid = int(f[1])
        if gid not in wanted:
            continue
        preferred = len(f) > 4 and f[4] == "1"
        short = len(f) > 5 and f[5] == "1"
        colloquial = len(f) > 6 and f[6] == "1"
        historic = len(f) > 7 and f[7] == "1"
        if historic or colloquial:
            continue
        rank = 0 if preferred else 1 if short else 2
        if gid not in ru or rank < ru[gid][0]:
            ru[gid] = (rank, f[3])
    tmp = db.with_suffix(".building")
    tmp.unlink(missing_ok=True)
    conn = sqlite3.connect(tmp)
    try:
        conn.executescript(
            """
            CREATE TABLE places (id INTEGER PRIMARY KEY, name TEXT, ru TEXT, lat REAL, lon REAL,
                                 code TEXT, country TEXT, admin1 TEXT, population INTEGER);
            CREATE TABLE countries (code TEXT PRIMARY KEY, name TEXT, ru TEXT);
            CREATE TABLE admin1 (code TEXT PRIMARY KEY, name TEXT, ru TEXT);
            CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT);
            """
        )
        conn.executemany(
            "INSERT INTO places VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                (p[0], p[1], ru.get(p[0], (0, None))[1], p[2], p[3], p[4], p[5], p[6], p[7])
                for p in places.values()
            ],
        )
        conn.executemany(
            "INSERT INTO countries VALUES (?, ?, ?)",
            [(code, name, ru.get(gid, (0, None))[1]) for code, (name, gid) in countries.items()],
        )
        conn.executemany(
            "INSERT INTO admin1 VALUES (?, ?, ?)",
            [(code, name, ru.get(gid, (0, None))[1]) for code, (name, gid) in admin1.items()],
        )
        conn.executemany(
            "INSERT INTO meta VALUES (?, ?)",
            [
                ("source", "GeoNames (CC BY 4.0), https://www.geonames.org/"),
                ("source_date", source_date or ""),
                ("built_at", datetime.now(UTC).isoformat(timespec="seconds")),
                ("places", str(len(places))),
            ],
        )
        conn.commit()
    finally:
        conn.close()
    tmp.replace(db)
    return db
