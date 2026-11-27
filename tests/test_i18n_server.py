"""Тексты сервера на английском (docs/I18N.md): язык — cookie photoranker_lang (её ставит
страница) или заголовок X-PhotoRanker-Lang; без них — русский. Ошибки, задания и их ход
(сохранённый по-русски), журнал решений, причины манифеста и имена групп (только
автоматические), ETag манифеста и Атласа по языку, английские слова запросов альбомов."""

import asyncio
import json
import sys
from collections.abc import Callable, Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

from photoranker.domain.photo import PhotoId, ShootId
from photoranker.i18n import COOKIE, stored, using
from photoranker.i18n import en as EN
from photoranker.ingest import ingest_directory
from photoranker.pipeline.models import ModelRuntime
from photoranker.pipeline.runner import Runner
from photoranker.server import groups as G
from photoranker.server import manifest as mf
from photoranker.server.events import Event, EventBus
from photoranker.server.groups import GroupKind, Planned
from photoranker.server.query import PhotoFacts, QueryError, parse
from photoranker.server.regroup import event_name
from photoranker.server.services import Services
from photoranker.storage.catalog import Catalog
from tests.conftest import real_rgb, write_jpeg
from tests.server_env import H, server
from tests.test_server_manifest import stages

# cookie страницы — заголовком Cookie: cookies= у запроса TestClient устарел
EN_COOKIE = {"Cookie": f"{COOKIE}=en"}


@pytest.fixture
def lib(
    tmp_path: Path, photo_factory: Callable[..., Path]
) -> Iterator[tuple[Services, TestClient, str]]:
    """Съёмка «Съёмка» из четырёх кадров, проанализированная подделками стадий (без моделей):
    две серии, оценка, группы-серии с автоматическими именами «12:00 · 2 кадра»."""
    darker = (real_rgb("astronaut") * 0.3).astype(np.uint8)
    photo_factory("a/1.jpg", "astronaut", taken=datetime(2026, 10, 7, 12, 0, 0))
    write_jpeg(tmp_path / "shoot" / "a/2.jpg", darker, taken=datetime(2026, 10, 7, 12, 0, 1))
    photo_factory("b/3.jpg", "coffee", taken=datetime(2026, 10, 7, 12, 0, 40))
    photo_factory("b/4.jpg", "chelsea", taken=datetime(2026, 10, 7, 12, 0, 41))
    path = tmp_path / "lib.db"
    with Catalog(path) as catalog:
        shoot, _ = ingest_directory(catalog, tmp_path / "shoot", "Съёмка")
    analysis, display = stages()
    with server(tmp_path, catalog=path, display=display) as (services, client):
        catalog = services.db.catalog()
        runtime = ModelRuntime(python=Path(sys.executable), models_dir=tmp_path / "models")
        assert Runner(catalog, analysis, workers=0, models=runtime).run(shoot).failed == 0
        yield services, client, shoot.id


# ---- ошибки ---------------------------------------------------------------------------


def test_http_errors_follow_the_page_language(tmp_path: Path) -> None:
    with server(tmp_path) as (_, client):
        r = client.get("/api/v1/jobs/424242")
        assert r.status_code == 404 and r.json()["error"] == "нет задания 424242"
        r = client.get("/api/v1/jobs/424242", headers=EN_COOKIE)
        assert r.status_code == 404 and r.json()["error"] == "no job 424242"
        # заголовок — для клиентов без cookie; неизвестный язык — русский
        r = client.get("/api/v1/jobs/424243", headers={"X-PhotoRanker-Lang": "en"})
        assert r.json()["error"] == "no job 424243"
        r = client.get("/api/v1/jobs/424243", headers={"X-PhotoRanker-Lang": "de"})
        assert r.json()["error"] == "нет задания 424243"
        # ошибка нижнего слоя (library.NotFound) и отказ проверки доступа
        r = client.get("/api/v1/shoots/nope/photos", headers=EN_COOKIE)
        assert r.status_code == 404 and r.json()["error"] == "no shoot nope"
        r = client.post("/api/v1/gc", headers=EN_COOKIE)  # без X-PhotoRanker
        assert r.status_code == 403 and r.json()["error"] == "X-PhotoRanker header required"
        r = client.post("/api/v1/gc")
        assert r.json()["error"] == "нужен заголовок X-PhotoRanker"


# ---- задания: заголовок, ход и ошибка, сохранённые по-русски --------------------------


def _finished_job(catalog: Catalog, shoot: str, message: str, error: str | None) -> int:
    """Готовое задание прямо в каталоге: исполнитель его не подхватит (не в очереди)."""
    now = datetime.now(UTC).isoformat()
    state = "failed" if error else "done"
    result = json.dumps({"warnings": ["не прочитано файлов при проверке папки: 3"]})
    with catalog.transaction() as conn:
        cur = conn.execute(
            "INSERT INTO jobs (kind, shoot_id, params, state, message, result, error, created_at,"
            " started_at, finished_at) VALUES ('analyze', ?, '{}', ?, ?, ?, ?, ?, ?, ?)"
            " RETURNING id",
            (shoot, state, message, result, error, now, now, now),
        )
        return int(cur.fetchone()[0])


def test_job_title_and_stored_message_in_english(
    tmp_path: Path, photo_factory: Callable[..., Path]
) -> None:
    photo_factory("1.jpg")
    with server(tmp_path) as (services, client):
        catalog = services.db.catalog()
        shoot, _ = ingest_directory(catalog, tmp_path / "shoot", "Съёмка")
        job = _finished_job(catalog, shoot.id, "копирование 12 файлов", "съёмка удалена")

        ru = client.get(f"/api/v1/jobs/{job}").json()["job"]
        assert ru["title"] == "анализ «Съёмка»" and ru["message"] == "копирование 12 файлов"
        assert ru["error"] == "съёмка удалена"

        en = client.get(f"/api/v1/jobs/{job}", headers=EN_COOKIE).json()["job"]
        assert en["title"] == "analysis “Съёмка”"  # имя съёмки — как дал пользователь
        assert en["message"] == "copying 12 files" and en["error"] == "the shoot was deleted"
        assert en["result"]["warnings"] == ["files not read while checking the folder: 3"]
        assert en["kind"] == "analyze" and en["state"] == "failed"  # значения — не переводятся


def test_stored_progress_messages() -> None:
    """Ход заданий пишется по-русски (поток заданий без языка), переводится при выдаче."""
    with using("en"):
        assert stored("анализ") == "analysis"  # страница сравнивает его с t('анализ')
        assert stored("этап 1 из 2: карта резкости, лица, фокус") == (
            "stage 1 of 2: sharpness map, faces, focus"
        )
        said = "консультант, серия №1 (3 равноценных): вопрос модели: 3 кадров по порядку"
        assert stored(said + ", лица крупно") == (
            "consultant, series 1 (3 equal): asking the model: 3 photos in order, faces close up"
        )
        assert stored("миниатюры Атласа: 120") == "Atlas thumbnails: 120"
        assert stored("нет такой папки: D:\\фото") == "no such folder: D:\\фото"
        assert stored("что-то своё") == "что-то своё"  # без перевода — как есть
    assert stored("копирование 12 файлов") == "копирование 12 файлов"  # русский — как есть


def test_every_stored_template_is_translated() -> None:
    """Каждый шаблон en.STORED — ключ словаря; образец с числами переводится целиком."""
    with using("en"):
        for key in EN.STORED:
            sample = key
            for name in ("n", "k", "id", "path", "name", "kind", "error", "stages", "dir",
                         "names", "url", "answer", "free", "need", "reason"):  # fmt: skip
                sample = sample.replace("{" + name + "}", "7")
            assert "{" not in sample, key
            out = stored(sample)
            assert out != sample and not any("а" <= c <= "я" for c in out.lower()), (sample, out)


def test_job_events_are_translated_for_the_subscriber() -> None:
    data = {"id": 1, "kind": "export", "state": "running", "message": "копирование 5 файлов"}

    async def second_event() -> str:
        bus = EventBus()
        stream = bus.stream(None, None)
        assert (await anext(stream)).startswith("retry")
        bus.publish("job", data)
        out = await asyncio.wait_for(anext(stream), 5)
        await stream.aclose()
        return out

    with using("en"):
        assert '"message":"copying 5 files"' in asyncio.run(second_event())
    assert '"message":"копирование 5 файлов"' in asyncio.run(second_event())
    restore = Event(2, "restore", {"error": "результата нет"})
    with using("en"):
        assert '"error":"no result"' in restore.shown()


# ---- журнал решений -------------------------------------------------------------------


def test_trace_steps_in_english(tmp_path: Path, photo_factory: Callable[..., Path]) -> None:
    photo_factory("1.jpg", "coffee")
    with server(tmp_path) as (services, client):
        shoot, _ = ingest_directory(services.db.catalog(), tmp_path / "shoot", "Съёмка")
        (pid,) = {loc.photo for loc in services.db.catalog().locations(shoot.id)}
        url = f"/api/v1/shoots/{shoot.id}/photos/{pid}/trace"
        ru = client.get(url).json()
        en = client.get(url, headers=EN_COOKIE).json()
        assert [s["stage"] for s in ru["steps"]] == [s["stage"] for s in en["steps"]]
        first = en["steps"][0]
        assert first["summary"] == "not computed yet" and first["status"] == "pending"
        assert ru["steps"][0]["summary"] == "ещё не считалось"
        by_stage = {s["stage"]: s for s in en["steps"]}
        human = by_stage["human"]
        assert (human["actor"], human["kindText"]) == ("Person", "person")
        assert human["summary"] == "has not looked at this photo yet"
        assert en["actors"]["ranking"]["name"] == "Judge"

        journal = client.get(f"/api/v1/shoots/{shoot.id}/journal", headers=EN_COOKIE).json()
        texts = [e["text"] for e in journal["entries"]]
        assert "shoot “Съёмка” created" in texts, texts


def test_trace_judge_doubt_and_consultant_in_english(
    tmp_path: Path, photo_factory: Callable[..., Path]
) -> None:
    from photoranker.server.trace import journal, photo_trace
    from tests.vlm_env import analyzed_disputed

    catalog, shoot_id, display, _ = analyzed_disputed(tmp_path, photo_factory)
    shoot = catalog.shoot_by_id(shoot_id)
    assert shoot is not None
    pid = catalog.shoot_photos(shoot_id)[0][1].id
    with using("en"):
        t = photo_trace(catalog, display, shoot, pid, names={}, vlm_model=None)
        steps = {s["stage"]: s for s in t["steps"]}
        assert steps["doubt"]["actor"] == "Judge" and steps["doubt"]["summary"].startswith(
            "in doubt: 3 photos are equal"
        )
        assert steps["consultant"]["summary"] == (
            "not connected (serve --vlm-model): a person decides"
        )
        assert steps["series"]["summary"].startswith("series 1: 3 photos, this one is #")
        j = journal(catalog, display, shoot, names={})
        assert any(e["text"].startswith("assessed the series: best ") for e in j["entries"])
    catalog.close()


# ---- манифест: причины, имена групп, ETag ---------------------------------------------


def test_manifest_reason_group_names_and_etag(lib: tuple[Services, TestClient, str]) -> None:
    _, client, shoot = lib
    url = f"/api/v1/shoots/{shoot}/manifest"
    ru = client.get(url)
    en = client.get(url, headers=EN_COOKIE)
    assert ru.status_code == en.status_code == 200
    assert ru.headers["etag"] != en.headers["etag"]
    # смена языка не отдаёт 304 со старым текстом; тот же язык — 304
    stale = client.get(url, headers={"If-None-Match": ru.headers["etag"], **EN_COOKIE})
    assert stale.status_code == 200
    same = client.get(url, headers={"If-None-Match": en.headers["etag"], **EN_COOKIE})
    assert same.status_code == 304

    def reasons(r: Any) -> set[str]:
        return {p["decision"]["system"]["reason"] for p in r.json()["photos"]}

    assert "Лучший в серии из 2" in reasons(ru) and "Best in a series of 2" in reasons(en)
    names_ru = {g["name"] for g in ru.json()["groups"]}
    names_en = {g["name"] for g in en.json()["groups"]}
    assert {"12:00 · 2 кадра", "Лучшие", "Брак"} <= names_ru
    assert {"12:00 · 2 photos", "Best", "Rejects"} <= names_en
    csv = client.get(url, params={"format": "csv"}, headers=EN_COOKIE).content.decode("utf-8-sig")
    assert "Best in a series of 2" in csv and "12:00 · 2 photos" in csv

    # имя от пользователя не переводится, даже если совпадает со словом словаря
    series = next(g for g in en.json()["groups"] if g["kind"] == "series")
    r = client.patch(f"/api/v1/groups/{series['id']}", json={"name": "Брак"}, headers=H)
    assert r.status_code == 200
    renamed = client.get(f"/api/v1/groups/{series['id']}", headers=EN_COOKIE).json()["group"]
    assert renamed["name"] == "Брак" and renamed["name_source"] == "user"
    again = client.get(url, headers=EN_COOKIE).json()
    assert next(g for g in again["groups"] if g["id"] == series["id"])["name"] == "Брак"


def test_auto_group_names_in_english(lib: tuple[Services, TestClient, str]) -> None:
    services, client, shoot = lib
    catalog = services.db.catalog()
    photos = [str(loc.photo) for loc in catalog.locations(ShootId(shoot))]
    G.sync(
        catalog, shoot=None, kind=GroupKind.VISUAL, planned=[Planned(tuple(photos[:2]), "Тема 3")]
    )
    G.sync(
        catalog, shoot=None, kind=GroupKind.ANIMAL, planned=[Planned(tuple(photos[2:]), "Собаки")]
    )
    G.sync(
        catalog,
        shoot=None,
        kind=GroupKind.PERSON,
        planned=[Planned(tuple(f"{p}#0" for p in photos[:2]), "Человек 3 · 57 фото")],
    )
    names = {g["name"] for g in client.get("/api/v1/groups", headers=EN_COOKIE).json()["groups"]}
    assert {"Theme 3", "Dogs", "Person 3 · 57 photos"} <= names
    ru = {g["name"] for g in client.get("/api/v1/groups").json()["groups"]}
    assert {"Тема 3", "Собаки", "Человек 3 · 57 фото"} <= ru
    # событие съёмки: имя по времени и месту (место — из справочника, по-русски)
    when = datetime(2026, 10, 7, 19, 0)
    name = event_name(when, when, "Казань")
    G.sync(
        catalog, shoot=ShootId(shoot), kind=GroupKind.EVENT, planned=[Planned(tuple(photos), name)]
    )
    (event,) = G.groups(catalog, ShootId(shoot), GroupKind.EVENT)
    got = client.get(f"/api/v1/groups/{event.id}", headers=EN_COOKIE).json()["group"]
    assert (name, got["name"]) == ("7 октября, вечер · Казань", "October 7, evening · Казань")
    with using("en"):  # серии без времени и имена мест без справочника
        assert G.shown_name("Серия 12 · 6 кадров", "auto") == "Series 12 · 6 photos"
        assert G.shown_name("Серия 12 · 6 кадров", "user") == "Серия 12 · 6 кадров"
        assert G.shown_name("7–8 октября", "auto") == "October 7–8"
        assert G.shown_name("55,796° с. ш., 49,109° в. д.", "auto") == "55.796° N, 49.109° E"

    # Атлас: имена переводит ответ (снимок общий), ETag — у каждого языка свой; снимок
    # собирает фон — здесь собрать свежий сразу
    services.atlas.rebuild(catalog, services.library.display, "library")
    a_ru = client.get("/api/v1/atlas")
    a_en = client.get("/api/v1/atlas", headers=EN_COOKIE)
    assert a_ru.status_code == a_en.status_code == 200
    assert a_ru.headers["etag"] != a_en.headers["etag"]
    assert "Theme 3" in {g["name"] for g in a_en.json()["groups"]}
    assert "Тема 3" in {g["name"] for g in a_ru.json()["groups"]}
    stale = client.get(
        "/api/v1/atlas", headers={"If-None-Match": a_ru.headers["etag"], **EN_COOKIE}
    )
    assert stale.status_code == 200

    # запрос альбома находит автоматическое имя на обоих языках
    for q in ('тема:"Тема 3"', 'theme:"Theme 3"', "animal:Dogs", "животное:Собаки"):
        r = client.get("/api/v1/query", params={"q": q}, headers=EN_COOKIE).json()
        assert r["ok"] and r["count"] == 2, (q, r)


# ---- язык запросов умных альбомов ------------------------------------------------------


def _facts(**kw: object) -> PhotoFacts:
    base: dict[str, object] = {
        "photo_id": "p", "shoot": "Свадьба", "decision": "best", "rating": 5, "color": "red",
        "findings": ("eyes.closed",), "day": None, "camera": "Canon", "lens": "RF 50mm",
        "keywords": ("море",), "groups": {"person": (("per_1", "Анна"),),
                                          "visual": (("vis_1", "Закаты"),)},
    }  # fmt: skip
    base.update(kw)
    return PhotoFacts(**base)  # type: ignore[arg-type]


def test_english_query_keywords() -> None:
    p = _facts()
    for q in (
        "people:Анна and stars>=4",
        "theme:Закаты or not label:green",
        "word:море and decision:best",
        "issue:eyes",
        'finding:"eyes closed"',
        "rating:5 label:red",
        "not decision:rejects",
    ):
        assert parse(q)(p), q
    assert not parse("label:blue")(p) and not parse("decision:duplicates")(p)
    # русские слова работают по-прежнему
    assert parse("человек:Анна и звёзды>=4 и тема:Закаты и находка:глаза")(p)


def test_query_errors_in_english() -> None:
    with using("en"), pytest.raises(QueryError) as e:
        parse("цвет:красный")
    assert e.value.message.startswith("unknown field “цвет”; available: person, event")
    assert str(e.value).endswith("(character 1)")
    with pytest.raises(QueryError) as e:
        parse("цвет:красный")
    assert e.value.message.startswith("неизвестное поле «цвет»; есть: человек, событие")


def test_photo_facts_carry_english_auto_names() -> None:
    """Факты кадра для запросов — общие для всех языков: у автоматического имени группы есть и
    английское (theme:Sunsets), у имени от пользователя — только оно само."""
    from types import SimpleNamespace

    auto = G.Group("vis_1", None, GroupKind.VISUAL, "Закаты", "auto", None, (PhotoId("p"),), {})
    mine = G.Group("vis_2", None, GroupKind.VISUAL, "Закаты", "user", None, (PhotoId("p"),), {})
    camera = SimpleNamespace(make=None, model=None)
    record: Any = SimpleNamespace(
        capture=SimpleNamespace(captured_at=None, lens=None, camera=camera)
    )
    shoot: Any = SimpleNamespace(id=ShootId("s"), name="Съёмка")
    vote = mf.SystemVote("keep", None, None, None, False, "", None)
    facts = mf.photo_facts(PhotoId("p"), shoot, record, "keep", None, vote, (), [auto, mine])
    assert sorted(facts.groups["visual"]) == [
        ("vis_1", "Sunsets"),
        ("vis_1", "Закаты"),
        ("vis_2", "Закаты"),
    ]
