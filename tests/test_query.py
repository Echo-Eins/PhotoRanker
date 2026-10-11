"""Язык умных альбомов (docs/GROUPS.md, раздел 6): разбор, связки, поля, ошибки с местом."""

from datetime import date

import pytest

from photoranker.server.query import PhotoFacts, QueryError, parse


def facts(**kw: object) -> PhotoFacts:
    base: dict[str, object] = {
        "photo_id": "p", "shoot": "Свадьба Ани", "decision": "keep", "rating": 0, "color": None,
        "findings": (), "day": date(2026, 10, 7), "camera": "Canon EOS R6", "lens": "RF 50mm",
        "keywords": (), "groups": {},
    }  # fmt: skip
    base.update(kw)
    return PhotoFacts(**base)  # type: ignore[arg-type]


ANNA = facts(
    rating=5,
    decision="best",
    groups={
        "person": (("per_1", "Анна"),),
        "event": (("evt_1", "Банкет"),),
        "place": (("plc_1", "Казань, Пасси"),),
    },
)
BORIS = facts(
    rating=3,
    findings=("blur.subject_motion",),
    color="red",
    groups={"person": (("per_2", "Борис"),), "place": (("plc_2", "Свияжск"),)},
)


def ok(q: str, p: PhotoFacts) -> bool:
    return parse(q)(p)


def test_fields_and_connectives() -> None:
    q = "человек:Анна и рейтинг>=4 и событие:Банкет"
    assert ok(q, ANNA) and not ok(q, BORIS)
    assert ok("(место:Казань или место:Свияжск) и не находка:смаз", ANNA)
    assert not ok("(место:Казань или место:Свияжск) и не находка:смаз", BORIS)
    assert ok("человек:анна рейтинг:5", ANNA)  # «и» можно не писать, регистр не важен
    assert ok("person:Борис and not decision:best", BORIS)
    assert ok("не не человек:Анна", ANNA)
    assert ok("решение:лучший", ANNA) and ok("решение:оставить", BORIS)
    assert ok("метка:красная", BORIS) and not ok("метка:зелёная", BORIS)
    assert (
        ok("находка:blur", BORIS) and ok("находка:смаз", BORIS) and not ok("находка:глаза", BORIS)
    )
    assert ok('камера:"eos r6"', ANNA) and ok("объектив:50mm", ANNA)
    assert ok("съёмка:свадьба", ANNA)
    assert ok("рейтинг<4", BORIS) and ok("рейтинг>2", BORIS) and not ok("рейтинг=2", BORIS)
    assert ok("место:plc_1", ANNA)  # по id
    assert ok("место:Казань", ANNA) and not ok("место:Каз", ANNA)  # имя целиком или до запятой


def test_dates() -> None:
    assert ok("дата:2026-10-07", ANNA) and not ok("дата:2026-10-08", ANNA)
    assert ok("дата:2026-10", ANNA) and ok("дата:2026", ANNA)
    assert ok("дата:2026-10-01..2026-10-31", ANNA) and not ok("дата:2026-11..2026-12", ANNA)
    assert ok("дата:2026-02..2026-10", ANNA)  # конец февраля — по календарю
    assert not ok("дата:2026", facts(day=None))


@pytest.mark.parametrize(
    ("query", "message", "position"),
    [
        ("", "пустой запрос", 0),
        ("человек:Анна и", "оборван", 14),
        ("(человек:Анна", "скобка", 0),
        ("человек:Анна)", "лишняя закрывающая скобка", 12),
        ("цвет:красный", "неизвестное поле «цвет»", 0),
        ("рейтинг>=много", "рейтинг — число", 0),
        ("решение:может", "решение —", 0),
        ("дата:вчера", "не дата", 0),
        ("человек>Анна", "сравнение — «:»", 0),
        ("Анна", "ждём условие", 0),
        ("находка:ерунда", "неизвестная находка", 0),
    ],
)
def test_errors_point_to_the_place(query: str, message: str, position: int) -> None:
    with pytest.raises(QueryError) as e:
        parse(query)
    assert message in e.value.message and e.value.position == position
