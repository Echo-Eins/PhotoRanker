"""Несогласия фотографа с оценкой системы (domain.decisions.Disagreement): каталог, API и
разметка из обычного отбора для калибровки (docs/CALIBRATION.md, раздел 6а)."""

from pathlib import Path

import pytest

from photoranker.domain.decisions import Choice, Decision, Disagreement, Feedback
from photoranker.domain.findings import Finding, FindingCode
from photoranker.domain.photo import PhotoId, ShootId
from photoranker.eval.decisions import decision_labels, false_rejects
from photoranker.eval.system import SystemOutput
from photoranker.labels.model import Grade
from photoranker.storage.catalog import Catalog
from tests.server_env import H
from tests.test_server_manifest import Env
from tests.test_server_manifest import env as env  # фикстура: съёмка на сервере


def test_catalog_keeps_one_disagreement_per_pair(tmp_path: Path, env: Env) -> None:
    catalog = env.services.db.catalog()
    shoot = ShootId(env.shoot)
    a, b, *_ = [rec.id for _, rec in catalog.shoot_photos(shoot)]
    catalog.add_feedback(shoot, Disagreement.PREFER, a, b, "rules-v1")
    again = catalog.add_feedback(shoot, Disagreement.PREFER, a, b, "rules-v2")
    assert [(f.id, f.model) for f in catalog.feedback(shoot)] == [(again.id, "rules-v2")]
    # передумал: «b лучше a» снимает «a лучше b»
    back = catalog.add_feedback(shoot, Disagreement.PREFER, b, a, "rules-v1")
    assert [(f.photo, f.other) for f in catalog.feedback(shoot)] == [(b, a)]
    catalog.add_feedback(shoot, Disagreement.NOT_REJECT, a, None, "rules-v1")
    assert len(catalog.feedback(shoot)) == 2
    with pytest.raises(KeyError):
        catalog.add_feedback(shoot, Disagreement.NOT_REJECT, PhotoId("нет"), None, "rules-v1")
    with pytest.raises(ValueError):
        catalog.add_feedback(shoot, Disagreement.PREFER, a, None, "rules-v1")
    with pytest.raises(ValueError):
        catalog.add_feedback(shoot, Disagreement.NOT_REJECT, a, b, "rules-v1")
    assert catalog.remove_feedback(shoot, back.id) and not catalog.remove_feedback(shoot, back.id)
    assert [f.kind for f in catalog.feedback(shoot)] == [Disagreement.NOT_REJECT]


def test_api_records_disagreements_with_the_current_model(env: Env) -> None:
    data = env.client.get(f"/api/v1/shoots/{env.shoot}/photos").json()
    by_path = {p["path"]: p for p in data["photos"]}
    best, other = by_path["a/1.jpg"], by_path["a/2.jpg"]  # одна серия, лучший — a/1
    assert best["verdict"]["best"] and not other["verdict"]["best"]
    url = f"/api/v1/shoots/{env.shoot}/feedback"
    r = env.client.post(
        url, json={"kind": "prefer", "photo_id": other["id"], "other_id": best["id"]}, headers=H
    )
    assert r.status_code == 200, r.text
    item = r.json()["item"]
    assert (item["kind"], item["model"]) == ("prefer", data["ranking"]["model"])
    assert env.client.get(url).json()["items"] == [item]
    bad = {"kind": "not_reject", "photo_id": "нет-такого"}
    assert env.client.post(url, json=bad, headers=H).status_code == 404
    pair = {"kind": "prefer", "photo_id": other["id"]}  # «лучше» — без второго кадра
    assert env.client.post(url, json=pair, headers=H).status_code == 422
    assert env.client.delete(f"{url}/{item['id']}", headers=H).status_code == 200
    assert env.client.get(url).json()["items"] == []
    assert env.client.delete(f"{url}/{item['id']}", headers=H).status_code == 404


def out(series: int, rank: int, *, rejected: bool = False, code: FindingCode | None = None):  # type: ignore[no-untyped-def]
    found = () if code is None else (Finding(code, 1.0, 0.9, None, None, {}),)
    return SystemOutput(series, rank, rejected, found)


def test_labels_from_decisions_and_disagreements() -> None:
    outputs = {
        "a": out(0, 1),
        "b": out(0, 2),
        "c": out(0, 3, rejected=True, code=FindingCode.SUBJECT_MOTION),
        "d": out(1, 1),
        "e": out(1, 2),
    }
    decisions = {
        "a": Decision(Choice.KEEP, 2),
        "b": Decision(Choice.KEEP, 4),  # звёзды внутри одного выбора: b ≻ a
        "c": Decision(Choice.BEST),  # оставил то, что система отбраковала
        "d": Decision(None, 3),
    }
    feedback = [
        Feedback(1, Disagreement.PREFER, "pe", "pd", "rules-v1", ""),  # e ≻ d
        Feedback(2, Disagreement.NOT_REJECT, "pc", None, "rules-v1", ""),
    ]
    files = {"pa": "a", "pb": "b", "pc": "c", "pd": "d", "pe": "e"}
    dl = decision_labels("s", outputs, decisions, feedback, files)
    grades = {p.file: (p.series, p.grade) for p in dl.labels.photos}
    assert grades == {
        "a": (1, Grade.SPARE), "b": (1, Grade.SPARE), "c": (1, Grade.BEST), "d": (2, Grade.WEAK),
    }  # fmt: skip
    assert dl.series_of["e"] == 1  # e без решения — в серии, которую видел фотограф
    assert set(dl.pairs) == {("b", "a"), ("e", "d")}
    assert dl.not_reject == {"c"} and dl.feedback == 2
    count, codes = false_rejects(outputs, decisions, dl.not_reject)
    assert count == 1 and codes == {FindingCode.SUBJECT_MOTION: 1}


def test_unknown_photo_ids_in_feedback_are_skipped(tmp_path: Path) -> None:
    outputs = {"a": out(0, 1), "b": out(0, 2)}
    feedback = [Feedback(1, Disagreement.PREFER, "gone", "pa", "rules-v1", "")]
    dl = decision_labels("s", outputs, {}, feedback, {"pa": "a"})
    assert dl.pairs == () and dl.labels.photos == ()
    with Catalog(tmp_path / "lib.db") as catalog:
        assert catalog.feedback(ShootId("нет")) == []
