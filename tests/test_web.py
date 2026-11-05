"""Страница разметки: сессия, HTTP-маршруты, превью. Логику JS проверяет node (core.test.mjs)."""

import shutil
import subprocess
from collections.abc import Callable
from datetime import datetime
from io import BytesIO
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from photoranker.cli import main
from photoranker.ingest import ingest_directory
from photoranker.labels.check import check_labels
from photoranker.labels.csvio import read_labels
from photoranker.storage.catalog import Catalog
from photoranker.web.app import create_app
from photoranker.web.previews import PreviewCache, snap_size
from photoranker.web.session import (
    InvalidLabelsError,
    LabelingSession,
    StaleRevisionError,
)

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def env(tmp_path: Path, photo_factory: Callable[..., Path]) -> dict[str, Any]:
    names = ("astronaut", "astronaut", "coffee", "chelsea")
    for i, name in enumerate(names):
        orientation = 6 if i == 3 else None  # последний — вертикальный кадр с камеры
        photo_factory(
            f"IMG_{i}.jpg",
            name,
            taken=datetime(2026, 9, 14, 15, 2, 10 + i),
            orientation=orientation,
        )
    library = tmp_path / "lib.db"
    with Catalog(library) as catalog:
        ingest_directory(catalog, tmp_path / "shoot", "s1")
        session = LabelingSession.open(
            catalog, "s1", "anna", tmp_path / "labels" / "s1" / "anna.csv"
        )
    previews = PreviewCache(tmp_path / "cache")
    client = TestClient(create_app(session, previews, warm_up=False))
    return {
        "session": session,
        "client": client,
        "tmp": tmp_path,
        "library": library,
        "previews": previews,
    }


def full_labels(session: LabelingSession) -> list[dict[str, Any]]:
    """Серии 1,1,2,3; у первой серии лучший и запасной; одиночки — лучший и брак с причиной."""
    plan = [(1, 4, {}, ""), (1, 3, {"eyes": 1}, ""), (2, 4, {}, ""), (3, 1, {"shake": 2}, "")]
    return [
        {"file": p.location.rel_path, "series": s, "grade": g, "defects": d, "comment": c}
        for p, (s, g, d, c) in zip(session.photos, plan, strict=True)
    ]


def test_new_session_is_empty_and_ordered_by_time(env: dict[str, Any]) -> None:
    snap = env["client"].get("/api/session").json()
    assert [p["file"] for p in snap["photos"]] == [
        "IMG_0.jpg",
        "IMG_1.jpg",
        "IMG_2.jpg",
        "IMG_3.jpg",
    ]
    assert snap["photos"][3]["width"] < snap["photos"][3]["height"]  # ориентация учтена
    assert all(lab["series"] is None and lab["grade"] is None for lab in snap["labels"])
    assert snap["progress"] == {"total": 4, "series": 0, "graded": 0}
    assert snap["issues"] == [] and snap["revision"] == 0
    assert [d["key"] for d in snap["defects"]][:2] == ["focus_missed", "focus_soft"]
    assert not env["session"].labels_path.exists()  # файл появится при первой правке


def test_save_writes_csv_that_passes_strict_check(env: dict[str, Any]) -> None:
    client, session = env["client"], env["session"]
    res = client.put("/api/labels", json={"revision": 0, "labels": full_labels(session)})
    assert res.status_code == 200, res.text
    assert res.json()["revision"] == 1 and res.json()["progress"]["graded"] == 4
    client.put("/api/labels", json={"revision": 1, "labels": full_labels(session)})
    assert not session.labels_path.with_suffix(".csv.bak").exists()  # файла до сессии не было
    labels, issues = read_labels(session.labels_path, "s1")
    assert issues == [] and labels is not None
    files = [p.location.rel_path for p in session.photos]
    assert check_labels(labels, files) == []
    text = session.labels_path.read_text(encoding="utf-8")
    assert "2026-09-14 15:02:10.00" in text  # время из шаблона сохраняется


def test_stale_revision_is_rejected(env: dict[str, Any]) -> None:
    client, session = env["client"], env["session"]
    assert (
        client.put("/api/labels", json={"revision": 0, "labels": full_labels(session)}).status_code
        == 200
    )
    res = client.put("/api/labels", json={"revision": 0, "labels": full_labels(session)})
    assert res.status_code == 409 and res.json()["revision"] == 1
    with pytest.raises(StaleRevisionError):
        session.update(5, full_labels(session))


@pytest.mark.parametrize(
    ("patch", "status"),
    [
        ({"grade": 5}, 422),  # схема запроса
        ({"series": 0}, 422),
        ({"defects": {"blurr": 1}}, 422),  # неизвестный дефект
        ({"defects": {"shake": 3}}, 422),
        ({"file": "other.jpg"}, 422),  # порядок кадров нарушен
    ],
)
def test_invalid_payload(env: dict[str, Any], patch: dict[str, Any], status: int) -> None:
    labels = full_labels(env["session"])
    labels[0] = {**labels[0], **patch}
    res = env["client"].put("/api/labels", json={"revision": 0, "labels": labels})
    assert res.status_code == status
    assert env["session"].revision == 0 and not env["session"].labels_path.exists()


def test_reopen_keeps_labels_orphans_and_makes_backup(env: dict[str, Any]) -> None:
    session = env["session"]
    session.update(0, full_labels(session))
    path = session.labels_path
    # Строка о кадре, которого в съёмке нет, и неверное значение — как после ручной правки.
    text = path.read_text(encoding="utf-8").replace("IMG_2.jpg,", "IMG_2.jpg,", 1)
    text += "gone.jpg,,9,4,,,,,,,,,удалён\n"
    text = text.replace(",1,3,,,,,,,1,,", ",1,3,,,,,,,7,,")  # eyes = 7
    path.write_text(text, encoding="utf-8")
    with Catalog(env["library"], readonly=True) as catalog:
        again = LabelingSession.open(catalog, "s1", "anna", path)
    messages = [i.message for i in again.issues()]
    assert any("нет в съёмке" in m for m in messages)
    assert any("eyes" in m for m in messages)
    assert again.labels()[1].defects == {}  # неверный уровень прочитан как пустой
    again.update(0, full_labels(again))
    assert path.with_suffix(".csv.bak").read_text(encoding="utf-8") == text  # копия до записи
    assert "gone.jpg" in path.read_text(encoding="utf-8")  # чужая строка не потеряна
    assert not any("eyes" in i.message for i in again.issues())


def test_series_rules_apply_only_to_finished_series(env: dict[str, Any]) -> None:
    session = env["session"]
    labels = full_labels(session)
    labels[0]["grade"] = 3  # в серии 1 нет лучшего…
    labels[1]["grade"] = None  # …но серия ещё не доразмечена: молчим
    session.update(0, labels)
    assert not any("нет лучшего" in i.message for i in session.issues())
    labels[1]["grade"] = 2
    session.update(1, labels)
    assert any("в серии 1 нет лучшего" in i.message for i in session.issues())


def test_previews_are_oriented_sized_and_cached(env: dict[str, Any]) -> None:
    client, previews, session = env["client"], env["previews"], env["session"]
    res = client.get("/api/preview/3?max=200")
    assert res.status_code == 200 and res.headers["content-type"] == "image/jpeg"
    img = Image.open(BytesIO(res.content))
    assert img.height > img.width  # вертикальный кадр повёрнут
    assert max(img.size) <= snap_size(200)
    cached = previews.path_for(session.photos[3].record, snap_size(200))
    assert cached.exists()
    mtime = cached.stat().st_mtime_ns
    client.get("/api/preview/3?max=300")  # тот же размер кэша
    assert cached.stat().st_mtime_ns == mtime
    big = Image.open(BytesIO(client.get("/api/preview/0?max=3000").content))
    assert big.size == (512, 512)  # не увеличивает
    assert client.get("/api/preview/99").status_code == 404
    assert client.get("/api/preview/0?max=0").status_code == 422


def test_original_index_static_and_about(env: dict[str, Any]) -> None:
    client, session = env["client"], env["session"]
    res = client.get("/api/original/2")
    assert res.status_code == 200 and res.content == session.photos[2].path.read_bytes()
    page = client.get("/")
    assert page.status_code == 200 and "/static/app.js" in page.text
    for name in ("app.js", "core.js", "style.css"):
        assert client.get(f"/static/{name}").status_code == 200
    about = client.get("/about").text
    assert "AGPL" in about and "Исходный код" in about
    shutil.move(session.photos[2].path, env["tmp"] / "moved.jpg")
    assert client.get("/api/original/2").status_code == 404


def test_invalid_existing_file_is_refused(env: dict[str, Any]) -> None:
    path = env["session"].labels_path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("что-то другое\n1,2,3\n", encoding="utf-8")
    with Catalog(env["library"], readonly=True) as catalog, pytest.raises(InvalidLabelsError):
        LabelingSession.open(catalog, "s1", "anna", path)


def test_cli_label_reports_missing_shoot(
    env: dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(
        ["--library", str(env["library"]), "label", "nope", "--annotator", "a", "--no-browser"]
    )
    assert code == 2 and "нет съёмки" in capsys.readouterr().err


@pytest.mark.skipif(shutil.which("node") is None, reason="нужен Node.js")
def test_frontend_core_logic() -> None:
    result = subprocess.run(
        ["node", "--test", str(ROOT / "tests" / "web" / "core.test.mjs")],
        capture_output=True,
        encoding="utf-8",
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_security_headers_on_page_and_api(env: dict[str, Any]) -> None:
    """Страница разметки и её API — с теми же заголовками безопасности, что сервер
    (web.headers): CSP со своим адресом, без фреймов и угадывания типов."""
    for r in (env["client"].get("/"), env["client"].get("/api/session")):
        assert r.status_code == 200
        assert "default-src 'self'" in r.headers["content-security-policy"]
        assert r.headers["x-frame-options"] == "DENY"
        assert r.headers["x-content-type-options"] == "nosniff"
