"""Атлас на сервере (docs/ATLAS.md, разделы 2, 3 и 8): раскладки детерминированы и
устойчивы, клетки миниатюр постоянны, API отдаёт столбцы, позиции и страницы."""

import pickle
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from photoranker.atlas import layouts as L
from photoranker.atlas import textures as T


def clusters(n: int, seed: int, dim: int = 48) -> tuple[list[str], np.ndarray, np.ndarray]:
    """n векторов в 4 сгустках; id — по номеру."""
    rng = np.random.default_rng(seed)
    centres = rng.standard_normal((4, dim)) * 3
    label = rng.integers(0, 4, n)
    v = centres[label] + rng.standard_normal((n, dim))
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    return [f"p{seed}_{i:05}" for i in range(n)], v.astype(np.float32), label


def test_similarity_is_deterministic_and_stable() -> None:
    ids, v, label = clusters(400, 1)
    a = L.similarity(ids, v, "fp1", None)
    b = L.similarity(ids, v, "fp1", None)
    assert np.array_equal(a.positions, b.positions)  # тот же вход — те же координаты бит в бит
    r = np.linalg.norm(a.positions, axis=1)
    assert np.percentile(r, 98) == pytest.approx(L.RADIUS, rel=0.01)
    # сгустки разделены: соседи кадра — из его сгустка
    d = np.linalg.norm(a.positions[:, None] - a.positions[None], axis=2)
    np.fill_diagonal(d, np.inf)
    assert (label[d.argmin(axis=1)] == label).mean() > 0.95

    # +10 % кадров — старые на месте, новые рядом со своими
    more_ids, more_v, more_label = clusters(40, 2)
    centres_seed1 = np.random.default_rng(1).standard_normal((4, 48)) * 3
    # новые — из тех же сгустков: векторы рядом с центрами первого набора
    rng = np.random.default_rng(3)
    more_v = centres_seed1[more_label] + rng.standard_normal((40, 48))
    more_v = (more_v / np.linalg.norm(more_v, axis=1, keepdims=True)).astype(np.float32)
    c = L.similarity(ids + more_ids, np.vstack([v, more_v]), "fp2", a)
    assert np.array_equal(c.positions[:400], a.positions)
    assert c.train_ids == a.train_ids
    centroid = np.stack([a.positions[label == k].mean(axis=0) for k in range(4)])
    nearest = np.linalg.norm(c.positions[400:, None] - centroid[None], axis=2).argmin(axis=1)
    assert (nearest == more_label).mean() > 0.9


def manifold(n: int, seed: int = 11, dim: int = 48) -> tuple[list[str], np.ndarray]:
    """Векторы со структурой, как у настоящих снимков: пять сгустков на трёхмерном
    многообразии, гладко отображённом в dim измерений (у изотропных гауссовых сгустков
    внутреннего порядка нет — любой пересчёт перемешивает точки внутри сгустка)."""
    rng = np.random.default_rng(seed)
    centres = rng.uniform(-4, 4, (5, 3))
    z = centres[rng.integers(0, 5, n)] + rng.standard_normal((n, 3)) * 0.8
    w1 = np.random.default_rng(99).standard_normal((3, 32))
    w2 = np.random.default_rng(98).standard_normal((32, dim))
    v = np.tanh(z @ w1 * 0.5) @ w2 + rng.standard_normal((n, dim)) * 0.05
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    return [f"m{i:05}" for i in range(n)], v.astype(np.float32)


def test_full_refit_is_aligned_with_previous() -> None:
    """+50 % кадров — полный пересчёт с тёплым стартом от прежней раскладки и совмещением:
    старые кадры сдвигаются меньше чем на 8 % поперечника (без тёплого старта — ≈ 10 %)."""
    ids, v = manifold(1500)
    a = L.similarity(ids[:1000], v[:1000], "fp1", None)
    b = L.similarity(ids, v, "fp2", a)
    assert len(b.train_ids) == 1500
    shift = np.linalg.norm(b.positions[:1000] - a.positions, axis=1)
    diameter = 2 * L.RADIUS
    assert np.median(shift) / diameter < 0.08, np.median(shift) / diameter
    # сохранение и чтение
    path = Path(__import__("tempfile").mkdtemp()) / "s.pkl"
    L.save_similarity(path, b)
    back = L.load_similarity(path)
    assert back is not None and back.ids == b.ids and np.array_equal(back.positions, b.positions)
    assert L.load_similarity(path.with_name("нет.pkl")) is None
    # чужой pickle не исполняется: здесь он создал бы файл при чтении
    marker = path.with_name("метка.txt")

    class Payload:
        def __reduce__(self) -> tuple[Any, tuple[str, str]]:
            return (open, (str(marker), "w"))

    evil = path.with_name("evil.pkl")
    evil.write_bytes(pickle.dumps({"ids": [], "positions": Payload(), "model": None,
                                   "fingerprint": "", "train_ids": [], "space": ""}))  # fmt: skip
    assert L.load_similarity(evil) is None and not marker.exists()


def test_procrustes_recovers_similarity_transform() -> None:
    rng = np.random.default_rng(7)
    x = rng.standard_normal((50, 3))
    angle = 0.7
    r = np.array([[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1]])
    y = (x @ r) * 2.5 + np.array([1.0, -2.0, 3.0])
    rr, s, ms, mt = L.procrustes(x.astype(np.float32), y.astype(np.float32))
    assert np.allclose((x - ms) @ rr * s + mt, y, atol=1e-4)


def test_other_layouts() -> None:
    n = 12
    sim = np.random.default_rng(0).standard_normal((n, 3)).astype(np.float32) * 20
    day = 86400.0
    t = [1e9 + i * 600 for i in range(6)] + [1e9 + 3 * day + i * 600 for i in range(5)] + [None]
    events = [0] * 6 + [1] * 5 + [-1]
    pos = L.time_layout(t, events, sim)
    assert np.isfinite(pos).all()
    assert pos[11, 1] < -60  # без времени — у основания
    assert pos[6:11, 1].mean() > pos[0:6, 1].mean()  # позже — выше
    people = [[0], [0, 1], [1], [], [2], [2], [0, 2], [], [], [1], [], []]
    pp = L.people_layout(people, 3, sim)
    assert pp is not None and np.isfinite(pp).all()
    assert np.linalg.norm(pp[3]) > 60  # без людей — оболочка снаружи
    assert L.people_layout([[]] * n, 0, sim) is None
    gps = [(55.7963, 49.1088), (55.7965, 49.1090), (48.8566, 2.3522)] + [None] * 9
    pl = L.places_layout(gps, t, sim)
    assert pl is not None and pl[3, 1] < -50  # без GPS — под плоскостью
    near = np.linalg.norm(pl[0] - pl[1])
    far = np.linalg.norm(pl[0] - pl[2])
    assert near < 2 < far < 120  # город и другая страна — в одном кадре
    assert L.places_layout([None] * n, t, sim) is None
    q = L.quality_layout([0.5, 1.0, None], [0.1, 0.9, 0.5], [0.2, None, 0.9])
    assert q.shape == (3, 3) and q[2, 0] == -58 and q[1, 2] == -58


def test_cells_are_permanent() -> None:
    import tempfile

    root = Path(tempfile.mkdtemp())
    cells = T.Cells(root / "cells.json")
    assert cells.assign(["a", "b", "c"])
    assert cells.index == {"a": 0, "b": 1, "c": 2}
    assert not cells.assign(["a", "b", "c"])
    cells.assign(["z", "a", "b", "c"])  # старый снимок добавили — номера прежних не сдвинулись
    assert cells.index == {"a": 0, "b": 1, "c": 2, "z": 3}
    cells.assign(["a", "b", "z"])  # убран один из четырёх — дыра
    assert cells.index == {"a": 0, "b": 1, "z": 3}
    assert T.Cells(root / "cells.json").index == cells.index
    cells.assign(["z"])  # дыр больше четверти — заново
    assert cells.index == {"z": 0}
    assert (
        T.fit(6000, 4000) == (64, 43) and T.fit(3000, 4500) == (43, 64) and T.fit(0, 0) == (64, 64)
    )


def test_atlas_api_end_to_end(tmp_path: Path, photo_factory: Any) -> None:
    import sys
    from datetime import datetime

    from photoranker.ingest import ingest_directory
    from photoranker.pipeline.models import ModelRuntime
    from photoranker.pipeline.setup import AnalysisSetup
    from photoranker.server import jobs
    from photoranker.storage.catalog import Catalog
    from tests.server_env import H, server
    from tests.test_server_manifest import stages

    for i, name in enumerate(["astronaut", "coffee", "chelsea", "rocket", "camera", "astronaut"]):
        photo_factory(f"s/{i}.jpg", name, taken=datetime(2026, 10, 7, 12, i * 10, 0))
    path = tmp_path / "lib.db"
    with Catalog(path) as catalog:
        shoot, _ = ingest_directory(catalog, tmp_path / "shoot", "Съёмка")
    analysis, display = stages()
    runtime = ModelRuntime(python=Path(sys.executable), models_dir=tmp_path / "models")
    with server(
        tmp_path, lambda: AnalysisSetup(analysis, runtime, ()), catalog=path, display=display
    ) as (s, client):
        client.post(f"/api/v1/shoots/{shoot.id}/analyze", json={}, headers=H)

        def wait() -> None:
            deadline = time.monotonic() + 120
            while any(j.state.value in ("queued", "running") for j in jobs.recent(s.db.catalog())):
                assert time.monotonic() < deadline
                time.sleep(0.1)

        wait()
        r = client.get("/api/v1/atlas")
        assert r.status_code == 200
        body = r.json()
        n = len(body["photos"]["id"])
        assert n == 6 and all(
            len(body["photos"][k]) == n for k in ("t", "decision", "w", "h", "groups", "cell")
        )
        assert body["vectors"] == "embedding"
        # пространство досчитывают задание atlas и фон; снимок обновляется фоном (событие atlas)
        deadline = time.monotonic() + 60
        while True:
            wait()
            body = client.get("/api/v1/atlas").json()
            if body["exact"] and min(body["photos"]["cell"]) >= 0:
                break
            assert time.monotonic() < deadline, body["exact"]
            time.sleep(0.3)
        assert body["pages"] and all(p["ready"] for p in body["pages"])
        etag = client.get("/api/v1/atlas").headers["etag"]
        assert client.get("/api/v1/atlas", headers={"If-None-Match": etag}).status_code == 304
        page = client.get(f"/api/v1/atlas/page/0?v={body['pages'][0]['version']}")
        assert page.status_code == 200
        img = Image.open(__import__("io").BytesIO(page.content))
        assert img.size == (T.PAGE, T.PAGE)
        # клетка первого кадра — не фон
        c = body["photos"]["cell"][0]
        x, y = (c % T.PER_ROW) * T.CELL, (c // T.PER_ROW) * T.CELL
        cell = np.asarray(img.crop((x, y, x + T.CELL, y + T.CELL)))
        assert cell.std() > 10
        for name in ("similarity", "time", "quality"):
            lay = client.get(f"/api/v1/atlas/layout/{name}")
            assert lay.status_code == 200 and len(lay.content) == n * 12, name
            assert np.isfinite(np.frombuffer(lay.content, "<f4")).all()
        assert client.get("/api/v1/atlas/layout/people").status_code == 404  # людей нет
        assert client.get("/api/v1/atlas/layout/places").status_code == 404  # GPS нет
        assert (
            client.get(f"/api/v1/atlas?scope=shoot:{shoot.id}").json()["photos"]["id"]
            == body["photos"]["id"]
        )
        assert client.get("/api/v1/atlas?scope=shoot:нет").status_code == 404
        views = {"views": [{"name": "Обзор", "hash": "#/atlas?layout=time"}]}
        assert client.put("/api/v1/atlas/views", json=views, headers=H).json() == views
        assert client.get("/api/v1/atlas/views").json() == views


def test_page_rebuilt_when_thumbs_appear(tmp_path: Path) -> None:
    members = {0: "aa" * 16, 1: "bb" * 16}
    _, v1 = T.build_page(tmp_path, 0, members)  # миниатюр ещё нет — фон
    thumb = T.thumb_path(tmp_path, "aa" * 16)
    thumb.parent.mkdir(parents=True)
    Image.new("RGB", (64, 43), (200, 30, 30)).save(thumb)
    v2 = T.page_version(tmp_path, members)
    assert v2 != v1  # появилась миниатюра — другая версия
    path, v3 = T.build_page(tmp_path, 0, members)
    assert v3 == v2 and not T.page_path(tmp_path, 0, v1).exists()  # прежняя версия убрана
    with Image.open(path) as img:
        assert img.getpixel((10, 10))[0] > 150  # кадр на месте
        assert img.getpixel((80, 10)) == pytest.approx(T.BACKGROUND, abs=6)
    T.write_index(tmp_path, {0: v3})
    assert T.read_index(tmp_path) == {0: v3}
