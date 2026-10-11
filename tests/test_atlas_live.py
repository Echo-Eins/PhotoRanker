"""Живой Атлас (docs/ATLAS.md, раздел 2): снимки с устойчивым порядком, разница вместо снимка
целиком, фон, который пополняет пространство, пока идёт анализ, — новые кадры встают в конец,
получают клетки, миниатюры и места в «Сходстве», клиенту уходит событие `atlas`."""

import io
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from photoranker.atlas import data as D
from photoranker.atlas import layouts as L
from photoranker.atlas import snapshots as S
from photoranker.atlas import textures as T
from tests.conftest import write_jpeg


def atlas(ids: list[str], decisions: list[int], groups: list[tuple[str, list[int]]]) -> D.Atlas:
    """Данные области в порядке времени (как atlas_data.build)."""
    n = len(ids)
    member: list[list[int]] = [[] for _ in range(n)]
    for k, (_, rows) in enumerate(groups):
        for i in rows:
            member[i].append(k)
    cols: dict[str, list[Any]] = {name: [None] * n for name in S.ROW_COLUMNS}
    cols["decision"] = decisions
    cols["findings"] = [[] for _ in range(n)]
    return D.Atlas(
        ids=ids,
        shoot=[0] * n,
        shoots=[{"id": "s1", "name": "С"}],
        cols=cols,
        groups=[
            {"id": g, "kind": "event", "name": g, "size": len(rows), "parent": None}
            for g, rows in groups
        ],
        photo_groups=member,
        revision="r",
    )


def snap(a: D.Atlas, prev: S.Snapshot | None, seq: int) -> S.Snapshot:
    stable, base, gids = S.stabilize(a, prev)
    cells = list(range(len(stable.ids)))
    return S.Snapshot(
        "library", base, seq, "r", stable, gids, S.row_hashes(stable, cells), cells, [], {}, 0.0
    )


def test_order_is_stable_and_delta_is_small() -> None:
    first = snap(atlas(["a", "c"], [2, 2], [("e1", [0, 1])]), None, 1)
    # новый кадр «b» по времени между «a» и «c», решение «a» изменилось, новая группа
    fresh = atlas(["a", "b", "c"], [0, 2, 2], [("e1", [0, 2]), ("e2", [1])])
    second = snap(fresh, first, 2)
    assert second.base == first.base
    assert second.atlas.ids == ["a", "c", "b"]  # новый — в конец, номера прежних те же
    assert second.group_ids == ["e1", "e2"]
    assert second.atlas.photo_groups == [[0], [0], [1]]
    assert S.changed_rows(first.rows, second.rows) == [0, 2]  # «a» изменился, «b» новый
    body = S.body(second, [0, 2], since=1)
    assert body["delta"] == {"since": 1, "rows": [0, 2]}
    assert body["photos"]["id"] == ["a", "b"] and body["photos"]["decision"] == [0, 2]
    assert body["n"] == 3
    # группа ушла: номер остаётся занятым, размер 0
    third = snap(atlas(["a", "b", "c"], [0, 2, 2], [("e2", [1])]), second, 3)
    assert third.base == first.base and third.group_ids == ["e1", "e2"]
    assert third.atlas.groups[0]["gone"] and third.atlas.groups[0]["size"] == 0
    # кадр удалён — номера сдвинулись бы: новая база, клиент берёт снимок целиком
    fourth = snap(atlas(["a", "c"], [0, 2], [("e2", [])]), third, 4)
    assert fourth.base != first.base and fourth.atlas.ids == ["a", "c"]


def test_extend_respects_vector_space() -> None:
    rng = np.random.default_rng(3)
    centres = rng.standard_normal((3, 16)) * 4
    v = (centres[rng.integers(0, 3, 120)] + rng.standard_normal((120, 16))).astype(np.float32)
    ids = [f"p{i:03}" for i in range(120)]
    base = L.similarity(ids[:100], v[:100], "fp1", None, space="embedding:x")
    new = {pid: v[i] for i, pid in enumerate(ids) if i >= 100}
    grown = L.extend(base, ids, new, "fp2", "embedding:x")
    assert grown is not None and grown.space == "embedding:x"
    assert np.array_equal(grown.positions[:100], base.positions)  # старые на месте
    assert np.isfinite(grown.positions[100:]).all()
    # новые — у своих: ближайший старый сосед того же сгустка
    labels = np.argmin(((v[:, None, :] - centres[None]) ** 2).sum(-1), axis=1)
    near = [
        int(np.argmin(np.linalg.norm(base.positions - grown.positions[i], axis=1)))
        for i in range(100, 120)
    ]
    assert (
        np.mean([labels[j] == labels[i] for i, j in zip(range(100, 120), near, strict=True)]) >= 0.8
    )
    assert L.extend(base, ids, new, "fp2", "semantic:y") is None  # другое пространство — пересчёт
    # сохранено до учёта пространства: размерность совпала бы (DINOv2 и SigLIP 2 — 768),
    # но transform в неизвестное пространство неверен — только пересчёт
    legacy = L.Similarity(
        base.ids, base.positions, base.model, base.fingerprint, base.train_ids, ""
    )
    assert L.extend(legacy, ids, new, "fp2", "embedding:x") is None
    wide = {pid: np.zeros(32, np.float32) for pid in new}
    assert L.extend(base, ids, wide, "fp2", "embedding:x") is None  # другая размерность
    many = {f"n{i}": v[i % 120] for i in range(40)}
    assert L.extend(base, ids[:100] + list(many), many, "fp3", "embedding:x") is None  # > 25 %


def test_small_page_is_built_alongside(tmp_path: Path) -> None:
    pid = "cc" * 16
    thumb = T.thumb_path(tmp_path, pid)
    thumb.parent.mkdir(parents=True)
    Image.new("RGB", (64, 48), (30, 200, 40)).save(thumb)
    _, version = T.build_page(tmp_path, 0, {0: pid})
    small = T.page_path(tmp_path, 0, version, small=True)
    with Image.open(small) as img:
        assert img.size == (T.PAGE * T.SMALL // T.CELL,) * 2
        assert img.getpixel((4, 4))[1] > 150  # та же клетка, в масштабе
    small.unlink()
    T.build_page(tmp_path, 0, {0: pid})  # собрана до уменьшенных — дописывается
    assert small.is_file()


def library(folder: Path, n: int, start: int = 0) -> None:
    rng = np.random.default_rng(start + 1)
    palette = [(200, 40, 40), (40, 180, 60), (40, 60, 200), (200, 180, 40)]
    for i in range(start, start + n):
        img = np.full((72, 96, 3), palette[i % 4], np.uint8)
        img = np.clip(img.astype(int) + rng.integers(-30, 30, img.shape), 0, 255).astype(np.uint8)
        img[: 10 + i % 40, : 12 + i % 50] = 255 - img[: 10 + i % 40, : 12 + i % 50]
        write_jpeg(
            folder / f"f{i:03}.jpg", img, taken=datetime(2026, 10, 7, 8 + i // 30, i % 60, 0)
        )


def test_atlas_fills_while_library_grows(tmp_path: Path) -> None:
    from photoranker.ingest import ingest_directory
    from photoranker.pipeline.models import ModelRuntime
    from photoranker.pipeline.setup import AnalysisSetup
    from photoranker.server import jobs
    from photoranker.storage.catalog import Catalog
    from tests.server_env import H, server
    from tests.test_server_manifest import stages

    folder = tmp_path / "shoot"
    library(folder, 56)
    path = tmp_path / "lib.db"
    with Catalog(path) as catalog:
        shoot, _ = ingest_directory(catalog, folder, "Съёмка")
    analysis, display = stages()
    runtime = ModelRuntime(python=Path(sys.executable), models_dir=tmp_path / "models")
    with server(
        tmp_path, lambda: AnalysisSetup(analysis, runtime, ()), catalog=path, display=display
    ) as (s, client):

        def idle(limit: float = 240) -> None:
            deadline = time.monotonic() + limit
            while any(j.state.value in ("queued", "running") for j in jobs.recent(s.db.catalog())):
                assert time.monotonic() < deadline, "задания не закончились"
                time.sleep(0.1)

        def until(check: Any, limit: float = 120) -> dict[str, Any]:
            deadline = time.monotonic() + limit
            while True:
                body: dict[str, Any] = client.get("/api/v1/atlas").json()
                if check(body):
                    return body
                assert time.monotonic() < deadline, {k: body[k] for k in ("seq", "n", "exact")}
                time.sleep(0.3)

        client.post(f"/api/v1/shoots/{shoot.id}/analyze", json={}, headers=H)
        idle()
        first = until(
            lambda b: (
                b["exact"] and min(b["photos"]["cell"]) >= 0 and all(p["ready"] for p in b["pages"])
            )
        )
        idle()  # задание atlas (UMAP), если его поставил фон
        first = until(lambda b: b["exact"])
        assert first["n"] == 56
        old_ids = list(first["photos"]["id"])
        page = client.get(f"/api/v1/atlas/page/0?v={first['pages'][0]['version']}&small=1")
        assert page.status_code == 200
        assert Image.open(io.BytesIO(page.content)).size == (1024, 1024)

        # съёмка пополнилась (как загрузка с телефона): 6 кадров — меньше четверти
        library(folder, 6, start=56)
        with Catalog(path) as catalog:
            ingest_directory(catalog, folder, "Съёмка")
        client.post(f"/api/v1/shoots/{shoot.id}/analyze", json={}, headers=H)
        grown = until(lambda b: b["n"] == 62 and b["exact"] and min(b["photos"]["cell"]) >= 0)
        assert grown["base"] == first["base"] and grown["photos"]["id"][:56] == old_ids
        # разница с первым снимком: новые строки в конце, прежние — только изменившиеся
        delta = client.get(f"/api/v1/atlas?since={first['seq']}&base={first['base']}").json()
        rows = delta["delta"]["rows"]
        assert set(range(56, 62)) <= set(rows) and rows == sorted(rows)
        assert delta["photos"]["id"] == [grown["photos"]["id"][i] for i in rows]
        stale = client.get(f"/api/v1/atlas?since={first['seq']}&base=другая").json()
        assert "delta" not in stale and stale["n"] == 62  # чужая база — целиком
        etag = client.get("/api/v1/atlas").headers["etag"]
        assert client.get("/api/v1/atlas", headers={"If-None-Match": etag}).status_code == 304
        lay = client.get("/api/v1/atlas/layout/similarity")
        assert len(lay.content) == 62 * 12 and np.isfinite(np.frombuffer(lay.content, "<f4")).all()
        assert lay.headers["x-atlas-seq"] and lay.headers["x-atlas-base"] == first["base"]
        # клиентам — событие atlas
        seen = [e for e in list(s.events._buffer) if e.type == "atlas"]
        assert seen and seen[-1].data["scope"] == "library"
        assert seen[-1].data["seq"] >= grown["seq"] - 1

        # поток заданий занят (долгий анализ другой съёмки) — пространство пополняет фон:
        # задания Атласа нет, а новые кадры получают клетки, миниатюры и места в «Сходстве»
        from photoranker.pipeline.runner import Runner

        s.runner.stop()
        before = client.get("/api/v1/atlas").json()
        library(folder, 4, start=62)
        with Catalog(path) as catalog:
            fresh, _ = ingest_directory(catalog, folder, "Съёмка")
            with Runner(catalog, analysis, workers=0, models=runtime) as r:
                r.run(fresh)
        assert not [j for j in jobs.recent(s.db.catalog()) if j.state.value == "running"]
        late = until(
            lambda b: b["n"] == 66 and b["exact"] and min(b["photos"]["cell"]) >= 0, limit=90
        )
        assert late["photos"]["id"][:62] == before["photos"]["id"]
        lay = np.frombuffer(client.get("/api/v1/atlas/layout/similarity").content, "<f4")
        assert len(lay) == 66 * 3 and np.isfinite(lay).all()
        assert all(
            T.thumb_path(s.atlas.textures, pid).is_file() for pid in late["photos"]["id"][62:]
        )

        # Атлас давно не открывали (фон его не обслуживал), а кадры прибавились: открытие
        # отдаёт прежний снимок сразу и будит фон без паузы — свежий приходит событием
        library(folder, 3, start=66)
        with Catalog(path) as catalog:
            fresh, _ = ingest_directory(catalog, folder, "Съёмка")
            with Runner(catalog, analysis, workers=0, models=runtime) as r:
                r.run(fresh)
        s.atlas._used["library"] = time.monotonic() - 3600
        s.atlas._urgent = False
        opened = time.monotonic()
        stale = client.get("/api/v1/atlas").json()
        assert time.monotonic() - opened < 1 and stale["n"] == 66  # не ждёт сборки
        assert s.atlas._urgent or s.atlas._snaps["library"].seq > stale["seq"]  # фон разбужен
        until(lambda b: b["n"] == 69, limit=15)
        s.atlas._urgent = False
        client.get("/api/v1/atlas")  # открыт только что — обслуживается, будить незачем
        assert not s.atlas._urgent
