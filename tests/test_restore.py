"""Восстановление резкости (docs/RESTORE.md): плитки покрывают всё и склеиваются без швов,
поле контекста, вклейка с растушёвкой и степенью, EXIF копии; служба — очередь, отмена,
ход, сохранение новым файлом; настоящая модель — через процесс моделей."""

import io
import itertools
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pytest
from PIL import Image

from photoranker import restore as R
from tests.conftest import real_rgb, write_jpeg


def test_tiles_cover_and_end_at_the_edge() -> None:
    for length in (1, 7, 512, 513, 900, 1000, 4096):
        origins = R.tile_origins(max(length, 512))
        covered = np.zeros(max(length, 512), bool)
        for o in origins:
            covered[o : o + 512] = True
        assert covered.all(), length
        assert origins[-1] == max(length, 512) - 512 and origins == sorted(set(origins))
        assert all(b - a <= 512 - R.OVERLAP for a, b in itertools.pairwise(origins))
    assert R.tiles_for(100, 100) == 1 and R.tiles_for(1000, 600) == 3 * 2


@pytest.mark.parametrize("shape", [(37, 53), (512, 512), (600, 1100), (1030, 520)])
def test_pointwise_network_is_reproduced_exactly(shape: tuple[int, int]) -> None:
    """Сеть, меняющая каждую точку одинаково, — и после склейки то же самое: веса плиток
    в сумме 1 везде, плитки на месте, дополнение отражением отрезается."""
    rng = np.random.default_rng(1)
    image = rng.integers(0, 256, (*shape, 3), dtype=np.uint8)

    def net(tiles: np.ndarray) -> np.ndarray:
        assert tiles.shape[1:] == (64, 64, 3)
        return (255 - tiles).astype(np.uint8)

    seen: list[tuple[int, int]] = []
    out = R.restore_image(
        image, net, tile=64, overlap=16, batch=3, progress=lambda d, t: seen.append((d, t))
    )
    assert out.shape == image.shape and (out == 255 - image).all()
    assert seen[-1][0] == seen[-1][1] and [d for d, _ in seen] == sorted(d for d, _ in seen)


def test_tile_borders_are_blended_without_seams() -> None:
    """Сеть, сдвигающая яркость каждой плитки по-своему: на стыках — плавный переход,
    а не ступенька на всю разницу."""
    image = np.full((200, 200, 3), 100, np.uint8)
    calls = [0]

    def net(tiles: np.ndarray) -> np.ndarray:
        out = []
        for t in tiles:
            calls[0] += 1
            out.append(np.clip(t.astype(int) + (calls[0] % 2) * 40, 0, 255).astype(np.uint8))
        return np.stack(out)

    out = R.restore_image(image, net, tile=64, overlap=32).astype(int)[..., 0]
    step = np.abs(np.diff(out, axis=1)).max()
    assert step <= 8, step  # без смешивания — ступенька 40


def test_cancel_between_batches() -> None:
    image = np.zeros((300, 300, 3), np.uint8)
    done: list[int] = []
    with pytest.raises(InterruptedError):
        R.restore_image(
            image,
            lambda t: t,
            tile=64,
            overlap=16,
            progress=lambda d, _t: done.append(d),
            cancelled=lambda: len(done) >= 2,
        )
    assert len(done) == 2


def test_region_uses_context_and_returns_its_size() -> None:
    frame = np.arange(300 * 400 * 3, dtype=np.uint32).reshape(300, 400, 3).astype(np.uint8)
    box = R.Box(100, 50, 220, 170)
    sizes: list[tuple[int, int]] = []

    def net(tiles: np.ndarray) -> np.ndarray:
        sizes.append(tiles.shape[1:3])
        return tiles

    out = R.restore_region(frame, box, net, tile=64, overlap=16)
    assert out.shape == (box.h, box.w, 3) and (out == frame[50:170, 100:220]).all()
    outer = R.plan(box, 400, 300)
    assert (outer.x0, outer.y0, outer.x1, outer.y1) == (68, 18, 252, 202)  # поле контекста
    assert R.plan(R.Box(0, 0, 40, 40), 400, 300) == R.Box(0, 0, 72, 72)  # у края кадра — обрезано


def test_box_fit() -> None:
    assert R.Box.fit((50, 60, 10, 20), 100, 100) == R.Box(10, 20, 50, 60)  # углы в любом порядке
    assert R.Box.fit((-10, -5, 30.4, 40.6), 100, 100) == R.Box(0, 0, 31, 41)
    big = R.Box.fit((0, 0, 9000, 6000), 9504, 6336)
    assert (
        big.w == R.MAX_SIDE and big.h == R.MAX_SIDE and big.x0 == 4500 - R.MAX_SIDE // 2
    )  # вокруг середины
    tiny = R.Box.fit((99, 99, 100, 100), 100, 100)
    assert tiny.w == 16 and tiny.h == 16 and tiny.x1 == 100
    for bad in ((200, 200, 300, 300), (float("nan"), 0, 1, 1)):
        with pytest.raises(ValueError):
            R.Box.fit(bad, 100, 100)


def test_composite_strength_and_feather() -> None:
    frame = np.full((100, 120, 3), 50, np.uint8)
    box = R.Box(0, 20, 60, 80)  # левый край области — край кадра
    restored = np.full((60, 60, 3), 250, np.uint8)
    assert (R.composite(frame, box, restored, 0.0) == frame).all()
    full = R.composite(frame, box, restored, 1.0, feather=10).astype(int)[..., 0]
    assert full[50, 30] == 250  # середина — результат
    assert full[50, 0] == 250  # у края кадра — без растушёвки
    assert 50 < full[50, 58] < 250 and full[50, 59] < full[50, 55]  # к краю области — к исходнику
    assert (full[:20] == 50).all() and (full[:, 60:] == 50).all()  # вне области — исходник
    half = R.composite(frame, box, restored, 0.5, feather=10).astype(int)[..., 0]
    assert half[50, 30] == 150


def test_saved_copy_keeps_exif_with_upright_orientation(tmp_path: Path) -> None:
    src = write_jpeg(
        tmp_path / "a.jpg", real_rgb("astronaut"), orientation=6, taken=datetime(2026, 10, 7, 12)
    )
    exif = R.source_exif(src)
    assert exif is not None
    data = R.encode_jpeg(np.zeros((32, 48, 3), np.uint8), exif)
    with Image.open(io.BytesIO(data)) as img:
        e = img.getexif()
        assert e[0x0112] == 1 and img.size == (48, 32)
        assert any(v for k, v in e.get_ifd(0x8769).items() if k == 0x9003)  # время съёмки


# ---- служба ----


class FakeModel:
    device = "cpu"

    def __init__(self, delay: float) -> None:
        self.delay = delay
        self.calls = 0

    def restore(self, tiles: np.ndarray) -> np.ndarray:
        self.calls += 1
        time.sleep(self.delay)
        return np.clip(tiles.astype(int) + 20, 0, 255).astype(np.uint8)


class FakeWorker:
    instances: ClassVar[list[FakeWorker]] = []

    def __init__(self, runtime: Any, delay: float = 0.0) -> None:
        self.model = FakeModel(delay)
        self.closed = False
        self.loaded: list[Any] = []
        FakeWorker.instances.append(self)

    def load(self, spec: Any) -> FakeModel:
        self.loaded.append(spec)
        return self.model

    def close(self) -> None:
        self.closed = True


class FakeEnhancer:
    """OSEDiff без сети: подсказка — постоянная, улучшение — +30 к каждой точке."""

    device = "cuda:0"

    def __init__(self) -> None:
        self.prompts: list[tuple[int, ...]] = []
        self.used: list[str] = []

    def prompt(self, image: np.ndarray) -> str:
        self.prompts.append(image.shape)
        return "cat, dog, ,"

    def enhance(self, tiles: np.ndarray, prompt: str) -> np.ndarray:
        from photoranker.pipeline.models import ModelError

        if self.oom_while is not None and self.oom_while():
            raise ModelError("CUDA out of memory (имитация)", oom=True)
        self.used.append(prompt)
        return np.clip(tiles.astype(int) + 30, 0, 255).astype(np.uint8)

    oom_while: Any = None  # условие «видеопамяти не хватает»


class FakeTorchWorker(FakeWorker):
    def __init__(self, runtime: Any, delay: float = 0.0) -> None:
        super().__init__(runtime, delay)
        self.runtime = runtime
        self.enhancer = FakeEnhancer()

    def load(self, spec: Any) -> Any:
        self.loaded.append(spec)
        return self.enhancer if spec.backend == "osediff" else self.model


def make_service(tmp_path: Path, delay: float = 0.0, events: list | None = None) -> Any:
    from photoranker.pipeline.models import ModelRuntime
    from photoranker.server.restore import RestoreService

    models = tmp_path / "models"
    models.mkdir(exist_ok=True)
    for name in ("restormer-defocus-fp32.onnx", "restormer-motion-fp32.onnx"):
        (models / name).write_bytes(b"onnx")
    return RestoreService(
        tmp_path / "restore",
        ModelRuntime(models_dir=models, device="cpu"),
        (lambda t, d: events.append((t, dict(d)))) if events is not None else None,
        worker_factory=lambda rt: FakeWorker(rt, delay),
        tile=64,
        verify=False,
    )


def make_enhance_service(tmp_path: Path, delay: float = 0.0) -> Any:
    """Служба с поддельными процессами обоих движков и «собранной» OSEDiff; delay — пауза
    Restormer на плитку (задача успевает идти, пока страница уходит к другому кадру)."""
    from photoranker.pipeline.models import ModelRuntime
    from photoranker.server.restore import RestoreService

    models = tmp_path / "models"
    (models / "osediff").mkdir(parents=True, exist_ok=True)
    (models / "osediff" / "osediff.json").write_text("{}")
    for name in ("restormer-defocus-fp32.onnx", "restormer-motion-fp32.onnx"):
        (models / name).write_bytes(b"onnx")
    workers: list[FakeTorchWorker] = []

    def factory(rt: Any) -> FakeTorchWorker:
        w = FakeTorchWorker(rt, delay)
        workers.append(w)
        return w

    svc = RestoreService(
        tmp_path / "restore",
        ModelRuntime(models_dir=models, device="cpu"),
        worker_factory=factory,
        tile=64,
        verify=False,
        torch_python=Path(sys.executable),
    )
    svc.fake_workers = workers  # type: ignore[attr-defined]
    return svc


def photo(tmp_path: Path) -> tuple[Any, Path]:
    from photoranker.domain.geometry import Size
    from photoranker.domain.photo import (
        CameraId,
        CaptureInfo,
        ImageFormat,
        Orientation,
        PhotoId,
        PhotoRecord,
        TimeSource,
    )

    path = write_jpeg(tmp_path / "IMG_0001.jpg", real_rgb("astronaut"), taken=datetime(2026, 10, 7))
    capture = CaptureInfo(datetime(2026, 10, 7), TimeSource.EXIF_ORIGINAL, CameraId("A", "B"))
    record = PhotoRecord(
        PhotoId("f" * 64),
        ImageFormat.JPEG,
        path.stat().st_size,
        Size(512, 512),
        Orientation.NORMAL,
        capture,
    )
    return record, path


def wait(svc: Any, tid: str, states: tuple[str, ...] = ("done", "error", "cancelled")) -> Any:
    deadline = time.monotonic() + 20
    while svc.get(tid).state not in states:
        assert time.monotonic() < deadline, svc.get(tid).json()
        time.sleep(0.02)
    return svc.get(tid)


def test_service_restores_region_and_saves_a_new_file(tmp_path: Path) -> None:
    events: list = []
    svc = make_service(tmp_path, events=events)
    try:
        status = svc.status()
        # шума нет, среды с torch для «Улучшить детали» — тоже
        assert [m["available"] for m in status["modes"]] == [True, True, False, False]
        assert "torch" in status["modes"][3]["why"] and status["modes"][3]["scales"] == [1, 2, 4]
        record, path = photo(tmp_path)
        with pytest.raises(Exception, match="«Шум» недоступно"):
            svc.submit(record, path, "denoise", (0, 0, 100, 100), path.name)
        task = svc.submit(record, path, "motion", (100, 120, 260, 230), path.name)
        assert task.total == R.tiles_for(110 + 64, 160 + 64, 64)
        t = wait(svc, task.id)
        assert t.state == "done" and t.done == t.total and t.device == "cpu", t.json()
        with (
            Image.open(svc.result(task.id, "before")) as b,
            Image.open(svc.result(task.id, "after")) as a,
        ):
            assert b.size == a.size == (160, 110)
            diff = np.asarray(a, np.int16) - np.asarray(b, np.int16)
            assert 15 < diff.mean() < 25  # «сеть» прибавила 20
        states = [d["state"] for k, d in events if k == "restore" and d["id"] == task.id]
        assert states[0] == "queued" and "running" in states and states[-1] == "done"
        saved = svc.save(task.id, 0.5)
        file = svc.saved_file(saved["file"])
        assert file.name == "IMG_0001_fix-motion-1.jpg" and (saved["width"], saved["height"]) == (
            512,
            512,
        )
        with Image.open(file) as img:
            out = np.asarray(img, np.int16)
        src = np.asarray(Image.open(path), np.int16)
        assert abs(out[175, 180].mean() - src[175, 180].mean() - 10) < 6  # половина от +20
        assert abs(out[20, 20].mean() - src[20, 20].mean()) < 3  # вне области — исходник
        assert svc.save(task.id, 1.0)["file"] == "IMG_0001_fix-motion-2.jpg"  # не перезаписывает
        with pytest.raises(KeyError):
            svc.saved_file("../restore/x.jpg")
    finally:
        svc.close()
    assert FakeWorker.instances[-1].closed


def test_service_cancels_superseded_and_running_tasks(tmp_path: Path) -> None:
    svc = make_service(tmp_path, delay=0.05)
    try:
        record, path = photo(tmp_path)
        first = svc.submit(record, path, "defocus", (0, 0, 400, 400), path.name)
        wait(svc, first.id, ("running",))
        queued = svc.submit(record, path, "defocus", (0, 0, 200, 200), path.name)
        newer = svc.submit(record, path, "motion", (0, 0, 120, 120), path.name)
        assert svc.get(queued.id).state == "cancelled"  # ещё не начатая того же кадра — не нужна
        svc.cancel(first.id)
        assert wait(svc, first.id).state == "cancelled"
        assert svc.get(first.id).done < svc.get(first.id).total
        assert wait(svc, newer.id).state == "done"
        with pytest.raises(KeyError):
            svc.result(first.id, "after")
    finally:
        svc.close()


def test_restore_api(tmp_path: Path, photo_factory: Any) -> None:
    from photoranker.ingest import ingest_directory
    from photoranker.storage.catalog import Catalog
    from tests.server_env import H, server

    photo_factory("s/1.jpg", "astronaut", taken=datetime(2026, 10, 7, 12))
    path = tmp_path / "lib.db"
    with Catalog(path) as catalog:
        shoot, _ = ingest_directory(catalog, tmp_path / "shoot", "Съёмка")
        pid = str(catalog.locations(shoot.id)[0].photo)
    with server(tmp_path, catalog=path) as (s, client):
        assert s.restore is not None
        s.restore.close()
        s.restore = make_service(tmp_path)
        st = client.get("/api/v1/restore").json()
        assert {m["key"] for m in st["modes"]} == {
            "defocus",
            "motion",
            "denoise",
            "enhance",
        } and st["maxSide"] == R.MAX_SIDE
        assert st["suggest"]["blur.camera_shake"] == "motion"
        r = client.post(
            f"/api/v1/photos/{pid}/restore",
            json={"mode": "defocus", "box": [10, 10, 90, 70]},
            headers=H,
        )
        assert r.status_code == 202, r.text
        tid = r.json()["id"]
        wait(s.restore, tid)
        body = client.get(f"/api/v1/restore/{tid}").json()
        assert body["state"] == "done" and body["box"] == [10, 10, 90, 70]
        assert client.get(f"/api/v1/restore/{tid}/after.jpg").status_code == 200
        assert client.get(f"/api/v1/restore/{tid}/nope.jpg").status_code == 404
        saved = client.post(f"/api/v1/restore/{tid}/save", json={"strength": 1}, headers=H).json()
        got = client.get(saved["url"])
        assert got.status_code == 200 and saved["file"] in got.headers["content-disposition"]
        assert client.get("/api/v1/restore/files/nope.jpg").status_code == 404
        # задачи кадра — новые первыми: вернувшись к кадру, страница находит идущую или готовую
        again = client.post(
            f"/api/v1/photos/{pid}/restore",
            json={"mode": "motion", "box": [0, 0, 64, 64]},
            headers=H,
        ).json()["id"]
        wait(s.restore, again)
        listed = client.get(f"/api/v1/photos/{pid}/restore").json()["tasks"]
        assert [t["id"] for t in listed] == [again, tid] and listed[0]["state"] == "done"
        assert client.get("/api/v1/photos/other/restore").json() == {"tasks": []}
        bad = client.post(
            f"/api/v1/photos/{pid}/restore", json={"mode": "x", "box": [0, 0, 9, 9]}, headers=H
        )
        assert bad.status_code == 400
        assert client.get("/api/v1/restore/0123456789abcdef").status_code == 404
        s.restore.close()


ONNX_MODELS = Path.home() / ".cache/photoranker/models"


@pytest.mark.skipif(
    not (ONNX_MODELS / "restormer-motion-fp32.onnx").is_file(),
    reason="нет модели restormer-motion (tools/export_onnx.py --only restormer)",
)
def test_real_model_through_the_model_process(tmp_path: Path) -> None:
    """Настоящий Restormer в процессе моделей на процессоре, плитки 64: смаз уменьшается."""
    from scipy import ndimage

    from photoranker.pipeline.models import ModelRuntime
    from photoranker.server.restore import RestoreService

    sharp = real_rgb("astronaut")[100:228, 150:278].astype(np.float32)
    k = np.zeros((9, 9), np.float32)
    k[4, :] = 1 / 9  # смаз 9 px по горизонтали
    blurred = np.stack([ndimage.convolve(sharp[..., c], k, mode="reflect") for c in range(3)], -1)
    frame = np.clip(blurred, 0, 255).astype(np.uint8)
    src = tmp_path / "blurred.png"
    Image.fromarray(frame).save(src)
    record, _ = photo(tmp_path)
    record = type(record)(
        record.id,
        record.format,
        1,
        type(record.stored_size)(128, 128),
        record.orientation,
        record.capture,
    )
    svc = RestoreService(
        tmp_path / "restore",
        ModelRuntime(models_dir=ONNX_MODELS, device="cpu", python=Path(sys.executable)),
        tile=64,
    )
    try:
        task = svc.submit(record, src, "motion", (16, 16, 112, 112), src.name)
        t = wait(svc, task.id)
        assert t.state == "done", t.json()
        with Image.open(svc.result(task.id, "after")) as a:
            after = np.asarray(a, np.float32)

        def err(img: np.ndarray) -> float:
            return float(np.abs(img[8:-8, 8:-8] - sharp[24:104, 24:104]).mean())

        before = frame[16:112, 16:112].astype(np.float32)
        assert err(after) < err(before) * 0.85, (err(before), err(after))
    finally:
        svc.close()
    _ = threading


@pytest.mark.slow
def test_restore_tool_in_browser(tmp_path: Path) -> None:
    """Просмотр кадра: щелчок по снимку в выборе области ставит её (масштаб тот же), [ —
    меньше, Enter — исправить, итог — на месте области, ползунок тащится, сила — прозрачность,
    \\ — исходник, пока держат, сохранение — ссылка на файл."""
    import json
    import subprocess
    from urllib.parse import quote

    from tests.test_atlas_e2e import CHROME, NODE, served

    if CHROME is None or NODE is None:
        pytest.skip("нужны Chrome и Node.js")
    with served(tmp_path) as it:
        it.services.restore.close()
        it.services.restore = make_enhance_service(tmp_path, delay=0.15)
        loc = it.services.db.catalog().locations(it.shoot.id)[0]
        route = f"#/s/{quote(str(it.shoot.id))}/p/{quote(loc.rel_path, safe='')}"
        url = f"http://127.0.0.1:{it.port}/{route}"
        run = subprocess.run(
            [NODE, str(Path(__file__).parent / "web" / "e2e_restore.mjs"), str(it.debug_port), url],
            capture_output=True,
            encoding="utf-8",
            timeout=180,
            check=False,
        )
        assert run.returncode == 0, run.stdout + run.stderr
        r = json.loads(run.stdout.strip().splitlines()[-1])
        it.services.restore.close()
    assert "failure" not in r, r.get("failure")
    assert r["errors"] == [], r["errors"]
    sec = r["section"]
    assert [m[0] for m in sec["modes"]] == ["defocus", "motion", "denoise", "enhance"], sec
    assert sec["modes"][2][2] is True and sec["modes"][3][2] is False  # шума нет, улучшение есть
    assert "all" in sec["areas"] and not sec["box"] and sec["run"] is True, (
        sec
    )  # без области — нельзя
    p = r["picked"]
    assert p["shown"] and p["zoom"] == r["zoomBefore"], (
        p,
        r["zoomBefore"],
    )  # щелчок — область, не масштаб
    x, y = r["clickAt"]
    assert p["rect"][0] <= x <= p["rect"][2] and p["rect"][1] <= y <= p["rect"][3], p  # там же
    # кадры стенда — 128×96: область уже во всю высоту, [ уменьшать некуда (не меньше 128)
    assert r["smaller"] == p["size"] == "96×96 px", (r["smaller"], p["size"])
    d = r["done"]
    # слева от ползунка — до, справа — после; подписи — в своих половинах, внутри области
    assert d["same"] and d["clip"] == "inset(0px 0px 0px 50%)" and d["natural"][0] > 0, d
    tags = r["tags"]
    assert tags["before"]["text"] == "До" and tags["after"]["text"] == "После", tags
    assert all(t["inBox"] and t["inStage"] for t in tags.values()), tags
    assert tags["before"]["x"] < tags["after"]["x"], tags
    # область приближена так, что её верх за краем сцены: подписи — в видимой части
    edge = r["edgeTags"]
    assert edge["boxTop"] < edge["stageTop"], json.dumps(edge)  # верх области — за краем сцены
    assert edge["before"] is not None and edge["before"] >= edge["stageTop"], edge
    # Готовый результат переключает на настоящие 100%, даже если маленький кадр
    # был вписан с увеличением. Перетаскивание ползунка сохраняет именно этот масштаб.
    assert d["zoom"] == "100 %"
    assert r["split"] != d["clip"] and r["zoomAfterDrag"] == d["zoom"], (
        r["split"],
        r["zoomAfterDrag"],
    )
    assert r["opacity"] == "0.4" and r["peek"] is True and r["peekReleased"] is False, r
    assert r["saved"][0].endswith("_fix-motion-1.jpg") and r["saved"][1].startswith(
        "/api/v1/restore/files/"
    )
    ui = r["enhanceUi"]
    assert ui["scales"] == ["×1", "×2", "×4"] and ui["warn"], ui
    assert ["motion", False] in ui["chains"] and ["denoise", True] in ui["chains"], ui  # шума нет
    e = r["enhanced"]
    w, h = (int(v) for v in e["box"].split(" ")[0].split("×"))
    assert e["natural"] == [4 * w, 4 * h], e  # ×4
    assert "cat, dog" in e["prompt"] and e["save"] == "Сохранить область ×4", e
    # переход к другому кадру задачу не отменяет: идёт дальше, готовность — уведомлением со
    # ссылкой, по ней — снова тот кадр с итогом на месте области
    bg = r["background"]
    assert bg["switched"] and bg["stateAfterSwitch"] in ("queued", "running"), bg
    assert bg["final"] == "done" and "Исправление готово" in bg["toast"], bg
    assert bg["back"] and bg["shown"], bg


def test_upscale_adain_and_dape_input() -> None:
    rng = np.random.default_rng(3)
    img = rng.integers(0, 256, (40, 60, 3), dtype=np.uint8)
    assert R.upscale(img, 1) is img and R.upscale(img, 2).shape == (80, 120, 3)
    assert R.dape_input(img).shape == (R.DAPE_SIZE, R.DAPE_SIZE, 3)
    shifted = np.clip(img.astype(int) * 0.6 + 70, 0, 255).astype(np.uint8)
    fixed = R.adain(shifted, img).astype(np.float32)
    src = img.astype(np.float32)
    assert np.abs(fixed.mean(axis=(0, 1)) - src.mean(axis=(0, 1))).max() < 1.0
    assert np.abs(fixed.std(axis=(0, 1)) - src.std(axis=(0, 1))).max() < 1.5


def test_enhance_chain_scale_and_save(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """«Улучшить детали»: сначала смаз (Restormer, процесс ONNX), затем OSEDiff (процесс torch;
    оба держатся), ×2 и ×4 — итог в 2 и 4 раза больше, подсказка — по области; сохранение с
    увеличением — отдельным кадром области; область — не больше предела итога / увеличение."""
    svc = make_enhance_service(tmp_path)
    try:
        st = {m["key"]: m for m in svc.status()["modes"]}
        assert st["enhance"]["available"] and st["enhance"]["generative"]
        record, path = photo(tmp_path)
        task = svc.submit(
            record, path, "enhance", (100, 120, 260, 230), path.name, scale=2, chain="motion"
        )
        t = wait(svc, task.id)
        assert t.state == "done" and t.done == t.total, t.json()
        onnx, torch_w = svc.fake_workers
        assert (
            onnx.loaded[0].backend == "restore" and not onnx.closed
        )  # Restormer — первым, оба держатся
        assert torch_w.loaded[0].backend == "osediff" and torch_w.runtime.python == Path(
            sys.executable
        )
        assert torch_w.enhancer.prompts == [
            (R.DAPE_SIZE, R.DAPE_SIZE, 3)
        ]  # подсказка — раз на область
        assert set(torch_w.enhancer.used) == {"cat, dog, ,"} and t.prompt == "cat, dog, ,"
        with (
            Image.open(svc.result(task.id, "after")) as a,
            Image.open(svc.result(task.id, "before")) as b,
        ):
            assert a.size == (320, 220) and b.size == (160, 110)  # ×2
            after = np.asarray(a, np.float32)
        src = np.asarray(Image.open(path), np.float32)[120:230, 100:260]
        # цвет — по входу OSEDiff (AdaIN): +30 «улучшения» убран, +20 «смаза» (вход) остаётся
        assert abs(after.mean() - (src.mean() + 20)) < 4.0
        saved = svc.save(task.id, 1.0)
        assert saved["file"] == "IMG_0001_x2-enhance-1.jpg" and (
            saved["width"],
            saved["height"],
        ) == (320, 220)
        # без цепочки, ×1: процесс ONNX не поднимается, сохранение — полным кадром
        t1 = wait(svc, svc.submit(record, path, "enhance", (0, 0, 100, 100), path.name).id)
        assert t1.state == "done" and len(svc.fake_workers) == 2
        assert svc.save(t1.id, 1.0)["width"] == 512
        # пределы: увеличение и цепочка — только у улучшения; область ×2 — до 3072 / 2
        with pytest.raises(Exception, match="только у"):
            svc.submit(record, path, "motion", (0, 0, 100, 100), path.name, scale=2)
        with pytest.raises(Exception, match="перед улучшением"):
            svc.submit(record, path, "enhance", (0, 0, 100, 100), path.name, chain="enhance")
        with pytest.raises(Exception, match="увеличение"):
            svc.submit(record, path, "enhance", (0, 0, 100, 100), path.name, scale=3)
        # ×4 — итог вчетверо больше; область ужимается вокруг середины до предела / 4
        # (предел итога здесь 1024 вместо 3072 — кадр теста 512 px)
        import dataclasses

        monkeypatch.setitem(
            R.MODES, "enhance", dataclasses.replace(R.MODES["enhance"], max_out=1024)
        )
        t4 = wait(svc, svc.submit(record, path, "enhance", (0, 0, 512, 400), path.name, scale=4).id)
        assert t4.state == "done" and t4.done == t4.total, t4.json()
        assert (t4.box.x0, t4.box.y0, t4.box.x1, t4.box.y1) == (128, 72, 384, 328)
        with (
            Image.open(svc.result(t4.id, "after")) as a,
            Image.open(svc.result(t4.id, "before")) as b,
        ):
            assert a.size == (1024, 1024) and b.size == (256, 256)
        saved4 = svc.save(t4.id, 1.0)
        assert saved4["file"] == "IMG_0001_x4-enhance-1.jpg"
        assert (saved4["width"], saved4["height"]) == (1024, 1024)
    finally:
        svc.close()
    assert all(w.closed for w in svc.fake_workers)


def test_out_of_video_memory_retries_engines_one_at_a_time(tmp_path: Path) -> None:
    """Оба движка держатся загруженными; не хватило видеопамяти (OSEDiff, пока открыт процесс
    Restormer) — процессы закрываются, задача считается заново поодиночке и доходит до конца."""
    svc = make_enhance_service(tmp_path)
    try:
        record, path = photo(tmp_path)
        first = wait(svc, svc.submit(record, path, "motion", (0, 0, 100, 100), path.name).id)
        assert first.state == "done"
        onnx = svc.fake_workers[0]

        def crowded() -> bool:  # видеопамяти мало, пока жив процесс ONNX
            return any(
                not w.closed and w.loaded and w.loaded[0].backend == "restore"
                for w in svc.fake_workers
            )

        FakeEnhancer.oom_while = staticmethod(crowded)
        try:
            t = wait(
                svc,
                svc.submit(record, path, "enhance", (0, 0, 120, 120), path.name, chain="motion").id,
            )
        finally:
            FakeEnhancer.oom_while = None
        assert t.state == "done" and t.done == t.total, t.json()
        assert onnx.closed and svc._exclusive
        # и поодиночке не хватает (память держит чужой процесс) — ошибка понятная, без CUDA
        FakeEnhancer.oom_while = staticmethod(lambda: True)
        try:
            t = wait(svc, svc.submit(record, path, "enhance", (0, 0, 120, 120), path.name).id)
        finally:
            FakeEnhancer.oom_while = None
        assert t.state == "error" and "видеопамяти" in t.error and "CUDA" not in t.error, t.error
    finally:
        svc.close()


TORCH_PYTHON = Path(__file__).resolve().parents[1] / ".venv-models" / "bin" / "python"


@pytest.mark.slow
@pytest.mark.skipif(
    not (ONNX_MODELS / "osediff" / "osediff.json").is_file() or not TORCH_PYTHON.is_file(),
    reason="нет сборки OSEDiff (tools/export_osediff.py) или среды с torch (.venv-models)",
)
def test_real_osediff_through_the_torch_process(tmp_path: Path) -> None:
    """Настоящая OSEDiff в процессе среды с torch: размытая область становится резче (дисперсия
    лапласиана — к уровню резкого исходника), подсказка — теги по области, ×2 и ×4 — в 2 и 4 раза
    больше."""
    from scipy import ndimage

    from photoranker.pipeline.models import ModelRuntime
    from photoranker.server.restore import RestoreService

    sharp = real_rgb("astronaut")[:256, 128:384]
    blurred = np.stack(
        [ndimage.gaussian_filter(sharp[..., c].astype(np.float32), 1.5) for c in range(3)], -1
    )
    src = tmp_path / "soft.png"
    Image.fromarray(np.clip(blurred, 0, 255).astype(np.uint8)).save(src)
    record, _ = photo(tmp_path)
    record = type(record)(
        record.id,
        record.format,
        1,
        type(record.stored_size)(256, 256),
        record.orientation,
        record.capture,
    )
    svc = RestoreService(
        tmp_path / "restore",
        ModelRuntime(models_dir=ONNX_MODELS, device="auto"),
        torch_python=TORCH_PYTHON,
    )

    def lap(img: np.ndarray) -> float:
        return float(ndimage.laplace(img.astype(np.float32).mean(-1)).var())

    try:
        t = svc.submit(record, src, "enhance", (0, 0, 256, 256), src.name)
        deadline = time.monotonic() + 600
        while svc.get(t.id).state not in ("done", "error", "cancelled"):
            assert time.monotonic() < deadline
            time.sleep(0.2)
        t = svc.get(t.id)
        assert t.state == "done", t.json()
        assert t.prompt and t.prompt.endswith(", ,")
        with Image.open(svc.result(t.id, "after")) as a:
            after = np.asarray(a)
        assert lap(after) > 5 * lap(np.asarray(Image.open(src))), (
            lap(after),
            lap(np.asarray(Image.open(src))),
        )
        assert lap(after) > 0.5 * lap(sharp)
        for box, scale in (((64, 64, 192, 192), 2), ((96, 96, 160, 160), 4)):
            t2 = svc.submit(record, src, "enhance", box, src.name, scale=scale)
            while svc.get(t2.id).state not in ("done", "error", "cancelled"):
                time.sleep(0.2)
            assert svc.get(t2.id).state == "done", svc.get(t2.id).json()
            with Image.open(svc.result(t2.id, "after")) as a:
                assert a.size == (256, 256)  # 128 × 2 и 64 × 4
    finally:
        svc.close()


def test_release_idle_gives_the_gpu_to_analysis(tmp_path: Path) -> None:
    """Анализу не хватило видеопамяти: простаивающие процессы исправления закрываются (True),
    а идущее исправление не трогается (False); следующая задача поднимает процесс снова."""
    svc = make_enhance_service(tmp_path)
    try:
        record, path = photo(tmp_path)
        t = wait(svc, svc.submit(record, path, "enhance", (0, 0, 100, 100), path.name).id)
        assert t.state == "done"
        worker = svc.fake_workers[-1]
        t.state = "running"  # как будто идёт исправление
        assert svc.release_idle() is False and not worker.closed
        t.state = "done"
        assert svc.release_idle() is True and worker.closed
        assert svc.release_idle() is False  # закрывать уже нечего
        again = wait(svc, svc.submit(record, path, "enhance", (0, 0, 100, 100), path.name).id)
        assert again.state == "done" and not svc.fake_workers[-1].closed
    finally:
        svc.close()


def test_osediff_models_from_the_component_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Приложение на ПК (Windows): модель OSEDiff — в каталоге компонента, а не в каталоге
    моделей установки; процесс torch получает этот каталог. Без компонента — подсказка, где
    его поставить, а не про tools/ из исходников."""
    from photoranker.pipeline.models import ModelRuntime
    from photoranker.server.restore import RestoreService

    models = tmp_path / "models"
    models.mkdir()
    component = tmp_path / "components" / "osediff" / "models"
    (component / "osediff").mkdir(parents=True)
    (component / "osediff" / "osediff.json").write_text("{}")
    loaded: list[ModelRuntime] = []

    def factory(rt: ModelRuntime) -> Any:
        loaded.append(rt)
        return FakeTorchWorker(rt)

    monkeypatch.setenv("PHOTORANKER_EMBEDDED", "1")
    svc = RestoreService(
        tmp_path / "restore",
        ModelRuntime(models_dir=models, device="cpu"),
        worker_factory=factory,
        verify=False,
        torch_python=None,
    )
    try:
        assert "Компоненты" in (svc.availability(R.MODES["enhance"]) or "")
    finally:
        svc.close()
    svc = RestoreService(
        tmp_path / "restore",
        ModelRuntime(models_dir=models, device="cpu"),
        worker_factory=factory,
        verify=False,
        torch_python=Path(sys.executable),
        torch_models_dir=component,
    )
    try:
        assert svc.availability(R.MODES["enhance"]) is None
        record, path = photo(tmp_path)
        t = wait(svc, svc.submit(record, path, "enhance", (0, 0, 64, 64), path.name).id)
        assert t.state == "done", t.json()
        (torch_rt,) = [rt for rt in loaded if rt.python == Path(sys.executable)]
        assert torch_rt.models_dir == component  # модель — из каталога компонента
    finally:
        svc.close()
