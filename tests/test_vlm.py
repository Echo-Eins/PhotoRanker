"""Выбор среди равноценных моделью VLM (analysis.vlm, refine): разбор ответа, адрес только
этого компьютера, просьба к серверу, совместимому с OpenAI (подставной сервер), хранение
по составу кандидатов и показ на странице."""

import json
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any, ClassVar

import pytest

from photoranker.analysis.vlm import candidates_key, disputed, parse_answer, prompt
from photoranker.domain.photo import PhotoId, ShootId
from photoranker.refine import RefineError, VlmEndpoint, is_local, refine_shoot


def test_answer_is_parsed_and_order_completed() -> None:
    ids = ["a", "b", "c"]
    text = 'Вот ответ: {"best": 2, "order": [2, 2, 7, 1], "reason": " глаза открыты у всех "}'
    c = parse_answer(text, ids, "m")
    assert c is not None
    assert (c.best, c.order, c.model) == ("b", ("b", "a", "c"), "m")
    assert c.reason == "глаза открыты у всех"
    assert c.key == candidates_key(["c", "a", "b"])  # состав без порядка
    assert parse_answer('{"best": "3"}', ids, "m").best == "c"  # type: ignore[union-attr]
    for bad in ("нет JSON", '{"best": 4}', '{"best": 0}', '{"best": true}', "[1, 2]", "{oops}"):
        assert parse_answer(bad, ids, "m") is None, bad
    assert "3 кадров" in prompt(3) and '"best"' in prompt(3) and "лицо" not in prompt(3)
    assert "лицо главного человека крупно" in prompt(3, crops=True)
    en = prompt(3, crops=True, language="en")
    assert "3 frames" in en and "close-up" in en and "in Russian" in en


def test_face_crop_square_with_margin_inside_frame() -> None:
    """Кроп лица — квадрат с полями 0,6 размера лица с каждой стороны, не мельче 256 px, в
    пределах кадра: у края сдвигается внутрь, а не режется."""
    from photoranker.analysis.vlm import face_crop
    from photoranker.domain.geometry import Box, Size

    frame = Size(4000, 3000)
    c = face_crop(Box(1000, 1000, 1200, 1300), frame)  # 200×300: сторона 300 × 2,2 = 660
    assert (c.x1 - c.x0, c.y1 - c.y0) == (660, 660)
    assert (c.x0 + c.x1) / 2 == 1100 and (c.y0 + c.y1) / 2 == 1150
    tiny = face_crop(Box(10, 10, 50, 50), frame)  # мелкое лицо у угла: 256 px, от угла
    assert (tiny.x0, tiny.y0, tiny.x1 - tiny.x0) == (0, 0, 256)
    huge = face_crop(Box(0, 0, 3900, 2900), frame)  # больше кадра — весь кадр по меньшей стороне
    assert (huge.x1 - huge.x0, huge.y1 - huge.y0) == (3000, 3000)


def test_consensus_and_request_content() -> None:
    """Ответ принимается, если лучший совпал при обратном порядке; расхождение — «не
    определилась». В вопросе — подписанные кадры, а с лицами — и они, по одному на кадр."""
    from photoranker.analysis.vlm import consensus
    from photoranker.refine import request_content

    ids = ["a", "b", "c"]
    first = parse_answer('{"best": 3, "reason": "улыбка"}', ids, "m")
    assert first is not None and first.agreed
    same = parse_answer('{"best": 1}', list(reversed(ids)), "m")  # в обратной нумерации — c
    other = parse_answer('{"best": 2}', list(reversed(ids)), "m")
    assert consensus(first, same).agreed and consensus(first, None).agreed
    assert not consensus(first, other).agreed
    plain = request_content([b"x", b"y"], None, "ru")
    assert [p["type"] for p in plain] == ["text", "text", "image_url", "text", "image_url"]
    assert plain[1]["text"] == "Кадр 1:" and "лицо" not in str(plain[0]["text"])
    with_faces = request_content([b"x", b"y"], [b"f", b"g"], "en")
    assert [p["type"] for p in with_faces].count("image_url") == 4
    assert with_faces[3]["text"] == "Frame 1, close-up of the main person's face:"
    assert "close-up" in str(with_faces[0]["text"])


def test_only_this_computer_without_permission() -> None:
    assert is_local("http://127.0.0.1:1234/v1") and is_local("http://localhost:11434/v1")
    assert not is_local("https://api.example.com/v1") and not is_local("nonsense")
    with pytest.raises(RefineError, match="облако"):
        VlmEndpoint("https://api.example.com/v1", "m").check()
    VlmEndpoint("https://api.example.com/v1", "m", allow_remote=True).check()
    with pytest.raises(RefineError, match="модель"):
        VlmEndpoint().check()


class Stub(BaseHTTPRequestHandler):
    answers: ClassVar[list[str]] = []
    seen: ClassVar[list[dict[str, Any]]] = []

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        Stub.seen.append(body)
        text = Stub.answers.pop(0) if Stub.answers else '{"best": 1}'
        out = json.dumps({"choices": [{"message": {"content": text}}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def log_message(self, *_: object) -> None:
        pass


@pytest.fixture
def stub() -> Iterator[str]:
    server = HTTPServer(("127.0.0.1", 0), Stub)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    Stub.answers, Stub.seen = [], []
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}/v1"
    finally:
        server.shutdown()


def test_refine_asks_once_per_disputed_series_and_keeps_answers(
    stub: str, tmp_path: Path, photo_factory: Any
) -> None:
    from tests.vlm_env import analyzed_disputed

    catalog, shoot, pipeline, source = analyzed_disputed(tmp_path, photo_factory)
    groups = list(disputed(_ranking(catalog, shoot, pipeline)))
    assert len(groups) == 1 and len(groups[0][1]) == 3
    # прямой порядок: лучший — 3-й; обратный порядок (3, 2, 1): тот же кадр — 1-й
    Stub.answers = ['{"best": 3, "order": [3, 1, 2], "reason": "все смотрят в камеру"}',
                    '{"best": 1}']  # fmt: skip
    endpoint = VlmEndpoint(stub, "gemma", ttl_s=30)
    report = refine_shoot(catalog, shoot, pipeline, endpoint, source)
    assert (report.series, report.asked, report.cached, report.failed) == (1, 1, 0, 0)
    assert (report.undecided, report.requests) == (0, 2) and report.seconds > 0
    forward, backward = Stub.seen
    assert forward["model"] == "gemma" and forward["ttl"] == 30 and forward["temperature"] == 0
    parts = forward["messages"][0]["content"]
    images = [p for p in parts if p["type"] == "image_url"]
    assert len(images) == 3 and images[0]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    reversed_images = [p for p in backward["messages"][0]["content"] if p["type"] == "image_url"]
    assert reversed_images == images[::-1]  # те же кадры, в обратном порядке
    (stored,) = catalog.vlm_choices(shoot)
    assert stored.best == groups[0][1][2] and stored.reason == "все смотрят в камеру"
    assert stored.agreed
    # тот же состав, модель и версия вопроса — не спрашивается снова; force — спрашивается
    again = refine_shoot(catalog, shoot, pipeline, endpoint, source)
    assert (again.asked, again.cached) == (0, 1) and len(Stub.seen) == 2
    Stub.answers = ["не знаю"]
    forced = refine_shoot(catalog, shoot, pipeline, endpoint, source, force=True)
    assert (forced.asked, forced.failed, forced.requests) == (1, 1, 1)  # второй вопрос не нужен
    assert len(catalog.vlm_choices(shoot)) == 1
    # ответы разошлись: хранится как «не определилась», к оценке не прикладывается
    from photoranker.analysis.vlm import apply

    Stub.answers = ['{"best": 3, "reason": "улыбка"}', '{"best": 3}']  # обратный: 3-й — это 1-й
    undecided = refine_shoot(catalog, shoot, pipeline, endpoint, source, force=True)
    assert (undecided.asked, undecided.undecided) == (1, 1)
    (stored,) = catalog.vlm_choices(shoot)
    assert not stored.agreed and stored.best == groups[0][1][2]
    ranking = _ranking(catalog, shoot, pipeline)
    assert apply(ranking, catalog.vlm_choices(shoot)) == ranking
    assert refine_shoot(catalog, shoot, pipeline, endpoint, source).cached == 1  # не заново
    # без проверки обратным порядком — один вопрос, ответ принимается
    Stub.answers = ['{"best": 2, "reason": "взгляд"}']
    once = VlmEndpoint(stub, "gemma", double_check=False)
    single = refine_shoot(catalog, shoot, pipeline, once, source, force=True)
    assert (single.asked, single.requests, single.undecided) == (1, 1, 0)
    assert catalog.vlm_choices(shoot)[0].agreed


def test_unreachable_model_is_an_error(tmp_path: Path, photo_factory: Any) -> None:
    from tests.vlm_env import analyzed_disputed

    catalog, shoot, pipeline, source = analyzed_disputed(tmp_path, photo_factory)
    endpoint = VlmEndpoint("http://127.0.0.1:9/v1", "gemma", timeout_s=2)
    with pytest.raises(RefineError, match="недоступна"):
        refine_shoot(catalog, shoot, pipeline, endpoint, source)


def _ranking(catalog: Any, shoot: ShootId, pipeline: Any) -> Any:
    from photoranker.refine import current_ranking

    return current_ranking(catalog, shoot, pipeline)


_ = PhotoId


def test_choice_reorders_the_series_only_for_the_same_candidates(
    stub: str, tmp_path: Path, photo_factory: Any
) -> None:
    from photoranker.analysis.vlm import apply
    from photoranker.domain.ranking import Outcome
    from photoranker.refine import current_ranking
    from tests.vlm_env import analyzed_disputed

    catalog, shoot, pipeline, source = analyzed_disputed(tmp_path, photo_factory)
    ranking = current_ranking(catalog, shoot, pipeline)
    (series,) = ranking.items
    ids = [str(v.photo) for v in series.verdicts]
    Stub.answers = ['{"best": 3, "order": [3, 2, 1], "reason": "улыбается"}', '{"best": 1}']
    refine_shoot(catalog, shoot, pipeline, VlmEndpoint(stub, "gemma"), source)
    (applied,) = apply(ranking, catalog.vlm_choices(shoot)).items
    assert [str(v.photo) for v in applied.verdicts] == [ids[2], ids[1], ids[0]]
    best, *others = applied.verdicts
    assert (best.rank, best.outcome, best.note) == (1, Outcome.BEST, "улыбается")
    assert all(v.outcome is Outcome.EQUAL and v.note is None for v in others)
    # другой состав (правка серии) — выбор не прикладывается
    from dataclasses import replace

    smaller = replace(ranking, items=(replace(series, verdicts=series.verdicts[:2]),))
    assert apply(smaller, catalog.vlm_choices(shoot)) == smaller


def test_server_job_page_and_manifest_show_the_choice(
    stub: str, tmp_path: Path, photo_factory: Any
) -> None:
    import time

    from photoranker.server import jobs
    from tests.server_env import H, server
    from tests.vlm_env import analyzed_disputed

    catalog, shoot, display, _ = analyzed_disputed(tmp_path, photo_factory)
    path = catalog.path
    catalog.close()
    with server(tmp_path, catalog=path, display=display) as (services, client):
        assert client.get("/api/v1/env").json()["capabilities"]["vlm"] is False
    Stub.answers = ['{"best": 2, "order": [2, 1, 3], "reason": "взгляд в камеру"}', '{"best": 2}']
    with server(tmp_path, catalog=path, display=display, vlm_url=stub, vlm_model="gemma") as (
        services,
        client,
    ):
        assert client.get("/api/v1/env").json()["capabilities"]["vlm"] is True
        r = client.post(f"/api/v1/shoots/{shoot}/refine", json={}, headers=H)
        assert r.status_code == 200, r.text
        deadline = time.monotonic() + 60
        while any(
            j.state.value in ("queued", "running") for j in jobs.recent(services.db.catalog())
        ):
            assert time.monotonic() < deadline
            time.sleep(0.05)
        (job,) = [j for j in jobs.recent(services.db.catalog()) if j.kind.value == "refine"]
        assert job.state.value == "done" and job.result is not None and job.result["asked"] == 1
        assert job.result["requests"] == 2 and job.result["undecided"] == 0
        photos = client.get(f"/api/v1/shoots/{shoot}/photos").json()["photos"]
        (best,) = [p for p in photos if p["verdict"]["best"]]
        assert best["verdict"]["note"] == "взгляд в камеру" and best["path"] == "1.jpg"
        m = client.get(f"/api/v1/shoots/{shoot}/manifest").json()
        (chosen,) = [p for p in m["photos"] if p["decision"]["system"]["value"] == "best"]
        assert "выбрала модель: взгляд в камеру" in chosen["decision"]["system"]["reason"]


def test_refine_without_model_is_refused(tmp_path: Path, photo_factory: Any) -> None:
    from tests.server_env import H, server
    from tests.vlm_env import analyzed_disputed

    catalog, shoot, display, _ = analyzed_disputed(tmp_path, photo_factory)
    path = catalog.path
    catalog.close()
    with server(tmp_path, catalog=path, display=display) as (_, client):
        r = client.post(f"/api/v1/shoots/{shoot}/refine", json={}, headers=H)
        assert r.status_code == 409 and "--vlm-model" in r.json()["error"]


def test_cli_refine(
    stub: str, tmp_path: Path, photo_factory: Any, monkeypatch: Any, capsys: Any
) -> None:
    import photoranker.cli as cli
    from tests.vlm_env import analyzed_disputed

    catalog, _, display, _ = analyzed_disputed(tmp_path, photo_factory)
    path = catalog.path
    catalog.close()
    monkeypatch.setattr(cli, "default_pipeline", lambda: display)
    Stub.answers = ['{"best": 1, "reason": "все глаза открыты"}', '{"best": 3}']
    base = ["--library", str(path), "refine", "s", "--vlm-url", stub]
    assert cli.main([*base, "--vlm-model", "gemma"]) == 0
    out = capsys.readouterr().out
    assert "спорных серий 1, спрошено 1" in out and "0.jpg из 3: все глаза открыты" in out
    assert "с на серию" in out
    assert cli.main(base) == 1 and "модель" in capsys.readouterr().err


def test_trace_shows_doubt_question_and_check(
    stub: str, tmp_path: Path, photo_factory: Any
) -> None:
    """Журнал решений (docs/SERVER.md, раздел 11): судья сомневается в серии и сам не решает,
    консультанта спрашивают дважды (прямой и обратный порядок), ход — словами по шагам;
    в панели кадра и в хронике съёмки виден исполнитель каждого шага."""
    from photoranker.server.trace import journal, photo_trace
    from tests.vlm_env import analyzed_disputed

    catalog, shoot_id, display, source = analyzed_disputed(tmp_path, photo_factory)
    shoot = catalog.shoot_by_id(shoot_id)
    assert shoot is not None
    ((_, ids),) = list(disputed(_ranking(catalog, shoot_id, display)))
    best = str(ids[2])

    def steps(vlm_model: str | None) -> dict[str, dict[str, Any]]:
        t = photo_trace(catalog, display, shoot, best, names={}, vlm_model=vlm_model)
        return {s["stage"]: s for s in t["steps"]}

    before = steps(None)
    assert before["doubt"]["actor"] == "Судья" and "сомневаюсь" in before["doubt"]["summary"]
    assert before["consultant"]["status"] == "skipped"
    assert steps("gemma")["consultant"]["status"] == "waiting"

    said: list[str] = []
    Stub.answers = ['{"best": 3, "reason": "все смотрят в камеру"}', '{"best": 1}']
    refine_shoot(catalog, shoot_id, display, VlmEndpoint(stub, "gemma"), source, say=said.append)
    assert any("вопрос модели: 3 кадров" in m for m in said)
    assert any("проверка — те же кадры в обратном порядке" in m for m in said)
    assert said[-1].startswith("консультант, серия №1") and "проверка совпала" in said[-1]
    (choice,) = catalog.vlm_choices(shoot_id)
    assert choice.agreed and choice.check == choice.best == ids[2]

    after = steps("gemma")
    assert after["consultant"]["status"] == "ok" and after["consultant"]["kind"] == "consultant"
    assert "все смотрят в камеру" in after["consultant"]["summary"]
    assert after["human"]["status"] == "waiting" and after["human"]["kind"] == "human"
    j = journal(catalog, display, shoot, names={})
    s = j["summary"]
    assert (s["disputed"], s["consulted"], s["accepted"]) == (1, 1, 1)
    kinds = {e["kind"] for e in j["entries"]}
    assert {"judge", "consultant"} <= kinds
    assert [e["at"] for e in j["entries"]] == sorted(e["at"] for e in j["entries"])
