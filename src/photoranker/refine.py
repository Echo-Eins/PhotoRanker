"""Уточнение спорных серий моделью VLM (analysis.vlm): кандидаты — лучший и равноценные ему
по нынешней оценке съёмки, кадры — уменьшенными, ответ — в каталог (таблица vlm_choices).

Модель — сервер, совместимый с OpenAI (`POST {url}/chat/completions`): LM Studio,
llama.cpp, Ollama. Адрес вне этого компьютера — только с allow_remote: на снимках люди, а
облако по умолчанию выключено (ROADMAP, раздел 7). Модель не должна вытеснять ничего из
видеопамяти и сама не должна уходить в оперативную (min_free_vram); после работы LM Studio
выгружает её сам через ttl_s простоя.
"""

import base64
import io
import ipaddress
import json
import socket
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

from PIL import Image

from photoranker.analysis.vlm import (
    MAX_SIDE,
    VlmChoice,
    candidates_key,
    disputed,
    parse_answer,
    prompt,
)
from photoranker.domain.photo import PhotoId, PhotoRecord, ShootId
from photoranker.domain.ranking import ShootRanking
from photoranker.imaging.decode import load_working
from photoranker.pipeline import scheduler
from photoranker.pipeline.pipeline import Pipeline
from photoranker.pipeline.roles import RANKING
from photoranker.storage.catalog import Catalog, shoot_scope
from photoranker.storage.codec import decode

DEFAULT_URL = "http://127.0.0.1:1234/v1"  # LM Studio
GiB = 1 << 30


class RefineError(RuntimeError):
    """Уточнение не запустить: нет оценки, модель недоступна, адрес не разрешён."""


@dataclass(frozen=True)
class VlmEndpoint:
    url: str = DEFAULT_URL
    model: str = ""
    allow_remote: bool = False
    timeout_s: float = 600.0  # первая просьба ждёт и загрузку модели
    ttl_s: int = 120  # LM Studio: выгрузить модель через столько секунд простоя
    min_free_vram: float | None = None  # ГБ свободной видеопамяти до загрузки; None — не мерить

    def check(self) -> None:
        if not self.model:
            raise RefineError("не задана модель VLM (--vlm-model)")
        if not self.allow_remote and not is_local(self.url):
            raise RefineError(
                f"адрес модели {self.url} — не этот компьютер; на снимках люди, поэтому "
                "облако — только явным разрешением (--vlm-allow-remote)"
            )


def is_local(url: str) -> bool:
    """Адрес — этот компьютер (петля): имя разрешается, и все его адреса — loopback."""
    host = urlsplit(url).hostname
    if not host:
        return False
    if host == "localhost":
        return True
    try:
        infos = socket.getaddrinfo(host, None)
    except OSError:
        return False
    return bool(infos) and all(ipaddress.ip_address(i[4][0]).is_loopback for i in infos)


def jpeg_for_model(path: Path, record: PhotoRecord) -> bytes:
    rgb = load_working(path, record.orientation, record.stored_size, MAX_SIDE)
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, "JPEG", quality=85)
    return buf.getvalue()


def ask(endpoint: VlmEndpoint, images: Sequence[bytes]) -> str:
    """Одна просьба: подписанные кадры и вопрос; ответ модели текстом."""
    content: list[dict[str, object]] = [{"type": "text", "text": prompt(len(images))}]
    for i, data in enumerate(images, start=1):
        content.append({"type": "text", "text": f"Кадр {i}:"})
        url = "data:image/jpeg;base64," + base64.b64encode(data).decode("ascii")
        content.append({"type": "image_url", "image_url": {"url": url}})
    body = {
        "model": endpoint.model,
        "messages": [{"role": "user", "content": content}],
        "temperature": 0,
        "max_tokens": 400,
        "ttl": endpoint.ttl_s,
    }
    request = urllib.request.Request(
        endpoint.url.rstrip("/") + "/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=endpoint.timeout_s) as r:
            answer = json.loads(r.read())
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        raise RefineError(f"модель VLM недоступна ({endpoint.url}): {e}") from e
    try:
        return str(answer["choices"][0]["message"]["content"])
    except (KeyError, IndexError, TypeError) as e:
        raise RefineError(f"неожиданный ответ сервера модели: {str(answer)[:200]}") from e


def current_ranking(catalog: Catalog, shoot: ShootId, pipeline: Pipeline) -> ShootRanking:
    a = catalog.artifact(shoot_scope(shoot), RANKING.name, pipeline.fingerprint(RANKING))
    if a is None or a.status != "ok" or a.payload is None:
        raise RefineError("оценки съёмки нет: сначала анализ")
    return decode(ShootRanking, a.payload)


@dataclass
class RefineReport:
    series: int = 0  # спорных серий
    asked: int = 0
    cached: int = 0  # ответ того же состава и модели уже был
    failed: int = 0  # ответ не разобрать
    choices: list[VlmChoice] = field(default_factory=list)


def refine_shoot(
    catalog: Catalog,
    shoot: ShootId,
    pipeline: Pipeline,
    endpoint: VlmEndpoint,
    source: Callable[[PhotoId], tuple[PhotoRecord, Path]],
    *,
    force: bool = False,
    progress: Callable[[int, int], None] | None = None,
    check: Callable[[], None] | None = None,
) -> RefineReport:
    """Спросить модель о каждой спорной серии съёмки, ответы — в каталог. force — спросить и
    там, где ответ этой модели на тот же состав уже есть."""
    endpoint.check()
    groups = list(disputed(current_ranking(catalog, shoot, pipeline)))
    if groups and endpoint.min_free_vram is not None and is_local(endpoint.url):
        # модель целиком в видеопамяти: занятая чужой задачей карта — не время
        free = scheduler.detect_hardware("gpu").vram_free
        if free is not None and free < endpoint.min_free_vram * GiB:
            raise RefineError(
                f"видеопамяти свободно {free / GiB:.1f} ГБ, модели нужно "
                f"{endpoint.min_free_vram:g}: видеокарта занята — уточнить позже"
            )
    report = RefineReport(series=len(groups))
    known = {(c.key, c.model) for c in catalog.vlm_choices(shoot)}
    for k, (_, candidates) in enumerate(groups):
        if check is not None:
            check()
        if progress is not None:
            progress(k, len(groups))
        ids = [str(p) for p in candidates]
        if not force and (candidates_key(ids), endpoint.model) in known:
            report.cached += 1
            continue
        images = [jpeg_for_model(path, record) for record, path in map(source, candidates)]
        report.asked += 1
        choice = parse_answer(ask(endpoint, images), ids, endpoint.model)
        if choice is None:
            report.failed += 1
            continue
        catalog.put_vlm_choice(shoot, choice)
        report.choices.append(choice)
    if progress is not None:
        progress(len(groups), len(groups))
    return report
