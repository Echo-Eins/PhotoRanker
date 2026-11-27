"""Уточнение спорных серий моделью VLM (analysis.vlm): кандидаты — лучший и равноценные ему
по нынешней оценке съёмки, кадры — уменьшенными, к ним — лицо главного человека крупно,
ответ — в каталог (таблица vlm_choices).

Модель — сервер, совместимый с OpenAI (`POST {url}/chat/completions`): LM Studio,
llama.cpp, Ollama. Адрес вне этого компьютера — только с allow_remote: на снимках люди, а
облако по умолчанию выключено (ROADMAP, раздел 7). Модель не должна вытеснять ничего из
видеопамяти и сама не должна уходить в оперативную (min_free_vram); после работы LM Studio
выгружает её сам через ttl_s простоя.

Вопрос задаётся дважды — в прямом и в обратном порядке кадров (double_check): модели тянет
к первому или последнему кадру, и выбор принимается, только если лучший совпал
(analysis.vlm.consensus); иначе ответ хранится как «не определилась» и к оценке не
прикладывается. Время на серию — в отчёте (RefineReport.seconds): столько стоит вопрос
модели без очереди заданий.

Ход (say) и ошибки — по-русски: уточнение идёт заданием, без языка запроса; на язык страницы
их переводит выдача (`i18n.stored`, шаблоны en.STORED).
"""

import base64
import io
import ipaddress
import json
import logging
import socket
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

from PIL import Image

from photoranker.analysis.vlm import (
    CROP_SIDE,
    LABELS,
    MAX_SIDE,
    PROMPT_VERSION,
    Language,
    VlmChoice,
    candidates_key,
    consensus,
    disputed,
    face_crop,
    parse_answer,
    prompt,
)
from photoranker.domain.geometry import Box
from photoranker.domain.photo import PhotoId, PhotoRecord, ShootId
from photoranker.domain.ranking import ShootRanking
from photoranker.domain.subjects import Subjects
from photoranker.i18n import tr
from photoranker.imaging.decode import RGB8, load_working
from photoranker.pipeline import scheduler
from photoranker.pipeline.pipeline import Pipeline
from photoranker.pipeline.roles import RANKING, SUBJECTS
from photoranker.storage.catalog import Catalog, photo_scope, shoot_scope
from photoranker.storage.codec import decode

log = logging.getLogger(__name__)

DEFAULT_URL = "http://127.0.0.1:1234/v1"  # LM Studio
GiB = 1 << 30
CROP_SOURCE_SIDE = 2048  # кадр, из которого режется лицо: крупнее рабочей копии моделей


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
    language: Language = "ru"  # язык вопроса; причина — всегда по-русски
    crops: bool = True  # к кадрам — лицо главного человека крупно (где оно есть у всех)
    double_check: bool = True  # тот же вопрос в обратном порядке кадров; расхождение — ничья

    def check(self) -> None:
        if not self.model:
            raise RefineError(tr("не задана модель VLM (--vlm-model)"))
        if not self.allow_remote and not is_local(self.url):
            raise RefineError(
                tr(
                    "адрес модели {url} — не этот компьютер; на снимках люди, поэтому облако —"
                    " только явным разрешением (--vlm-allow-remote)",
                    url=self.url,
                )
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


def _jpeg(rgb: RGB8, max_side: int) -> bytes:
    image = Image.fromarray(rgb)
    image.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    image.save(buf, "JPEG", quality=85)
    return buf.getvalue()


def jpeg_for_model(path: Path, record: PhotoRecord) -> bytes:
    """Кадр целиком, длинная сторона MAX_SIDE."""
    return _jpeg(load_working(path, record.orientation, record.stored_size, MAX_SIDE), MAX_SIDE)


def face_for_model(path: Path, record: PhotoRecord, face: Box) -> bytes:
    """Лицо главного человека крупно: кроп (analysis.vlm.face_crop) из кадра до
    CROP_SOURCE_SIDE, длинная сторона CROP_SIDE. Рамка лица — в каноническом кадре."""
    rgb = load_working(path, record.orientation, record.stored_size, CROP_SOURCE_SIDE)
    scale = rgb.shape[1] / record.size.width
    box = face_crop(face, record.size)
    x0, y0 = int(box.x0 * scale), int(box.y0 * scale)
    x1, y1 = max(x0 + 1, int(box.x1 * scale)), max(y0 + 1, int(box.y1 * scale))
    return _jpeg(rgb[y0:y1, x0:x1], CROP_SIDE)


def request_content(
    frames: Sequence[bytes], crops: Sequence[bytes] | None, language: Language
) -> list[dict[str, object]]:
    """Содержимое вопроса: текст, затем подписанные кадры (и лица, если есть)."""
    content: list[dict[str, object]] = [
        {"type": "text", "text": prompt(len(frames), crops=crops is not None, language=language)}
    ]
    frame_label, crop_label = LABELS[language]

    def image(data: bytes) -> dict[str, object]:
        url = "data:image/jpeg;base64," + base64.b64encode(data).decode("ascii")
        return {"type": "image_url", "image_url": {"url": url}}

    for i, data in enumerate(frames, start=1):
        content.append({"type": "text", "text": frame_label.format(i=i)})
        content.append(image(data))
        if crops is not None:
            content.append({"type": "text", "text": crop_label.format(i=i)})
            content.append(image(crops[i - 1]))
    return content


def ask(endpoint: VlmEndpoint, frames: Sequence[bytes], crops: Sequence[bytes] | None) -> str:
    """Одна просьба: подписанные кадры (и лица) и вопрос; ответ модели текстом."""
    body = {
        "model": endpoint.model,
        "messages": [
            {"role": "user", "content": request_content(frames, crops, endpoint.language)}
        ],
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
        raise RefineError(
            tr("модель VLM недоступна ({url}): {error}", url=endpoint.url, error=e)
        ) from e
    try:
        return str(answer["choices"][0]["message"]["content"])
    except (KeyError, IndexError, TypeError) as e:
        raise RefineError(
            tr("неожиданный ответ сервера модели: {answer}", answer=str(answer)[:200])
        ) from e


def ask_series(
    endpoint: VlmEndpoint,
    ids: Sequence[str],
    frames: Sequence[bytes],
    crops: Sequence[bytes] | None,
    say: Callable[[str], None] | None = None,
) -> tuple[VlmChoice | None, int]:
    """Выбор модели для одной серии и число вопросов: в прямом порядке, а при double_check —
    и в обратном (ответ разбирается в обратной нумерации); None — ответ не разобрать. say —
    что сейчас происходит, словами (ход задания на странице, журнал решений)."""
    if say is not None:
        say(
            tr("вопрос модели: {n} кадров по порядку, лица крупно", n=len(ids))
            if crops
            else tr("вопрос модели: {n} кадров по порядку", n=len(ids))
        )
    first = parse_answer(ask(endpoint, frames, crops), ids, endpoint.model)
    if first is None or not endpoint.double_check:
        return (None if first is None else consensus(first, None)), 1
    if say is not None:
        say(
            tr(
                "ответ: кадр {n}; проверка — те же кадры в обратном порядке",
                n=ids.index(first.best) + 1,
            )
        )
    reversed_crops = None if crops is None else list(reversed(crops))
    text = ask(endpoint, list(reversed(frames)), reversed_crops)
    second = parse_answer(text, list(reversed(ids)), endpoint.model)
    if second is None:
        return None, 2
    return consensus(first, second), 2


def current_ranking(catalog: Catalog, shoot: ShootId, pipeline: Pipeline) -> ShootRanking:
    a = catalog.artifact(shoot_scope(shoot), RANKING.name, pipeline.fingerprint(RANKING))
    if a is None or a.status != "ok" or a.payload is None:
        raise RefineError(tr("оценки съёмки нет: сначала анализ"))
    return decode(ShootRanking, a.payload)


def main_faces(catalog: Catalog, pipeline: Pipeline, ranking: ShootRanking) -> dict[PhotoId, Box]:
    """Рамка лица главного объекта серии в каждом кадре, где он человек с лицом."""
    out: dict[PhotoId, Box] = {}
    fingerprint = pipeline.fingerprint(SUBJECTS)
    for s in ranking.items:
        for v in s.verdicts:
            if v.main_subject is None:
                continue
            a = catalog.artifact(photo_scope(v.photo), SUBJECTS.name, fingerprint)
            if a is None or a.payload is None:
                continue
            for subject in decode(Subjects, a.payload).items:
                if subject.index == v.main_subject and subject.face is not None:
                    out[v.photo] = subject.face.box
    return out


@dataclass
class RefineReport:
    series: int = 0  # спорных серий
    asked: int = 0  # серий, о которых спрашивали
    cached: int = 0  # ответ того же состава, модели и версии вопроса уже был
    failed: int = 0  # ответ не разобрать
    undecided: int = 0  # ответы в прямом и обратном порядке разошлись
    requests: int = 0  # вопросов модели всего
    seconds: float = 0.0  # время вопросов (с кадрами и лицами), без очереди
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
    say: Callable[[str], None] | None = None,
) -> RefineReport:
    """Спросить модель о каждой спорной серии съёмки, ответы — в каталог. force — спросить и
    там, где ответ этой модели на тот же состав уже есть. Лица крупно — только в сериях, где
    главный человек с лицом есть в каждом кадре: иначе кадры были бы подписаны по-разному.
    say — ход словами по каждой серии: вопрос, ответ, проверка, итог (журнал решений)."""
    endpoint.check()
    ranking = current_ranking(catalog, shoot, pipeline)
    groups = list(disputed(ranking))
    if groups and endpoint.min_free_vram is not None and is_local(endpoint.url):
        # модель целиком в видеопамяти: занятая чужой задачей карта — не время
        free = scheduler.detect_hardware("gpu").vram_free
        if free is not None and free < endpoint.min_free_vram * GiB:
            raise RefineError(
                tr(
                    "видеопамяти свободно {free} ГБ, модели нужно {need}: видеокарта занята —"
                    " уточнить позже",
                    free=f"{free / GiB:.1f}",
                    need=f"{endpoint.min_free_vram:g}",
                )
            )
    faces = main_faces(catalog, pipeline, ranking) if endpoint.crops else {}
    report = RefineReport(series=len(groups))
    known = {(c.key, c.model, c.prompt_version) for c in catalog.vlm_choices(shoot)}
    for k, (series, candidates) in enumerate(groups):
        if check is not None:
            check()
        if progress is not None:
            progress(k, len(groups))
        ids = [str(p) for p in candidates]
        label = tr("консультант, серия №{n} ({k} равноценных)", n=series + 1, k=len(ids))

        def tell(text: str, label: str = label) -> None:
            if say is not None:
                say(f"{label}: {text}")

        if not force and (candidates_key(ids), endpoint.model, PROMPT_VERSION) in known:
            report.cached += 1
            tell(tr("ответ уже есть — не спрашиваю снова"))
            continue
        started = time.perf_counter()
        sources = [source(p) for p in candidates]
        frames = [jpeg_for_model(path, record) for record, path in sources]
        crops = None
        if all(p in faces for p in candidates):
            crops = [
                face_for_model(path, record, faces[p])
                for p, (record, path) in zip(candidates, sources, strict=True)
            ]
        report.asked += 1
        choice, requests = ask_series(endpoint, ids, frames, crops, tell)
        report.requests += requests
        elapsed = time.perf_counter() - started
        report.seconds += elapsed
        log.debug("серия %d: %d кадров, %d вопросов, %.1f с", series, len(ids), requests, elapsed)
        if choice is None:
            report.failed += 1
            tell(tr("ответ не разобрать — решает человек"))
            continue
        best = ids.index(choice.best) + 1
        if choice.agreed:
            tell(
                tr(
                    "лучший — кадр {n}: «{reason}»; проверка совпала, принято",
                    n=best,
                    reason=choice.reason,
                )
            )
        else:
            report.undecided += 1
            tell(
                tr(
                    "кадр {n}, а при обратном порядке — другой: не определилась, решает человек",
                    n=best,
                )
            )
        catalog.put_vlm_choice(shoot, choice)
        report.choices.append(choice)
    if progress is not None:
        progress(len(groups), len(groups))
    return report


__all__ = [
    "DEFAULT_URL",
    "RefineError",
    "RefineReport",
    "VlmEndpoint",
    "ask",
    "current_ranking",
    "face_for_model",
    "is_local",
    "jpeg_for_model",
    "refine_shoot",
    "request_content",
]
