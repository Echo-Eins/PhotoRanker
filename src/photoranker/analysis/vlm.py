"""Выбор среди равноценных моделью «зрение + язык» (VLM): только серии, где у лучшего есть
равноценные (Outcome.EQUAL — различия видны лишь при 100 %), один вопрос на серию.

Приборы здесь уже ничего не различают: резкость и экспозиция у кандидатов одинаковы на
экране. Решают момент и выражение — открытые глаза у всех, взгляд, естественная улыбка,
поза, жест, — то, по чему выбирают люди (LABELING, оценка «слабый»). Модель видит
кандидатов уменьшенными (MAX_SIDE) и — где у серии есть главный человек с лицом — его лицо
крупно из полного кадра (face_crop, CROP_SIDE): на кадре в 768 px глаза группы — несколько
пикселей, а судить просят именно о них. Ответ — JSON: лучший, порядок, короткая причина.

Проверка обратным порядком (refine, consensus): модели тянет к первому или последнему
кадру, поэтому тот же вопрос задаётся дважды — в прямом и в обратном порядке кадров, —
и выбор принимается, только если лучший совпал; иначе ответ хранится как «не определилась»
(VlmChoice.agreed) и к оценке не прикладывается.

Модель — локальная, через API, совместимый с OpenAI (LM Studio, llama.cpp, Ollama): на
снимках люди, и облачный адрес — только явным разрешением (vlm.client). Ответ хранится по
составу кандидатов (candidates_key): правка серии меняет состав, и прежний выбор к ней не
прикладывается.
"""

import json
import re
from collections.abc import Iterator, Sequence
from dataclasses import replace
from typing import Literal

from photoranker.domain.geometry import Box, Size
from photoranker.domain.photo import PhotoId
from photoranker.domain.ranking import Outcome, ShootRanking, VlmChoice, candidates_key

# 1 — кадры целиком, вопрос по-русски; 2 — и лицо главного крупно, вопрос по-русски или
# по-английски (причина — всегда по-русски). Ответ прежней версии на тот же состав
# спрашивается заново.
PROMPT_VERSION = 2
MAX_CANDIDATES = 8  # больше — лучшие по баллу системы: модели тяжело держать много кадров
MAX_SIDE = 768  # длинная сторона кадра для модели, пиксели
CROP_SIDE = 512  # длинная сторона кропа лица главного человека, пиксели
CROP_MARGIN = 0.6  # поля вокруг рамки лица, в долях большей её стороны: причёска, плечи, жест
CROP_MIN = 256  # кроп не мельче этого в пикселях кадра: у мелкого лица — больше окружения

type Language = Literal["ru", "en"]

PROMPT_RU = """Перед тобой {n} кадров одной серии — один и тот же момент съёмки, снятый подряд.
Технически они равноценны: резкость и экспозиция на экране одинаковы.{crops} Выбери кадр,
который фотограф оставил бы, если можно оставить только один. Важнее всего момент: глаза
открыты у всех, никто не моргает и не щурится, взгляд и выражение естественные, удачные поза
и жест, никто не отвернулся и не загорожен, нет случайных людей и предметов на переднем
плане; затем — композиция. Если кадры совсем неотличимы — выбери любой и так и напиши.

Ответь только JSON, без пояснений вокруг:
{{"best": номер кадра, "order": [номера всех кадров от лучшего к худшему], "reason": "почему
лучший — коротко, по-русски, до 15 слов"}}"""
CROPS_RU = (
    " К каждому кадру приложено лицо главного человека крупно: по нему суди о глазах и выражении."
)

PROMPT_EN = """You are shown {n} frames of one burst: the same moment, shot in a row.
Technically they are equivalent: sharpness and exposure look the same on screen.{crops} Pick
the frame a photographer would keep if only one could stay. The moment matters most: everyone's
eyes open, nobody blinking or squinting, natural gaze and expression, a good pose and gesture,
nobody turned away or blocked, no stray people or objects in the foreground; then composition.
If the frames are indistinguishable, pick any and say so.

Reply with JSON only, no text around it:
{{"best": frame number, "order": [all frame numbers from best to worst], "reason": "why it is
the best — briefly, in Russian, up to 15 words"}}"""
CROPS_EN = (
    " Each frame comes with a close-up of the main person's face: judge eyes and expression by it."
)

LABELS = {
    "ru": ("Кадр {i}:", "Кадр {i}, лицо главного человека крупно:"),
    "en": ("Frame {i}:", "Frame {i}, close-up of the main person's face:"),
}


def prompt(n: int, *, crops: bool = False, language: Language = "ru") -> str:
    if language == "en":
        return PROMPT_EN.format(n=n, crops=CROPS_EN if crops else "")
    return PROMPT_RU.format(n=n, crops=CROPS_RU if crops else "")


def face_crop(face: Box, frame: Size, margin: float = CROP_MARGIN, least: float = CROP_MIN) -> Box:
    """Рамка кропа лица для модели: квадрат вокруг лица с полями margin с каждой стороны, не
    мельче least (мелкое лицо — больше окружения: плечи, жест), в пределах кадра (у края
    квадрат сдвигается внутрь, а не режется)."""
    side = max(face.x1 - face.x0, face.y1 - face.y0) * (1 + 2 * margin)
    side = min(max(side, least), frame.width, frame.height)
    cx, cy = (face.x0 + face.x1) / 2, (face.y0 + face.y1) / 2
    x0 = min(max(cx - side / 2, 0.0), frame.width - side)
    y0 = min(max(cy - side / 2, 0.0), frame.height - side)
    return Box(x0, y0, x0 + side, y0 + side)


_JSON = re.compile(r"\{.*\}", re.DOTALL)


def parse_answer(text: str, candidates: Sequence[str], model: str) -> VlmChoice | None:
    """Ответ модели → выбор; None — ответ не разобрать или номер вне кадров. Порядок
    достраивается: пропущенные кадры — в конец по их номеру, повторы и чужие номера — прочь."""
    found = _JSON.search(text)
    if found is None:
        return None
    try:
        data = json.loads(found.group(0))
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict):
        return None
    n = len(candidates)

    def index(value: object) -> int | None:
        if isinstance(value, bool):
            return None
        if isinstance(value, int | float) and float(value).is_integer() and 1 <= value <= n:
            return int(value) - 1
        if isinstance(value, str) and value.strip().isdigit():
            return index(int(value.strip()))
        return None

    best = index(data.get("best"))
    if best is None:
        return None
    order: list[int] = [best]
    raw = data.get("order")
    for v in raw if isinstance(raw, list) else []:
        i = index(v)
        if i is not None and i not in order:
            order.append(i)
    order += [i for i in range(n) if i not in order]
    reason = data.get("reason")
    return VlmChoice(
        tuple(candidates),
        candidates[best],
        tuple(candidates[i] for i in order),
        reason.strip()[:300] if isinstance(reason, str) else "",
        model,
        PROMPT_VERSION,
    )


def consensus(first: VlmChoice, second: VlmChoice | None) -> VlmChoice:
    """Ответ в прямом порядке кадров с отметкой, совпал ли его лучший с ответом в обратном
    порядке (agreed). second None — проверки не было: ответ принимается как есть."""
    return replace(
        first,
        agreed=second is None or second.best == first.best,
        check=None if second is None else second.best,
    )


def disputed(ranking: ShootRanking) -> Iterator[tuple[int, list[PhotoId]]]:
    """Спорные серии: лучший и равноценные ему (не брак), по месту; больше MAX_CANDIDATES —
    лучшие по баллу системы."""
    for s in ranking.items:
        top = [
            v.photo
            for v in s.verdicts
            if v.analyzed and not v.rejected and v.outcome in (Outcome.BEST, Outcome.EQUAL)
        ]
        if len(top) >= 2:
            yield s.series, top[:MAX_CANDIDATES]


def apply(ranking: ShootRanking, choices: Sequence[VlmChoice]) -> ShootRanking:
    """Выбор модели — в оценку съёмки: в спорной серии, на состав кандидатов которой ответ
    есть (последний по времени) и модель определилась (agreed), кандидаты встают в порядке
    модели, у её лучшего — исход «лучший» и её причина (PhotoVerdict.note), остальные
    кандидаты — равноценные. Так страница, манифест и «Отобрать лучшие» видят одно и то же;
    сама оценка в каталоге остаётся выводом системы."""
    if not choices:
        return ranking
    latest = {c.key: c for c in choices}
    groups = dict(disputed(ranking))
    items = []
    for s in ranking.items:
        group = groups.get(s.series)
        c = None if group is None else latest.get(candidates_key([str(p) for p in group]))
        if c is None or not c.agreed:
            items.append(s)
            continue
        by_id = {str(v.photo): v for v in s.verdicts}
        chosen = set(c.order)
        rest = [v for v in s.verdicts if str(v.photo) not in chosen]
        ordered = [by_id[p] for p in c.order] + rest
        verdicts = []
        for rank, v in enumerate(ordered, start=1):
            if str(v.photo) == c.best:
                v = replace(v, rank=rank, outcome=Outcome.BEST, note=c.reason or "выбор модели")
            elif str(v.photo) in chosen:
                v = replace(v, rank=rank, outcome=Outcome.EQUAL, note=None)
            else:
                v = replace(v, rank=rank)
            verdicts.append(v)
        items.append(replace(s, verdicts=tuple(verdicts)))
    return replace(ranking, items=tuple(items))


__all__ = [
    "CROP_SIDE",
    "LABELS",
    "MAX_CANDIDATES",
    "MAX_SIDE",
    "PROMPT_VERSION",
    "Language",
    "VlmChoice",
    "candidates_key",
    "consensus",
    "face_crop",
    "prompt",
]
