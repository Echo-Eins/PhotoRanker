"""Выбор среди равноценных моделью «зрение + язык» (VLM): только серии, где у лучшего есть
равноценные (Outcome.EQUAL — различия видны лишь при 100 %), один вызов на серию.

Приборы здесь уже ничего не различают: резкость и экспозиция у кандидатов одинаковы на
экране. Решают момент и выражение — открытые глаза у всех, взгляд, естественная улыбка,
поза, жест, — то, по чему выбирают люди (LABELING, оценка «слабый»). Модель видит
кандидатов уменьшенными (MAX_SIDE) и отвечает JSON: лучший, порядок, короткая причина.

Модель — локальная, через API, совместимый с OpenAI (LM Studio, llama.cpp, Ollama): на
снимках люди, и облачный адрес — только явным разрешением (vlm.client). Ответ хранится по
составу кандидатов (candidates_key): правка серии меняет состав, и прежний выбор к ней не
прикладывается.
"""

import json
import re
from collections.abc import Iterator, Sequence
from dataclasses import replace

from photoranker.domain.photo import PhotoId
from photoranker.domain.ranking import Outcome, ShootRanking, VlmChoice, candidates_key

PROMPT_VERSION = 1
MAX_CANDIDATES = 8  # больше — лучшие по баллу системы: модели тяжело держать много кадров
MAX_SIDE = 768  # длинная сторона кадра для модели, пиксели

PROMPT = """Перед тобой {n} кадров одной серии — один и тот же момент съёмки, снятый подряд.
Технически они равноценны: резкость и экспозиция на экране одинаковы. Выбери кадр, который
фотограф оставил бы, если можно оставить только один. Важнее всего момент: глаза открыты у
всех, никто не моргает и не щурится, взгляд и выражение естественные, удачные поза и жест,
никто не отвернулся и не загорожен, нет случайных людей и предметов на переднем плане;
затем — композиция. Если кадры совсем неотличимы — выбери любой и так и напиши.

Ответь только JSON, без пояснений вокруг:
{{"best": номер кадра, "order": [номера всех кадров от лучшего к худшему], "reason": "почему
лучший — коротко, по-русски, до 15 слов"}}"""


def prompt(n: int) -> str:
    return PROMPT.format(n=n)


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
    есть (последний по времени), кандидаты встают в порядке модели, у её лучшего — исход
    «лучший» и её причина (PhotoVerdict.note), остальные кандидаты — равноценные. Так
    страница, манифест и «Отобрать лучшие» видят одно и то же; сама оценка в каталоге
    остаётся выводом системы."""
    if not choices:
        return ranking
    latest = {c.key: c for c in choices}
    groups = dict(disputed(ranking))
    items = []
    for s in ranking.items:
        group = groups.get(s.series)
        c = None if group is None else latest.get(candidates_key([str(p) for p in group]))
        if c is None:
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


__all__ = ["MAX_CANDIDATES", "MAX_SIDE", "PROMPT_VERSION", "VlmChoice", "candidates_key"]
