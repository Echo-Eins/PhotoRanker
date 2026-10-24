"""Серии похожих кадров: правила разметки (docs/LABELING.md, раздел 4) в виде алгоритма.

Серия — непрерывный отрезок по времени, из которого при отборе оставят один кадр:
- поток каждой камеры режется отдельно (двое снимают один момент с разных точек — разные
  серии; кадры двух камер, перемешанные по времени, не рвут друг другу серии);
- новая серия — где сменилась ориентация кадра (правило 4), где кадр не похож на
  последние кадры текущей серии (сменился сюжет, план, место), где заметно сменилась
  крупность людей (правило 3) или состав группы (правило 2);
- «похож» — сходство эмбеддингов не ниже порога потока камеры (stream_threshold: под
  съёмку — у телефона серийные кадры почти одинаковы, и порог выше). Эмбеддинг — патчи
  DINOv2 по сетке 3×3 (stages/embedding.py): сходство чувствительно к компоновке,
  крупности и ракурсу, а не только к смыслу кадра — так ближе к правилам 2 и 3;
- сравнение с несколькими последними кадрами серии, а не только с соседним: если один
  кадр серии ушёл в сторону (сработала чужая вспышка, кто-то заслонил часть кадра),
  следующий всё равно сравнивается с прежними и остаётся в серии. Кадр же совсем другого
  сюжета — граница: вернулись к сюжету после него — новая серия (правило 1);
- крупность и состав — по людям, сопоставленным между кадрами (analysis.people): кадр
  сравнивается с последним кадром серии, где есть лица. Крупность — по членам группы
  (прохожие вдали плана не меняют) и, где тела видны целиком, сверяется с телами: рамку
  лица меняет и поворот головы (people.shot_scale). Смена состава, которая через
  кадр-другой откатывается к прежнему (прохожий за группой, детектор на кадр потерял
  человека), серию не рвёт: решение смотрит на несколько кадров вперёд. Крупность — во сколько раз
  выросли или уменьшились лица тех же людей; состав — не потерялся ли член группы (лицо
  видно, целиком в кадре, сравнимо с крупнейшим). Этого сходство кадров не видит: тот же
  человек крупнее или мельче, без соседа по краю — для эмбеддинга почти тот же кадр.
  Простой подсчёт людей не годится: прохожие, затылки и край толпы появляются и
  пропадают внутри серий (замер 2026-10-08);
- пауза между кадрами в решение не входит: порог, мягче для очередей, на разметке ничего
  не дал (замер 2026-10-07, tools/series_bench.py); время задаёт только порядок, кадры
  без времени съёмки идут в конце потока своей камеры.

Пороги — по разметке bench/series (две съёмки, один разметчик): см. SeriesParams.
"""

import math
import statistics
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import pairwise
from typing import Literal

import numpy as np
import numpy.typing as npt

from photoranker.analysis.clock import ClockParams
from photoranker.analysis.people import (
    FramePeople,
    PeopleParams,
    align,
    composition_changed,
    scale_changed,
    shot_scale,
)
from photoranker.domain.photo import PhotoId
from photoranker.domain.series import SeriesBoundary


@dataclass(frozen=True, slots=True)
class SeriesParams:
    # Замер 2026-10-08 (bench/series, правила v1.1, DINOv2-B/14, grid3, назад 3, люди
    # сопоставляются), Pairwise F1 NRW / Apolda: 0,70 — 0,95 / 0,70; 0,725 — 0,975 / 0,73;
    # 0,75 — 0,975 / 0,71; 0,775 — 0,975 / 0,71; 0,80 — 0,98 / 0,55. Выше плато рвутся
    # серии парка (тот же цветник с разных точек), ниже — склеиваются кадры людей с другого
    # ракурса. 0,75 — середина плато 0,725–0,775.
    similarity: float = 0.75
    # Порог под съёмку. Постоянный порог мерился на зеркалках, а у телефона серийные кадры
    # почти одинаковы: медиана сходства соседних кадров съёмки — 0,976 (Dep1, 126 кадров)
    # против 0,864 у NRW и 0,536 у Apolda, и другой сюжет на том же фоне — 0,75–0,78 (две
    # машины во дворе музея, крепость и мост с той же воды) — проходит порог 0,75. Поток
    # камеры режется по порогу не ниже медианы сходства его соседних кадров (одной
    # ориентации) минус relative, но не выше similarity_max; меньше relative_min_pairs пар —
    # порог similarity. relative ≥ 1 — порог постоянный.
    relative: float = 0.08
    similarity_max: float = 0.9
    relative_min_pairs: int = 10
    lookback: int = 3  # с сколькими последними кадрами серии сравнивать
    square_tolerance: float = 0.1  # кадр ближе к квадрату — подходит к любой ориентации
    # Правило 3: лица тех же людей стали крупнее или мельче больше чем в scale_ratio раз —
    # новая серия («объект стал больше или меньше примерно на четверть» плюс запас на
    # разброс лица). Замер 2026-10-08 по сопоставленным лицам: внутри серий NRW — не больше
    # 1,24 (спорная пара) из 72 пар, на границах, которые сходство склеило бы, — 1,35 и выше.
    scale_ratio: float = 1.3
    composition: bool = True  # правило 2: член группы потерялся — новая серия
    # Мимолётная смена состава — откатилась к прежнему не позже чем через столько кадров,
    # ещё похожих на серию: прохожий прошёл за группой, детектор на кадр потерял человека.
    # Серию не рвёт; 0 — любая смена рвёт.
    transient: int = 2
    people: PeopleParams = PeopleParams()
    # часы второй камеры — по почти одинаковым кадрам с опорной (analysis.clock): поток
    # камеры режется по её же часам, а серии разных камер встают по поправленному времени
    clock: ClockParams = ClockParams()


@dataclass(frozen=True, slots=True)
class Frame:
    photo: PhotoId
    time: float | None  # секунды по часам камеры
    camera: str
    width: int  # канонический кадр
    height: int
    vector: npt.NDArray[np.float32]  # нормирован
    people: FramePeople | None = None  # люди кадра; None — объекты кадра не получены


def orientation(f: Frame, tolerance: float) -> str:
    ratio = f.width / f.height
    if abs(math.log(ratio)) <= math.log(1 + tolerance):
        return "square"
    return "landscape" if ratio > 1 else "portrait"


type PeopleChange = Literal["scale", "composition"]


def people_change(
    series: FramePeople | None, people: FramePeople | None, p: SeriesParams
) -> PeopleChange | None:
    """Правила 3 и 2 по людям: сменилась крупность или состав группы. series — люди
    последнего опорного кадра серии (с лицами); без лиц в одном из кадров решения нет."""
    if series is None or people is None:
        return None
    alignment = align(series, people, p.people)
    if alignment is None:
        return None
    if scale_changed(shot_scale(series, people, alignment, p.people), p.scale_ratio):
        return "scale"
    if p.composition and composition_changed(series, people, alignment, p.people):
        return "composition"
    return None


def _composition_returns(
    series: FramePeople | None, current: Sequence[Frame], upcoming: Sequence[Frame], p: SeriesParams
) -> bool:
    """Смена состава мимолётна: среди следующих кадров, ещё похожих на серию, есть кадр с
    прежним составом. Кадр без лиц решения не даёт и пропускается; кадр не похожий на
    серию или другой ориентации — серия кончилась раньше, смена не откатилась."""
    for g in upcoming:
        if (
            not same_orientation(current[-1], g, p.square_tolerance)
            or link_similarity(current, g, p.lookback) < p.similarity
        ):
            return False
        if _with_faces(g.people) is None:
            continue
        change = people_change(series, g.people, p)
        if change is None:
            return True
        if change == "scale":
            return False
    return False


def _with_faces(people: FramePeople | None) -> FramePeople | None:
    return people if people is not None and people.faces else None


def same_orientation(a: Frame, b: Frame, tolerance: float) -> bool:
    oa, ob = orientation(a, tolerance), orientation(b, tolerance)
    return oa == ob or "square" in (oa, ob)


@dataclass(frozen=True, slots=True)
class Segment:
    frames: tuple[Frame, ...]
    links: tuple[float, ...]  # сходство каждого кадра (кроме первого) с серией
    boundary: SeriesBoundary | None = None  # почему отделена от прежней; None — первая
    threshold: float | None = None  # порог сходства потока камеры (stream_threshold)

    @property
    def cohesion(self) -> float:
        return float(np.mean(self.links)) if self.links else 1.0

    @property
    def weakest(self) -> float | None:
        return min(self.links) if self.links else None


def link_similarity(series: Sequence[Frame], frame: Frame, lookback: int) -> float:
    recent = np.stack([f.vector for f in series[-lookback:]])
    return float((recent @ frame.vector).max())


def stream_threshold(frames: Sequence[Frame], p: SeriesParams) -> float:
    """Порог сходства потока камеры: медиана сходства соседних кадров одной ориентации
    минус relative, в пределах similarity…similarity_max (SeriesParams.relative)."""
    sims = [
        float(a.vector @ b.vector)
        for a, b in pairwise(frames)
        if same_orientation(a, b, p.square_tolerance)
    ]
    if len(sims) < p.relative_min_pairs:
        return p.similarity
    return min(max(p.similarity, statistics.median(sims) - p.relative), p.similarity_max)


def segment_stream(frames: Sequence[Frame], p: SeriesParams) -> list[Segment]:
    """Кадры одной камеры по времени → серии; у каждой, кроме первой, — почему граница.
    Порог сходства — p.similarity (поток под свой порог настраивает find_series)."""
    out: list[Segment] = []
    current: list[Frame] = []
    links: list[float] = []
    people: FramePeople | None = None  # люди опорного кадра серии — последнего с лицами
    boundary: SeriesBoundary | None = None  # граница перед текущей серией
    for k, f in enumerate(frames):
        cut = None
        if current:
            sim = link_similarity(current, f, p.lookback)
            if not same_orientation(current[-1], f, p.square_tolerance):
                cut = SeriesBoundary("orientation", sim)
            elif sim < p.similarity:
                cut = SeriesBoundary("similarity", sim)
            else:
                change = people_change(people, f.people, p)
                upcoming = frames[k + 1 : k + 1 + p.transient]
                if change is None or (
                    change == "composition" and _composition_returns(people, current, upcoming, p)
                ):
                    current.append(f)
                    links.append(sim)
                    if change is None:  # кадр с мимолётным составом опорным не становится
                        people = _with_faces(f.people) or people
                    continue
                cut = SeriesBoundary(change, sim, _scale(people, f.people, p))
            out.append(Segment(tuple(current), tuple(links), boundary, p.similarity))
        current, links, people, boundary = [f], [], _with_faces(f.people), cut
    if current:
        out.append(Segment(tuple(current), tuple(links), boundary, p.similarity))
    return out


def _scale(series: FramePeople | None, people: FramePeople | None, p: SeriesParams) -> float | None:
    """Во сколько раз крупнее план (people.shot_scale) — для объяснения границы."""
    if series is None or people is None:
        return None
    alignment = align(series, people, p.people)
    return None if alignment is None else shot_scale(series, people, alignment, p.people)


def find_series(
    frames: Sequence[Frame], p: SeriesParams, offsets: Mapping[str, float] | None = None
) -> list[Segment]:
    """Кадры съёмки → серии по всем камерам, по времени первого кадра; offsets — сдвиг
    часов камеры (секунды, analysis.clock): серии разных камер — по поправленному времени."""
    shift = offsets or {}
    streams: dict[str, list[Frame]] = {}
    for f in frames:
        streams.setdefault(f.camera, []).append(f)
    segments = []
    for stream in streams.values():
        timed = sorted((f for f in stream if f.time is not None), key=lambda f: f.time or 0.0)
        untimed = [f for f in stream if f.time is None]
        ordered = [*timed, *untimed]
        segments += segment_stream(ordered, replace(p, similarity=stream_threshold(ordered, p)))
    order = {f.photo: i for i, f in enumerate(frames)}

    def key(s: Segment) -> tuple[bool, float, int]:
        f = s.frames[0]
        t = None if f.time is None else f.time + shift.get(f.camera, 0.0)
        return (t is None, t or 0.0, order[f.photo])

    return sorted(segments, key=key)
