"""Серии похожих кадров: правила разметки (docs/LABELING.md, раздел 4) в виде алгоритма.

Серия — непрерывный отрезок по времени, из которого при отборе оставят один кадр:
- поток каждой камеры режется отдельно (двое снимают один момент с разных точек — разные
  серии; кадры двух камер, перемешанные по времени, не рвут друг другу серии);
- новая серия — где сменилась ориентация кадра (правило 4), где кадр не похож на
  последние кадры текущей серии (сменился сюжет, план, место) или где заметно сменилась
  крупность главного человека (правило 3);
- «похож» — сходство эмбеддингов не ниже порога. Эмбеддинг — патчи DINOv2 по сетке 3×3
  (stages/embedding.py): сходство чувствительно к компоновке, крупности и ракурсу, а не
  только к смыслу кадра — так ближе к правилам 2 и 3;
- сравнение с несколькими последними кадрами серии, а не только с соседним: если один
  кадр серии ушёл в сторону (сработала чужая вспышка, кто-то заслонил часть кадра),
  следующий всё равно сравнивается с прежними и остаётся в серии. Кадр же совсем другого
  сюжета — граница: вернулись к сюжету после него — новая серия (правило 1);
- крупность — высота лица главного человека в долях высоты кадра (subject_scale). Она
  ловит то, чего сходство кадров не видит: тот же человек крупнее или мельче — для
  эмбеддинга почти тот же кадр. Мерится, только когда главный однозначен и его лицо
  найдено; иначе не сравнивается вовсе — по лицу другого человека сравнение было бы
  ложным. Сравнивается с последним кадром серии, где она измерена;
- число людей в кадре (правило 2) в решение не входит: второстепенные люди появляются и
  пропадают внутри серий, и признак на разметке только вредил (замер 2026-10-08);
- пауза между кадрами в решение не входит: порог, мягче для очередей, на разметке ничего
  не дал (замер 2026-10-07, tools/series_bench.py); время задаёт только порядок, кадры
  без времени съёмки идут в конце потока своей камеры.

Пороги — по разметке bench/series (две съёмки, один разметчик): см. SeriesParams.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from photoranker.domain.photo import PhotoId
from photoranker.domain.subjects import SubjectCategory, Subjects


@dataclass(frozen=True, slots=True)
class SeriesParams:
    # Замер 2026-10-08 (bench/series, DINOv2-B/14, grid3, назад 3, с крупностью), Pairwise F1
    # NRW / Apolda: 0,70 — 0,91 / 0,70; 0,725 — 0,94 / 0,73; 0,75 — 0,965 / 0,71;
    # 0,775 — 0,965 / 0,71; 0,80 — 0,97 / 0,55; 0,825 — 0,94 / 0,42. Выше плато рвутся серии
    # парка (тот же цветник с разных точек), ниже — склеиваются кадры людей с другого
    # ракурса или с другим составом людей. 0,75 — середина плато 0,725–0,775.
    similarity: float = 0.75
    lookback: int = 3  # с сколькими последними кадрами серии сравнивать
    square_tolerance: float = 0.1  # кадр ближе к квадрату — подходит к любой ориентации
    # Правило 3: крупность изменилась больше чем в scale_ratio раз — новая серия («объект
    # стал больше или меньше примерно на четверть» плюс запас на разброс лица). Замер
    # 2026-10-08: внутри серий NRW отношение не выше 1,2 (одна спорная пара — 1,24), на
    # границах, которые сходство склеивает, — от 1,42; итог одинаков при 1,3 и 1,4.
    scale_ratio: float = 1.3
    # Главный человек однозначен, если второй по заметности меньше этой доли главного: у
    # двоих почти равных «главный» переходит от одного к другому, и их лица разного
    # размера давали ложную смену крупности (NRW #109→#110: 1,34 при доле 0,8).
    main_dominance: float = 0.7


@dataclass(frozen=True, slots=True)
class Frame:
    photo: PhotoId
    time: float | None  # секунды по часам камеры
    camera: str
    width: int  # канонический кадр
    height: int
    vector: npt.NDArray[np.float32]  # нормирован
    scale: float | None = None  # крупность главного человека (subject_scale); None — не мерена


def orientation(f: Frame, tolerance: float) -> str:
    ratio = f.width / f.height
    if abs(math.log(ratio)) <= math.log(1 + tolerance):
        return "square"
    return "landscape" if ratio > 1 else "portrait"


def subject_scale(subjects: Subjects, frame_height: int, dominance: float) -> float | None:
    """Крупность плана: высота лица главного человека в долях высоты кадра (в серии
    ориентация одна, а обрезка по ширине крупность не меняет). Главный — самый заметный
    человек; None — людей нет, главный неоднозначен (второй заметен не меньше доли
    dominance от него) или его лицо не найдено (отвернулся, закрыто)."""
    people = sorted(
        (s for s in subjects.items if s.category is SubjectCategory.PERSON),
        key=lambda s: -s.prominence,
    )
    if not people:
        return None
    main, face = people[0], people[0].face
    if face is None or (len(people) > 1 and people[1].prominence >= dominance * main.prominence):
        return None
    return face.box.height / frame_height


def scale_changed(series_scale: float | None, scale: float | None, ratio: float) -> bool:
    if series_scale is None or scale is None or min(series_scale, scale) <= 0:
        return False
    return max(series_scale, scale) / min(series_scale, scale) > ratio


def same_orientation(a: Frame, b: Frame, tolerance: float) -> bool:
    oa, ob = orientation(a, tolerance), orientation(b, tolerance)
    return oa == ob or "square" in (oa, ob)


@dataclass(frozen=True, slots=True)
class Segment:
    frames: tuple[Frame, ...]
    links: tuple[float, ...]  # сходство каждого кадра (кроме первого) с серией

    @property
    def cohesion(self) -> float:
        return float(np.mean(self.links)) if self.links else 1.0


def link_similarity(series: Sequence[Frame], frame: Frame, lookback: int) -> float:
    recent = np.stack([f.vector for f in series[-lookback:]])
    return float((recent @ frame.vector).max())


def segment_stream(frames: Sequence[Frame], p: SeriesParams) -> list[Segment]:
    """Кадры одной камеры по времени → серии."""
    out: list[Segment] = []
    current: list[Frame] = []
    links: list[float] = []
    scale: float | None = None  # крупность серии — по последнему кадру, где она измерена
    for f in frames:
        if current:
            sim = link_similarity(current, f, p.lookback)
            if (
                same_orientation(current[-1], f, p.square_tolerance)
                and sim >= p.similarity
                and not scale_changed(scale, f.scale, p.scale_ratio)
            ):
                current.append(f)
                links.append(sim)
                scale = f.scale if f.scale is not None else scale
                continue
            out.append(Segment(tuple(current), tuple(links)))
        current, links, scale = [f], [], f.scale
    if current:
        out.append(Segment(tuple(current), tuple(links)))
    return out


def find_series(frames: Sequence[Frame], p: SeriesParams) -> list[Segment]:
    """Кадры съёмки → серии по всем камерам, по времени первого кадра."""
    streams: dict[str, list[Frame]] = {}
    for f in frames:
        streams.setdefault(f.camera, []).append(f)
    segments = []
    for stream in streams.values():
        timed = sorted((f for f in stream if f.time is not None), key=lambda f: f.time or 0.0)
        untimed = [f for f in stream if f.time is None]
        segments += segment_stream([*timed, *untimed], p)
    order = {f.photo: i for i, f in enumerate(frames)}
    return sorted(
        segments,
        key=lambda s: (s.frames[0].time is None, s.frames[0].time or 0.0, order[s.frames[0].photo]),
    )
