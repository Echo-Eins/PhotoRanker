"""Часы камер одной съёмки (docs/ROADMAP.md, раздел 8): у второй камеры часы часто
сдвинуты — на минуты или на целый час (летнее время, не тот пояс), — и её серии встают не
на свои места, а события делятся по ложным паузам.

Сдвиг оценивается по самим снимкам: две камеры снимают одно и то же, и у каждого кадра
второй камеры ищется самый похожий кадр опорной (эмбеддинг, как у серий). Пара с почти
одинаковым кадром (сходство не ниже min_similarity) — свидетель «в этот момент»: разность
их времени — кандидат сдвига. Случайные похожие кадры (тот же зал через полчаса) дают
разброс, а настоящий сдвиг — скопление: берётся окно шириной agree_s с наибольшим числом
кандидатов, сдвиг — медиана в нём. Мало согласных пар (min_pairs) или они — не большинство
свидетелей (min_share) — часы камеры не трогаются: лучше не поправить, чем испортить.

Опорная камера — та, у которой больше кадров со временем; её сдвиг — 0.
"""

import statistics
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from photoranker.domain.series import CameraClock


@dataclass(frozen=True, slots=True)
class ClockParams:
    min_similarity: float = 0.9  # «тот же момент» — почти тот же кадр (серии — от 0,75)
    agree_s: float = 60.0  # свидетели согласны, если их сдвиги в одном окне такой ширины
    min_pairs: int = 3
    min_share: float = 0.5  # согласных — не меньше этой доли свидетелей
    min_offset_s: float = 30.0  # меньше — часы и так совпадают: не трогать
    max_offset_s: float = 14 * 3600.0  # больше — не часы, а другой день


@dataclass(frozen=True, slots=True)
class ClockFrame:
    camera: str
    time: float  # секунды по часам камеры
    vector: npt.NDArray[np.float32]  # нормирован


def camera_offsets(
    frames: Sequence[ClockFrame], p: ClockParams = ClockParams()
) -> list[CameraClock]:
    """Сдвиги часов камер относительно опорной; камеры без уверенной оценки — без сдвига
    (в списке их нет)."""
    by_camera: dict[str, list[ClockFrame]] = {}
    for f in frames:
        by_camera.setdefault(f.camera, []).append(f)
    if len(by_camera) < 2:
        return []
    reference = max(by_camera, key=lambda c: (len(by_camera[c]), c))
    ref = by_camera[reference]
    ref_vectors = np.stack([f.vector for f in ref])
    ref_times = np.array([f.time for f in ref])
    out = []
    for camera, own in sorted(by_camera.items()):
        if camera == reference:
            continue
        sims = np.stack([f.vector for f in own]) @ ref_vectors.T
        best = sims.argmax(axis=1)
        shifts = [
            float(ref_times[j] - f.time)
            for f, j, s in zip(own, best, sims.max(axis=1), strict=True)
            if s >= p.min_similarity and abs(ref_times[j] - f.time) <= p.max_offset_s
        ]
        offset = _densest(shifts, p)
        if offset is not None:
            agreeing, value = offset
            if abs(value) >= p.min_offset_s:
                out.append(CameraClock(camera, round(value, 1), agreeing))
    return out


def _densest(shifts: Sequence[float], p: ClockParams) -> tuple[int, float] | None:
    """Самое плотное окно сдвигов: (сколько в нём, медиана) или None — не уверены."""
    if len(shifts) < p.min_pairs:
        return None
    values = sorted(shifts)
    best_lo = best_hi = 0
    hi = 0
    for lo in range(len(values)):
        while hi < len(values) and values[hi] - values[lo] <= p.agree_s:
            hi += 1
        if hi - lo > best_hi - best_lo:
            best_lo, best_hi = lo, hi
    count = best_hi - best_lo
    if count < p.min_pairs or count < p.min_share * len(values):
        return None
    return count, statistics.median(values[best_lo:best_hi])
