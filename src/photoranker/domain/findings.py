"""Находки: дефекты и их причины в виде, пригодном и для ранжирования, и для объяснения."""

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum

from photoranker.domain.geometry import Box


class FindingCode(StrEnum):
    """Стабильные коды находок: по ним строятся тексты причин и метрики Macro-F1 дефектов."""

    FOCUS_MISSED = "focus.missed"  # объект мягкий, а резко что-то другое
    SOFT_OVERALL = "focus.soft_overall"  # мягко всё, без направления
    CAMERA_SHAKE = "blur.camera_shake"  # смаз в одном направлении по всему кадру
    SUBJECT_MOTION = "blur.subject_motion"  # смазан объект, фон резкий
    EYES_CLOSED = "eyes.closed"
    EYES_HALF_CLOSED = "eyes.half_closed"
    HIGHLIGHTS_CLIPPED = "exposure.highlights_clipped"
    SHADOWS_CRUSHED = "exposure.shadows_crushed"
    SUBJECT_UNDEREXPOSED = "exposure.subject_under"
    SUBJECT_OVEREXPOSED = "exposure.subject_over"
    SUBJECT_CUT = "framing.subject_cut"  # объект обрезан краем кадра
    CUT_AT_JOINT = "framing.cut_at_joint"  # край кадра проходит по суставу


@dataclass(frozen=True, slots=True)
class Finding:
    code: FindingCode
    severity: float  # 0..1: насколько сильно
    confidence: float  # 0..1: насколько мы уверены
    subject: int | None  # Subject.index, если находка про конкретный объект
    region: Box | None  # что подсветить в интерфейсе
    evidence: Mapping[str, float]  # измерения, на которых основан вывод

    def __post_init__(self) -> None:
        for name in ("severity", "confidence"):
            value = getattr(self, name)
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} должен быть в [0, 1], получено {value}")
