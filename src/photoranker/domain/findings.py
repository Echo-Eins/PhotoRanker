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


# Слова для людей: манифест, CSV, отчёты. Страница держит тот же словарь (static/ui/core.js,
# FINDING_TEXT) — их равенство проверяет test_server_manifest.py. Значения — по-русски, это ключи
# словаря перевода (photoranker.i18n.en): переводят там, где текст выдают (tr).
FINDING_TEXT: Mapping[FindingCode, str] = {
    FindingCode.FOCUS_MISSED: "фокус мимо",
    FindingCode.SOFT_OVERALL: "мягко",
    FindingCode.CAMERA_SHAKE: "шевелёнка",
    FindingCode.SUBJECT_MOTION: "смаз объекта",
    FindingCode.EYES_CLOSED: "закрыты глаза",
    FindingCode.EYES_HALF_CLOSED: "полузакрыты глаза",
    FindingCode.HIGHLIGHTS_CLIPPED: "выбиты света",
    FindingCode.SHADOWS_CRUSHED: "провалены тени",
    FindingCode.SUBJECT_UNDEREXPOSED: "недодержка",
    FindingCode.SUBJECT_OVEREXPOSED: "пересвет",
    FindingCode.SUBJECT_CUT: "срезано лицо",
    FindingCode.CUT_AT_JOINT: "край по суставу",
}
FEATURE_TEXT: Mapping[str, str] = {
    "focus.visible": "мягче на экране (от лучшего в серии)",
    "focus.fine": "мягче при 100 % (от лучшего в серии)",
    "defect.minor": "мелкие дефекты резкости — видны при 100 %",
    "face.smile": "улыбка",
    "face.facing": "лица к камере",
    "eyes.open_min": "глаза открыты",
    "exposure.ev_off": "экспозиция не как у серии",
    **{code.value: text for code, text in FINDING_TEXT.items()},
}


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
                raise ValueError(f"{name} должен быть в [0, 1], получено {value}")  # i18n: нет
