"""Правки пользователя поверх автоматической группировки (docs/GROUPS.md, раздел 3).

Правка — связь между единицами (кадрами; у людей — лицами «кадр#номер»), а не «кадр X в
группе ser_…»: id групп переживают пересчёт только по сходству состава, и правка,
привязанная к id, терялась бы вместе с ним. Связь же применяется к любому новому
разбиению — правка переживает пересчёт с новой версией конвейера.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum


class EditOp(StrEnum):
    TOGETHER = "together"  # unit — в той же группе, что anchor
    APART = "apart"  # unit — не в одной группе с anchor
    MERGE = "merge"  # группа unit и группа anchor — одна


@dataclass(frozen=True, slots=True)
class Edit:
    op: EditOp
    unit: str
    anchor: str
    at: str  # время записи (ISO): порядок применения — более поздняя правка побеждает
    id: int = 0


def apply_edits(partition: Sequence[Sequence[str]], edits: Sequence[Edit]) -> list[list[str]]:
    """Применить правки к разбиению по порядку времени. Правка, чьей единицы или опоры нет
    в разбиении (кадр убран из съёмки), пропускается. Порядок единиц внутри группы —
    прежний, перенесённые — в конце (вызывающий упорядочивает по времени сам)."""
    groups: list[list[str]] = [list(g) for g in partition]
    where = {u: i for i, g in enumerate(groups) for u in g}
    for e in sorted(edits, key=lambda e: (e.at, e.id)):
        if e.unit not in where or e.anchor not in where or e.unit == e.anchor:
            continue
        a, b = where[e.unit], where[e.anchor]
        match e.op:
            case EditOp.MERGE:
                if a != b:
                    for u in groups[a]:
                        where[u] = b
                    groups[b].extend(groups[a])
                    groups[a] = []
            case EditOp.APART:
                if a == b:
                    groups[a].remove(e.unit)
                    groups.append([e.unit])
                    where[e.unit] = len(groups) - 1
            case EditOp.TOGETHER:
                if a != b:
                    groups[a].remove(e.unit)
                    groups[b].append(e.unit)
                    where[e.unit] = b
    return [g for g in groups if g]
