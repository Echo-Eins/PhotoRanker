"""Конфигурация конвейера: какие реализации стоят за ролями, порядок и отпечатки."""

import hashlib
import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any, get_args, get_origin

from photoranker.pipeline.roles import Role, Scope
from photoranker.pipeline.stage import PhotoStage, ShootStage
from photoranker.storage.codec import to_jsonable, type_signature

type AnyStage = PhotoStage[Any] | ShootStage[Any]


class PipelineError(ValueError):
    pass


def _declared_output(stage: AnyStage) -> Any:
    for base in getattr(type(stage), "__orig_bases__", ()):
        if get_origin(base) in (PhotoStage, ShootStage):
            return get_args(base)[0]
    return None


@dataclass(frozen=True)
class Pipeline:
    """Набор стадий, по одной реализации на роль.

    Отпечаток стадии — SHA-256 от имени роли, реализации, версии, параметров, структуры
    типа результата и отпечатков стадий, от которых она зависит. Результат в каталоге
    годен, пока отпечаток совпадает: смена параметров стадии делает недействительными
    только её результаты и результаты зависящих от неё стадий.
    """

    stages: tuple[AnyStage, ...]
    _by_role: dict[str, AnyStage] = field(init=False, repr=False, compare=False)
    _order: tuple[AnyStage, ...] = field(init=False, repr=False, compare=False)
    _fingerprints: dict[str, str] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        by_role: dict[str, AnyStage] = {}
        for stage in self.stages:
            self._validate_stage(stage)
            name = stage.provides.name
            if name in by_role:
                raise PipelineError(f"роль {name!r} производят две стадии")
            by_role[name] = stage
        for stage in self.stages:
            for dep in stage.requires:
                if dep.name not in by_role:
                    raise PipelineError(
                        f"{stage.implementation} требует {dep.name!r}, но её никто не производит"
                    )
                if by_role[dep.name].provides != dep:
                    raise PipelineError(f"роль {dep.name!r} объявлена по-разному")
                if isinstance(stage, PhotoStage) and dep.scope is Scope.SHOOT:
                    raise PipelineError(
                        f"покадровая стадия {stage.implementation} не может зависеть "
                        f"от результата съёмки {dep.name!r}"
                    )
        object.__setattr__(self, "_by_role", by_role)
        object.__setattr__(self, "_order", self._topological_order(by_role))
        fingerprints: dict[str, str] = {}
        for stage in self._order:
            fingerprints[stage.provides.name] = self._fingerprint(stage, fingerprints)
        object.__setattr__(self, "_fingerprints", fingerprints)

    @staticmethod
    def _validate_stage(stage: AnyStage) -> None:
        cls = type(stage)
        dataclass_params = getattr(cls, "__dataclass_params__", None)
        if dataclass_params is None or not dataclass_params.frozen:
            raise PipelineError(f"{cls.__name__}: стадия должна быть неизменяемым датаклассом")
        for attr in ("implementation", "version", "provides"):
            if not hasattr(cls, attr):
                raise PipelineError(f"{cls.__name__}: не задан {attr}")
        role = stage.provides
        expected = Scope.PHOTO if isinstance(stage, PhotoStage) else Scope.SHOOT
        if role.scope is not expected:
            raise PipelineError(f"{cls.__name__}: роль {role.name!r} другой области ({role.scope})")
        declared = _declared_output(stage)
        if declared is not None and declared is not role.output:
            raise PipelineError(
                f"{cls.__name__}: объявляет результат {declared!r}, а роль {role.name!r} — "
                f"{role.output!r}"
            )

    @staticmethod
    def _topological_order(by_role: dict[str, AnyStage]) -> tuple[AnyStage, ...]:
        order: list[AnyStage] = []
        state: dict[str, int] = {}  # 1 — в обработке, 2 — готово

        def visit(name: str, chain: tuple[str, ...]) -> None:
            if state.get(name) == 2:
                return
            if state.get(name) == 1:
                raise PipelineError(f"цикл зависимостей: {' → '.join((*chain, name))}")
            state[name] = 1
            for dep in by_role[name].requires:
                visit(dep.name, (*chain, name))
            state[name] = 2
            order.append(by_role[name])

        for name in by_role:
            visit(name, ())
        # Покадровые стадии раньше стадий съёмки: между ними барьер.
        return tuple(sorted(order, key=lambda s: isinstance(s, ShootStage)))

    @staticmethod
    def _fingerprint(stage: AnyStage, known: dict[str, str]) -> str:
        spec = {
            "role": stage.provides.name,
            "implementation": stage.implementation,
            "version": stage.version,
            "params": to_jsonable(stage.params()),
            "output": type_signature(stage.provides.output),
            "requires": {dep.name: known[dep.name] for dep in stage.requires},
        }
        blob = json.dumps(spec, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        return hashlib.sha256(blob.encode()).hexdigest()[:32]

    def has(self, role: Role[Any] | str) -> bool:
        return (role if isinstance(role, str) else role.name) in self._by_role

    def stage(self, role: Role[Any] | str) -> AnyStage:
        name = role if isinstance(role, str) else role.name
        try:
            return self._by_role[name]
        except KeyError:
            raise PipelineError(f"в конвейере нет стадии для {name!r}") from None

    def fingerprint(self, role: Role[Any] | str) -> str:
        return self._fingerprints[self.stage(role).provides.name]

    @property
    def order(self) -> tuple[AnyStage, ...]:
        return self._order

    def closure(self, roles: Iterable[Role[Any] | str]) -> tuple[AnyStage, ...]:
        """Стадии, нужные для получения ролей (вместе с зависимостями), в порядке исполнения."""
        needed: set[str] = set()

        def add(name: str) -> None:
            if name in needed:
                return
            needed.add(name)
            for dep in self.stage(name).requires:
                add(dep.name)

        for r in roles:
            add(r if isinstance(r, str) else r.name)
        return tuple(s for s in self._order if s.provides.name in needed)

    def describe(self, stages: Sequence[AnyStage] | None = None) -> str:
        """JSON-описание для журнала запусков: по нему запуск можно повторить."""
        items = [
            {
                "role": s.provides.name,
                "implementation": s.implementation,
                "version": s.version,
                "resource": s.resource.value,
                "params": to_jsonable(s.params()),
                "fingerprint": self._fingerprints[s.provides.name],
            }
            for s in (self._order if stages is None else stages)
        ]
        return json.dumps(items, ensure_ascii=False, sort_keys=True)
