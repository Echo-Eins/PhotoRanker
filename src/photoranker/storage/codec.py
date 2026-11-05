"""Сериализация доменных типов: структура — в JSON, массивы numpy — в отдельный npz-блок.

Поддерживаются: None, bool, int, float (только конечные), str, Enum, datetime, Path,
NewType, псевдонимы `type X = ...`, tuple[T, ...], tuple[A, B], list[T],
dict[str, T] и Mapping[str, T], датаклассы, объединения (X | None и объединения
датаклассов), numpy.ndarray.

Датакласс кодируется словарём с тегом "$type" (имя класса): по нему различаются
члены объединений, а при декодировании проверяется, что пришёл ожидаемый тип.
Массив кодируется ссылкой {"$array": "a0"} на запись в npz; тип и форма сохраняются
точно, pickle не используется.

Декодирование строгое: лишнее или недостающее поле — ошибка. Проверки значений
делают сами датаклассы в __post_init__.
"""

import io
import json
import math
import types
import typing
from collections.abc import Collection, Mapping
from dataclasses import dataclass, fields, is_dataclass
from datetime import datetime
from enum import Enum
from functools import cache
from pathlib import Path, PurePath
from typing import Any, TypeAliasType, cast, get_args, get_origin

import numpy as np

_TYPE_TAG = "$type"
_ARRAY_TAG = "$array"


class CodecError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class Encoded:
    body: str  # JSON
    arrays: bytes | None  # npz; None, если массивов нет


def to_jsonable(
    obj: object, arrays: dict[str, np.ndarray] | None = None, half: Collection[str] = ()
) -> Any:
    """Объект → значение, которое можно передать в json.dumps.

    Если arrays не передан, массивы запрещены (так кодируются параметры стадий). half —
    поля-массивы самого объекта (Role.half), которые хранятся в float16: float32 округляется
    при записи, а читается, каким записан, — доменный тип приводит к своему."""

    def enc(v: object, path: str) -> Any:
        if v is None or isinstance(v, (bool, int, str)):
            return v
        if isinstance(v, float):
            if not math.isfinite(v):
                raise CodecError(f"{path}: нечисловое значение {v}; для «нет данных» нужен None")
            return v
        if isinstance(v, Enum):
            return v.value
        if isinstance(v, datetime):
            return v.isoformat()
        if isinstance(v, PurePath):
            return str(v)
        if isinstance(v, np.ndarray):
            if arrays is None:
                raise CodecError(f"{path}: массивы здесь не поддерживаются")
            key = f"a{len(arrays)}"
            arrays[key] = v
            return {_ARRAY_TAG: key}
        if isinstance(v, np.generic):
            return enc(v.item(), path)
        if is_dataclass(v) and not isinstance(v, type):
            out: dict[str, Any] = {_TYPE_TAG: type(v).__name__}
            for f in fields(v):
                value = getattr(v, f.name)
                halve = path == "$" and f.name in half and isinstance(value, np.ndarray)
                if halve and value.dtype == np.float32:
                    value = value.astype(np.float16)
                out[f.name] = enc(value, f"{path}.{f.name}")
            return out
        if isinstance(v, (tuple, list)):
            return [enc(x, f"{path}[{i}]") for i, x in enumerate(v)]
        if isinstance(v, Mapping):
            result: dict[str, Any] = {}
            for k, x in v.items():
                if not isinstance(k, str) or k.startswith("$"):
                    raise CodecError(f"{path}: ключ {k!r} недопустим")
                result[k] = enc(x, f"{path}[{k!r}]")
            return result
        raise CodecError(f"{path}: тип {type(v).__qualname__} не поддерживается")

    return enc(obj, "$")


def encode(obj: object, half: Collection[str] = ()) -> Encoded:
    arrays: dict[str, np.ndarray] = {}
    body = json.dumps(
        to_jsonable(obj, arrays, half), ensure_ascii=False, separators=(",", ":"), allow_nan=False
    )
    blob = None
    if arrays:
        buf = io.BytesIO()
        np.savez_compressed(buf, allow_pickle=False, **arrays)
        blob = buf.getvalue()
    return Encoded(body, blob)


def decode[T](tp: type[T], encoded: Encoded) -> T:
    data = json.loads(encoded.body)
    arrays: dict[str, np.ndarray] = {}
    if encoded.arrays is not None:
        with np.load(io.BytesIO(encoded.arrays), allow_pickle=False) as npz:
            arrays = {k: npz[k] for k in npz.files}
    return cast(T, _decode(tp, data, arrays, "$"))


@cache
def _hints(cls: type) -> dict[str, Any]:
    return typing.get_type_hints(cls)


def _unalias(tp: Any) -> Any:
    while isinstance(tp, TypeAliasType):
        tp = tp.__value__
    return tp


def _is_union(tp: Any) -> bool:
    return get_origin(tp) in (types.UnionType, typing.Union)


def _origin(tp: Any) -> Any:
    """get_origin с раскрытием обобщённых псевдонимов: у npt.NDArray[np.float16] источник —
    псевдоним NDArray (TypeAliasType), а нужен np.ndarray."""
    origin = get_origin(tp)
    while isinstance(origin, TypeAliasType):
        value = origin.__value__
        origin = get_origin(value) or value
    return origin


def _decode(tp: Any, v: Any, arrays: dict[str, np.ndarray], path: str) -> Any:
    tp = _unalias(tp)
    if hasattr(tp, "__supertype__"):  # NewType
        return _decode(tp.__supertype__, v, arrays, path)
    if tp is types.NoneType or tp is None:
        if v is not None:
            raise CodecError(f"{path}: ожидался null")
        return None
    if _is_union(tp):
        return _decode_union(tp, v, arrays, path)

    origin = _origin(tp)
    if origin is not None:
        return _decode_generic(tp, origin, v, arrays, path)

    if tp is np.ndarray:
        return _decode_array(v, arrays, path)
    if tp is bool:
        if not isinstance(v, bool):
            raise CodecError(f"{path}: ожидалось bool, получено {v!r}")
        return v
    if tp is int:
        if not isinstance(v, int) or isinstance(v, bool):
            raise CodecError(f"{path}: ожидалось int, получено {v!r}")
        return v
    if tp is float:
        if not isinstance(v, (int, float)) or isinstance(v, bool):
            raise CodecError(f"{path}: ожидалось число, получено {v!r}")
        return float(v)
    if tp is str:
        if not isinstance(v, str):
            raise CodecError(f"{path}: ожидалась строка, получено {v!r}")
        return v
    if isinstance(tp, type) and issubclass(tp, Enum):
        try:
            return tp(v)
        except ValueError as e:
            raise CodecError(f"{path}: {e}") from e
    if tp is datetime:
        return datetime.fromisoformat(v)
    if tp in (Path, PurePath):
        return Path(v)
    if isinstance(tp, type) and is_dataclass(tp):
        return _decode_dataclass(tp, v, arrays, path)
    raise CodecError(f"{path}: тип {tp!r} не поддерживается")


def _decode_union(tp: Any, v: Any, arrays: dict[str, np.ndarray], path: str) -> Any:
    members = [m for m in get_args(tp) if m is not types.NoneType]
    if v is None:
        if len(members) != len(get_args(tp)):
            return None
        raise CodecError(f"{path}: null недопустим")
    if len(members) == 1:
        return _decode(members[0], v, arrays, path)
    if not isinstance(v, dict) or _TYPE_TAG not in v:
        raise CodecError(f"{path}: у объединения {tp!r} нужен тег {_TYPE_TAG}")
    for m in members:
        m = _unalias(m)
        if isinstance(m, type) and is_dataclass(m) and m.__name__ == v[_TYPE_TAG]:
            return _decode_dataclass(m, v, arrays, path)
    raise CodecError(f"{path}: тип {v[_TYPE_TAG]!r} не входит в {tp!r}")


def _decode_generic(tp: Any, origin: Any, v: Any, arrays: dict[str, np.ndarray], path: str) -> Any:
    args = get_args(tp)
    if origin is np.ndarray:
        return _decode_array(v, arrays, path)
    if origin is tuple:
        if not isinstance(v, list):
            raise CodecError(f"{path}: ожидался список")
        if len(args) == 2 and args[1] is Ellipsis:
            return tuple(_decode(args[0], x, arrays, f"{path}[{i}]") for i, x in enumerate(v))
        if len(args) != len(v):
            raise CodecError(f"{path}: ожидалось {len(args)} элементов, получено {len(v)}")
        return tuple(
            _decode(a, x, arrays, f"{path}[{i}]")
            for i, (a, x) in enumerate(zip(args, v, strict=True))
        )
    if origin is list:
        if not isinstance(v, list):
            raise CodecError(f"{path}: ожидался список")
        return [_decode(args[0], x, arrays, f"{path}[{i}]") for i, x in enumerate(v)]
    if origin in (dict, Mapping):
        if not isinstance(v, dict):
            raise CodecError(f"{path}: ожидался словарь")
        if args[0] is not str:
            raise CodecError(f"{path}: ключи словаря должны быть строками")
        return {k: _decode(args[1], x, arrays, f"{path}[{k!r}]") for k, x in v.items()}
    raise CodecError(f"{path}: тип {tp!r} не поддерживается")


def _decode_array(v: Any, arrays: dict[str, np.ndarray], path: str) -> np.ndarray:
    if not isinstance(v, dict) or set(v) != {_ARRAY_TAG}:
        raise CodecError(f"{path}: ожидалась ссылка на массив")
    try:
        return arrays[v[_ARRAY_TAG]]
    except KeyError:
        raise CodecError(f"{path}: массив {v[_ARRAY_TAG]!r} отсутствует") from None


def _decode_dataclass(cls: type, v: Any, arrays: dict[str, np.ndarray], path: str) -> Any:
    if not isinstance(v, dict):
        raise CodecError(f"{path}: ожидался объект {cls.__name__}")
    if v.get(_TYPE_TAG) != cls.__name__:
        raise CodecError(f"{path}: ожидался {cls.__name__}, получен {v.get(_TYPE_TAG)!r}")
    hints = _hints(cls)
    names = [f.name for f in fields(cls) if f.init]
    extra = set(v) - set(names) - {_TYPE_TAG}
    missing = set(names) - set(v)
    if extra or missing:
        raise CodecError(
            f"{path}: поля {cls.__name__} не совпадают (лишние {sorted(extra)}, "
            f"недостающие {sorted(missing)})"
        )
    kwargs = {n: _decode(hints[n], v[n], arrays, f"{path}.{n}") for n in names}
    try:
        return cls(**kwargs)
    except (TypeError, ValueError) as e:
        raise CodecError(f"{path}: {cls.__name__}: {e}") from e


def type_signature(tp: Any) -> str:
    """Структура типа строкой: имена и типы полей, рекурсивно; у перечислений — значения.

    Входит в отпечаток стадии: изменили структуру результата — старый кэш не подойдёт,
    даже если версию стадии забыли поднять."""
    seen: set[Any] = set()

    def sig(t: Any) -> str:
        t = _unalias(t)
        if hasattr(t, "__supertype__"):
            return f"{t.__name__}<{sig(t.__supertype__)}>"
        if t is types.NoneType or t is None:
            return "None"
        if _is_union(t):
            return "|".join(sorted(sig(a) for a in get_args(t)))
        origin = get_origin(t)
        if origin is not None:
            args = ",".join("..." if a is Ellipsis else sig(a) for a in get_args(t))
            name = getattr(origin, "__qualname__", None) or getattr(
                origin, "__name__", repr(origin)
            )
            return f"{name}[{args}]"
        if isinstance(t, type) and issubclass(t, Enum):
            return f"{t.__qualname__}{{{','.join(str(m.value) for m in t)}}}"
        if isinstance(t, type) and is_dataclass(t):
            if t in seen:
                return t.__qualname__
            seen.add(t)
            hints = _hints(t)
            body = ",".join(f"{f.name}:{sig(hints[f.name])}" for f in fields(t))
            return f"{t.__qualname__}({body})"
        if isinstance(t, type):
            return t.__qualname__
        return repr(t)

    return sig(tp)
