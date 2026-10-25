"""Сборка графов ONNX в коде, без пакета onnx: ModelProto пишется в protobuf вручную.

Ядра анализа на видеокарте (карта резкости — photoranker_models.sharpness) — это не
обученные модели, а формулы: свёртки, сравнения, выборки. Их граф строится при загрузке
из исходника, поэтому в каталоге моделей файла для них нет и сверять нечего, а отпечаток
стадии следует за исходником, как у правил. Пакет onnx в среде приложения не нужен (его
нет и в сборке для Windows), а ONNX Runtime принимает модель байтами.

Пишется только то, что нужно ядрам: узлы с атрибутами, константы (raw_data), входы и
выходы с формой (размер или имя оси), набор операций. Номера полей — из onnx.proto3.

Модуль не зависит от photoranker.
"""

import struct
from collections.abc import Sequence
from typing import Any

import numpy as np

# TensorProto.DataType
FLOAT, UINT8, INT8, UINT16, INT16, INT32, INT64, BOOL, FLOAT16, DOUBLE = (
    1, 2, 3, 4, 5, 6, 7, 9, 10, 11,
)  # fmt: skip
_DTYPES = {
    np.dtype(np.float32): FLOAT,
    np.dtype(np.uint8): UINT8,
    np.dtype(np.int8): INT8,
    np.dtype(np.uint16): UINT16,
    np.dtype(np.int16): INT16,
    np.dtype(np.int32): INT32,
    np.dtype(np.int64): INT64,
    np.dtype(np.bool_): BOOL,
    np.dtype(np.float16): FLOAT16,
    np.dtype(np.float64): DOUBLE,
}
# AttributeProto.AttributeType
_A_FLOAT, _A_INT, _A_STRING, _A_TENSOR, _A_FLOATS, _A_INTS = 1, 2, 3, 4, 6, 7

type Dim = int | str


def _varint(value: int) -> bytes:
    if value < 0:
        value += 1 << 64  # int64 в protobuf — дополнительный код на 10 байтах
    out = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        if value:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            return bytes(out)


def _key(field: int, wire: int) -> bytes:
    return _varint(field << 3 | wire)


def _int(field: int, value: int) -> bytes:
    return _key(field, 0) + _varint(value)


def _bytes(field: int, value: bytes) -> bytes:
    return _key(field, 2) + _varint(len(value)) + value


def _str(field: int, value: str) -> bytes:
    return _bytes(field, value.encode("utf-8"))


def _float(field: int, value: float) -> bytes:
    return _key(field, 5) + struct.pack("<f", value)


def _packed_ints(field: int, values: Sequence[int]) -> bytes:
    return _bytes(field, b"".join(_varint(int(v)) for v in values))


def _packed_floats(field: int, values: Sequence[float]) -> bytes:
    return _bytes(field, struct.pack(f"<{len(values)}f", *values))


def tensor_proto(array: np.ndarray, name: str) -> bytes:
    a = np.asarray(array, order="C")  # ascontiguousarray сделал бы из скаляра вектор
    if a.dtype not in _DTYPES:
        raise TypeError(f"тип {a.dtype} не поддержан")
    raw = a.astype(a.dtype.newbyteorder("<"), copy=False).tobytes()
    return (
        (_packed_ints(1, a.shape) if a.ndim else b"")
        + _int(2, _DTYPES[a.dtype])
        + _str(8, name)
        + _bytes(9, raw)
    )


def _value_info(name: str, elem: int, shape: Sequence[Dim] | None) -> bytes:
    tensor = _int(1, elem)
    if shape is not None:
        dims = b"".join(_bytes(1, _int(1, d) if isinstance(d, int) else _str(2, d)) for d in shape)
        tensor += _bytes(2, dims)
    return _str(1, name) + _bytes(2, _bytes(1, tensor))


def _attribute(name: str, value: Any) -> bytes:
    head = _str(1, name)
    if isinstance(value, bool | int | np.integer):
        return head + _int(3, int(value)) + _int(20, _A_INT)
    if isinstance(value, float | np.floating):
        return head + _float(2, float(value)) + _int(20, _A_FLOAT)
    if isinstance(value, str):
        return head + _bytes(4, value.encode("utf-8")) + _int(20, _A_STRING)
    if isinstance(value, np.ndarray):
        return head + _bytes(5, tensor_proto(value, "")) + _int(20, _A_TENSOR)
    if isinstance(value, list | tuple):
        if all(isinstance(v, int | np.integer) for v in value):
            return head + _packed_ints(8, value) + _int(20, _A_INTS)
        return head + _packed_floats(7, [float(v) for v in value]) + _int(20, _A_FLOATS)
    raise TypeError(f"атрибут {name}: тип {type(value).__name__} не поддержан")


class Graph:
    """Граф: op() добавляет узел и возвращает имя выхода (или кортеж имён); const() —
    константу. Имена промежуточных значений выдаются по порядку: v0, v1, …"""

    def __init__(self, name: str) -> None:
        self.name = name
        self._nodes: list[bytes] = []
        self._inits: list[bytes] = []
        self._inputs: list[bytes] = []
        self._outputs: list[bytes] = []
        self._consts: dict[tuple[str, tuple[int, ...], bytes], str] = {}
        self._count = 0

    def _fresh(self, prefix: str = "v") -> str:
        self._count += 1
        return f"{prefix}{self._count}"

    def input(self, name: str, dtype: Any, shape: Sequence[Dim]) -> str:
        self._inputs.append(_value_info(name, _DTYPES[np.dtype(dtype)], shape))
        return name

    def output(self, value: str, name: str, dtype: Any, shape: Sequence[Dim] | None = None) -> None:
        """Выход графа под именем name (значение value переименовывается узлом Identity)."""
        self.op("Identity", value, out=name)
        self._outputs.append(_value_info(name, _DTYPES[np.dtype(dtype)], shape))

    def const(self, value: Any, dtype: Any = None) -> str:
        """Константа; одинаковые константы — одно значение графа."""
        a = np.asarray(value, dtype=dtype)
        key = (a.dtype.str, a.shape, a.tobytes())
        if key not in self._consts:
            name = self._fresh("c")
            self._inits.append(tensor_proto(a, name))
            self._consts[key] = name
        return self._consts[key]

    def op(
        self,
        op_type: str,
        *inputs: str,
        outputs: int = 1,
        out: str | None = None,
        domain: str = "",
        **attrs: Any,
    ) -> Any:
        """Узел op_type; пустая строка во входах — пропущенный необязательный вход."""
        names = (
            [out] if out is not None and outputs == 1 else [self._fresh() for _ in range(outputs)]
        )
        body = b"".join(_str(1, i) for i in inputs)
        body += b"".join(_str(2, n) for n in names)
        body += _str(3, f"{op_type}_{len(self._nodes)}") + _str(4, op_type)
        body += b"".join(_bytes(5, _attribute(k, v)) for k, v in attrs.items())
        if domain:
            body += _str(7, domain)
        self._nodes.append(body)
        return names[0] if outputs == 1 else tuple(names)

    def model(self, opset: int = 18, metadata: dict[str, str] | None = None) -> bytes:
        graph = b"".join(_bytes(1, n) for n in self._nodes) + _str(2, self.name)
        graph += b"".join(_bytes(5, t) for t in self._inits)
        graph += b"".join(_bytes(11, i) for i in self._inputs)
        graph += b"".join(_bytes(12, o) for o in self._outputs)
        model = _int(1, 9) + _str(2, "photoranker") + _bytes(7, graph)
        model += _bytes(8, _str(1, "") + _int(2, opset))
        for k, v in (metadata or {}).items():
            model += _bytes(14, _str(1, k) + _str(2, v))
        return model
