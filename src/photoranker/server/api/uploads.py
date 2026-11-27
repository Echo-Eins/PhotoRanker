"""Загрузка: пакеты и объекты (docs/SERVER.md, раздел 6).

PUT куска пишет тело на диск по мере прихода, не собирая его в памяти; блок, не
пришедший за BLOCK_TIMEOUT_S, обрывает кусок (408) — зависшее соединение не держит
объект, и повтор клиента не упирается в «уже принимается»."""

import asyncio
import re
from typing import Annotated, Any

from fastapi import APIRouter, Request, Response
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, StringConstraints, model_validator
from starlette.requests import ClientDisconnect

from photoranker.i18n import tr
from photoranker.server.api import services
from photoranker.server.app import principal
from photoranker.server.objects import ChunkWriter, ObjectError, State, Status
from photoranker.server.uploads import FileDecl, Role

router = APIRouter(prefix="/api/v1", tags=["загрузка"])  # i18n: нет

BLOCK_TIMEOUT_S = 60.0
FLUSH_BYTES = 1 << 20  # блоки тела копятся до мегабайта и пишутся одним вызовом
_RANGE = re.compile(r"bytes (\d+)-(\d+)/(\d+)")

Hash = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{32}$")]


class PreviewIn(BaseModel):
    blake2b: Hash
    size: int = Field(gt=0)


class FileIn(BaseModel):
    client_path: str = Field(min_length=1, max_length=4096)
    size: int = Field(ge=0)
    mtime: str | None = Field(default=None, max_length=64)
    blake2b: Hash
    role: Role = Role.PRIMARY
    photo: Hash | None = None  # raw: кадр (photo_id), к которому относится файл
    preview: PreviewIn | None = None  # primary RAW: загружается встроенное превью

    @model_validator(mode="after")
    def roles(self) -> FileIn:
        if any(ord(c) < 32 for c in self.client_path):
            raise ValueError(tr("управляющие знаки в пути"))
        if self.role is Role.RAW and self.photo is None:
            raise ValueError(tr("у raw нужен photo — кадр, к которому он относится"))
        if self.role is not Role.RAW and self.photo not in (None, self.blake2b):
            raise ValueError(tr("photo у primary и copy — их собственный хэш"))
        if self.preview is not None and self.role is not Role.PRIMARY:
            raise ValueError(tr("preview бывает только у primary"))
        if self.role is Role.PRIMARY and self.preview is None and self.size == 0:
            raise ValueError(tr("пустой файл — не снимок"))
        return self

    def decl(self) -> FileDecl:
        return FileDecl(
            self.client_path,
            self.size,
            self.mtime,
            self.blake2b,
            self.role,
            self.photo,
            self.preview.blake2b if self.preview else None,
            self.preview.size if self.preview else None,
        )


class ShootRef(BaseModel):
    id: str | None = Field(default=None, max_length=64)
    name: str | None = Field(default=None, max_length=200)


class BatchIn(BaseModel):
    shoot: ShootRef
    files: list[FileIn] = Field(min_length=1)


@router.post("/batches")
def declare(body: BatchIn, request: Request) -> dict[str, Any]:
    """Объявить пакет: ответ говорит у каждого объекта, загружать ли его (needed), докачать
    ли с байта (partial, offset) или он уже есть (present)."""
    who = principal(request)
    batch = services(request).uploads.declare(
        [f.decl() for f in body.files],
        shoot_id=body.shoot.id,
        shoot_name=body.shoot.name,
        device_id=who.device_id,
    )
    return {"batch": batch}


@router.get("/batches")
def batches(request: Request, state: str = "open") -> dict[str, Any]:
    """Пакеты этого устройства (с этого компьютера — все): приложение после перезапуска
    находит недогруженное."""
    who = principal(request)
    s = services(request)
    sql = "SELECT id FROM batches WHERE state = ?"
    params: list[object] = [state]
    if not who.local:
        sql += " AND device_id IS ?"
        params.append(who.device_id)
    rows = s.db.catalog().fetch(sql + " ORDER BY created_at DESC LIMIT 100", params)
    return {"batches": [s.uploads.batch(r["id"]) for r in rows]}


@router.get("/batches/{batch_id}")
def batch(batch_id: str, request: Request) -> dict[str, Any]:
    return {"batch": services(request).uploads.batch(batch_id)}


@router.post("/batches/{batch_id}/commit")
def commit(batch_id: str, request: Request) -> dict[str, Any]:
    who = principal(request)
    batch = services(request).uploads.commit(batch_id, device_id=who.device_id, local=who.local)
    return {"batch": batch}


@router.delete("/batches/{batch_id}")
def abort(batch_id: str, request: Request) -> dict[str, Any]:
    who = principal(request)
    batch = services(request).uploads.abort(batch_id, device_id=who.device_id, local=who.local)
    return {"batch": batch}


def _status_headers(status: Status) -> dict[str, str]:
    headers = {"Upload-Offset": str(status.received), "Upload-State": status.state.value}
    if status.size is not None:
        headers["Upload-Length"] = str(status.size)
    return headers


def _object(object_id: str, status: Status) -> JSONResponse:
    body = {"object": {"id": object_id, **status.json()}}
    return JSONResponse(body, headers=_status_headers(status))


@router.head("/objects/{object_id}")
def object_head(object_id: str, request: Request) -> Response:
    """Откуда продолжать: Upload-Offset — сколько байт уже принято."""
    s = services(request)
    status = s.objects.status(s.db.catalog(), object_id)
    return Response(status_code=200, headers=_status_headers(status))


@router.get("/objects/{object_id}")
def object_status(object_id: str, request: Request) -> JSONResponse:
    s = services(request)
    status = s.objects.status(s.db.catalog(), object_id)
    return JSONResponse(
        {"object": {"id": object_id, **status.json()}}, headers=_status_headers(status)
    )


@router.put("/objects/{object_id}")
async def put_object(object_id: str, request: Request) -> Response:
    """Кусок объекта: Content-Range: bytes S-E/T (E — включительно), тело — ровно эти байты.
    S должно равняться уже принятому (иначе 409 и Upload-Offset); последний кусок сверяет
    хэш всего объекта с адресом."""
    s = services(request)
    who = principal(request)
    store, uploads = s.objects, s.uploads
    store.check_id(object_id)
    m = _RANGE.fullmatch(request.headers.get("content-range", "").strip())
    if m is None:
        raise ObjectError(tr("нужен заголовок Content-Range: bytes S-E/T"))
    start, end, total = (int(x) for x in m.groups())
    length = end - start + 1
    if end < start:
        raise ObjectError(tr("Content-Range: конец раньше начала"))
    if request.headers.get("content-length") != str(length):
        raise ObjectError(tr("Content-Length должен равняться длине куска из Content-Range"))

    def prepare() -> ChunkWriter | Status:
        catalog = s.db.catalog()
        current = store.status(catalog, object_id)
        if current.state is State.PRESENT:
            return current
        expected = uploads.expected_size(object_id)
        if expected is None:
            raise _Undeclared()
        if expected != total:
            raise ObjectError(
                tr(
                    "в пакете объявлен размер {expected}, в Content-Range — {total}",
                    expected=expected,
                    total=total,
                )
            )
        return store.begin(catalog, object_id, start, length, total)

    try:
        writer = await run_in_threadpool(prepare)
    except _Undeclared:
        return JSONResponse(
            {"error": tr("объект не объявлен ни в одном открытом пакете (POST /api/v1/batches)")},
            status_code=409,
        )
    if isinstance(writer, Status):  # уже есть целиком: повтор ничего не меняет
        return JSONResponse(
            {"object": {"id": object_id, **writer.json()}}, headers=_status_headers(writer)
        )
    try:
        pending = bytearray()
        stream = request.stream().__aiter__()
        while True:
            try:
                block = await asyncio.wait_for(anext(stream), BLOCK_TIMEOUT_S)
            except StopAsyncIteration:
                break
            except TimeoutError:
                return JSONResponse(
                    {"error": tr("тело куска не приходило {n} с", n=f"{BLOCK_TIMEOUT_S:.0f}")},
                    status_code=408,
                    headers={"Upload-Offset": str(start), "Connection": "close"},
                )
            pending += block
            if len(pending) >= FLUSH_BYTES:
                data, pending = bytes(pending), bytearray()
                await run_in_threadpool(writer.write, data)
        if pending:
            await run_in_threadpool(writer.write, bytes(pending))

        def finish() -> Status:
            status = writer.commit(s.db.catalog(), device_id=who.device_id)
            writer.close()  # объект свободен до импорта: импорт его не пишет
            uploads.touch(object_id)
            if status.state is State.PRESENT:
                uploads.object_ready(object_id, status)
            return status

        status = await run_in_threadpool(finish)
    except ClientDisconnect:
        return Response(status_code=499)  # клиент ушёл: ответ никто не прочтёт
    finally:
        writer.close()
    return JSONResponse(
        {"object": {"id": object_id, **status.json()}}, headers=_status_headers(status)
    )


class _Undeclared(Exception):
    pass
