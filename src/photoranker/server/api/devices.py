"""Устройства и сопряжение (docs/SERVER.md, раздел 9)."""

import html
from typing import Any, Literal
from urllib.parse import urlencode

import segno
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, Field

from photoranker.i18n import lang, tr
from photoranker.server import auth
from photoranker.server.api import services
from photoranker.server.app import SESSION_COOKIE, LocalOnly, principal
from photoranker.server.auth import DeviceKind, PairingError

router = APIRouter(prefix="/api/v1", tags=["устройства"])  # i18n: нет
page = APIRouter(include_in_schema=False)


def device_json(d: auth.Device) -> dict[str, Any]:
    return {
        "id": d.id,
        "name": d.name,
        "kind": d.kind.value,
        "created_at": d.created_at,
        "last_seen_at": d.last_seen_at,
        "revoked_at": d.revoked_at,
    }


class PairIn(BaseModel):
    code: str = Field(min_length=1, max_length=12)
    name: str = Field(default="", max_length=200)
    kind: Literal["app", "browser"] = "app"


@router.post("/pairings")
def create_pairing(request: Request, _: LocalOnly) -> dict[str, Any]:
    """Новый код сопряжения — только с этого компьютера. QR несёт адрес, код и отпечаток
    сертификата: приложение приколет сертификат, не спрашивая человека."""
    s = services(request)
    pairing = auth.create_pairing(s.db.catalog())
    cert = s.certificate
    query = {"code": pairing.code, "name": s.config.name}
    if cert is not None:
        from photoranker.server.discovery import lan_addresses

        query["fp"] = cert.fingerprint
        query["port"] = str(s.config.network_port)
        # адреса — как у mDNS (физические интерфейсы): приложение подключается без поиска
        query["hosts"] = ",".join(str(a) for a in lan_addresses())
    uri = f"photoranker://pair?{urlencode(query)}"
    return {
        "code": pairing.code,
        "expires_at": pairing.expires_at.isoformat(),
        "uri": uri,
        "qr_svg": segno.make(uri, error="m").svg_inline(scale=4),
        "fingerprint": None if cert is None else cert.fingerprint_text,
        "network": s.config.network,
    }


@router.post("/pair")
def pair(body: PairIn, request: Request) -> JSONResponse:
    """Обмен кода на токен. Приложению токен отдаётся в ответе (один раз); браузеру — в
    cookie сеанса: HttpOnly (недоступна скриптам), Secure, SameSite=Strict."""
    s = services(request)
    kind = DeviceKind(body.kind)
    try:
        paired = auth.pair(s.db.catalog(), body.code, body.name, kind)
    except PairingError as e:
        return JSONResponse({"error": str(e)}, status_code=429 if e.locked else 403)
    if kind is DeviceKind.APP:
        return JSONResponse({"device": device_json(paired.device), "token": paired.token})
    response = JSONResponse({"device": device_json(paired.device)})
    response.set_cookie(
        SESSION_COOKIE,
        paired.token,
        max_age=10 * 365 * 24 * 3600,
        httponly=True,
        secure=not principal(request).local,
        samesite="strict",
    )
    return response


@router.get("/devices")
def list_devices(request: Request, _: LocalOnly) -> dict[str, Any]:
    return {"devices": [device_json(d) for d in auth.devices(services(request).db.catalog())]}


@router.get("/devices/me")
def me(request: Request) -> dict[str, Any]:
    p = principal(request)
    return {"local": p.local, "device": None if p.device is None else device_json(p.device)}


@router.delete("/devices/{device_id}")
def revoke(device_id: str, request: Request) -> dict[str, Any]:
    """Отозвать: с этого компьютера — любое, по сети — только себя (выход)."""
    p = principal(request)
    if not p.local and p.device_id != device_id:
        raise HTTPException(403, tr("чужое устройство отзывается только на компьютере сервера"))
    s = services(request)
    try:
        device = auth.revoke(s.db.catalog(), device_id)
    except KeyError as e:
        raise HTTPException(404, str(e.args[0])) from e
    s.events.publish("device", {"id": device_id, "revoked": True}, audience=device_id)
    s.events.disconnect(device_id)
    return {"device": device_json(device)}


@page.get("/pair", response_class=HTMLResponse)
def pair_page(request: Request) -> str:
    """Вход браузера в сети: код с экрана сервера → cookie сеанса → библиотека. Язык —
    cookie страницы (если браузер уже бывал на ней) или русский."""
    name = html.escape(services(request).config.name)
    t = {
        "title": tr("Вход — PhotoRanker"),
        "server": tr("Сервер «{name}»", name=name),
        "hint": tr("Введите код с экрана сервера: «Сервер → Новое устройство»."),
        "code": tr("6 цифр"),
        "device": tr("Имя этого устройства"),
        "enter": tr("Войти"),
    }
    t = {k: v if k == "server" else html.escape(v) for k, v in t.items()}
    return f"""<!doctype html><html lang={lang()}><meta charset=utf-8>
<meta name=viewport content="width=device-width">
<title>{t["title"]}</title>
<style>body{{font:16px system-ui;max-width:24rem;margin:15vh auto;padding:0 1rem;line-height:1.5}}
input,button{{font:inherit;padding:.5rem;width:100%;box-sizing:border-box;margin:.25rem 0}}
.err{{color:#c33}}</style>
<h1>{t["server"]}</h1>
<p>{t["hint"]}</p>
<form id=f><input id=code inputmode=numeric autocomplete=one-time-code maxlength=6
placeholder="{t["code"]}" required><input id=name placeholder="{t["device"]}" maxlength=64>
<button>{t["enter"]}</button><p class=err id=e></p></form>
<script>
const $ = (id) => document.getElementById(id);
$('f').onsubmit = async (ev) => {{
  ev.preventDefault();
  const body = {{code: $('code').value, name: $('name').value || navigator.userAgent.slice(0, 60),
    kind: 'browser'}};
  const r = await fetch('/api/v1/pair', {{method: 'POST', body: JSON.stringify(body),
    headers: {{'Content-Type': 'application/json', 'X-PhotoRanker': '1'}}}});
  if (r.ok) location.href = '/'; else $('e').textContent = (await r.json()).error;
}};
</script>"""
