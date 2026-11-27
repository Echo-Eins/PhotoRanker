"""Устройства, токены и сопряжение (docs/SERVER.md, раздел 9).

- Код сопряжения — 6 цифр, живёт 5 минут, одноразовый; в каталоге — только sha256.
- Перебор: 5 неверных кодов за 5 минут гасят все действующие коды (нужен новый), 20 за
  час — сопряжение закрыто до конца часа. Миллион вариантов при пяти попытках на код —
  шанс угадать 1 к 200 000.
- Токен устройства — 256 бит (secrets), отдаётся один раз; в каталоге — только sha256, и
  украденная копия каталога токенов не раскрывает.
- Отзыв действует сразу: проверка токена каждый раз идёт в каталог.
"""

import hashlib
import hmac
import secrets
import sqlite3
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from enum import StrEnum

from photoranker.i18n import tr
from photoranker.storage.catalog import Catalog

PAIRING_TTL = timedelta(minutes=5)
FAILURES_PER_CODE_WINDOW = (5, timedelta(minutes=5))
FAILURES_PER_HOUR = 20
LAST_SEEN_STEP = timedelta(minutes=1)  # чаще не пишем: каждый запрос — не повод для записи
MAX_NAME = 64


class DeviceKind(StrEnum):
    APP = "app"  # приложение на ПК, телефон — токен в заголовке Authorization
    BROWSER = "browser"  # браузер в сети — токен в cookie сеанса


@dataclass(frozen=True, slots=True)
class Device:
    id: str
    name: str
    kind: DeviceKind
    created_at: str
    last_seen_at: str | None
    revoked_at: str | None


@dataclass(frozen=True, slots=True)
class Pairing:
    code: str
    expires_at: datetime


@dataclass(frozen=True, slots=True)
class Paired:
    device: Device
    token: str  # показывается один раз


class PairingError(Exception):
    def __init__(self, message: str, *, locked: bool = False) -> None:
        super().__init__(message)
        self.locked = locked  # перебор: закрыто на время


def _sha256(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def _now() -> datetime:
    return datetime.now(UTC)


def _device(r: sqlite3.Row) -> Device:
    return Device(
        r["id"],
        r["name"],
        DeviceKind(r["kind"]),
        r["created_at"],
        r["last_seen_at"],
        r["revoked_at"],
    )


def create_pairing(catalog: Catalog) -> Pairing:
    code = f"{secrets.randbelow(1_000_000):06d}"
    now = _now()
    with catalog.transaction() as conn:
        conn.execute(
            "INSERT INTO pairings (code_sha256, created_at, expires_at) VALUES (?, ?, ?)",
            (_sha256(code), now.isoformat(), (now + PAIRING_TTL).isoformat()),
        )
    return Pairing(code, now + PAIRING_TTL)


def pair(catalog: Catalog, code: str, name: str, kind: DeviceKind) -> Paired:
    """Обменять код на токен нового устройства. Неверный, истёкший или использованный код
    — PairingError; перебор — PairingError(locked=True). Промах записывается и при ошибке:
    исключение — после фиксации транзакции, иначе откат стёр бы счётчик перебора."""
    now = _now()
    # имя по умолчанию хранится (в списке устройств — как есть)
    name = " ".join(name.split())[:MAX_NAME] or "устройство"  # i18n: нет
    failure: PairingError | None = None
    paired: Paired | None = None
    with catalog.transaction() as conn:
        hour_ago = (now - timedelta(hours=1)).isoformat()
        conn.execute("DELETE FROM pairing_failures WHERE at < ?", (hour_ago,))
        failures = conn.execute("SELECT count(*) FROM pairing_failures").fetchone()[0]
        active = conn.execute(
            "SELECT id, code_sha256 FROM pairings WHERE used_at IS NULL AND expires_at > ?",
            (now.isoformat(),),
        ).fetchall()
        wanted = _sha256(code.strip()) if code.strip().isdigit() else ""
        match = next(
            (r["id"] for r in active if hmac.compare_digest(r["code_sha256"], wanted)), None
        )
        if failures >= FAILURES_PER_HOUR:
            failure = PairingError(
                tr("слишком много неверных кодов; попробуйте через час"), locked=True
            )
        elif match is None:
            conn.execute("INSERT INTO pairing_failures (at) VALUES (?)", (now.isoformat(),))
            limit, window = FAILURES_PER_CODE_WINDOW
            recent = conn.execute(
                "SELECT count(*) FROM pairing_failures WHERE at >= ?",
                ((now - window).isoformat(),),
            ).fetchone()[0]
            if recent >= limit:  # гасим действующие коды: дальше угадывать нечего
                conn.execute(
                    "UPDATE pairings SET used_at = ? WHERE used_at IS NULL", (now.isoformat(),)
                )
            failure = PairingError(tr("неверный или истёкший код"))
        else:
            conn.execute("UPDATE pairings SET used_at = ? WHERE id = ?", (now.isoformat(), match))
            token = secrets.token_urlsafe(32)
            device = Device(
                f"dev_{secrets.token_hex(8)}", name, kind, now.isoformat(), now.isoformat(), None
            )
            conn.execute(
                "INSERT INTO devices (id, name, kind, token_sha256, created_at, last_seen_at)"
                " VALUES (?, ?, ?, ?, ?, ?)",
                (device.id, name, kind.value, _sha256(token), device.created_at, device.created_at),
            )
            paired = Paired(device, token)
    if failure is not None:
        raise failure
    assert paired is not None
    return paired


def authenticate(catalog: Catalog, token: str) -> Device | None:
    """Устройство по токену; отозванное или неизвестное — None."""
    if not token:
        return None
    row = catalog.fetch_one(
        "SELECT * FROM devices WHERE token_sha256 = ? AND revoked_at IS NULL", (_sha256(token),)
    )
    if row is None:
        return None
    device = _device(row)
    now = _now()
    seen = device.last_seen_at
    if seen is None or now - datetime.fromisoformat(seen) >= LAST_SEEN_STEP:
        with catalog.transaction() as conn:
            conn.execute(
                "UPDATE devices SET last_seen_at = ? WHERE id = ?", (now.isoformat(), device.id)
            )
    return device


def devices(catalog: Catalog) -> list[Device]:
    return [_device(r) for r in catalog.fetch("SELECT * FROM devices ORDER BY created_at")]


def revoke(catalog: Catalog, device_id: str) -> Device:
    with catalog.transaction() as conn:
        row = conn.execute("SELECT * FROM devices WHERE id = ?", (device_id,)).fetchone()
        if row is None:
            raise KeyError(tr("нет устройства {id}", id=device_id))
        if row["revoked_at"] is None:
            conn.execute(
                "UPDATE devices SET revoked_at = ? WHERE id = ?", (_now().isoformat(), device_id)
            )
        row = conn.execute("SELECT * FROM devices WHERE id = ?", (device_id,)).fetchone()
    return _device(row)
