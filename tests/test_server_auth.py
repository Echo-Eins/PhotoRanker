"""Сопряжение, токены, отзыв и перебор кодов; сертификат сети (docs/SERVER.md, раздел 9)."""

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from cryptography import x509

from photoranker.server import auth
from photoranker.server.auth import DeviceKind, PairingError
from photoranker.server.datadir import DataDir
from photoranker.server.tls import ensure_certificate
from photoranker.storage.catalog import Catalog


@pytest.fixture
def catalog(tmp_path: Path) -> Catalog:
    return Catalog(tmp_path / "catalog.db")


def test_pairing_gives_a_token_once(catalog: Catalog) -> None:
    p = auth.create_pairing(catalog)
    assert len(p.code) == 6 and p.code.isdigit()
    paired = auth.pair(catalog, p.code, "  Ноутбук \n Пети ", DeviceKind.APP)
    assert paired.device.name == "Ноутбук Пети" and len(paired.token) >= 43
    assert auth.authenticate(catalog, paired.token) == paired.device
    stored = catalog.fetch("SELECT token_sha256 FROM devices")[0]["token_sha256"]
    assert paired.token not in stored and len(stored) == 64  # в каталоге — только хэш
    with pytest.raises(PairingError):
        auth.pair(catalog, p.code, "второй", DeviceKind.APP)  # код одноразовый


def test_expired_code_is_rejected(catalog: Catalog) -> None:
    p = auth.create_pairing(catalog)
    past = (datetime.now(UTC) - timedelta(seconds=1)).isoformat()
    with catalog.transaction() as conn:
        conn.execute("UPDATE pairings SET expires_at = ?", (past,))
    with pytest.raises(PairingError, match="неверный или истёкший"):
        auth.pair(catalog, p.code, "x", DeviceKind.APP)


def test_guessing_burns_the_codes_and_then_locks(catalog: Catalog) -> None:
    p = auth.create_pairing(catalog)
    wrong = f"{(int(p.code) + 1) % 1_000_000:06d}"
    for _ in range(5):
        with pytest.raises(PairingError):
            auth.pair(catalog, wrong, "x", DeviceKind.APP)
    with pytest.raises(PairingError):  # после пяти промахов настоящий код уже погашен
        auth.pair(catalog, p.code, "x", DeviceKind.APP)
    for _ in range(14):
        with pytest.raises(PairingError):
            auth.pair(catalog, "000000", "x", DeviceKind.APP)
    fresh = auth.create_pairing(catalog)
    with pytest.raises(PairingError) as e:  # 20 промахов за час — закрыто даже для верного
        auth.pair(catalog, fresh.code, "x", DeviceKind.APP)
    assert e.value.locked


def test_revoked_token_stops_working_at_once(catalog: Catalog) -> None:
    paired = auth.pair(catalog, auth.create_pairing(catalog).code, "браузер", DeviceKind.BROWSER)
    revoked = auth.revoke(catalog, paired.device.id)
    assert revoked.revoked_at is not None
    assert auth.authenticate(catalog, paired.token) is None
    assert auth.authenticate(catalog, "") is None and auth.authenticate(catalog, "x" * 43) is None
    assert [d.id for d in auth.devices(catalog)] == [paired.device.id]
    with pytest.raises(KeyError):
        auth.revoke(catalog, "dev_нет")


def test_certificate_is_stable_and_private(tmp_path: Path) -> None:
    data = DataDir(tmp_path / "data").ensure()
    first = ensure_certificate(data.tls, "Дом-ПК")
    again = ensure_certificate(data.tls, "Дом-ПК")
    assert first == again and len(first.fingerprint) == 64  # не перевыпускается: приколка
    assert first.key.stat().st_mode & 0o777 == 0o600
    assert data.root.stat().st_mode & 0o777 == 0o700
    cert = x509.load_pem_x509_certificate(first.cert.read_bytes())
    names = cert.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
    assert "localhost" in names.get_values_for_type(x509.DNSName)
    assert first.fingerprint_text.count(" ") == 15
