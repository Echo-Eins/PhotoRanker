"""Объявление сервера в сети: mDNS, служба _photoranker._tcp (python-zeroconf, LGPL-2.1).

Приложение видит «Найден сервер „Дом-ПК“» без ввода адреса. В объявлении — порт сети, id
сервера и начало отпечатка сертификата (чтобы приложение узнало уже сопряжённый сервер на
новом адресе); код сопряжения в сеть не объявляется никогда."""

import ipaddress
import logging
import socket

from zeroconf import InterfaceChoice, ServiceInfo, Zeroconf

log = logging.getLogger(__name__)
SERVICE = "_photoranker._tcp.local."


# Виртуальные интерфейсы: мосты контейнеров и машин, туннели и VPN. Их адреса устройствам
# домашней сети недоступны; объявлять их — значит отправить приложение по ложному адресу.
VIRTUAL = (
    "lo", "docker", "br-", "veth", "virbr", "vmnet", "vboxnet", "tun", "tap", "wg", "zt",
    "tailscale", "cni", "flannel", "podman", "utun", "vEthernet", "VirtualBox", "VMware",
)  # fmt: skip


def lan_addresses() -> list[ipaddress.IPv4Address]:
    """IPv4 физических интерфейсов. Маршрут по умолчанию для этого не годится: с VPN он
    ведёт в туннель (так на машине разработки: «в интернет» — tun0, дом — wlan0)."""
    import ifaddr

    out: list[ipaddress.IPv4Address] = []
    for adapter in ifaddr.get_adapters():
        names = (adapter.name, adapter.nice_name)
        if any(str(n).startswith(VIRTUAL) for n in names):
            continue
        for ip in adapter.ips:
            if not isinstance(ip.ip, str):
                continue  # IPv6 — кортеж; объявляем IPv4
            address = ipaddress.IPv4Address(ip.ip)
            if not (address.is_loopback or address.is_link_local) and address not in out:
                out.append(address)
    return out


class Discovery:
    def __init__(self, name: str, port: int, server_id: str, fingerprint: str) -> None:
        self.addresses = lan_addresses()
        self.info = ServiceInfo(
            SERVICE,
            f"{name}.{SERVICE}",
            port=port,
            addresses=[a.packed for a in self.addresses],
            properties={"v": "1", "id": server_id, "fp": fingerprint[:16]},
            server=f"{socket.gethostname() or 'photoranker'}.local.",
        )
        self._zc: Zeroconf | None = None

    def start(self) -> Discovery:
        try:
            # только основной интерфейс: на всех (InterfaceChoice.All) zeroconf подписывается
            # на multicast и в мостах контейнеров, и ядро упирается в igmp_max_memberships
            only = [str(a) for a in self.addresses] or InterfaceChoice.Default
            self._zc = Zeroconf(interfaces=only)
            self._zc.register_service(self.info, allow_name_change=True)
        except OSError as e:  # нет сети или порт 5353 занят — сервер работает и без объявления
            log.warning("объявление в сети не удалось: %s", e)
            self._zc = None
        return self

    def stop(self) -> None:
        if self._zc is not None:
            self._zc.unregister_service(self.info)
            self._zc.close()
            self._zc = None
