"""Запуск службы: локальный слушатель (HTTP, 127.0.0.1) и, с --network, слушатель сети
(HTTPS) в одном цикле asyncio; остановка по SIGINT/SIGTERM — плавная: текущий кадр
анализа дописывается, задание вернётся в очередь при следующем запуске."""

import asyncio
import contextlib
import logging
import os
import signal
import socket
import threading
from collections.abc import Callable, Iterator
from typing import BinaryIO

import uvicorn

from photoranker.server import logs
from photoranker.server.app import create_app
from photoranker.server.config import ServerConfig
from photoranker.server.discovery import Discovery
from photoranker.server.services import start

log = logging.getLogger(__name__)
# остановка: запросам — столько секунд дописаться, потом соединения закрываются
GRACE_S = 5


class _Server(uvicorn.Server):
    """Сигналы ловит serve() для обоих слушателей сразу, а не каждый слушатель сам."""

    @contextlib.contextmanager
    def capture_signals(self) -> Iterator[None]:
        yield


def local_hosts(port: int) -> list[str]:
    return [f"{h}:{port}" for h in ("127.0.0.1", "localhost", "[::1]")]


def port_busy(host: str, port: int) -> bool:
    with socket.socket() as probe:
        return probe.connect_ex((host if host != "0.0.0.0" else "127.0.0.1", port)) == 0


def private_stdin() -> BinaryIO:
    """Забрать stdin себе, а процессу (и его детям) — пустой ввод.

    В Windows поток, ждущий чтения из синхронной трубы stdin, блокирует её дублирование:
    subprocess при каждом запуске наследует стандартный ввод (DuplicateHandle), и любой
    дочерний процесс — git для версии в /health, процесс моделей — висел бы, пока приложение
    держит трубу открытой. Поэтому трубу читает только своя копия, а стандартный ввод —
    NUL."""
    own = os.dup(0)  # копия не наследуется детьми
    null = os.open(os.devnull, os.O_RDONLY)
    os.dup2(null, 0)
    os.close(null)
    if os.name == "nt":  # subprocess берёт стандартный ввод через GetStdHandle
        import ctypes
        import msvcrt

        ctypes.windll.kernel32.SetStdHandle(-10, msvcrt.get_osfhandle(0))  # type: ignore[attr-defined]
    return os.fdopen(own, "rb", buffering=0)


def _wait_for_eof(
    loop: asyncio.AbstractEventLoop, stop: Callable[[], None], pipe: BinaryIO
) -> None:
    """Читать трубу до конца: приложение на ПК закрыло её (выход) или его не стало —
    плавная остановка, как по SIGTERM."""
    with contextlib.suppress(OSError, ValueError):
        while pipe.read(4096):
            pass
    log.info("stdin закрыт — остановка")
    with contextlib.suppress(RuntimeError):  # цикл уже закрыт
        loop.call_soon_threadsafe(stop)


def serve(config: ServerConfig) -> None:
    # до запуска служб: их потоки и процессы не должны унаследовать трубу приложения
    pipe = private_stdin() if config.stop_on_stdin_eof else None
    logs.setup(config.data.ensure().logs)
    services = start(config)
    app = create_app(services, local_hosts=local_hosts(config.port))
    servers = [
        _Server(
            uvicorn.Config(
                app,
                host=config.host,
                port=config.port,
                log_level="warning",
                lifespan="off",
                timeout_graceful_shutdown=GRACE_S,
            )
        )
    ]
    discovery = None
    if config.network:
        cert = services.certificate
        assert cert is not None
        servers.append(
            _Server(
                uvicorn.Config(
                    app,
                    host=config.network_host,
                    port=config.network_port,
                    ssl_certfile=str(cert.cert),
                    ssl_keyfile=str(cert.key),
                    log_level="warning",
                    lifespan="off",
                    timeout_graceful_shutdown=GRACE_S,
                )
            )
        )
        server_id = services.db.catalog().setting("server_id") or ""
        discovery = Discovery(config.name, config.network_port, server_id, cert.fingerprint).start()

    async def run() -> None:
        loop = asyncio.get_running_loop()

        def stop() -> None:
            # потоки событий (SSE) не кончаются сами: без закрытия слушатель ждал бы их вечно,
            # и остановка не дошла бы до заданий
            services.events.close()
            for s in servers:
                s.should_exit = True

        for sig in (signal.SIGINT, signal.SIGTERM):
            with contextlib.suppress(NotImplementedError):  # Windows: только Ctrl+C ниже
                loop.add_signal_handler(sig, stop)
        if pipe is not None:
            threading.Thread(
                target=_wait_for_eof, args=(loop, stop, pipe), name="stdin-eof", daemon=True
            ).start()
        await asyncio.gather(*(s.serve() for s in servers))

    log.info("сервер запущен: %s", ", ".join(f"{s.config.host}:{s.config.port}" for s in servers))
    try:
        asyncio.run(run())
    except KeyboardInterrupt:
        pass
    finally:
        if discovery is not None:
            discovery.stop()
        services.close()
        log.info("сервер остановлен")
