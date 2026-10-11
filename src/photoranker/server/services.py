"""Службы сервера и их жизнь: открыть всё при запуске, остановить в обратном порядке."""

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from photoranker.pipeline.defaults import default_pipeline
from photoranker.pipeline.pipeline import Pipeline
from photoranker.pipeline.setup import AnalysisSetup, analysis_setup
from photoranker.server import jobs
from photoranker.server.config import ServerConfig
from photoranker.server.db import Database
from photoranker.server.events import EventBus, RevisionWatcher
from photoranker.server.jobs import JobRunner
from photoranker.server.tasks import handlers
from photoranker.server.tls import Certificate, ensure_certificate
from photoranker.web.library import Library
from photoranker.web.previews import PreviewCache, default_cache_dir

log = logging.getLogger(__name__)


@dataclass
class Services:
    config: ServerConfig
    db: Database
    library: Library
    previews: PreviewCache
    events: EventBus
    runner: JobRunner
    watcher: RevisionWatcher
    certificate: Certificate | None
    setup_override: Callable[[], AnalysisSetup] | None = None
    started_at: float = field(default_factory=time.time)

    def setup(self) -> AnalysisSetup:
        return self.setup_override() if self.setup_override else _setup(self.config)

    def close(self) -> None:
        """Остановить в обратном порядке: задания (текущий кадр дописывается), наблюдатель,
        каталог."""
        self.runner.stop()
        self.watcher.stop()
        self.library.close()
        self.db.close()


def _setup(config: ServerConfig) -> AnalysisSetup:
    """Каждое задание — заново: модели могли поставить, пока сервер работает."""
    return analysis_setup(
        sharpness_mp=config.sharpness_mp,
        models_dir=config.models_dir,
        device=config.device,
        no_models=config.no_models,
    )


def start(
    config: ServerConfig,
    *,
    run_jobs: bool = True,
    setup: Callable[[], AnalysisSetup] | None = None,
    previews_dir: Path | None = None,
    display: Pipeline | None = None,
) -> Services:
    """Открыть каталог данных (миграции — с копией перед ними), службы и потоки. setup и
    previews_dir, display — подмены для тестов: свой конвейер анализа, свой кэш превью,
    свой конвейер показа (по его отпечаткам страница ищет результаты)."""
    data = config.data.ensure()
    db = Database(data.catalog, backup_dir=data.backups).open()
    catalog = db.catalog()
    if catalog.setting("server_id") is None:
        import secrets

        catalog.set_setting("server_id", secrets.token_hex(16))
    shown = display or default_pipeline(sharpness_max_megapixels=config.sharpness_mp)
    library = Library(data.catalog, shown)
    events = EventBus()

    def notify(job: jobs.Job) -> None:
        events.publish("job", job.json())

    analysis = setup or (lambda: _setup(config))
    runner = JobRunner(db, handlers(analysis, library, workers=config.workers), notify)
    watcher = RevisionWatcher(db, events)
    certificate = ensure_certificate(data.tls, config.name) if config.network else None
    services = Services(
        config,
        db,
        library,
        PreviewCache(previews_dir or default_cache_dir()),
        events,
        runner,
        watcher,
        certificate,
        setup,
    )
    watcher.start()
    if run_jobs:
        runner.start()
    return services
