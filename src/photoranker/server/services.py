"""Службы сервера и их жизнь: открыть всё при запуске, остановить в обратном порядке."""

import logging
import os
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from photoranker.atlas.service import AtlasService, photo_source
from photoranker.domain.photo import ShootId
from photoranker.pipeline.defaults import default_pipeline
from photoranker.pipeline.models import ModelRuntime, default_models_dir
from photoranker.pipeline.pipeline import Pipeline
from photoranker.pipeline.sandbox import Sandbox
from photoranker.pipeline.setup import AnalysisSetup, analysis_setup
from photoranker.refine import VlmEndpoint
from photoranker.server import albums, jobs
from photoranker.server.config import ServerConfig
from photoranker.server.db import Database
from photoranker.server.events import EventBus, RevisionWatcher
from photoranker.server.jobs import JobKind, JobRunner
from photoranker.server.objects import ObjectStore
from photoranker.server.regroup import people_enabled
from photoranker.server.restore import RestoreService
from photoranker.server.tasks import handlers, queue_stale_assessments
from photoranker.server.tls import Certificate, ensure_certificate
from photoranker.server.uploads import Uploads
from photoranker.server.warm import PreviewWarmer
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
    objects: ObjectStore
    uploads: Uploads
    sandbox: Sandbox
    atlas: AtlasService
    setup_override: Callable[[], AnalysisSetup] | None = None
    warmer: PreviewWarmer | None = None
    restore: RestoreService | None = None
    started_at: float = field(default_factory=time.time)

    def setup(self) -> AnalysisSetup:
        if self.setup_override:
            return self.setup_override()
        return _setup(self.config, people=people_enabled(self.db.catalog()))

    def close(self) -> None:
        """Остановить наблюдатель и фоновые службы, затем закрыть каталог.

        Текущий кадр задания дописывается до освобождения его соединений.
        """
        self.watcher.stop()
        self.runner.stop(timeout=None)
        self.atlas.stop()
        if self.warmer is not None:
            self.warmer.close()
        if self.restore is not None:
            self.restore.close()
        self.previews.close()
        albums.set_facts_dir(None)
        self.sandbox.close()
        self.library.close()
        self.db.close()


def torch_python(config: ServerConfig) -> Path | None:
    """Интерпретатор среды с torch (OSEDiff): явно — флаг или $PHOTORANKER_TORCH_PYTHON; иначе
    .venv-models рядом с исходниками (среда сборки моделей, tools/models_env.py)."""
    if config.torch_python is not None:
        return config.torch_python
    if env := os.environ.get("PHOTORANKER_TORCH_PYTHON"):
        return Path(env)
    root = Path(__file__).resolve().parents[3]  # src/photoranker/server → корень исходников
    for name in ("bin/python", "Scripts/python.exe"):
        candidate = root / ".venv-models" / name
        if candidate.is_file():
            return candidate
    return None


def _env_path(name: str) -> Path | None:
    value = os.environ.get(name)
    return Path(value) if value else None


def _setup(config: ServerConfig, *, people: bool = False) -> AnalysisSetup:
    """Каждое задание — заново: модели могли поставить (и узнавание — включить), пока
    сервер работает."""
    return analysis_setup(
        sharpness_mp=config.sharpness_mp,
        models_dir=config.models_dir,
        device=config.device,
        no_models=config.no_models,
        people=people,
    )


def vlm_endpoint(config: ServerConfig) -> VlmEndpoint | None:
    """Модель уточнения спорных серий; None — не задана (уточнение выключено)."""
    if not config.vlm_model:
        return None
    return VlmEndpoint(
        config.vlm_url,
        config.vlm_model,
        allow_remote=config.vlm_allow_remote,
        min_free_vram=config.vlm_min_vram,
        language="en" if config.vlm_prompt == "en" else "ru",
        crops=config.vlm_crops,
        double_check=config.vlm_double_check,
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

    objects = ObjectStore(
        data,
        max_object_bytes=config.max_object_bytes,
        max_chunk_bytes=config.max_chunk_bytes,
        min_free_bytes=config.min_free_bytes,
    )
    sandbox = Sandbox(max_memory=config.sandbox_memory_bytes)
    analysis = setup or (lambda: _setup(config, people=people_enabled(db.catalog())))
    atlas = AtlasService(data.atlas)
    albums.set_facts_dir(data.atlas / "facts")  # факты поиска по библиотеке между запусками
    runner = JobRunner(
        db,
        handlers(
            analysis,
            library,
            objects,
            workers=config.workers,
            memory_limit=config.worker_memory_bytes,
            task_timeout_s=config.task_timeout_s,
            sandbox=sandbox,
            geo_dir=config.geo_dir,
            models_dir=config.models_dir,
            atlas=atlas,
            relieve_memory=lambda: services.restore is not None and services.restore.release_idle(),
            vlm=vlm_endpoint(config),
        ),
        notify,
    )
    watcher = RevisionWatcher(db, events)
    certificate = ensure_certificate(data.tls, config.name) if config.network else None

    def analyze(shoot: ShootId, closing: bool) -> None:
        """Анализ загружаемой съёмки: идущий сам заметит новые кадры, пока пакет открыт;
        закрытие пакета ставит проход, который точно увидит всё (идущий мог уже решить
        закончиться)."""
        catalog = db.catalog()
        if not closing and jobs.active(catalog, JobKind.ANALYZE, shoot) is not None:
            return
        jobs.submit(catalog, JobKind.ANALYZE, shoot, {}, merge_running=not closing)
        runner.wake()

    uploads = Uploads(
        db,
        objects,
        sandbox,
        max_batch_files=config.max_batch_files,
        max_pixels=config.max_pixels,
        publish=events.publish,
        analyze=analyze,
    )
    services = Services(
        config,
        db,
        library,
        PreviewCache(
            previews_dir or default_cache_dir(),
            max_bytes=config.preview_cache_bytes,
            reserve_bytes=config.min_free_bytes,
        ),
        events,
        runner,
        watcher,
        certificate,
        objects,
        uploads,
        sandbox,
        atlas,
        setup,
    )

    def atlas_job() -> None:
        """Атласу нужен тяжёлый проход (полный пересчёт «Сходства», тысячи миниатюр) — задание."""
        catalog = db.catalog()
        if jobs.active(catalog, JobKind.ATLAS, None) is None:
            jobs.submit(catalog, JobKind.ATLAS, None, {})
            runner.wake()

    services.warmer = PreviewWarmer(services.previews, library.source)
    # восстановление резкости: свой процесс моделей (не анализа), поднимается к первой задаче
    services.restore = RestoreService(
        data.root / "restore",
        ModelRuntime(models_dir=config.models_dir or default_models_dir(), device=config.device),
        events.publish,
        torch_python=torch_python(config),
        torch_models_dir=_env_path("PHOTORANKER_TORCH_MODELS_DIR"),
    )
    watcher.on_change = lambda _shoot, _revision: atlas.mark_dirty()
    watcher.start()
    atlas.start(db.catalog, shown, photo_source(library), events.publish, atlas_job)
    if run_jobs:
        runner.start()

        def stale() -> None:
            """Оценки, устаревшие после обновления, — в очередь (каталог большой — потоком,
            чтобы не задерживать запуск)."""
            try:
                if queue_stale_assessments(db.catalog(), library):
                    runner.wake()
            except Exception:  # подсказка, а не условие работы сервера
                log.exception("проверка устаревших оценок")

        threading.Thread(target=stale, name="stale-assessments", daemon=True).start()
    return services
