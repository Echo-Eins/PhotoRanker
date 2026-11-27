"""Журнал решений (docs/SERVER.md, раздел 11): как система выбирала кадр и что происходило
со съёмкой — для панели «Как решала система» в режиме разработчика и телефона."""

from typing import Any

from fastapi import APIRouter, HTTPException, Query, Request

from photoranker.domain.photo import ShootId
from photoranker.i18n import tr
from photoranker.server import trace
from photoranker.server.api import services

router = APIRouter(prefix="/api/v1", tags=["журнал решений"])  # i18n: нет


def _shoot(request: Request, shoot_id: str) -> Any:
    shoot = services(request).db.catalog().shoot_by_id(ShootId(shoot_id))
    if shoot is None:
        raise HTTPException(404, tr("нет съёмки {id}", id=shoot_id))
    return shoot


@router.get("/shoots/{shoot_id}/photos/{photo_id}/trace")
def photo_trace(shoot_id: str, photo_id: str, request: Request) -> dict[str, Any]:
    """Шаги выбора для кадра: наблюдатели, серия, судья, сомнение, консультант, человек,
    итог; пока идёт анализ — недостающие шаги «ждут», задания съёмки — в `jobs`."""
    s = services(request)
    shoot = _shoot(request, shoot_id)
    try:
        return trace.photo_trace(
            s.db.catalog(),
            s.library.display,
            shoot,
            photo_id,
            names=s.library.client_names(shoot),
            vlm_model=s.config.vlm_model,
        )
    except KeyError as e:
        raise HTTPException(404, str(e.args[0])) from e


@router.get("/shoots/{shoot_id}/journal")
def journal(
    shoot_id: str, request: Request, limit: int = Query(300, ge=1, le=2000)
) -> dict[str, Any]:
    """Хроника съёмки по времени: загрузка, наблюдатели, серии, судья и его сомнения,
    консультант, правки и решения человека, задания; сводка цикла."""
    s = services(request)
    shoot = _shoot(request, shoot_id)
    return trace.journal(
        s.db.catalog(),
        s.library.display,
        shoot,
        names=s.library.client_names(shoot),
        limit=limit,
    )
