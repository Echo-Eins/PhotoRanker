"""Маршруты API v1 по темам; общий доступ к службам сервера."""

from fastapi import Request

from photoranker.server.services import Services


def services(request: Request) -> Services:
    s: Services = request.app.state.services
    return s
