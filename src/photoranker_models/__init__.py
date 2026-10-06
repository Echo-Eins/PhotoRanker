"""Процесс моделей PhotoRanker: отдельный интерпретатор со своей средой (torch, ultralytics).

Совместим с Python 3.12 и не импортирует photoranker: приложение на 3.14 общается с ним
через photoranker_models.protocol.
"""
