"""Доменные типы: контракты между стадиями анализа, хранилищем и интерфейсом.

Все типы — неизменяемые датаклассы без ввода-вывода. Геометрия везде в каноническом
кадре (см. geometry). Сериализацию даёт photoranker.storage.codec.

    geometry   — Size, Point, Box, Disk, BoxMask, Region, Rescale, coverage()
    photo      — PhotoRecord, CaptureInfo, Orientation, Shoot, PhotoLocation
    subjects   — Detection(s), Keypoints и схемы, Face(s), Pose(s), Subject(s), FocusTarget
    sharpness  — SharpnessMap, RegionSharpness, FocusReport
    findings   — FindingCode, Finding
    series     — Embedding, Series, SeriesSet
    ranking    — FeatureVector, Contribution, PhotoVerdict, SeriesRanking, ShootRanking
"""
