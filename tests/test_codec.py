import io
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta, timezone

import numpy as np
import pytest

from photoranker.analysis.sharpness import SharpnessParams, compute_sharpness_map
from photoranker.domain.findings import Finding, FindingCode
from photoranker.domain.geometry import Box, BoxMask, Disk, Point
from photoranker.domain.photo import CameraId, CaptureInfo, PhotoId, TimeSource
from photoranker.domain.ranking import Contribution, PhotoVerdict, SeriesRanking, ShootRanking
from photoranker.domain.series import Embedding
from photoranker.domain.sharpness import SharpnessMap
from photoranker.domain.subjects import (
    COCO17,
    Detection,
    Detections,
    EyeObservation,
    Face,
    FocusTarget,
    Keypoints,
    Subject,
    SubjectCategory,
    Subjects,
    TargetLevel,
)
from photoranker.storage.codec import CodecError, Encoded, decode, encode, type_signature
from tests.conftest import real_luminance


def roundtrip[T](tp: type[T], value: T) -> T:
    return decode(tp, encode(value))


def test_capture_info_roundtrip_with_timezone() -> None:
    info = CaptureInfo(
        captured_at=datetime(2026, 10, 6, 14, 30, 15, 42000, tzinfo=timezone(timedelta(hours=3))),
        time_source=TimeSource.EXIF_ORIGINAL,
        camera=CameraId("Canon", "EOS R6", "0123"),
        exposure_time_s=1 / 250,
        f_number=2.8,
        iso=800,
    )
    assert roundtrip(CaptureInfo, info) == info


def _subject() -> Subject:
    kp = Keypoints(
        COCO17, np.arange(34, dtype=np.float32).reshape(17, 2), np.full(17, 0.9, np.float32)
    )
    eye = EyeObservation(Point(5, 6), 3.0, openness=0.8, confidence=0.9)
    face = Face(Box(0, 0, 20, 20), 0.95, landmarks=None, eye_left=eye, eye_right=None)
    mask = BoxMask(Box(0, 0, 40, 80), np.eye(8, 4, dtype=bool))
    return Subject(
        index=0,
        category=SubjectCategory.PERSON,
        label="person",
        box=Box(0, 0, 40, 80),
        score=0.9,
        mask=mask,
        face=face,
        keypoints=kp,
        eyes=(eye,),
        prominence=0.7,
    )


def test_subjects_with_arrays_and_unions_roundtrip() -> None:
    subjects = Subjects((_subject(),))
    encoded = encode(subjects)
    assert encoded.arrays is not None  # массивы ушли в npz, а не в JSON
    assert "$array" in encoded.body
    assert decode(Subjects, encoded) == subjects


def test_union_of_regions_keeps_concrete_type() -> None:
    for region in (
        Box(0, 0, 1, 1),
        Disk(Point(1, 1), 2.0),
        BoxMask(Box(0, 0, 2, 2), np.ones((2, 2), bool)),
    ):
        target = FocusTarget(TargetLevel.EYE, region, subject=None)
        back = roundtrip(FocusTarget, target)
        assert type(back.region) is type(region)
        assert back == target


def test_detections_findings_ranking_roundtrip() -> None:
    det = Detections("yolo-test", (Detection(SubjectCategory.ANIMAL, "dog", Box(1, 2, 3, 4), 0.5),))
    assert roundtrip(Detections, det) == det
    finding = Finding(
        FindingCode.CAMERA_SHAKE, 0.7, 0.6, None, Box(0, 0, 5, 5), {"sigma_along": 3.1}
    )
    verdict = PhotoVerdict(
        PhotoId("ab" * 16),
        rank=1,
        score=0.5,
        rejected=False,
        findings=(finding,),
        contributions=(Contribution("focus.eye_sigma_rel", -0.2, 1.5),),
        main_subject=0,
        note=None,
    )
    ranking = ShootRanking("linear-v1", (SeriesRanking(0, (verdict,), disputed=False),))
    assert roundtrip(ShootRanking, ranking) == ranking


def test_sharpness_map_roundtrip_is_exact() -> None:
    m = compute_sharpness_map(real_luminance("chelsea"), SharpnessParams(tile=32))
    back = roundtrip(SharpnessMap, m)
    assert back == m
    assert back.log_ratio.dtype == np.float16
    assert np.isnan(back.edge_sigma).any() == np.isnan(m.edge_sigma).any()


def test_embedding_validates_norm() -> None:
    v = np.ones(4, np.float32) / 2
    assert roundtrip(Embedding, Embedding("m", v)) == Embedding("m", v)
    with pytest.raises(ValueError):
        Embedding("m", np.ones(4, np.float32))


def test_decoding_is_strict() -> None:
    good = encode(Box(0, 0, 1, 1))
    with pytest.raises(CodecError):
        decode(Point, good)  # пришёл не тот тип
    with pytest.raises(CodecError):
        decode(Box, Encoded(good.body.replace('"x1"', '"xx"'), None))  # поле переименовано
    with pytest.raises(CodecError):
        decode(
            Box, Encoded('{"$type":"Box","x0":0,"y0":0,"x1":-1,"y1":1}', None)
        )  # не проходит проверку
    with pytest.raises(CodecError):  # NaN в скалярах запрещён: «нет данных» — это None
        encode(Finding(FindingCode.FOCUS_MISSED, 0.5, 0.5, None, None, {"x": float("nan")}))


def test_type_signature_tracks_structure() -> None:
    @dataclass(frozen=True)
    class A:
        x: int

    @dataclass(frozen=True)
    class B:
        x: int
        y: float | None

    assert type_signature(A) != type_signature(B)
    assert type_signature(SharpnessMap) == type_signature(SharpnessMap)
    assert "NDArray[float16]" in type_signature(SharpnessMap)


def test_datetimes_survive_without_timezone() -> None:
    naive = datetime(2026, 1, 2, 3, 4, 5)
    aware = datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC)
    for dt in (naive, aware):
        info = CaptureInfo(dt, TimeSource.FILE_MTIME, CameraId())
        assert roundtrip(CaptureInfo, info).captured_at == dt


def test_half_precision_storage_for_declared_fields() -> None:
    """Role.half: объявленное поле-массив хранится в float16 (вдвое меньше), читается как
    float32 — доменный тип приводит; без half — как есть. У эмбеддинга серий округление
    меняет сходства не больше чем на 3,5·10⁻⁵, серии те же (замер в pipeline.roles)."""
    rng = np.random.default_rng(7)
    v = rng.normal(size=6912).astype(np.float32)
    v /= np.linalg.norm(v)
    e = Embedding("m", v)
    plain, half = encode(e), encode(e, half={"vector"})
    assert plain.arrays is not None and half.arrays is not None
    with np.load(io.BytesIO(half.arrays)) as z:
        assert z["a0"].dtype == np.float16
    with np.load(io.BytesIO(plain.arrays)) as z:
        assert z["a0"].dtype == np.float32
    assert len(half.arrays) < 0.6 * len(plain.arrays)
    back = decode(Embedding, half)
    assert back.vector.dtype == np.float32 and float(back.vector @ v) > 1 - 1e-4
    assert decode(Embedding, plain) == e
