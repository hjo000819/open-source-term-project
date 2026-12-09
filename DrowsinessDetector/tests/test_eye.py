"""눈 감김(EAR) 계산 테스트."""
from types import SimpleNamespace

import pytest

from detector.eye import (
    LEFT_EYE,
    RIGHT_EYE,
    compute_ear,
    eye_aspect_ratio,
)


def opened_eye(width: float = 40.0, height: float = 12.0):
    """뜬 눈 모양의 6점 (p1 왼쪽, p4 오른쪽, 위/아래 2점씩)."""
    return [
        (0.0, 0.0),                 # p1
        (width / 3, -height),       # p2
        (2 * width / 3, -height),   # p3
        (width, 0.0),               # p4
        (2 * width / 3, height),    # p5
        (width / 3, height),        # p6
    ]


def test_open_eye_ratio():
    ear = eye_aspect_ratio(opened_eye(40, 12))
    assert ear == pytest.approx(0.6, abs=1e-6)  # (12+12) / (2*20)


def test_closed_eye_ratio_is_small():
    ear = eye_aspect_ratio(opened_eye(40, 1.5))
    assert ear < 0.1


def test_invalid_points_return_zero():
    assert eye_aspect_ratio([]) == 0.0
    assert eye_aspect_ratio([(0, 0), (1, 1)]) == 0.0
    # 가로 길이가 0이면 0으로 나누지 않고 0을 돌려준다
    assert eye_aspect_ratio([(5, 5)] * 6) == 0.0


def _fake_landmarks(ear_scale: float = 1.0):
    """Face Mesh 랜드마크를 흉내 낸 객체 목록 (468개)."""
    landmarks = [SimpleNamespace(x=0.5, y=0.5, z=0.0) for _ in range(478)]
    for eye in (LEFT_EYE, RIGHT_EYE):
        # 눈 하나를 0.30 근처가 되도록 배치한다
        height = 0.009 * ear_scale
        xs = [0.40, 0.42, 0.44, 0.46, 0.44, 0.42]
        ys = [0.50, 0.50 - height, 0.50 - height, 0.50, 0.50 + height, 0.50 + height]
        for idx, x, y in zip(eye, xs, ys):
            landmarks[idx] = SimpleNamespace(x=x, y=y, z=0.0)
    return landmarks


def test_compute_ear_from_landmarks():
    landmarks = _fake_landmarks(ear_scale=1.0)
    result = compute_ear(landmarks, width=1000, height=1000, threshold=0.21)
    assert 0.2 < result.average < 0.4
    assert result.closed is False
    assert result.left == pytest.approx(result.right, abs=1e-6)


def test_compute_ear_detects_closed_eye():
    landmarks = _fake_landmarks(ear_scale=0.15)
    result = compute_ear(landmarks, width=1000, height=1000, threshold=0.21)
    assert result.average < 0.21
    assert result.closed is True
