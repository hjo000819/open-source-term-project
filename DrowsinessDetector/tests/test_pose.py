"""머리 자세(고개 숙임) 추정 테스트.

정준 얼굴 모델을 알려진 각도로 회전시켜 2D로 투영한 뒤,
그 점들로부터 각도를 다시 계산해 복원되는지 확인한다.
"""
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from detector.pose import (
    CANONICAL_FACE_POINTS,
    POSE_LANDMARKS,
    angle_from_rotation,
    estimate_head_pose,
    smooth_angle,
)

WIDTH, HEIGHT = 640, 480


def _rotation(pitch_deg=0.0, yaw_deg=0.0, roll_deg=0.0):
    ax, ay, az = np.radians([pitch_deg, -yaw_deg, roll_deg])
    rx = np.array([[1, 0, 0], [0, np.cos(ax), -np.sin(ax)], [0, np.sin(ax), np.cos(ax)]])
    ry = np.array([[np.cos(ay), 0, np.sin(ay)], [0, 1, 0], [-np.sin(ay), 0, np.cos(ay)]])
    rz = np.array([[np.cos(az), -np.sin(az), 0], [np.sin(az), np.cos(az), 0], [0, 0, 1]])
    return rz @ ry @ rx


def projected_landmarks(pitch=0.0, yaw=0.0, roll=0.0, noise=0.0):
    """정준 모델을 회전·투영해 랜드마크 목록(정규화 좌표)을 만든다."""
    rotation = _rotation(pitch, yaw, roll)
    rvec, _ = cv2.Rodrigues(rotation)
    rng = np.random.default_rng(0)
    points = CANONICAL_FACE_POINTS + rng.normal(0, noise, CANONICAL_FACE_POINTS.shape)
    image_points, _ = cv2.projectPoints(
        points, rvec, np.array([[0.0], [0.0], [60.0]]),
        np.array([[WIDTH, 0, WIDTH / 2], [0, WIDTH, HEIGHT / 2], [0, 0, 1]], dtype=np.float64),
        np.zeros((5, 1)),
    )
    image_points = image_points.reshape(-1, 2)

    landmarks = [SimpleNamespace(x=0.5, y=0.5, z=0.0) for _ in range(468)]
    for idx, (px, py) in zip(POSE_LANDMARKS, image_points):
        landmarks[idx] = SimpleNamespace(x=float(px / WIDTH), y=float(py / HEIGHT), z=0.0)
    return landmarks


@pytest.mark.parametrize("pitch", [-15, 0, 10, 20, 30])
def test_pitch_recovered_from_synthetic_face(pitch):
    pose = estimate_head_pose(projected_landmarks(pitch=pitch), WIDTH, HEIGHT)
    assert pose is not None
    assert pose.pitch == pytest.approx(pitch, abs=2.0)


def test_positive_pitch_means_head_down():
    """+pitch는 고개를 숙인 자세요, -pitch는 든 자세여야 한다."""
    down = estimate_head_pose(projected_landmarks(pitch=25), WIDTH, HEIGHT)
    up = estimate_head_pose(projected_landmarks(pitch=-25), WIDTH, HEIGHT)
    assert down.pitch > 20
    assert up.pitch < -20


@pytest.mark.parametrize("yaw", [-20, 0, 20])
def test_yaw_recovered(yaw):
    pose = estimate_head_pose(projected_landmarks(yaw=yaw), WIDTH, HEIGHT)
    assert pose is not None
    assert pose.yaw == pytest.approx(yaw, abs=2.0)


def test_roll_follows_eye_line():
    pose = estimate_head_pose(projected_landmarks(roll=10), WIDTH, HEIGHT)
    assert pose is not None
    assert pose.roll == pytest.approx(10, abs=2.0)


def test_returns_none_when_points_too_close():
    """얼굴이 너무 작게 잡히면(NaN/한 점) 자세를 계산하지 않는다."""
    flat = [SimpleNamespace(x=0.5, y=0.5, z=0.0) for _ in range(468)]
    assert estimate_head_pose(flat, WIDTH, HEIGHT) is None


def test_smooth_angle_keeps_previous_when_missing():
    assert smooth_angle(None, 20.0, 0.5) == 20.0
    assert smooth_angle(20.0, None, 0.5) == 20.0
    assert smooth_angle(10.0, 20.0, 0.5) == pytest.approx(15.0)
    assert smooth_angle(10.0, 20.0, 1.0) == pytest.approx(20.0)


def test_angle_from_rotation_is_zero_for_identity():
    pose = angle_from_rotation(np.eye(3), eye_line_roll=0.0)
    assert pose.pitch == pytest.approx(0.0, abs=1e-6)
    assert pose.yaw == pytest.approx(0.0, abs=1e-6)
