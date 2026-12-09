"""머리 자세(고개 숙임) 추정.

얼굴 랜드마크 12개를 MediaPipe의 **정준 얼굴 모델**(canonical face model) 3D 좌표와
대응시켜 `cv2.solvePnP`로 회전을 풀고, 얼굴이 향하는 방향 벡터에서
pitch(고개 숙임) / yaw(좌우 회전) / roll(갸우뚱)을 구합니다.

- pitch > 0 : 고개를 아래로 숙인 상태 (카메라 축 기준)
- yaw   > 0 : 화면 기준 오른쪽으로 고개를 돌린 상태
- roll       : 두 눈을 잇는 선의 기울기(도)

같은 사람이라도 얼굴형과 카메라 위치에 따라 정면일 때의 값이 0이 아닐 수 있어,
앱에서는 시작할 때의 정면 자세를 기준값으로 잡아 빼는 보정(캘리브레이션)을 합니다.

3D 기준 좌표 출처: MediaPipe canonical_face_model.obj (Apache-2.0).
좌표계는 OpenCV 카메라 좌표(x: 오른쪽, y: 아래, z: 카메라 앞쪽)로 변환해 두었습니다.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import cv2
import numpy as np

# 정면 얼굴의 3D 기준점 (mm, OpenCV 카메라 좌표계)
# 순서: 코끝, 콧대, 미간, 턱, 왼눈 바깥, 오른눈 바깥, 왼눈 안쪽, 오른눈 안쪽, 입꼬리 좌우, 윗입술, 아랫입술
POSE_LANDMARKS: Sequence[int] = (1, 6, 168, 152, 33, 263, 133, 362, 61, 291, 13, 14)

CANONICAL_FACE_POINTS = np.array(
    [
        (0.000, 1.127, -7.476),    # 1   코끝
        (0.000, -2.473, -5.789),   # 6   콧대
        (0.000, -3.271, -5.236),   # 168 미간
        (0.000, 9.403, -4.264),    # 152 턱
        (-4.446, -2.664, -3.173),  # 33  왼눈 바깥
        (4.446, -2.664, -3.173),   # 263 오른눈 바깥
        (-1.856, -2.585, -3.758),  # 133 왼눈 안쪽
        (1.856, -2.585, -3.758),   # 362 오른눈 안쪽
        (-2.456, 4.343, -4.284),   # 61  입꼬리 왼쪽
        (2.456, 4.343, -4.284),    # 291 입꼬리 오른쪽
        (0.000, 3.994, -5.219),    # 13  윗입술
        (0.000, 4.542, -5.405),    # 14  아랫입술
    ],
    dtype=np.float64,
)

# 롤 계산에 쓰는 두 눈 바깥 점 (POSE_LANDMARKS 안에서의 위치)
_LEFT_EYE_OUTER = 4
_RIGHT_EYE_OUTER = 5


@dataclass(frozen=True)
class HeadPose:
    """한 프레임의 머리 자세 (단위: 도)."""

    pitch: float
    yaw: float
    roll: float


def _landmark_points(landmarks, width: int, height: int) -> np.ndarray:
    """POSE_LANDMARKS에 해당하는 랜드마크를 픽셀 좌표 (N,2) 배열로 만든다."""
    return np.array(
        [[landmarks[i].x * width, landmarks[i].y * height] for i in POSE_LANDMARKS],
        dtype=np.float64,
    )


def _camera_matrix(width: int, height: int, focal_scale: float = 1.0) -> np.ndarray:
    """카메라 내부 파라미터. 초점거리는 화면 너비 기준으로 근사한다."""
    focal = width * focal_scale
    return np.array(
        [[focal, 0.0, width / 2.0], [0.0, focal, height / 2.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )


def angle_from_rotation(rotation: np.ndarray, eye_line_roll: float) -> HeadPose:
    """회전 행렬에서 pitch/yaw를, 눈 선에서 roll을 구한다."""
    normal = rotation @ np.array([0.0, 0.0, -1.0])  # 얼굴이 향하는 방향
    pitch = float(np.degrees(np.arcsin(np.clip(normal[1], -1.0, 1.0))))
    yaw = float(np.degrees(np.arctan2(normal[0], -normal[2])))
    return HeadPose(pitch=pitch, yaw=yaw, roll=float(eye_line_roll))


def estimate_head_pose(landmarks, width: int, height: int,
                       focal_scale: float = 1.0) -> Optional[HeadPose]:
    """랜드마크에서 머리 자세를 추정한다. 실패하면 None."""
    try:
        points_2d = _landmark_points(landmarks, width, height)
    except (IndexError, AttributeError):
        return None

    # 점이 화면 안에 충분히 퍼져 있어야 자세가 안정적으로 풀린다
    if not np.isfinite(points_2d).all():
        return None
    if np.ptp(points_2d[:, 0]) < 8 or np.ptp(points_2d[:, 1]) < 8:
        return None

    camera = _camera_matrix(width, height, focal_scale)
    dist = np.zeros((5, 1))
    rotation = None
    for flag in (cv2.SOLVEPNP_ITERATIVE, cv2.SOLVEPNP_SQPNP):
        try:
            ok, rvec, tvec = cv2.solvePnP(
                CANONICAL_FACE_POINTS, points_2d, camera, dist, flags=flag
            )
        except cv2.error:
            continue
        if not ok or not np.isfinite(rvec).all() or not np.isfinite(tvec).all():
            continue
        # 얼굴이 카메라 뒤에 있거나 비현실적으로 멀면 잘못된 해로 본다
        distance = float(np.linalg.norm(tvec))
        if distance < 50.0 or distance > 5000.0:
            continue
        rotation, _ = cv2.Rodrigues(rvec)
        break

    if rotation is None:
        return None

    # 롤: 두 눈 바깥 점을 잇는 선의 기울기. 얼굴이 돌아가도 비교적 안정적이다.
    eye_line = points_2d[_RIGHT_EYE_OUTER] - points_2d[_LEFT_EYE_OUTER]
    roll = float(np.degrees(np.arctan2(eye_line[1], eye_line[0])))

    return angle_from_rotation(rotation, roll)


def smooth_angle(previous: Optional[float], current: Optional[float],
                 alpha: float) -> Optional[float]:
    """지수평활(EMA). 검출이 끊기면(None) 이전 값을 유지한다."""
    if current is None:
        return previous
    if previous is None:
        return current
    return alpha * current + (1.0 - alpha) * previous
