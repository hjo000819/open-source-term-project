"""눈 감김 정도(EAR, Eye Aspect Ratio) 계산.

EAR은 눈꺼풀 위·아래 점 6개로 만든 비율로, 눈을 뜨면 0.25~0.35,
감으면 0.10 아래로 떨어집니다. 얼굴 크기와 카메라 거리에 영향을 받지 않도록
눈 가로 길이로 세로 길이를 나눈 값입니다.

    EAR = (|p2-p6| + |p3-p5|) / (2 * |p1-p4|)

참고: Soukupová & Čech (2016), "Real-Time Eye Blink Detection using Facial Landmarks".
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence, Tuple

import numpy as np

# MediaPipe Face Mesh에서 눈꺼풀 윤곽을 이루는 랜드마크 번호
# (p1: 바깥쪽, p2~p3: 위쪽, p4: 안쪽, p5~p6: 아래쪽)
LEFT_EYE = (33, 160, 158, 133, 153, 144)
RIGHT_EYE = (362, 385, 387, 263, 373, 380)


@dataclass(frozen=True)
class EyeResult:
    """한 프레임의 눈 감김 측정 결과 (EAR과 눈 감김 여부)."""

    left: float
    right: float
    average: float
    closed: bool


def eye_aspect_ratio(points: Sequence[Sequence[float]]) -> float:
    """눈 윤곽 6점(픽셀 좌표)의 EAR을 계산한다.

    점이 6개가 아니거나 가로 길이가 0에 가까우면 0.0을 돌려준다.
    """
    if points is None or len(points) != 6:
        return 0.0
    p = np.asarray(points, dtype=np.float64)
    width = float(np.linalg.norm(p[0] - p[3]))
    if width < 1e-6:
        return 0.0
    vertical = float(np.linalg.norm(p[1] - p[5]) + np.linalg.norm(p[2] - p[4]))
    ear = vertical / (2.0 * width)
    # 비정상 검출로 큰 값이 나오는 것을 막는다
    return float(np.clip(ear, 0.0, 1.0))


def _eye_points(landmarks, indices: Tuple[int, ...], width: int, height: int):
    """정규화 랜드마크를 픽셀 좌표 6점으로 바꾼다."""
    return [
        (landmarks[i].x * width, landmarks[i].y * height)
        for i in indices
    ]


def compute_ear(landmarks, width: int, height: int, threshold: float) -> EyeResult:
    """Face Mesh 랜드마크에서 양쪽 눈 EAR과 평균, 감김 여부를 구한다."""
    left = eye_aspect_ratio(_eye_points(landmarks, LEFT_EYE, width, height))
    right = eye_aspect_ratio(_eye_points(landmarks, RIGHT_EYE, width, height))
    average = (left + right) / 2.0
    return EyeResult(left=left, right=right, average=average, closed=average < threshold)
