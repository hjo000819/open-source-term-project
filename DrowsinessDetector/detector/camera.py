"""웹캠 입력 처리.

카메라를 열고 프레임을 읽는 부분만 따로 모아 두어, 데모 모드와 코드를 공유합니다.
"""
from __future__ import annotations

import sys
from typing import Optional

import cv2
import numpy as np


class CameraSource:
    """cv2.VideoCapture 래퍼. 열기 실패를 명확한 예외로 알린다."""

    def __init__(self, index: int = 0, width: int = 960, height: int = 720,
                 mirror: bool = True):
        self.index = index
        self.width = width
        self.height = height
        self.mirror = mirror
        backend = cv2.CAP_DSHOW if sys.platform.startswith("win") else 0
        self._capture = cv2.VideoCapture(index, backend) if backend else cv2.VideoCapture(index)
        self._capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self._capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        if not self._capture.isOpened():
            self._capture.release()
            raise RuntimeError(
                f"카메라 {index}번을 열 수 없습니다. 카메라가 연결되어 있는지, "
                "다른 앱이 사용 중인지 확인하세요. 웹캠이 없으면 `--demo`로 실행하세요."
            )

    def read(self) -> Optional[np.ndarray]:
        ok, frame = self._capture.read()
        if not ok or frame is None:
            return None
        if self.mirror:
            frame = cv2.flip(frame, 1)
        return frame

    def release(self) -> None:
        try:
            self._capture.release()
        except Exception:
            pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.release()
