"""얼굴 검출기.

기본은 MediaPipe Face Mesh입니다. 얼굴 랜드마크 468개와 깊이(z) 값을 주기 때문에
EAR과 머리 자세를 모두 계산할 수 있습니다.

MediaPipe를 설치하지 못한 환경을 위해 OpenCV Haar 캐스케이드 기반 대체 검출기도
넣어 두었습니다. 대체 검출기는 얼굴/눈 사각형만 찾으므로 EAR은 근사값이고
머리 자세는 제공하지 않습니다. 실행할 때 `--detector haar`로 고릅니다.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np

from .eye import EyeResult, compute_ear
from .pose import HeadPose, estimate_head_pose


@dataclass
class FaceResult:
    """한 프레임의 얼굴 분석 결과."""

    found: bool
    ear: Optional[EyeResult] = None
    pose: Optional[HeadPose] = None
    landmarks: Optional[List] = None
    backend: str = "mediapipe"


class BaseDetector:
    """검출기 공통 인터페이스."""

    name = "base"

    def detect(self, frame_bgr: np.ndarray) -> FaceResult:  # pragma: no cover - 인터페이스
        raise NotImplementedError

    def close(self) -> None:
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class MediaPipeFaceDetector(BaseDetector):
    """MediaPipe Face Mesh 기반 검출기 (기본)."""

    name = "mediapipe"

    def __init__(self, ear_threshold: float = 0.21, max_num_faces: int = 1,
                 min_detection_confidence: float = 0.5):
        try:
            import mediapipe as mp
            from mediapipe.python.solutions import face_mesh as mp_face_mesh
        except Exception as exc:  # pragma: no cover - 설치 환경 의존
            raise RuntimeError(
                "MediaPipe를 불러오지 못했습니다. `pip install -r requirements.txt`로 설치하거나 "
                "`--detector haar`로 대체 검출기를 사용하세요."
            ) from exc

        self._mp = mp
        self._face_mesh = mp_face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=max_num_faces,
            refine_landmarks=True,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=0.5,
        )
        self.ear_threshold = ear_threshold

    def detect(self, frame_bgr: np.ndarray) -> FaceResult:
        height, width = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        result = self._face_mesh.process(rgb)
        if not result.multi_face_landmarks:
            return FaceResult(found=False, backend=self.name)

        landmarks = result.multi_face_landmarks[0].landmark
        ear = compute_ear(landmarks, width, height, self.ear_threshold)
        pose = estimate_head_pose(landmarks, width, height)
        return FaceResult(found=True, ear=ear, pose=pose, landmarks=landmarks,
                          backend=self.name)

    def close(self) -> None:
        try:
            self._face_mesh.close()
        except Exception:  # pragma: no cover - 종료 중 예외는 무시
            pass


class HaarFaceDetector(BaseDetector):
    """OpenCV Haar 캐스케이드 대체 검출기.

    눈 사각형이 잡히면 눈을 뜬 것으로 보고 EAR 근사값 0.30,
    잡히지 않으면 감은 것으로 보고 0.10을 돌려줍니다. 머리 자세는 제공하지 않습니다.
    """

    name = "haar"

    OPEN_EAR = 0.30
    CLOSED_EAR = 0.10

    def __init__(self, ear_threshold: float = 0.21):
        cascade_dir = Path(cv2.data.haarcascades)
        self._face = cv2.CascadeClassifier(str(cascade_dir / "haarcascade_frontalface_default.xml"))
        self._eye = cv2.CascadeClassifier(str(cascade_dir / "haarcascade_eye.xml"))
        if self._face.empty() or self._eye.empty():
            raise RuntimeError("OpenCV Haar 캐스케이드 파일을 찾지 못했습니다.")
        self.ear_threshold = ear_threshold

    def detect(self, frame_bgr: np.ndarray) -> FaceResult:
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)
        faces = self._face.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=5,
                                            minSize=(80, 80))
        if len(faces) == 0:
            return FaceResult(found=False, backend=self.name)

        # 가장 큰 얼굴만 사용한다
        x, y, w, h = max(faces, key=lambda r: r[2] * r[3])
        upper = gray[y:y + h // 2, x:x + w]
        eyes = self._eye.detectMultiScale(upper, scaleFactor=1.1, minNeighbors=6)
        ear_value = self.OPEN_EAR if len(eyes) >= 1 else self.CLOSED_EAR
        ear = EyeResult(left=ear_value, right=ear_value, average=ear_value,
                        closed=ear_value < self.ear_threshold)
        return FaceResult(found=True, ear=ear, pose=None, backend=self.name)

    def close(self) -> None:
        pass


def create_detector(name: str, ear_threshold: float,
                    min_detection_confidence: float = 0.5) -> BaseDetector:
    """이름에 맞는 검출기를 만든다. 기본은 mediapipe."""
    if name == "haar":
        return HaarFaceDetector(ear_threshold=ear_threshold)
    return MediaPipeFaceDetector(ear_threshold=ear_threshold,
                                 min_detection_confidence=min_detection_confidence)
