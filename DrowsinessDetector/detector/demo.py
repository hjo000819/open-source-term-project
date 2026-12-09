"""웹캠 없이 동작을 확인하는 데모 모드.

실제 카메라 대신 '대본'에 따라 눈 감김과 고개 숙임이 일어나는 합성 영상을 만들고,
같은 시점의 EAR·머리 자세 값을 함께 내보냅니다. 상태 판정, 경고, CSV 기록은
실제 카메라 모드와 똑같은 코드가 처리하므로 데모만으로 전체 흐름을 확인할 수 있습니다.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, Optional

import cv2
import numpy as np

from .config import Config


@dataclass
class DemoFrame:
    """데모 한 프레임: 영상과 그 프레임의 측정값."""

    t: float
    frame: np.ndarray
    ear: float
    pitch: float
    yaw: float
    roll: float


# 대본: (시작 시각, 설명, EAR, pitch, yaw, roll)
# 값은 구간 안에서 선형으로 이어지도록 계산한다.
TIMELINE = [
    (0.0, "정상", 0.30, 0.0, 0.0, 0.0),
    (4.0, "깜빡임", 0.10, 0.0, 0.0, 0.0),
    (4.25, "정상", 0.30, 0.0, 0.0, 0.0),
    (8.0, "눈 감김", 0.09, 2.0, 0.0, -1.0),
    (12.5, "정상", 0.30, 0.0, 0.0, 0.0),
    (16.0, "고개 숙임", 0.26, 30.0, 3.0, 1.0),
    (21.0, "정상", 0.30, 0.0, 0.0, 0.0),
    (24.0, "눈 감김 + 고개 숙임", 0.08, 31.0, 2.0, -2.0),
    (31.0, "정상", 0.30, 0.0, 0.0, 0.0),
    (34.0, "종료", 0.30, 0.0, 0.0, 0.0),
]


class DemoScenario:
    """시간에 따른 합성 측정값과 합성 영상을 만들어 준다."""

    RAMP_SECONDS = 0.3  # 값이 바뀔 때 부드럽게 옮겨 가는 시간

    def __init__(self, config: Config, fps: int = 30, draw_frames: bool = True):
        self.config = config
        self.fps = max(1, fps)
        self.draw_frames = draw_frames
        self.duration = TIMELINE[-1][0]
        self._size = (config.frame_width, config.frame_height)
        self._backgrounds = {}

    # ------------------------------------------------------------------ 대본
    def state_at(self, t: float) -> tuple:
        """t초 시점의 (EAR, pitch, yaw, roll)을 구한다.

        대본의 각 구간은 '그 시각부터 새 값'이라는 뜻이고, 값이 갑자기 튀지 않도록
        구간이 바뀌는 직전 RAMP_SECONDS 동안만 선형으로 옮겨 간다.
        """
        t = min(max(t, 0.0), self.duration)
        previous = TIMELINE[0]
        for current in TIMELINE[1:]:
            if t < current[0]:
                ramp_start = max(previous[0], current[0] - self.RAMP_SECONDS)
                if t < ramp_start:
                    return previous[2], previous[3], previous[4], previous[5]
                ratio = (t - ramp_start) / max(1e-6, current[0] - ramp_start)
                ear = previous[2] + (current[2] - previous[2]) * ratio
                pitch = previous[3] + (current[3] - previous[3]) * ratio
                yaw = previous[4] + (current[4] - previous[4]) * ratio
                roll = previous[5] + (current[5] - previous[5]) * ratio
                return ear, pitch, yaw, roll
            previous = current
        last = TIMELINE[-1]
        return last[2], last[3], last[4], last[5]

    def frames(self, limit: Optional[float] = None) -> Iterator[DemoFrame]:
        """대본 전체(또는 limit 초까지)를 프레임 단위로 내보낸다."""
        end = self.duration if limit is None else min(limit, self.duration)
        steps = int(end * self.fps)
        for i in range(steps):
            t = i / self.fps
            ear, pitch, yaw, roll = self.state_at(t)
            frame = self.render(t, ear, pitch, roll) if self.draw_frames else self._blank()
            yield DemoFrame(t=t, frame=frame, ear=ear, pitch=pitch, yaw=yaw, roll=roll)

    # ------------------------------------------------------------------ 영상
    def _blank(self) -> np.ndarray:
        width, height = self._size
        return np.zeros((height, width, 3), dtype=np.uint8)

    def _background(self) -> np.ndarray:
        """웹캠 화면처럼 보이는 어두운 방 배경을 한 번만 그려 둔다."""
        if "bg" in self._backgrounds:
            return self._backgrounds["bg"]

        width, height = self._size
        image = np.zeros((height, width, 3), dtype=np.uint8)
        top = np.array([42, 40, 38], dtype=np.float32)
        bottom = np.array([20, 19, 19], dtype=np.float32)
        for y in range(height):
            ratio = y / max(1, height - 1)
            image[y, :] = (top * (1 - ratio) + bottom * ratio).astype(np.uint8)

        # 뒤쪽 벽의 흐릿한 사각형(창문/스위치)과 책상
        cv2.rectangle(image, (int(width * 0.72), int(height * 0.18)),
                      (int(width * 0.90), int(height * 0.46)), (54, 52, 50), -1)
        cv2.rectangle(image, (int(width * 0.72), int(height * 0.18)),
                      (int(width * 0.90), int(height * 0.46)), (66, 64, 62), 2)
        cv2.rectangle(image, (0, int(height * 0.80)), (width, height), (34, 32, 30), -1)
        # 모니터 불빛
        glow = np.zeros_like(image)
        cv2.ellipse(glow, (int(width * 0.30), int(height * 0.55)),
                    (int(width * 0.30), int(height * 0.35)), 0, 0, 360, (70, 78, 88), -1)
        image = cv2.addWeighted(image, 1.0, cv2.GaussianBlur(glow, (0, 0), 60), 0.55, 0)
        self._backgrounds["bg"] = image
        return image

    def render(self, t: float, ear: float, pitch: float, roll: float) -> np.ndarray:
        """합성 얼굴 영상을 그린다. pitch가 커지면 얼굴이 아래로 내려가고 작아진다."""
        width, height = self._size
        frame = self._background()
        skin = (152, 174, 202)
        skin_dark = (124, 144, 172)
        hair = (36, 34, 40)

        cx = int(width * 0.5)
        cy = int(height * 0.44 + pitch * 2.4)
        # 고개를 숙일수록 얼굴이 세로로 짧아 보인다
        face_w = int(width * 0.15)
        face_h = int(height * 0.225 * max(0.68, 1.0 - pitch / 150.0))
        shoulder_y = int(cy + face_h * 1.5)

        # 뒤로 넘긴 머리 (얼굴보다 큰 타원을 먼저 그려 머리카락 테두리를 만든다)
        cv2.ellipse(frame, (cx, cy - int(face_h * 0.18)),
                    (int(face_w * 1.20), int(face_h * 1.26)), roll, 0, 360, hair, -1)

        # 목 (어깨까지 부드럽게 이어지도록 둥근 사각형으로)
        neck_w = int(face_w * 0.30)
        cv2.rectangle(frame, (cx - neck_w, cy + int(face_h * 0.62)),
                      (cx + neck_w, shoulder_y + int(face_h * 0.12)), skin_dark, -1)
        cv2.ellipse(frame, (cx, cy + int(face_h * 0.62)),
                    (neck_w, int(face_h * 0.14)), 0, 0, 360, skin_dark, -1)

        # 어깨 (옷)
        cv2.ellipse(frame, (cx, shoulder_y + int(face_h * 1.10)),
                    (int(face_w * 2.4), int(face_h * 1.15)), 0, 180, 360, (92, 94, 100), -1)

        # 얼굴
        cv2.ellipse(frame, (cx, cy), (face_w, face_h), roll, 0, 360, skin, -1)


        # 눈썹
        brow_y = int(cy - face_h * 0.24)
        for sign in (-1, 1):
            bx = cx + sign * int(face_w * 0.40)
            cv2.line(frame, (bx - int(face_w * 0.21), brow_y + 2),
                     (bx + int(face_w * 0.19), brow_y - 1), hair, 3, cv2.LINE_AA)

        # 눈: EAR에 따라 감김 정도를 그린다
        eye_dx = int(face_w * 0.40)
        eye_y = int(cy - face_h * 0.08)
        eye_w = int(face_w * 0.21)
        openness = float(np.clip((ear - 0.06) / 0.26, 0.0, 1.0))
        for sign in (-1, 1):
            ex = cx + sign * eye_dx
            if openness < 0.18:
                # 감은 눈: 아래로 볼록한 곡선
                cv2.ellipse(frame, (ex, eye_y - max(2, eye_w // 10)),
                            (eye_w, max(2, int(eye_w * 0.16))), 0, 0, 180,
                            (62, 58, 64), 2, cv2.LINE_AA)
            else:
                eye_h = max(3, int(eye_w * 0.52 * openness))
                cv2.ellipse(frame, (ex, eye_y), (eye_w, eye_h), 0, 0, 360,
                            (246, 246, 246), -1)
                cv2.circle(frame, (ex, eye_y), max(2, int(eye_h * 0.55)), (58, 52, 52), -1)
                cv2.circle(frame, (ex + max(1, eye_h // 4), eye_y - max(1, eye_h // 4)),
                           max(1, eye_h // 6), (250, 250, 250), -1)
                cv2.ellipse(frame, (ex, eye_y), (eye_w, eye_h), 0, 0, 360,
                            (74, 64, 66), 1, cv2.LINE_AA)

        # 눈 밑 그늘 (피곤한 느낌)
        for sign in (-1, 1):
            cx_e = cx + sign * eye_dx
            cv2.ellipse(frame, (cx_e, eye_y + int(eye_w * 0.55)),
                        (int(eye_w * 0.9), int(eye_w * 0.18)), 0, 0, 360, skin_dark, -1)

        # 코
        nose_y = int(eye_y + face_h * 0.26)
        cv2.line(frame, (cx - int(face_w * 0.04), eye_y + int(face_h * 0.16)),
                 (cx, nose_y), skin_dark, 2, cv2.LINE_AA)
        cv2.line(frame, (cx, nose_y), (cx + int(face_w * 0.08), nose_y - 2),
                 skin_dark, 2, cv2.LINE_AA)

        # 입
        mouth_y = int(eye_y + face_h * 0.46)
        cv2.ellipse(frame, (cx, mouth_y), (int(face_w * 0.24), int(face_h * 0.06)),
                    0, 15, 165, (112, 94, 106), 2, cv2.LINE_AA)


        # 데모 모드 표시
        cv2.putText(frame, "DEMO", (width - 104, height - 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (160, 160, 160), 1, cv2.LINE_AA)
        cv2.putText(frame, "synthetic feed", (width - 186, height - 38),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (130, 130, 130), 1, cv2.LINE_AA)
        return frame


def scenario_from_config(config: Config, fps: int = 30,
                         draw_frames: bool = True) -> DemoScenario:
    return DemoScenario(config, fps=fps, draw_frames=draw_frames)
