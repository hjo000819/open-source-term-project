"""화면 오버레이(상태판).

OpenCV 기본 글꼴은 한글을 그리지 못하므로, 시스템 한글 글꼴을 찾아
Pillow로 글자를 그린 뒤 영상 위에 합성합니다. 한글 글꼴이 없는 환경에서는
자동으로 영문 라벨로 대체합니다.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .eye import LEFT_EYE, RIGHT_EYE
from .monitor import DROWSY, NORMAL, SUSPICIOUS, Snapshot

# 흔한 운영체제의 한글 글꼴 경로 (앞에서부터 찾는다)
FONT_CANDIDATES = [
    "/usr/share/fonts/truetype/nanum/NanumGothic.ttf",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/pickle-hwp/NotoSansCJKkr-Regular.otf",
    "C:/Windows/Fonts/malgun.ttf",
    "C:/Windows/Fonts/malgunbd.ttf",
    "/System/Library/Fonts/AppleSDGothicNeo.ttc",
    "/Library/Fonts/AppleGothic.ttf",
]

STATUS_COLORS = {
    NORMAL: (46, 204, 113),
    SUSPICIOUS: (241, 196, 15),
    DROWSY: (231, 76, 60),
}

# 한글 글꼴이 없을 때 쓰는 영문 대체 라벨
FALLBACK_LABELS = {
    "정상": "NORMAL",
    "졸음 의심": "SUSPICIOUS",
    "졸음": "DROWSY",
    "졸음 감지! 일어나세요": "DROWSY! WAKE UP",
    "눈 감김": "EYES",
    "고개 숙임": "HEAD",
    "위험도": "RISK",
    "경고": "ALERTS",
    "정면 재보정 중...": "CALIBRATING...",
}


def find_korean_font() -> Optional[str]:
    """설치된 한글 글꼴 경로를 찾는다. 없으면 None."""
    for candidate in FONT_CANDIDATES:
        if Path(candidate).exists():
            return candidate
    return None


class OverlayRenderer:
    """프레임 위에 상태판을 그리는 객체."""

    def __init__(self, width: int, height: int, font_path: Optional[str] = None,
                 ear_threshold: float = 0.21, head_pitch_threshold: float = 20.0):
        self.width = width
        self.height = height
        self.ear_threshold = ear_threshold
        self.head_pitch_threshold = head_pitch_threshold
        self.scale = max(0.6, width / 960.0)
        self.font_path = font_path if font_path is not None else find_korean_font()
        self._fonts = {}
        self._fallback_lang = self.font_path is None

    # ------------------------------------------------------------------ 글꼴
    def _font(self, size: int):
        size = max(10, int(size * self.scale))
        if size not in self._fonts:
            if self.font_path:
                try:
                    self._fonts[size] = ImageFont.truetype(self.font_path, size)
                except Exception:
                    self._fonts[size] = ImageFont.load_default()
            else:
                self._fonts[size] = ImageFont.load_default()
        return self._fonts[size]

    def _label(self, text: str) -> str:
        return FALLBACK_LABELS.get(text, text) if self._fallback_lang else text

    # ------------------------------------------------------------------ 그리기
    def draw(self, frame: np.ndarray, snap: Snapshot, fps: float = 0.0,
             muted: bool = False, flash: bool = False,
             landmarks=None) -> np.ndarray:
        """프레임(BGR)에 상태판을 합성해 돌려준다."""
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(rgb).convert("RGBA")
        layer = Image.new("RGBA", image.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(layer)

        self._draw_header(draw, snap)
        self._draw_left_panel(draw, snap)
        self._draw_right_panel(draw, snap)
        self._draw_footer(draw, snap, fps, muted)
        if snap.alarm or (snap.status == DROWSY and flash):
            self._draw_flash(draw)

        image = Image.alpha_composite(image, layer).convert("RGB")
        result = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
        self._draw_landmarks(result, snap, landmarks)
        return result

    # ------------------------------------------------------------------
    def _draw_header(self, draw: ImageDraw.ImageDraw, snap: Snapshot) -> None:
        pad = int(14 * self.scale)
        color = STATUS_COLORS.get(snap.status, STATUS_COLORS[NORMAL])
        rect = [pad, pad, int(340 * self.scale), int(96 * self.scale)]
        draw.rounded_rectangle(rect, radius=int(10 * self.scale), fill=color + (235,))

        status_text = self._label(snap.status)
        draw.text((rect[0] + int(16 * self.scale), rect[1] + int(8 * self.scale)),
                  status_text, font=self._font(30), fill=(255, 255, 255, 255))
        sub = f"{self._label('위험도')} {snap.risk:3d}"
        draw.text((rect[0] + int(16 * self.scale), rect[1] + int(52 * self.scale)),
                  sub, font=self._font(15), fill=(255, 255, 255, 235))

        # 위험도 막대
        bar_x = rect[2] - int(150 * self.scale)
        bar_y = rect[1] + int(58 * self.scale)
        bar_w = int(130 * self.scale)
        bar_h = int(10 * self.scale)
        draw.rounded_rectangle([bar_x, bar_y, bar_x + bar_w, bar_y + bar_h],
                               radius=int(bar_h / 2), fill=(0, 0, 0, 70))
        fill_w = int(bar_w * max(0, min(100, snap.risk)) / 100.0)
        if fill_w > 0:
            draw.rounded_rectangle([bar_x, bar_y, bar_x + fill_w, bar_y + bar_h],
                                   radius=int(bar_h / 2), fill=(255, 255, 255, 235))

        if not snap.face_found:
            draw.text((pad + int(8 * self.scale), rect[3] + int(6 * self.scale)),
                      self._label("얼굴을 찾는 중..."), font=self._font(15),
                      fill=(255, 255, 255, 210))

    def _panel(self, draw: ImageDraw.ImageDraw, x: int, y: int, w: int, h: int) -> None:
        draw.rounded_rectangle([x, y, x + w, y + h], radius=int(10 * self.scale),
                               fill=(12, 16, 22, 165), outline=(255, 255, 255, 40))

    def _draw_left_panel(self, draw: ImageDraw.ImageDraw, snap: Snapshot) -> None:
        pad = int(14 * self.scale)
        w = int(250 * self.scale)
        h = int(126 * self.scale)
        x = pad
        y = self.height - h - int(58 * self.scale)
        self._panel(draw, x, y, w, h)

        lines = [
            (f"EAR  {self._num(snap.ear, 3)}",
             (255, 255, 255, 255)
             if not (snap.ear is not None and snap.ear < self.ear_threshold)
             else (255, 120, 110, 255)),
            (f"{'눈 감김' if not self._fallback_lang else 'EYES CLOSED'}  "
             f"{snap.eye_closed_seconds:.1f}s", (205, 215, 225, 240)),
            (f"PERCLOS  {snap.perclos:4.1f}%", (205, 215, 225, 240)),
        ]
        ty = y + int(10 * self.scale)
        for i, (text, color) in enumerate(lines):
            label = text if i else text
            draw.text((x + int(12 * self.scale), ty), label,
                      font=self._font(18 if i == 0 else 15), fill=color)
            ty += int(30 * self.scale) if i == 0 else int(24 * self.scale)

    def _draw_right_panel(self, draw: ImageDraw.ImageDraw, snap: Snapshot) -> None:
        pad = int(14 * self.scale)
        w = int(268 * self.scale)
        h = int(126 * self.scale)
        x = self.width - w - pad
        y = self.height - h - int(58 * self.scale)
        self._panel(draw, x, y, w, h)

        head_color = ((255, 120, 110, 255)
                      if (snap.pitch is not None and snap.pitch >= self.head_pitch_threshold)
                      else (255, 255, 255, 255))
        rows = [
            (f"{'고개' if not self._fallback_lang else 'HEAD'}  pitch {self._num(snap.pitch, 1)}°", head_color, 18),
            (f"yaw {self._num(snap.yaw, 1)}°   roll {self._num(snap.roll, 1)}°",
             (205, 215, 225, 240), 15),
            (f"{'숙임 지속' if not self._fallback_lang else 'HEAD DOWN'}  "
             f"{snap.head_down_seconds:.1f}s", (205, 215, 225, 240), 15),
        ]
        ty = y + int(10 * self.scale)
        for text, color, size in rows:
            draw.text((x + int(12 * self.scale), ty), text, font=self._font(size), fill=color)
            ty += int(30 * self.scale) if size == 18 else int(24 * self.scale)

    def _draw_footer(self, draw: ImageDraw.ImageDraw, snap: Snapshot, fps: float,
                     muted: bool) -> None:
        pad = int(14 * self.scale)
        y = self.height - int(44 * self.scale)
        draw.rounded_rectangle([pad, y, self.width - pad, self.height - pad],
                               radius=int(8 * self.scale), fill=(12, 16, 22, 165))

        signal = snap.signal_text if not self._fallback_lang else snap.signal_text.replace(
            "눈 감김", "EYES").replace("고개 숙임", "HEAD").replace("+", "+")
        text = (f"{'감지 신호' if not self._fallback_lang else 'SIGNAL'}: {signal}    "
                f"{'경고' if not self._fallback_lang else 'ALERTS'} {snap.alert_count}    "
                f"FPS {fps:4.1f}    {'소리 끔' if muted else ''}    "
                f"q:종료  c:재보정  m:소리")
        draw.text((pad + int(10 * self.scale), y + int(9 * self.scale)), text,
                  font=self._font(14), fill=(225, 232, 240, 235))

    def _draw_flash(self, draw: ImageDraw.ImageDraw) -> None:
        thickness = int(10 * self.scale)
        draw.rectangle([0, 0, self.width - 1, self.height - 1],
                       outline=(255, 40, 40, 255), width=thickness)
        band_h = int(58 * self.scale)
        top = int(self.height * 0.15)
        draw.rectangle([0, top, self.width, top + band_h], fill=(200, 20, 20, 210))
        text = self._label("졸음 감지! 일어나세요")
        font = self._font(34)
        try:
            bbox = draw.textbbox((0, 0), text, font=font)
            tw = bbox[2] - bbox[0]
        except Exception:
            tw = len(text) * 18
        draw.text(((self.width - tw) / 2, top + int(10 * self.scale)), text,
                  font=font, fill=(255, 255, 255, 255))

    # ------------------------------------------------------------------
    def _draw_landmarks(self, frame: np.ndarray, snap: Snapshot, landmarks=None) -> None:
        """눈 윤곽을 표시한다 (감으면 빨강, 뜨면 초록)."""
        if not landmarks:
            return
        height, width = frame.shape[:2]
        color = ((80, 80, 255)
                 if (snap.ear is not None and snap.ear < self.ear_threshold)
                 else (80, 220, 120))
        for indices in (LEFT_EYE, RIGHT_EYE):
            pts = np.array([[int(landmarks[i].x * width), int(landmarks[i].y * height)]
                            for i in indices], dtype=np.int32)
            cv2.polylines(frame, [pts], True, color, 1, cv2.LINE_AA)
            for px, py in pts:
                cv2.circle(frame, (px, py), 1, color, -1, cv2.LINE_AA)

    @staticmethod
    def _num(value: Optional[float], digits: int) -> str:
        return "-" if value is None else f"{value:.{digits}f}"
