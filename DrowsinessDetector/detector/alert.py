"""졸음 경고음.

운영체제마다 소리를 내는 방법이 달라 순서대로 시도합니다.
  - Windows : winsound (시스템 비프)
  - macOS   : afplay 로 짧은 WAV 재생
  - Linux   : paplay / aplay 로 재생, 없으면 터미널 벨
소리를 낼 수 없는 환경(무음 서버, 오디오 장치 없음)에서도 앱이 멈추지 않도록
모든 경로를 예외 처리하고, 실제로 쓴 방법 이름을 돌려줍니다.
"""
from __future__ import annotations

import math
import shutil
import struct
import subprocess
import sys
import tempfile
import wave
from pathlib import Path
from typing import Optional


def _make_beep_wav(path: Path, frequency: float = 880.0, seconds: float = 0.45,
                   sample_rate: int = 22050) -> Path:
    """경고용 삐 소리 WAV를 만든다 (외부 음원 파일 없이 생성)."""
    total = int(sample_rate * seconds)
    fade = int(sample_rate * 0.02)  # 딱딱 끊기지 않게 양 끝을 부드럽게
    frames = bytearray()
    for i in range(total):
        t = i / sample_rate
        # 0.5초 안에서 880Hz와 1320Hz를 번갈아 울려 눈에 띄게 만든다
        freq = frequency if (int(t * 4) % 2 == 0) else frequency * 1.5
        amplitude = 0.45 * 32767
        envelope = 1.0
        if i < fade:
            envelope = i / fade
        elif i > total - fade:
            envelope = max(0.0, (total - i) / fade)
        value = int(amplitude * envelope * math.sin(2 * math.pi * freq * t))
        frames += struct.pack("<h", max(-32768, min(32767, value)))

    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(bytes(frames))
    return path


class AlertPlayer:
    """경고음을 재생하는 객체. 실제로 낸 방법을 문자열로 돌려준다."""

    def __init__(self, enabled: bool = True):
        self.enabled = enabled
        self._wav_path: Optional[Path] = None
        self.last_method: Optional[str] = None

    def _wav(self) -> Path:
        if self._wav_path is None or not self._wav_path.exists():
            tmp = Path(tempfile.gettempdir()) / "drowsiness_detector_alert.wav"
            self._wav_path = _make_beep_wav(tmp)
        return self._wav_path

    def play(self) -> Optional[str]:
        """경고음을 낸다. 꺼져 있으면 None."""
        if not self.enabled:
            return None

        if sys.platform.startswith("win"):
            try:
                import winsound
                winsound.Beep(880, 300)
                winsound.Beep(1320, 220)
                self.last_method = "winsound"
                return self.last_method
            except Exception:
                pass

        if sys.platform == "darwin" and shutil.which("afplay"):
            try:
                subprocess.Popen(["afplay", str(self._wav())],
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                self.last_method = "afplay"
                return self.last_method
            except Exception:
                pass

        for player in ("paplay", "aplay"):
            if shutil.which(player):
                try:
                    subprocess.Popen([player, str(self._wav())],
                                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                    self.last_method = player
                    return self.last_method
                except Exception:
                    continue

        # 마지막 수단: 콘솔 벨
        try:
            sys.stdout.write("\a")
            sys.stdout.flush()
        except Exception:
            return None
        self.last_method = "terminal-bell"
        return self.last_method
