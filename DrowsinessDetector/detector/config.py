"""DrowsinessDetector 설정 로딩·검증 모듈.

설정은 `config.yaml` 파일과 명령행 인자에서 읽어 하나의 `Config` 객체로 합칩니다.
명령행 인자가 yaml 값보다 우선합니다.
"""
from __future__ import annotations

from dataclasses import dataclass, fields, asdict
from pathlib import Path
from typing import Any, Dict, Optional

import yaml

# 설정 파일이 없을 때 사용하는 기본 경로
DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.yaml"


@dataclass
class Config:
    """앱 전체에서 쓰는 설정값 모음 (모두 기본값을 가진다)."""

    # --- 눈 감김(EAR) ---
    ear_threshold: float = 0.21          # 이 값보다 EAR이 작으면 눈을 감은 것으로 본다
    eye_suspect_seconds: float = 0.4     # 눈 감김이 이 시간 이상 이어지면 '졸음 의심'
    eye_drowsy_seconds: float = 1.5      # 눈 감김이 이 시간 이상 이어지면 '졸음' 경고

    # --- PERCLOS (일정 구간에서 눈을 감고 있던 시간 비율) ---
    perclos_window_seconds: float = 60.0
    perclos_min_seconds: float = 5.0     # 창이 이만큼 차기 전에는 PERCLOS를 쓰지 않는다
    perclos_suspect: float = 20.0        # %
    perclos_drowsy: float = 35.0         # %

    # --- 고개 숙임(머리 자세) ---
    head_pitch_threshold: float = 20.0   # 정면 기준 아래로 이 각도(도) 이상 숙이면 후보
    head_duration: float = 1.5           # 숙인 상태가 이 시간(초) 이상 유지되면 경고
    head_suspect_ratio: float = 0.7      # 임계의 70% 이상이면 '졸음 의심'
    pitch_smoothing: float = 0.35        # 자세 각도 지수평활 계수 (0<α<=1, 작을수록 부드러움)
    pitch_offset: Optional[float] = None  # 정면 기준 보정값. None이면 시작 시 자동 캘리브레이션
    auto_calibrate_seconds: float = 1.5  # 시작할 때 정면 자세를 재는 시간

    # --- 경고 ---
    alarm_enabled: bool = True
    alarm_cooldown_seconds: float = 3.0  # 경고음 최소 간격
    flash_seconds: float = 0.8           # 화면 플래시 지속 시간

    # --- 입력 ---
    camera_index: int = 0
    frame_width: int = 960
    frame_height: int = 720
    mirror: bool = True                  # 셀카처럼 좌우 반전
    detector: str = "mediapipe"          # mediapipe(기본) | haar(대체)
    min_detection_confidence: float = 0.5

    # --- 기록 ---
    log_dir: str = "logs"
    log_every_n_frames: int = 1

    def validate(self) -> "Config":
        """잘못된 설정값을 한국어 메시지와 함께 걸러 낸다."""
        if not 0.0 < self.ear_threshold < 1.0:
            raise ValueError("ear_threshold는 0과 1 사이여야 합니다.")
        if self.eye_drowsy_seconds <= 0 or self.eye_suspect_seconds < 0:
            raise ValueError("눈 감김 시간은 0보다 커야 합니다.")
        if self.eye_suspect_seconds > self.eye_drowsy_seconds:
            raise ValueError("eye_suspect_seconds는 eye_drowsy_seconds보다 작거나 같아야 합니다.")
        if not 0 < self.head_pitch_threshold < 90:
            raise ValueError("head_pitch_threshold는 0~90도 사이여야 합니다.")
        if self.head_duration <= 0:
            raise ValueError("head_duration은 0보다 커야 합니다.")
        if not 0 < self.pitch_smoothing <= 1.0:
            raise ValueError("pitch_smoothing은 0보다 크고 1 이하여야 합니다.")
        if not 0 <= self.perclos_suspect <= self.perclos_drowsy <= 100:
            raise ValueError("PERCLOS 임계값은 0~100 사이에서 suspect <= drowsy 여야 합니다.")
        if not 0 <= self.perclos_min_seconds <= self.perclos_window_seconds:
            raise ValueError("perclos_min_seconds는 0과 perclos_window_seconds 사이여야 합니다.")
        if self.detector not in ("mediapipe", "haar"):
            raise ValueError("detector는 'mediapipe' 또는 'haar' 중 하나여야 합니다.")
        if self.pitch_offset is not None and not -60 <= self.pitch_offset <= 60:
            raise ValueError("pitch_offset은 -60~60도 범위로 지정하세요.")
        return self

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Config":
        """dict에서 아는 키만 골라 Config를 만든다. 모르는 키는 오류로 알린다."""
        known = {f.name for f in fields(cls)}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"설정 파일에 알 수 없는 항목이 있습니다: {', '.join(sorted(unknown))}")
        return cls(**data).validate()


def load_config(path: Optional[str] = None, overrides: Optional[Dict[str, Any]] = None) -> Config:
    """yaml 파일을 읽고, None이 아닌 overrides 값을 덮어쓴다."""
    data: Dict[str, Any] = {}
    config_path = Path(path) if path else DEFAULT_CONFIG_PATH
    if config_path.exists():
        with open(config_path, "r", encoding="utf-8") as fp:
            loaded = yaml.safe_load(fp) or {}
        if not isinstance(loaded, dict):
            raise ValueError(f"설정 파일 형식이 올바르지 않습니다: {config_path}")
        data.update(loaded)
    elif path:
        raise FileNotFoundError(f"설정 파일을 찾을 수 없습니다: {config_path}")

    if overrides:
        data.update({k: v for k, v in overrides.items() if v is not None})
    return Config.from_dict(data)
