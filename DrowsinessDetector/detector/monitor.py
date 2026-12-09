"""졸음 상태 판정과 두 신호(눈 감김·고개 숙임) 융합.

한 프레임마다 EAR과 머리 자세를 받아
  - 눈 감김 지속 시간과 PERCLOS,
  - 고개 숙임 각도와 지속 시간
을 각각 관리하고, 두 신호를 합쳐 상태(정상/졸음 의심/졸음)와
0~100 사이의 '졸음 위험도'를 만듭니다.

위험도는 두 신호를 OR 확률처럼 합칩니다.
    risk = 100 * (1 - (1 - eye/100) * (1 - head/100))
한쪽만 올라가면 그 값만큼, 둘 다 올라가면 100에 가깝게 붙습니다.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Deque, List, Optional

from .config import Config
from .pose import HeadPose, smooth_angle

# 상태 이름 (화면 표시용)
NORMAL = "정상"
SUSPICIOUS = "졸음 의심"
DROWSY = "졸음"

# 감지 신호 이름
SIGNAL_EYE = "눈 감김"
SIGNAL_HEAD = "고개 숙임"


@dataclass
class Snapshot:
    """한 프레임 판정 결과."""

    timestamp: float
    status: str = NORMAL
    face_found: bool = False
    ear: Optional[float] = None
    eye_closed_seconds: float = 0.0
    perclos: float = 0.0
    pitch: Optional[float] = None
    yaw: Optional[float] = None
    roll: Optional[float] = None
    head_down_seconds: float = 0.0
    risk: int = 0
    signals: List[str] = field(default_factory=list)
    alarm: bool = False
    alert_count: int = 0
    calibrated: bool = False

    @property
    def signal_text(self) -> str:
        """'눈 감김', '고개 숙임', '눈 감김+고개 숙임' 처럼 표시용 문자열을 만든다."""
        if not self.signals:
            return "-"
        if len(self.signals) == 2:
            return "눈 감김+고개 숙임"
        return self.signals[0]


class DrowsinessMonitor:
    """프레임별 측정값을 받아 상태를 판정하는 상태 기계."""

    def __init__(self, config: Config):
        self.cfg = config
        self._closed_since: Optional[float] = None
        self._head_since: Optional[float] = None
        self._pitch: Optional[float] = None
        self._yaw: Optional[float] = None
        self._roll: Optional[float] = None

        # PERCLOS 계산용 (시각, 눈 감김 여부)
        self._window: Deque[tuple] = deque()

        # 정면 자세 자동 캘리브레이션
        self._pitch_offset: float = config.pitch_offset or 0.0
        self._calibrated: bool = config.pitch_offset is not None
        self._calib_values: List[float] = []
        self._first_face_time: Optional[float] = None

        # 경고
        self._last_alert_time: float = -1e9
        self.alert_count = 0
        self.eye_alerts = 0
        self.head_alerts = 0
        self.both_alerts = 0

        # 통계
        self.frames = 0
        self.detected_frames = 0
        self.drowsy_frames = 0
        self.suspicious_frames = 0
        self._last_time: Optional[float] = None
        self.drowsy_seconds = 0.0
        self.suspicious_seconds = 0.0

    # ------------------------------------------------------------------ 보조
    def _closed_seconds(self, t: float) -> float:
        return 0.0 if self._closed_since is None else max(0.0, t - self._closed_since)

    def _head_seconds(self, t: float) -> float:
        return 0.0 if self._head_since is None else max(0.0, t - self._head_since)

    def _perclos(self, t: float, closed: Optional[bool]) -> float:
        """최근 window 안에서 눈을 감고 있던 시간 비율(%).

        세션 시작 직후에는 표본이 적어 비율이 과장되므로, 창이
        perclos_min_seconds 이상 쌓이기 전까지는 0을 돌려준다.
        """
        if closed is not None:
            self._window.append((t, bool(closed)))
        cutoff = t - self.cfg.perclos_window_seconds
        while self._window and self._window[0][0] < cutoff:
            self._window.popleft()
        if not self._window:
            return 0.0
        span = self._window[-1][0] - self._window[0][0]
        if span < self.cfg.perclos_min_seconds:
            return 0.0
        closed_count = sum(1 for _, c in self._window if c)
        return 100.0 * closed_count / len(self._window)

    def _update_calibration(self, t: float, raw_pitch: Optional[float]) -> None:
        """시작 직후 몇 초 동안의 정면 자세를 기준값으로 삼는다."""
        if self._calibrated:
            return
        if raw_pitch is None:
            return
        if self._first_face_time is None:
            self._first_face_time = t
        self._calib_values.append(raw_pitch)
        elapsed = t - self._first_face_time
        if elapsed >= self.cfg.auto_calibrate_seconds and len(self._calib_values) >= 5:
            values = sorted(self._calib_values)
            self._pitch_offset = values[len(values) // 2]  # 중앙값
            self._calibrated = True

    def recalibrate(self) -> None:
        """사용자가 'C'를 누르면 정면 자세를 다시 잰다."""
        self._pitch_offset = 0.0
        self._calibrated = False
        self._calib_values = []
        self._first_face_time = None

    # ------------------------------------------------------------------ 판정
    def update(self, t: float, ear: Optional[float], pose: Optional[HeadPose],
               face_found: bool) -> Snapshot:
        self.frames += 1
        since_last = 0.0 if self._last_time is None else max(0.0, t - self._last_time)
        self._last_time = t

        if not face_found:
            # 얼굴이 사라지면 지속 시간을 초기화한다
            self._closed_since = None
            self._head_since = None
            self._pitch = None
            self._yaw = None
            self._roll = None
            self._perclos(t, None)
            snap = Snapshot(timestamp=t, status=NORMAL, face_found=False,
                            alert_count=self.alert_count, calibrated=self._calibrated)
            return snap

        self.detected_frames += 1
        raw_pitch = pose.pitch if pose is not None else None
        self._update_calibration(t, raw_pitch)

        # 각도 평활화 (떨림 억제)
        self._pitch = smooth_angle(self._pitch, raw_pitch, self.cfg.pitch_smoothing)
        self._yaw = smooth_angle(self._yaw, pose.yaw if pose else None, self.cfg.pitch_smoothing)
        self._roll = smooth_angle(self._roll, pose.roll if pose else None, self.cfg.pitch_smoothing)
        pitch = None if self._pitch is None else self._pitch - self._pitch_offset

        # --- 눈 감김 ---
        closed = ear is not None and ear < self.cfg.ear_threshold
        if closed:
            if self._closed_since is None:
                self._closed_since = t
        else:
            self._closed_since = None
        closed_seconds = self._closed_seconds(t)
        perclos = self._perclos(t, closed if ear is not None else None)

        # --- 고개 숙임 ---
        head_down = pitch is not None and pitch >= self.cfg.head_pitch_threshold
        if head_down:
            if self._head_since is None:
                self._head_since = t
        else:
            self._head_since = None
        head_seconds = self._head_seconds(t)

        # --- 신호별 점수 ---
        eye_score = 100.0 * max(
            min(closed_seconds / self.cfg.eye_drowsy_seconds, 1.0),
            min(perclos / self.cfg.perclos_drowsy, 1.0),
        )
        if pitch is None:
            head_score = 0.0
        else:
            angle_ratio = max(0.0, min(pitch / self.cfg.head_pitch_threshold, 1.0))
            duration_ratio = min(head_seconds / self.cfg.head_duration, 1.0)
            head_score = 100.0 * (0.4 * angle_ratio + 0.6 * duration_ratio)

        risk = int(round(100.0 * (1.0 - (1.0 - eye_score / 100.0) * (1.0 - head_score / 100.0))))

        # --- 상태 판정 ---
        # PERCLOS는 천천히 움직이는 지표라, 그것만으로 경고를 울리지 않고
        # '졸음 의심'과 위험도에 반영한다. 실제 경고는 눈 감김이 지속되거나
        # 고개 숙임이 지속될 때 발생한다.
        eye_drowsy = closed_seconds >= self.cfg.eye_drowsy_seconds
        head_drowsy = head_seconds >= self.cfg.head_duration
        eye_suspect = (closed_seconds >= self.cfg.eye_suspect_seconds
                       or perclos >= self.cfg.perclos_suspect)
        head_suspect = (
            pitch is not None
            and pitch >= self.cfg.head_pitch_threshold * self.cfg.head_suspect_ratio
        ) or head_seconds >= self.cfg.head_duration * self.cfg.head_suspect_ratio

        signals: List[str] = []
        if eye_drowsy:
            signals.append(SIGNAL_EYE)
        if head_drowsy:
            signals.append(SIGNAL_HEAD)

        if signals:
            status = DROWSY
        elif eye_suspect or head_suspect or perclos >= self.cfg.perclos_suspect:
            status = SUSPICIOUS
            if eye_suspect or perclos >= self.cfg.perclos_suspect:
                signals.append(SIGNAL_EYE)
            if head_suspect:
                signals.append(SIGNAL_HEAD)
        else:
            status = NORMAL

        # --- 통계 누적 ---
        if status == DROWSY:
            self.drowsy_frames += 1
            self.drowsy_seconds += since_last
        elif status == SUSPICIOUS:
            self.suspicious_frames += 1
            self.suspicious_seconds += since_last

        # --- 경고 발생 ---
        alarm = False
        if status == DROWSY and t - self._last_alert_time >= self.cfg.alarm_cooldown_seconds:
            alarm = True
            self._last_alert_time = t
            self.alert_count += 1
            if len(signals) == 2:
                self.both_alerts += 1
            elif SIGNAL_HEAD in signals:
                self.head_alerts += 1
            else:
                self.eye_alerts += 1

        return Snapshot(
            timestamp=t,
            status=status,
            face_found=True,
            ear=ear,
            eye_closed_seconds=closed_seconds,
            perclos=perclos,
            pitch=pitch,
            yaw=self._yaw,
            roll=self._roll,
            head_down_seconds=head_seconds,
            risk=risk,
            signals=signals,
            alarm=alarm,
            alert_count=self.alert_count,
            calibrated=self._calibrated,
        )

    # ------------------------------------------------------------------ 요약
    def summary(self) -> dict:
        """세션 요약 (종료 시 출력)."""
        return {
            "frames": self.frames,
            "detected_frames": self.detected_frames,
            "drowsy_seconds": round(self.drowsy_seconds, 2),
            "suspicious_seconds": round(self.suspicious_seconds, 2),
            "alerts": self.alert_count,
            "eye_alerts": self.eye_alerts,
            "head_alerts": self.head_alerts,
            "both_alerts": self.both_alerts,
            "pitch_offset": round(self._pitch_offset, 2) if self._calibrated else None,
        }
