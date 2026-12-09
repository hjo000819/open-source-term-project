"""세션 기록(CSV)과 종료 요약.

프레임마다 EAR, 눈 감김 지속 시간, PERCLOS, 머리 자세(pitch/yaw/roll),
고개 숙임 지속 시간, 위험도, 상태, 감지 신호, 누적 경고 횟수를 한 줄씩 남깁니다.
종료할 때 같은 이름의 `*_summary.txt`에 요약을 저장합니다.
"""
from __future__ import annotations

import csv
import math
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import List, Optional

from .monitor import DROWSY, SUSPICIOUS, Snapshot

CSV_HEADER = [
    "timestamp",       # 기록 시각 (ISO 8601)
    "elapsed_s",       # 세션 시작 후 경과 시간(초)
    "ear",             # 눈 감김 비율
    "eye_closed_s",    # 눈 감은 채로 지난 시간(초)
    "perclos",         # 최근 구간 눈 감김 비율(%)
    "pitch_deg",       # 고개 숙임 각도(도, 정면 기준)
    "yaw_deg",         # 좌우 회전 각도(도)
    "roll_deg",        # 머리 기울기(도)
    "head_down_s",     # 고개 숙임 지속 시간(초)
    "risk",            # 졸음 위험도 (0~100)
    "status",          # 정상 / 졸음 의심 / 졸음
    "signals",         # 눈 감김 / 고개 숙임 / 눈 감김+고개 숙임
    "alert_count",     # 누적 경고 횟수
    "face_found",      # 얼굴 검출 여부 (1/0)
]


@dataclass
class SessionStats:
    """CSV를 쓰면서 함께 모으는 세션 통계."""

    rows: int = 0
    ear_values: List[float] = field(default_factory=list)
    perclos_max: float = 0.0
    pitch_values: List[float] = field(default_factory=list)
    risk_max: int = 0
    drowsy_rows: int = 0
    suspicious_rows: int = 0
    first_t: Optional[float] = None
    last_t: Optional[float] = None
    alerts: int = 0


class SessionRecorder:
    """세션 동안 측정값을 CSV로 남기고 종료 시 요약을 만든다."""

    def __init__(self, log_dir: str = "logs", every_n_frames: int = 1,
                 prefix: str = "session", now: Optional[datetime] = None):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.every_n_frames = max(1, every_n_frames)
        self.stats = SessionStats()
        self._frames_seen = 0

        stamp = (now or datetime.now()).strftime("%Y%m%d_%H%M%S")
        self.path = self.log_dir / f"{prefix}_{stamp}.csv"
        self.summary_path = self.log_dir / f"{prefix}_{stamp}_summary.txt"
        self._fp = open(self.path, "w", newline="", encoding="utf-8")
        self._writer = csv.writer(self._fp)
        self._writer.writerow(CSV_HEADER)
        self._closed = False

    # ------------------------------------------------------------------
    def record(self, snapshot: Snapshot, elapsed: float,
               wall_clock: Optional[datetime] = None) -> None:
        """한 프레임을 기록한다. every_n_frames에 따라 건너뛸 수 있다."""
        if self._closed:
            return
        self._frames_seen += 1
        if (self._frames_seen - 1) % self.every_n_frames != 0:
            return

        now = wall_clock or datetime.now()
        self._writer.writerow([
            now.isoformat(timespec="seconds"),
            f"{elapsed:.2f}",
            "" if snapshot.ear is None else f"{snapshot.ear:.4f}",
            f"{snapshot.eye_closed_seconds:.2f}",
            f"{snapshot.perclos:.1f}",
            "" if snapshot.pitch is None else f"{snapshot.pitch:.1f}",
            "" if snapshot.yaw is None else f"{snapshot.yaw:.1f}",
            "" if snapshot.roll is None else f"{snapshot.roll:.1f}",
            f"{snapshot.head_down_seconds:.2f}",
            snapshot.risk,
            snapshot.status,
            snapshot.signal_text,
            snapshot.alert_count,
            1 if snapshot.face_found else 0,
        ])
        self._collect(snapshot, elapsed)

    def _collect(self, s: Snapshot, elapsed: float) -> None:
        st = self.stats
        st.rows += 1
        if s.ear is not None:
            st.ear_values.append(s.ear)
        if s.pitch is not None:
            st.pitch_values.append(s.pitch)
        st.perclos_max = max(st.perclos_max, s.perclos)
        st.risk_max = max(st.risk_max, s.risk)
        if s.status == DROWSY:
            st.drowsy_rows += 1
        elif s.status == SUSPICIOUS:
            st.suspicious_rows += 1
        if st.first_t is None:
            st.first_t = elapsed
        st.last_t = elapsed
        st.alerts = max(st.alerts, s.alert_count)

    # ------------------------------------------------------------------
    def summary(self) -> dict:
        st = self.stats
        duration = 0.0 if st.first_t is None else max(0.0, (st.last_t or 0.0) - st.first_t)
        ears = st.ear_values
        return {
            "path": str(self.path),
            "rows": st.rows,
            "duration_s": round(duration, 2),
            "alerts": st.alerts,
            "avg_ear": round(sum(ears) / len(ears), 4) if ears else None,
            "min_ear": round(min(ears), 4) if ears else None,
            "max_perclos": round(st.perclos_max, 1),
            "max_risk": st.risk_max,
            "drowsy_ratio": round(st.drowsy_rows / st.rows, 3) if st.rows else 0.0,
            "suspicious_ratio": round(st.suspicious_rows / st.rows, 3) if st.rows else 0.0,
        }

    def write_summary(self, extra_lines: Optional[List[str]] = None) -> Path:
        """사람이 읽는 요약 텍스트를 남긴다."""
        data = self.summary()
        lines = [
            "DrowsinessDetector 세션 요약",
            "=" * 32,
            f"기록 파일: {data['path']}",
            f"기록 줄 수: {data['rows']}",
            f"세션 길이: {data['duration_s']}초",
            f"경고 횟수: {data['alerts']}",
            f"평균 EAR: {data['avg_ear']}",
            f"최소 EAR: {data['min_ear']}",
            f"최대 PERCLOS: {data['max_perclos']}%",
            f"최대 위험도: {data['max_risk']}",
            f"졸음 비율: {data['drowsy_ratio']:.1%}",
            f"졸음 의심 비율: {data['suspicious_ratio']:.1%}",
        ]
        if extra_lines:
            lines.extend(extra_lines)
        self.summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return self.summary_path

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self._fp.flush()
            self._fp.close()
        except Exception:
            pass
        self.write_summary()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def format_summary(data: dict, monitor_summary: Optional[dict] = None) -> str:
    """종료 시 콘솔에 보여 줄 한국어 요약 문자열."""
    lines = [
        "",
        "─" * 46,
        " 세션 요약",
        "─" * 46,
        f" 기록 시간      : {data.get('duration_s', 0)}초 ({data.get('rows', 0)}줄)",
        f" 경고 횟수      : {data.get('alerts', 0)}회",
        f" 평균 EAR       : {data.get('avg_ear')}",
        f" 최소 EAR       : {data.get('min_ear')}",
        f" 최대 PERCLOS   : {data.get('max_perclos')}%",
        f" 최대 위험도    : {data.get('max_risk')}",
        f" 졸음 시간 비율 : {data.get('drowsy_ratio', 0):.1%}",
        f" CSV           : {data.get('path')}",
    ]
    if monitor_summary:
        lines.append(
            " 신호별 경고    : 눈 감김 {eye}회 · 고개 숙임 {head}회 · 둘 다 {both}회".format(
                eye=monitor_summary.get("eye_alerts", 0),
                head=monitor_summary.get("head_alerts", 0),
                both=monitor_summary.get("both_alerts", 0),
            )
        )
        offset = monitor_summary.get("pitch_offset")
        if offset is not None:
            lines.append(f" 정면 보정값    : {offset:+.1f}도")
    lines.append("─" * 46)
    return "\n".join(lines)


def safe_float(value: str) -> float:
    """CSV 빈 칸을 NaN으로 읽기 위한 도우미 (테스트·분석용)."""
    if value is None or value == "":
        return math.nan
    return float(value)
