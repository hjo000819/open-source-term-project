"""졸음 상태 판정·융합 로직 테스트."""
import pytest

from detector.config import Config
from detector.monitor import (
    DROWSY,
    NORMAL,
    SIGNAL_EYE,
    SIGNAL_HEAD,
    SUSPICIOUS,
    DrowsinessMonitor,
)
from detector.pose import HeadPose


def make_monitor(**kwargs):
    # 자동 캘리브레이션은 테스트에서 끄고 0도를 기준으로 삼는다
    kwargs.setdefault("pitch_offset", 0.0)
    config = Config(**kwargs).validate()
    return DrowsinessMonitor(config)


def feed(monitor, seconds, ear=0.30, pitch=0.0, fps=30, start=0.0):
    """같은 측정값을 seconds 동안 먹이고 마지막 스냅샷을 돌려준다."""
    snap = None
    steps = int(seconds * fps)
    for i in range(steps):
        t = start + i / fps
        snap = monitor.update(t, ear, HeadPose(pitch, 0.0, 0.0), face_found=True)
    return snap


def test_blink_does_not_alert():
    monitor = make_monitor()
    feed(monitor, 2.0)                     # 정상
    snap = feed(monitor, 0.3, ear=0.05, start=2.0)   # 짧은 깜빡임
    assert snap.status != DROWSY
    assert monitor.summary()["alerts"] == 0


def test_eyes_closed_triggers_drowsy_and_alert():
    monitor = make_monitor(eye_drowsy_seconds=1.5)
    for i in range(30):                       # 1초 정상
        monitor.update(i / 30, 0.30, HeadPose(0, 0, 0), True)

    alarms = []
    snap = None
    for i in range(30, 120):                  # 3초간 눈을 감는다
        snap = monitor.update(i / 30, 0.05, HeadPose(0, 0, 0), True)
        if snap.alarm:
            alarms.append(snap)

    assert snap.status == DROWSY
    assert snap.signals == [SIGNAL_EYE]
    assert len(alarms) == 1                   # 쿨다운(3초) 안에서는 한 번만
    assert monitor.summary()["eye_alerts"] == 1


def test_eye_suspicious_before_drowsy():
    monitor = make_monitor(eye_suspect_seconds=0.4, eye_drowsy_seconds=1.5)
    feed(monitor, 1.0)
    snap = feed(monitor, 0.6, ear=0.05, start=1.0)
    assert snap.status == SUSPICIOUS
    assert SIGNAL_EYE in snap.signals


def test_head_down_triggers_drowsy_without_closed_eyes():
    monitor = make_monitor(head_pitch_threshold=20.0, head_duration=1.5)
    feed(monitor, 1.0)
    snap = feed(monitor, 2.2, ear=0.30, pitch=30.0, start=1.0)
    assert snap.status == DROWSY
    assert snap.signals == [SIGNAL_HEAD]
    assert monitor.summary()["head_alerts"] == 1


def test_head_angle_alone_is_not_drowsy_before_duration():
    monitor = make_monitor(head_pitch_threshold=20.0, head_duration=1.5)
    feed(monitor, 1.0)
    snap = feed(monitor, 0.5, pitch=30.0, start=1.0)
    assert snap.status == SUSPICIOUS
    assert snap.signals == [SIGNAL_HEAD]


def test_both_signals_are_named_together():
    monitor = make_monitor()
    feed(monitor, 1.0)
    snap = feed(monitor, 2.2, ear=0.05, pitch=30.0, start=1.0)
    assert snap.status == DROWSY
    assert set(snap.signals) == {SIGNAL_EYE, SIGNAL_HEAD}
    assert snap.signal_text == "눈 감김+고개 숙임"
    # 경고는 눈이 먼저 임계에 닿으면 '눈 감김'으로 집계될 수 있다
    assert monitor.summary()["alerts"] >= 1


def test_risk_is_higher_when_both_signals_appear():
    eye_only = make_monitor()
    feed(eye_only, 0.8)
    eye_snap = feed(eye_only, 0.8, ear=0.05, start=0.8)

    both = make_monitor()
    feed(both, 0.8)
    both_snap = feed(both, 0.8, ear=0.05, pitch=30.0, start=0.8)

    assert eye_snap.risk < both_snap.risk
    assert 0 <= eye_snap.risk <= 100 and 0 <= both_snap.risk <= 100


def test_perclos_alone_does_not_raise_alarm():
    """PERCLOS는 천천히 움직이므로 그것만으로 경고를 울리지 않는다."""
    monitor = make_monitor(perclos_window_seconds=20.0, perclos_min_seconds=1.0,
                           perclos_suspect=5.0, perclos_drowsy=10.0)
    # 눈을 자주 깜빡여 PERCLOS를 올린다 (한 번에 1.4초 미만)
    t = 0.0
    for _ in range(12):
        feed(monitor, 0.7, ear=0.05, start=t)
        t += 0.7
        feed(monitor, 0.5, ear=0.30, start=t)
        t += 0.5
    assert monitor.summary()["alerts"] == 0


def test_face_lost_resets_timers():
    monitor = make_monitor()
    feed(monitor, 1.0)
    feed(monitor, 1.2, ear=0.05, start=1.0)
    # 얼굴이 사라진 프레임
    snap = monitor.update(2.4, None, None, face_found=False)
    assert snap.face_found is False
    assert snap.status == NORMAL
    # 다시 나타나면 지속 시간은 0부터
    snap = monitor.update(2.5, 0.05, HeadPose(0, 0, 0), face_found=True)
    assert snap.eye_closed_seconds == pytest.approx(0.0, abs=0.05)
    assert snap.status != DROWSY


def test_calibration_subtracts_neutral_pitch():
    """정면일 때의 값이 0이 아니어도, 시작 시 보정으로 상쇄된다."""
    monitor = make_monitor(pitch_offset=None, auto_calibrate_seconds=1.0)
    # 정면인데 센서가 -16도라고 보고하는 상황
    feed(monitor, 1.2, pitch=-16.0)
    snap = feed(monitor, 0.1, pitch=-16.0, start=1.2)
    assert snap.calibrated is True
    assert snap.pitch == pytest.approx(0.0, abs=1.0)

    # 이제 실제로 25도 숙이면 보정값을 뺀 25도로 보인다
    snap = feed(monitor, 2.0, pitch=-16.0 + 25.0, start=1.3)
    assert snap.pitch == pytest.approx(25.0, abs=2.0)
    assert snap.status == DROWSY


def test_recalibrate_restarts_calibration():
    monitor = make_monitor(pitch_offset=None, auto_calibrate_seconds=0.5)
    feed(monitor, 1.0, pitch=-10.0)
    assert monitor.summary()["pitch_offset"] == pytest.approx(-10.0, abs=1.0)
    monitor.recalibrate()
    assert monitor.summary()["pitch_offset"] is None
    feed(monitor, 0.8, pitch=5.0, start=1.0)
    assert monitor.summary()["pitch_offset"] == pytest.approx(5.0, abs=1.0)
