"""CSV 기록과 요약 테스트."""
import csv
from datetime import datetime
from pathlib import Path

from detector.monitor import DROWSY, NORMAL, Snapshot
from detector.recorder import CSV_HEADER, SessionRecorder, format_summary


def make_snapshot(**kwargs):
    base = dict(timestamp=1.0, status=NORMAL, face_found=True, ear=0.3,
                eye_closed_seconds=0.0, perclos=0.0, pitch=0.0, yaw=0.0,
                roll=0.0, head_down_seconds=0.0, risk=0, signals=[],
                alert_count=0)
    base.update(kwargs)
    return Snapshot(**base)


def test_csv_has_header_and_rows(tmp_path: Path):
    recorder = SessionRecorder(str(tmp_path), now=datetime(2026, 12, 9, 21, 0, 0))
    recorder.record(make_snapshot(), elapsed=0.0)
    recorder.record(make_snapshot(ear=0.08, status=DROWSY, eye_closed_seconds=1.6,
                                  pitch=28.5, yaw=2.0, roll=-1.5,
                                  head_down_seconds=0.5, risk=95,
                                  signals=["눈 감김", "고개 숙임"], alert_count=1),
                    elapsed=1.0)
    recorder.close()

    with open(recorder.path, newline="", encoding="utf-8") as fp:
        rows = list(csv.reader(fp))
    assert rows[0] == CSV_HEADER
    assert len(rows) == 3
    assert rows[2][2] == "0.0800"      # ear
    assert rows[2][5] == "28.5"        # pitch
    assert rows[2][6] == "2.0"         # yaw
    assert rows[2][7] == "-1.5"        # roll
    assert rows[2][9] == "95"          # risk
    assert rows[2][10] == DROWSY
    assert rows[2][12] == "1"          # alert_count


def test_summary_numbers_and_file(tmp_path: Path):
    recorder = SessionRecorder(str(tmp_path), now=datetime(2026, 12, 9, 21, 0, 0))
    recorder.record(make_snapshot(ear=0.30), elapsed=0.0)
    recorder.record(make_snapshot(ear=0.10), elapsed=1.0)
    recorder.record(make_snapshot(ear=0.20, status=DROWSY, alert_count=2,
                                  signals=["눈 감김"]), elapsed=2.0)
    recorder.close()

    summary = recorder.summary()
    assert summary["rows"] == 3
    assert summary["avg_ear"] == 0.2
    assert summary["min_ear"] == 0.1
    assert summary["alerts"] == 2
    assert summary["duration_s"] == 2.0
    assert Path(summary["path"]).exists()
    assert recorder.summary_path.exists()
    assert "세션 요약" in recorder.summary_path.read_text(encoding="utf-8")


def test_every_n_frames_decimation(tmp_path: Path):
    recorder = SessionRecorder(str(tmp_path), every_n_frames=3,
                               now=datetime(2026, 12, 9, 21, 0, 0))
    for i in range(7):
        recorder.record(make_snapshot(), elapsed=float(i))
    recorder.close()
    assert recorder.summary()["rows"] == 3  # 0, 3, 6 프레임만 기록


def test_empty_values_are_written_blank(tmp_path: Path):
    recorder = SessionRecorder(str(tmp_path), now=datetime(2026, 12, 9, 21, 0, 0))
    recorder.record(make_snapshot(face_found=False, ear=None, pitch=None,
                                  yaw=None, roll=None), elapsed=0.0)
    recorder.close()
    with open(recorder.path, newline="", encoding="utf-8") as fp:
        rows = list(csv.reader(fp))
    assert rows[1][2] == ""
    assert rows[1][5] == ""
    assert rows[1][13] == "0"


def test_format_summary_contains_key_lines():
    text = format_summary(
        {"duration_s": 10.0, "rows": 300, "alerts": 2, "avg_ear": 0.25,
         "min_ear": 0.09, "max_perclos": 40.0, "max_risk": 100,
         "drowsy_ratio": 0.2, "path": "logs/x.csv"},
        {"eye_alerts": 1, "head_alerts": 1, "both_alerts": 0, "pitch_offset": -16.0},
    )
    assert "경고 횟수" in text
    assert "눈 감김 1회" in text
    assert "정면 보정값" in text
