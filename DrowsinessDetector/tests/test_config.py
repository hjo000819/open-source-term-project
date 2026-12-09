"""설정 로딩·검증 테스트."""
from pathlib import Path

import pytest

from detector.config import Config, load_config


def test_default_config_file_loads():
    config = load_config()
    assert config.ear_threshold == pytest.approx(0.21)
    assert config.head_pitch_threshold == pytest.approx(20.0)
    assert config.detector == "mediapipe"
    assert config.alarm_enabled is True


def test_overrides_win_over_file():
    config = load_config(overrides={"ear_threshold": 0.25, "camera_index": 2})
    assert config.ear_threshold == 0.25
    assert config.camera_index == 2


def test_none_overrides_are_ignored():
    config = load_config(overrides={"ear_threshold": None, "head_duration": 2.0})
    assert config.ear_threshold == pytest.approx(0.21)
    assert config.head_duration == 2.0


def test_unknown_key_in_yaml_is_reported(tmp_path: Path):
    path = tmp_path / "bad.yaml"
    path.write_text("ear_threshold: 0.2\nno_such_option: 1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="알 수 없는 항목"):
        load_config(str(path))


def test_missing_explicit_path_raises(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        load_config(str(tmp_path / "nope.yaml"))


@pytest.mark.parametrize(
    "settings",
    [
        {"ear_threshold": 1.5},
        {"head_pitch_threshold": 0},
        {"head_duration": 0},
        {"pitch_smoothing": 0.0},
        {"perclos_suspect": 50, "perclos_drowsy": 20},
        {"detector": "magic"},
        {"eye_suspect_seconds": 2.0, "eye_drowsy_seconds": 1.0},
        {"pitch_offset": 90.0},
    ],
)
def test_invalid_values_raise(settings):
    with pytest.raises(ValueError):
        Config(**settings).validate()


def test_custom_yaml_round_trip(tmp_path: Path):
    path = tmp_path / "custom.yaml"
    path.write_text(
        "ear_threshold: 0.18\nhead_pitch_threshold: 25\nhead_duration: 2.5\n"
        "alarm_enabled: false\n",
        encoding="utf-8",
    )
    config = load_config(str(path))
    assert config.ear_threshold == 0.18
    assert config.head_pitch_threshold == 25
    assert config.head_duration == 2.5
    assert config.alarm_enabled is False
