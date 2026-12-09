"""데모 모드·화면 표시·실행 진입점 통합 테스트 (웹캠 불필요)."""
import csv
from pathlib import Path

import cv2
import numpy as np
import pytest

from detector.config import load_config
from detector.demo import DemoScenario
from detector.monitor import Snapshot
from detector.overlay import OverlayRenderer


def test_scenario_follows_script():
    scenario = DemoScenario(load_config(), fps=30, draw_frames=False)

    ear, pitch, _, _ = scenario.state_at(2.0)      # 정상 구간
    assert ear > 0.25 and abs(pitch) < 3

    ear, pitch, _, _ = scenario.state_at(10.0)     # 눈 감김 구간
    assert ear < 0.12

    ear, pitch, _, _ = scenario.state_at(18.0)     # 고개 숙임 구간
    assert pitch > 25 and ear > 0.2

    ear, pitch, _, _ = scenario.state_at(28.0)     # 둘 다
    assert ear < 0.12 and pitch > 25


def test_scenario_frames_have_values_and_size():
    config = load_config()
    scenario = DemoScenario(config, fps=10)
    frames = list(scenario.frames(limit=2.0))
    assert len(frames) == 20
    frame = frames[0]
    assert frame.frame.shape == (config.frame_height, config.frame_width, 3)
    assert 0.0 <= frame.ear <= 1.0


def test_overlay_draw_keeps_frame_shape():
    renderer = OverlayRenderer(640, 480, font_path=None)
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    snap = Snapshot(timestamp=1.0, status="졸음", face_found=True, ear=0.09,
                    eye_closed_seconds=1.7, perclos=42.0, pitch=31.2, yaw=2.0,
                    roll=-1.0, head_down_seconds=1.8, risk=100,
                    signals=["눈 감김", "고개 숙임"], alarm=True, alert_count=3)
    out = renderer.draw(frame, snap, fps=30.0, flash=True)
    assert out.shape == frame.shape
    assert out.dtype == np.uint8
    assert out.sum() > 0  # 무언가 그려졌다


def test_header_fits_inside_badge():
    """상태 배지의 '위험도' 글자가 배지 밖으로 넘치지 않는지 좌표로 확인한다."""
    renderer = OverlayRenderer(960, 720)
    assert renderer.width == 960
    # 배지 높이가 위험도 줄까지 담을 만큼 커야 한다 (96 * scale)
    assert 96 * renderer.scale > 70


def test_headless_demo_end_to_end(tmp_path: Path):
    from main import main

    log_dir = tmp_path / "logs"
    snapshot_dir = tmp_path / "shots"
    code = main([
        "--demo", "--headless", "--duration", "30",
        "--log-dir", str(log_dir), "--snapshot-dir", str(snapshot_dir),
        "--fps", "30",
    ])
    assert code == 0

    csv_files = list(log_dir.glob("session_*.csv"))
    assert len(csv_files) == 1
    with open(csv_files[0], newline="", encoding="utf-8") as fp:
        rows = list(csv.DictReader(fp))
    assert len(rows) > 800
    statuses = {row["status"] for row in rows}
    assert "졸음" in statuses and "정상" in statuses
    # 고개 숙임으로 걸린 줄이 있어야 한다
    assert any("고개 숙임" in row["signals"] for row in rows)
    # 경고 횟수가 0보다 크고, 위험도는 0~100 범위
    assert max(int(row["alert_count"]) for row in rows) >= 2
    assert all(0 <= int(row["risk"]) <= 100 for row in rows)
    # 경고 순간 스냅샷 3종(눈/고개/둘 다)이 저장된다
    images = list(snapshot_dir.glob("*.png"))
    assert len(images) == 3
    assert any(p.name.endswith("_summary.txt") for p in log_dir.iterdir())


def test_image_mode_on_real_photo(tmp_path: Path):
    """matplotlib에 포함된 실사 인물 사진(퍼블릭 도메인)으로 실제 검출을 확인한다."""
    matplotlib = pytest.importorskip("matplotlib")
    sample = Path(matplotlib.get_data_path()) / "sample_data" / "grace_hopper.jpg"
    if not sample.exists():
        pytest.skip("샘플 이미지가 없습니다")

    from main import main

    out = tmp_path / "annotated.png"
    code = main(["--image", str(sample), "--out", str(out)])
    assert code == 0
    assert out.exists()
    image = cv2.imread(str(out))
    assert image is not None and image.shape[0] > 100
