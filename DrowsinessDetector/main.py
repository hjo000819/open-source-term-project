"""DrowsinessDetector 실행 진입점.

사용법
------
    python main.py                # 웹캠으로 실시간 감지
    python main.py --demo         # 웹캠 없이 대본대로 재생하는 데모
    python main.py --image 사진.jpg   # 정지 이미지 한 장 분석

옵션은 `python main.py -h`로 확인할 수 있습니다.
"""
from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

import cv2

from detector.alert import AlertPlayer
from detector.camera import CameraSource
from detector.config import Config, load_config
from detector.demo import DemoScenario
from detector.face import FaceResult, create_detector
from detector.monitor import DrowsinessMonitor
from detector.overlay import OverlayRenderer
from detector.pose import HeadPose
from detector.recorder import SessionRecorder, format_summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="DrowsinessDetector",
        description="웹캠으로 눈 감김(EAR)과 고개 숙임(머리 자세)을 감지해 졸음을 알리는 앱",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--config", help="설정 파일 경로 (기본: config.yaml)")
    parser.add_argument("--demo", action="store_true", help="웹캠 없이 데모 모드로 실행")
    parser.add_argument("--image", help="정지 이미지 한 장을 분석하고 결과 이미지를 저장")
    parser.add_argument("--out", help="--image 결과 이미지 저장 경로")
    parser.add_argument("--camera", type=int, help="카메라 번호")
    parser.add_argument("--detector", choices=["mediapipe", "haar"],
                        help="얼굴 검출기 (기본 mediapipe)")
    parser.add_argument("--ear", type=float, help="EAR 임계값")
    parser.add_argument("--pitch", type=float, help="고개 숙임 각도 임계값(도)")
    parser.add_argument("--head-duration", type=float, help="고개 숙임 지속 시간(초)")
    parser.add_argument("--eye-duration", type=float, help="눈 감김 지속 시간(초)")
    parser.add_argument("--mute", action="store_true", help="경고음을 끈다")
    parser.add_argument("--headless", action="store_true", help="창을 띄우지 않는다(서버·테스트)")
    parser.add_argument("--duration", type=float, help="데모 실행 시간(초)")
    parser.add_argument("--fps", type=int, default=30, help="데모 재생 속도(프레임/초)")
    parser.add_argument("--log-dir", help="세션 CSV를 저장할 폴더")
    parser.add_argument("--snapshot-dir", help="경고 순간 화면을 PNG로 저장할 폴더")
    parser.add_argument("--record", help="실행 화면을 MP4로 저장할 경로 (데모와 함께 쓰면 시연 영상)")
    parser.add_argument("--no-calibration", action="store_true", help="정면 자세 자동 보정을 끈다")
    parser.add_argument("--version", action="version", version="DrowsinessDetector 1.1.0")
    return parser


def config_from_args(args: argparse.Namespace) -> Config:
    """명령행 인자를 설정에 반영한다."""
    overrides = {
        "camera_index": args.camera,
        "detector": args.detector,
        "ear_threshold": args.ear,
        "head_pitch_threshold": args.pitch,
        "head_duration": args.head_duration,
        "eye_drowsy_seconds": args.eye_duration,
        "log_dir": args.log_dir,
    }
    if args.no_calibration:
        overrides["pitch_offset"] = 0.0
    if args.mute:
        overrides["alarm_enabled"] = False
    config = load_config(args.config, overrides)
    if args.eye_duration is not None:
        # 눈 감김 지속 시간을 바꾸면 '의심' 단계도 같은 비율로 줄인다
        config.eye_suspect_seconds = min(config.eye_suspect_seconds, args.eye_duration * 0.27)
    return config


def _snapshot_path(directory: str, tag: str) -> Path:
    path = Path(directory)
    path.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%H%M%S_%f")[:-3]
    return path / f"{stamp}_{tag}.png"


def run_image(config: Config, args: argparse.Namespace) -> int:
    """정지 이미지 한 장을 분석한다."""
    image_path = Path(args.image)
    if not image_path.exists():
        print(f"이미지를 찾을 수 없습니다: {image_path}", file=sys.stderr)
        return 2
    frame = cv2.imread(str(image_path))
    if frame is None:
        print(f"이미지를 읽지 못했습니다: {image_path}", file=sys.stderr)
        return 2

    with create_detector(config.detector, config.ear_threshold,
                         config.min_detection_confidence) as detector:
        result: FaceResult = detector.detect(frame)

    if not result.found:
        print("얼굴을 찾지 못했습니다. 정면 얼굴이 크게 나온 사진으로 다시 시도하세요.")
        return 1

    ear = result.ear.average if result.ear else None
    pose = result.pose
    print(f"이미지: {image_path}")
    print(f"  EAR          : {ear:.3f} (왼 {result.ear.left:.3f} / 오른 {result.ear.right:.3f})")
    if pose:
        print(f"  머리 자세    : pitch {pose.pitch:+.1f}°  yaw {pose.yaw:+.1f}°  roll {pose.roll:+.1f}°")
    else:
        print("  머리 자세    : 계산할 수 없음")
    print(f"  눈 감김 판정 : {'감음' if ear is not None and ear < config.ear_threshold else '뜸'}")

    # 정지 이미지 한 장에서는 지속 시간을 잴 수 없으므로 측정값으로 바로 판정한다.
    from detector.monitor import DROWSY, NORMAL, SIGNAL_EYE, SIGNAL_HEAD, Snapshot
    signals = []
    if ear is not None and ear < config.ear_threshold:
        signals.append(SIGNAL_EYE)
    if pose is not None and pose.pitch >= config.head_pitch_threshold:
        signals.append(SIGNAL_HEAD)
    status = DROWSY if signals else NORMAL
    risk = 100 if len(signals) == 2 else (60 if signals else 0)
    snap = Snapshot(
        timestamp=0.0, status=status, face_found=True, ear=ear,
        pitch=pose.pitch if pose else None,
        yaw=pose.yaw if pose else None,
        roll=pose.roll if pose else None,
        risk=risk, signals=signals,
    )
    renderer = OverlayRenderer(frame.shape[1], frame.shape[0],
                               ear_threshold=config.ear_threshold,
                               head_pitch_threshold=config.head_pitch_threshold)
    annotated = renderer.draw(frame, snap, fps=0.0, muted=not config.alarm_enabled,
                              landmarks=result.landmarks)
    out_path = Path(args.out) if args.out else image_path.with_name(
        image_path.stem + "_annotated.png"
    )
    cv2.imwrite(str(out_path), annotated)
    print(f"  결과 이미지  : {out_path}")
    return 0


def run_demo(config: Config, args: argparse.Namespace) -> int:
    """대본 기반 데모. 실제 카메라 없이 전체 흐름을 확인한다."""
    scenario = DemoScenario(config, fps=args.fps,
                            draw_frames=(not args.headless) or bool(args.snapshot_dir)
                            or bool(args.record))
    monitor = DrowsinessMonitor(config)
    alert = AlertPlayer(enabled=config.alarm_enabled and not args.mute)
    renderer = OverlayRenderer(config.frame_width, config.frame_height,
                               ear_threshold=config.ear_threshold,
                               head_pitch_threshold=config.head_pitch_threshold)
    recorder = SessionRecorder(config.log_dir, config.log_every_n_frames)
    saved: set = set()
    flash_until = -1.0
    start = time.time()
    last_alert_t = -1.0
    writer = None
    if args.record:
        Path(args.record).parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(str(args.record), cv2.VideoWriter_fourcc(*"mp4v"),
                                 float(args.fps), (config.frame_width, config.frame_height))
        if not writer.isOpened():
            print(f"[경고] 영상 저장 파일을 열지 못했습니다: {args.record}", file=sys.stderr)
            writer = None

    try:
        for item in scenario.frames(limit=args.duration):
            pose = HeadPose(pitch=item.pitch, yaw=item.yaw, roll=item.roll)
            snap = monitor.update(item.t, item.ear, pose, face_found=True)
            recorder.record(snap, item.t)

            if snap.alarm and item.t - last_alert_t > 0.05:
                last_alert_t = item.t
                method = alert.play()
                flash_until = item.t + config.flash_seconds
                if args.headless:
                    print(f"[{item.t:5.1f}s] 경고 #{snap.alert_count} "
                          f"({snap.signal_text}) 위험도 {snap.risk} "
                          f"EAR {snap.ear:.3f} pitch {snap.pitch:+.1f}° 소리:{method}")

            if args.snapshot_dir and snap.alarm and snap.signal_text not in saved:
                saved.add(snap.signal_text)
                frame = renderer.draw(item.frame, snap, fps=float(args.fps),
                                      muted=not config.alarm_enabled,
                                      flash=True)
                path = _snapshot_path(args.snapshot_dir,
                                      snap.signal_text.replace("+", "_").replace(" ", ""))
                cv2.imwrite(str(path), frame)
                print(f"  스냅샷 저장: {path}")

            if writer is not None:
                recorded = renderer.draw(item.frame, snap, fps=float(args.fps),
                                         muted=not config.alarm_enabled,
                                         flash=item.t < flash_until)
                writer.write(recorded)

            if not args.headless:
                frame = renderer.draw(item.frame, snap, fps=float(args.fps),
                                      muted=not config.alarm_enabled,
                                      flash=item.t < flash_until)
                cv2.imshow("DrowsinessDetector", frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord("q")):
                    break
                # 실제 시간과 맞춰 재생
                target = start + item.t
                delay = target - time.time()
                if delay > 0:
                    time.sleep(delay)
    except KeyboardInterrupt:
        print("\n사용자가 중단했습니다.")
    finally:
        recorder.close()
        if writer is not None:
            writer.release()
        if not args.headless:
            cv2.destroyAllWindows()

    data = recorder.summary()
    print(format_summary(data, monitor.summary()))
    if args.record and Path(args.record).exists():
        print(f" 시연 영상       : {args.record}")
    if args.headless:
        print(f" 데모 모드로 {data['duration_s']}초 분량을 처리했습니다 "
              f"(웹캠 없이 검증).")
    return 0


def run_camera(config: Config, args: argparse.Namespace) -> int:
    """웹캠 실시간 감지."""
    try:
        camera = CameraSource(config.camera_index, config.frame_width,
                              config.frame_height, config.mirror)
    except RuntimeError as exc:
        print(f"[오류] {exc}", file=sys.stderr)
        return 1

    monitor = DrowsinessMonitor(config)
    alert = AlertPlayer(enabled=config.alarm_enabled)
    recorder = SessionRecorder(config.log_dir, config.log_every_n_frames)
    renderer = OverlayRenderer(config.frame_width, config.frame_height,
                               ear_threshold=config.ear_threshold,
                               head_pitch_threshold=config.head_pitch_threshold)
    flash_until = -1.0
    start = time.time()
    fps = 0.0
    last_alert_t = -1.0
    missed = 0

    try:
        with create_detector(config.detector, config.ear_threshold,
                             config.min_detection_confidence) as detector:
            while True:
                frame = camera.read()
                if frame is None:
                    missed += 1
                    if missed > 30:
                        print("[오류] 카메라에서 영상을 읽지 못했습니다.", file=sys.stderr)
                        break
                    continue
                missed = 0
                t = time.time() - start
                result = detector.detect(frame)
                snap = monitor.update(t, result.ear.average if result.ear else None,
                                      result.pose, face_found=result.found)
                recorder.record(snap, t)

                if snap.alarm and t - last_alert_t > 0.05:
                    last_alert_t = t
                    alert.play()
                    flash_until = t + config.flash_seconds

                frame = renderer.draw(frame, snap, fps=fps,
                                      muted=not config.alarm_enabled,
                                      flash=t < flash_until,
                                      landmarks=result.landmarks)
                cv2.imshow("DrowsinessDetector", frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord("q")):
                    break
                if key == ord("c"):
                    monitor.recalibrate()
                    print("정면 자세를 다시 보정합니다. 정면을 바라봐 주세요.")
                if key == ord("m"):
                    alert.enabled = not alert.enabled
                    print(f"경고음 {'켜짐' if alert.enabled else '꺼짐'}")
                fps = 0.9 * fps + 0.1 * (1.0 / max(1e-3, time.time() - start - t))
    except KeyboardInterrupt:
        print("\n사용자가 중단했습니다.")
    finally:
        camera.release()
        recorder.close()
        cv2.destroyAllWindows()

    print(format_summary(recorder.summary(), monitor.summary()))
    return 0


def main(argv: Optional[list] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        config = config_from_args(args)
    except (ValueError, FileNotFoundError) as exc:
        print(f"[설정 오류] {exc}", file=sys.stderr)
        return 2

    if args.image:
        return run_image(config, args)
    if args.demo:
        return run_demo(config, args)
    if args.headless:
        print("--headless는 --demo 또는 --image와 함께 사용하세요.", file=sys.stderr)
        return 2
    return run_camera(config, args)


if __name__ == "__main__":
    sys.exit(main())
