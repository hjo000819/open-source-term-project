import argparse
from math import isfinite
from time import monotonic

from detector.alert import AlertManager, draw_status
from detector.metrics import calculate_ear, calculate_neck_angle
from detector.state import SustainedCondition


WINDOW = "Drowsiness & Posture Detector"
EYES = ((362, 385, 387, 263, 373, 380), (33, 160, 158, 133, 153, 144))
EAR_SHOULDER_PAIRS = ((7, 11), (8, 12))


def parse_args():
    parser = argparse.ArgumentParser(description="Webcam drowsiness and posture alerts")
    parser.add_argument("--camera", type=int, default=0, help="Camera index (default: 0)")
    parser.add_argument("--ear", type=float, default=0.22, help="EAR threshold (default: 0.22)")
    parser.add_argument("--neck", type=float, default=28.0, help="Neck tilt threshold in degrees")
    parser.add_argument("--eye-seconds", type=float, default=0.75)
    parser.add_argument("--posture-seconds", type=float, default=1.2)
    parser.add_argument("--mute", action="store_true", help="Disable audible alerts")
    args = parser.parse_args()
    if args.camera < 0 or not 0 < args.ear < 1 or not 0 < args.neck < 90:
        parser.error("Use camera >= 0, 0 < EAR < 1 and 0 < neck < 90.")
    if any(not isfinite(value) or value <= 0 for value in (args.eye_seconds, args.posture_seconds)):
        parser.error("Durations must be finite and positive.")
    return args


def measure_eyes(cv2, frame, face, pixel):
    if face is None:
        return None
    eyes = [[pixel(face.landmark[index]) for index in indices] for indices in EYES]
    ratios = [calculate_ear(eye) for eye in eyes]
    if None in ratios:
        return None
    for eye in eyes:
        for x, y in eye:
            cv2.circle(frame, (round(x), round(y)), 2, (125, 242, 120), -1)
    return (ratios[0] + ratios[1]) / 2


def measure_posture(cv2, frame, pose, pixel):
    if pose is None:
        return None
    pairs = [(pose.landmark[ear], pose.landmark[shoulder])
             for ear, shoulder in EAR_SHOULDER_PAIRS]
    visible = [(ear, shoulder) for ear, shoulder in pairs
               if min(ear.visibility, shoulder.visibility) >= 0.55
               and all(0 <= point.x <= 1 and 0 <= point.y <= 1 for point in (ear, shoulder))]
    if not visible:
        return None
    ear, shoulder = max(visible, key=lambda pair: min(point.visibility for point in pair))
    ear_xy, shoulder_xy = pixel(ear), pixel(shoulder)
    angle = calculate_neck_angle(ear_xy, shoulder_xy)
    if angle is not None:
        cv2.line(frame, tuple(map(round, ear_xy)), tuple(map(round, shoulder_xy)),
                 (255, 211, 80), 2, cv2.LINE_AA)
    return angle


def main():
    args = parse_args()
    try:
        import cv2
        import mediapipe as mp
    except ImportError as error:
        raise SystemExit(f"Could not import a dependency: {error}. Install requirements.txt.") from error

    camera = cv2.VideoCapture(args.camera)
    if not camera.isOpened():
        camera.release()
        raise SystemExit(f"Could not open camera {args.camera}. Check permissions or try --camera 1.")

    eye_condition = SustainedCondition(args.eye_seconds)
    posture_condition = SustainedCondition(args.posture_seconds)
    alerts = AlertManager(enabled=not args.mute)
    try:
        with mp.solutions.holistic.Holistic(
            model_complexity=1, min_detection_confidence=0.5, min_tracking_confidence=0.5
        ) as holistic:
            while True:
                ok, frame = camera.read()
                if not ok:
                    raise SystemExit("Could not read a frame from the camera.")
                frame = cv2.flip(frame, 1)
                height, width = frame.shape[:2]

                def pixel(landmark):
                    return landmark.x * width, landmark.y * height

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                rgb.flags.writeable = False
                result = holistic.process(rgb)
                ear = measure_eyes(cv2, frame, result.face_landmarks, pixel)
                angle = measure_posture(cv2, frame, result.pose_landmarks, pixel)
                now = monotonic()
                warnings = []
                if eye_condition.update(ear is not None and ear < args.ear, now):
                    warnings.append("EYES CLOSED - TAKE A BREAK")
                if posture_condition.update(angle is not None and angle >= args.neck, now):
                    warnings.append("NECK TILT - ADJUST YOUR POSTURE")
                draw_status(cv2, frame, ear, angle, warnings)
                if warnings:
                    alerts.sound()
                cv2.imshow(WINDOW, frame)
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break
                if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    break
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
