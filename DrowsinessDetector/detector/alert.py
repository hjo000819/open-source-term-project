from threading import Thread
from time import monotonic


def play_beep():
    try:
        import winsound
    except ImportError:
        print("\a", end="", flush=True)
        return
    try:
        winsound.Beep(1100, 250)
    except RuntimeError:
        print("\a", end="", flush=True)


class AlertManager:
    def __init__(self, enabled=True):
        self.enabled = enabled
        self.next_beep = 0.0

    def sound(self):
        now = monotonic()
        if self.enabled and now >= self.next_beep:
            self.next_beep = now + 2.0
            Thread(target=play_beep, daemon=True).start()


def draw_status(cv2, frame, ear, angle, warnings):
    height, width = frame.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    for index, warning in enumerate(warnings):
        top = index * 36
        cv2.rectangle(frame, (0, top), (width, top + 35), (35, 42, 166), -1)
        cv2.putText(frame, warning, (14, top + 24), font, 0.58,
                    (255, 255, 255), 1, cv2.LINE_AA)

    ear_text = "--" if ear is None else f"{ear:.2f}"
    angle_text = "--" if angle is None else f"{angle:.1f} deg"
    cv2.rectangle(frame, (0, height - 54), (width, height), (22, 25, 34), -1)
    cv2.putText(frame, f"EAR {ear_text}   |   Neck tilt {angle_text}",
                (14, height - 31), font, 0.53, (245, 245, 245), 1, cv2.LINE_AA)
    cv2.putText(frame, "Q / ESC to quit", (14, height - 10), font, 0.42,
                (185, 190, 202), 1, cv2.LINE_AA)
