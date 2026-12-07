from math import atan2, degrees, dist


def calculate_ear(eye):
    """Compute EAR from six ordered landmarks in pixel coordinates."""
    width = dist(eye[0], eye[3])
    if width == 0:
        return None
    return (dist(eye[1], eye[5]) + dist(eye[2], eye[4])) / (2 * width)


def calculate_neck_angle(ear, shoulder):
    """Return the angle between the image's upward vertical and shoulder-to-ear line."""
    rise = shoulder[1] - ear[1]
    if rise <= 0:
        return None
    return degrees(atan2(abs(ear[0] - shoulder[0]), rise))
