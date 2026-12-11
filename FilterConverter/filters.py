"""Image filters used by the command-line converter."""

import cv2


def grayscale(image):
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def blur(image):
    return cv2.GaussianBlur(image, (15, 15), 0)


FILTERS = {"grayscale": grayscale, "blur": blur}
