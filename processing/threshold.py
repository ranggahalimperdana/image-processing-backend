import cv2
import numpy as np


def threshold_binary(image, value):
    # Pastikan grayscale
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image

    # Thresholding
    _, binary = cv2.threshold(
        gray,
        value,
        255,
        cv2.THRESH_BINARY
    )

    return binary
