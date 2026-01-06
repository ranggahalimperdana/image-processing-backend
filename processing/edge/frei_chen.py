import cv2
import numpy as np
from math import sqrt


def frei_chen(image):
    """
    Frei-Chen edge detection
    Menggunakan 4 kernel utama Frei-Chen
    """

    # Pastikan grayscale
    if len(image.shape) == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    image = np.float32(image)

    s2 = sqrt(2)

    # Kernel Frei-Chen (utama)
    kernels = [
        np.array([[1, 0, -1],
                  [s2, 0, -s2],
                  [1, 0, -1]], dtype=np.float32),

        np.array([[1, s2, 1],
                  [0, 0, 0],
                  [-1, -s2, -1]], dtype=np.float32),

        np.array([[0, -1, s2],
                  [1, 0, -1],
                  [-s2, 1, 0]], dtype=np.float32),

        np.array([[s2, -1, 0],
                  [-1, 0, 1],
                  [0, 1, -s2]], dtype=np.float32)
    ]

    # Hitung respon tiap kernel
    magnitude = np.zeros_like(image)

    for k in kernels:
        response = cv2.filter2D(image, -1, k)
        magnitude += response ** 2

    # Magnitude total
    magnitude = np.sqrt(magnitude)

    # Normalisasi
    magnitude = cv2.normalize(
        magnitude, None, 0, 255,
        cv2.NORM_MINMAX
    )

    return magnitude.astype(np.uint8)
