import cv2
import numpy as np


def roberts(image, threshold: int | None = None):
    """
    Roberts Cross Edge Detection
    threshold (optional):
      - None  → output grayscale edge
      - int   → output binary edge
    """

    # Pastikan grayscale
    if len(image.shape) == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    image = np.float32(image)

    # Roberts kernels
    kernel_x = np.array([[1, 0],
                         [0, -1]], dtype=np.float32)

    kernel_y = np.array([[0, 1],
                         [-1, 0]], dtype=np.float32)

    # Convolution
    gx = cv2.filter2D(image, cv2.CV_32F, kernel_x)
    gy = cv2.filter2D(image, cv2.CV_32F, kernel_y)

    # Gradient magnitude
    magnitude = np.sqrt(gx ** 2 + gy ** 2)

    # Normalisasi ke 0–255
    magnitude = cv2.normalize(
        magnitude, None,
        0, 255,
        cv2.NORM_MINMAX
    ).astype(np.uint8)

    # 🔥 INI KUNCI (threshold beneran kerja)
    if threshold is not None:
        _, magnitude = cv2.threshold(
            magnitude,
            threshold,
            255,
            cv2.THRESH_BINARY
        )

    return magnitude
