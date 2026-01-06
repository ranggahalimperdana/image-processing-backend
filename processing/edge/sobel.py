import cv2
import numpy as np

def sobel(image, threshold: int | None = None):
    if len(image.shape) == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    image = np.float32(image)

    gx = cv2.Sobel(image, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(image, cv2.CV_32F, 0, 1, ksize=3)

    magnitude = np.sqrt(gx**2 + gy**2)

    # 🔥 INI KUNCI UTAMA
    if threshold is not None:
        _, magnitude = cv2.threshold(
            magnitude,
            threshold,
            255,
            cv2.THRESH_BINARY
        )

    magnitude = np.clip(magnitude, 0, 255)
    return magnitude.astype(np.uint8)
