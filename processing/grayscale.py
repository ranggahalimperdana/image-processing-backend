import cv2


def to_grayscale(image):
    """
    Konversi citra RGB ke grayscale
    Sesuai modul praktikum PCD
    """
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
