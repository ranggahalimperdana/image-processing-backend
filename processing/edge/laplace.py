import cv2
import numpy as np

def laplace(img):
    lap = cv2.Laplacian(img, cv2.CV_32F)
    lap = np.absolute(lap)
    lap = cv2.normalize(lap, None, 0, 255, cv2.NORM_MINMAX)
    return lap.astype(np.uint8)
