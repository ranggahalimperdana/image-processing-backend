import cv2
import numpy as np

def histogram_gray(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    hist = cv2.calcHist([gray], [0], None, [256], [0,256])
    hist = hist.flatten()
    return hist.tolist()
