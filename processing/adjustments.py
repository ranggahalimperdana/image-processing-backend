import numpy as np

def brightness_contrast(img, brightness=0, contrast=0):
    img = img.astype(np.float32)

    img = img + brightness

    if contrast != 0:
        factor = (259 * (contrast + 255)) / (255 * (259 - contrast))
        img = factor * (img - 128) + 128

    return np.clip(img, 0, 255).astype(np.uint8)
