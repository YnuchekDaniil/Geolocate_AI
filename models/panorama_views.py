"""Project equirectangular street panoramas into normal perspective photos."""
from functools import lru_cache

import cv2
import numpy as np


@lru_cache(maxsize=12)
def rays(width, height, field_of_view):
    focal = (width / 2) / np.tan(np.radians(field_of_view) / 2)
    x = (np.arange(width, dtype=np.float32) - (width - 1) / 2) / focal
    y = ((height - 1) / 2 - np.arange(height, dtype=np.float32)) / focal
    return np.meshgrid(x, y)


def perspective(panorama, yaw, pitch=0., field_of_view=83., size=(720, 480)):
    source_height, source_width = panorama.shape[:2]
    if not 1.90 <= source_width / source_height <= 2.10:
        raise ValueError("A full equirectangular panorama must have roughly 2:1 dimensions")
    x, y = rays(*size, field_of_view)
    tilt = np.radians(pitch)
    vertical = np.cos(tilt) * y + np.sin(tilt)
    forward = np.cos(tilt) - np.sin(tilt) * y
    longitude = np.arctan2(x, forward) + np.radians(yaw)
    latitude = np.arctan2(vertical, np.hypot(x, forward))
    map_x = np.mod((longitude / (2 * np.pi) + .5) * source_width - .5, source_width).astype(np.float32)
    map_y = np.clip((.5 - latitude / np.pi) * source_height - .5, 0, source_height - 1).astype(np.float32)
    return cv2.remap(panorama, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
