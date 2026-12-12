import numpy as np


def scaled(features, weights):
    channels = np.r_[np.repeat(weights[0], 256), np.tile(weights[1:], 128)]
    descriptors = features * np.sqrt(channels)
    return descriptors / np.linalg.norm(descriptors, axis=1, keepdims=True)
