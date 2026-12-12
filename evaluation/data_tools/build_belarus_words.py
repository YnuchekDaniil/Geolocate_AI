import numpy as np
from threadpoolctl import threadpool_limits

from models.dense_belarus import RELEASE
from models.local_words import build_word_index


if __name__ == "__main__":
    with np.load(RELEASE, allow_pickle=False) as archive:
        image_ids = archive["image_ids"]
    with threadpool_limits(limits=3):
        build_word_index(image_ids)
