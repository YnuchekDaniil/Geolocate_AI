import json

import cv2
import torch
from threadpoolctl import threadpool_limits

from evaluation.benchmark_continuation import SELECTED
from evaluation.check_repeat_drives_holdout import benchmark
from evaluation.continue_belarus import REPORT, checkpoint
from models.continuation_belarus import ContinuationGeolocator


if __name__ == "__main__":
    choice = json.loads(SELECTED.read_text(encoding="utf-8"))["selection"]
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    with threadpool_limits(limits=1):
        locator = ContinuationGeolocator(choice, checkpoint(choice["arm"], choice["epoch"]))
        benchmark(locator, REPORT, choice, locator.extended)
