from concurrent.futures import ThreadPoolExecutor

import cv2

from evaluation.city_coverage import INVENTORY, read_rows
from models.belarus_geometry import CACHE, write_features
from utils import ROOT


if __name__ == "__main__":
    cv2.setNumThreads(1)
    CACHE.mkdir(parents=True, exist_ok=True)
    rows = read_rows(INVENTORY)
    with ThreadPoolExecutor(max_workers=6) as pool:
        for i, _ in enumerate(pool.map(lambda row: write_features(row["image_id"], ROOT / row["path"]), rows), 1):
            if i % 500 == 0 or i == len(rows):
                print(f"Local features: {i}/{len(rows)}", flush=True)
