"""Collect separate mid-sized-city calibration and test streets."""
from evaluation.city_coverage import read_rows
from evaluation.collect_world_streets_holdout import MANIFEST as LARGE_TEST, collect
from evaluation.collect_world_streets_validation import MANIFEST as LARGE_CALIBRATION
from utils import DATASET

FOLDER = DATASET / "world_small_cities_v1"
CALIBRATION = FOLDER / "val" / "manifest.csv"
TEST = FOLDER / "test" / "manifest.csv"
PER_CITY = 4
PLACES = {
    "val": (
        ("East Asia", "Japan", "Takamatsu"), ("South Asia", "India", "Mysore"),
        ("Africa", "South Africa", "George"), ("South America", "Brazil", "Blumenau"),
        ("North America", "United States", "Santa Rosa"), ("Oceania", "Australia", "Ballarat"),
    ),
    "test": (
        ("East Asia", "Japan", "Matsumoto"), ("South Asia", "India", "Mangalore"),
        ("Africa", "South Africa", "Pietermaritzburg"), ("South America", "Brazil", "São Carlos"),
        ("North America", "United States", "Boise"), ("Oceania", "Australia", "Bendigo"),
    ),
}


if __name__ == "__main__":
    excluded = read_rows(LARGE_TEST) + read_rows(LARGE_CALIBRATION)
    if TEST.is_file():
        excluded.extend(read_rows(TEST))
    collect(FOLDER / "val", PLACES["val"], PER_CITY, excluded=excluded)
    collect(FOLDER / "test", PLACES["test"], PER_CITY, excluded=excluded + read_rows(CALIBRATION))
