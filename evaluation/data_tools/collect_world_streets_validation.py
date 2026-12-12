"""Collect calibration drives from cities outside the frozen world holdout."""
from evaluation.city_coverage import read_rows
from evaluation.collect_world_streets_holdout import MANIFEST as HOLDOUT, collect
from utils import DATASET

FOLDER = DATASET / "world_streets_validation_v1"
MANIFEST = FOLDER / "manifest.csv"
PLACES = (
    ("East Asia", "Japan", "Nagoya"), ("East Asia", "Japan", "Sapporo"),
    ("South Asia", "India", "Kolkāta"), ("South Asia", "India", "Hyderābād"),
    ("Africa", "South Africa", "Durban"), ("Africa", "South Africa", "Pretoria"),
    ("South America", "Brazil", "Curitiba"), ("South America", "Brazil", "Belo Horizonte"),
    ("North America", "United States", "San Francisco"), ("North America", "United States", "Boston"),
    ("Oceania", "Australia", "Brisbane"), ("Oceania", "Australia", "Perth"),
)
PER_CITY = 4


if __name__ == "__main__":
    collect(FOLDER, PLACES, PER_CITY, excluded=read_rows(HOLDOUT))
