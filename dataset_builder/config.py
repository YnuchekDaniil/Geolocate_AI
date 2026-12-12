
import os

from dotenv import load_dotenv

from dataset_builder._paths import PROJECT_ROOT

# ==========================================
# PROJECT PATHS
# ==========================================

DATA_DIR = PROJECT_ROOT / "data"

COVERAGE_DIR = DATA_DIR / "coverage"

BOUNDARIES_DIR = DATA_DIR / "boundaries"

COVERAGE_DIR.mkdir(
    parents=True,
    exist_ok=True
)

BOUNDARIES_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ==========================================
# ENVIRONMENT
# ==========================================

load_dotenv(PROJECT_ROOT / ".env")

MAPILLARY_ACCESS_TOKEN = os.getenv(
    "MAPILLARY_ACCESS_TOKEN"
)


# ==========================================
# CITY BOUNDARIES
# ==========================================

CITIES = {
    "Minsk": {
        "boundary_file": (
            BOUNDARIES_DIR / "minsk.geojson"
        )
    },

    "Grodno": {
        "boundary_file": (
            BOUNDARIES_DIR / "grodno.geojson"
        )
    }
}


# ==========================================
# VALIDATION
# ==========================================

def validate_config():

    if not MAPILLARY_ACCESS_TOKEN:
        raise ValueError(
            "MAPILLARY_ACCESS_TOKEN not found. "
            "Check your .env file."
        )

    if not MAPILLARY_ACCESS_TOKEN.startswith("MLY|"):
        raise ValueError(
            "Unexpected Mapillary token format."
        )

    return True
