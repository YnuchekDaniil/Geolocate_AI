import csv
import os
from dataclasses import dataclass, replace
from functools import cached_property, lru_cache
from pathlib import Path

from PIL.ExifTags import GPSTAGS, IFD

ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "data" / "dataset"
EXPERIMENTS = DATASET / "experiments"
STREETCLIP_INDEX = EXPERIMENTS / "streetclip_retrieval" / "train_flat_embeddings.npz"

CITY_LABELS = {"Minsk": "Минск", "Grodno": "Гродно"}
LOCAL_CITY_CODES = {"minsk": "Minsk", "grodno": "Grodno", "hrodna": "Grodno"}


@dataclass(frozen=True)
class PhotoMatch:
    image_id: str
    path: Path
    latitude: float
    longitude: float

    @property
    def url(self):
        return f"https://www.mapillary.com/app/?pKey={self.image_id}"


@dataclass(frozen=True)
class UnescoMatch:
    site_id: int
    name: str
    latitude: float
    longitude: float

    @property
    def url(self):
        return f"https://whc.unesco.org/en/list/{self.site_id}/"


@dataclass(frozen=True)
class Location:
    city: str
    country: str
    latitude: float
    longitude: float
    region: str = ""
    matches: tuple[PhotoMatch, ...] = ()
    alternatives: tuple[str, ...] = ()
    method: str = ""
    regional_retrieval: bool = False
    text_evidence: str = ""
    population: int = 0
    alternative_areas: tuple[tuple[float, float], ...] = ()
    geometrically_verified: bool = False
    sequence_count: int = 1
    alternative_matches: tuple[PhotoMatch | None, ...] = ()
    alternative_cities: tuple[tuple[str, float, float], ...] = ()
    reference_alternatives: tuple[str, ...] = ()
    country_supported: bool | None = None
    city_supported: bool | None = None
    region_estimate: str = ""
    unesco: UnescoMatch | None = None


def get_exif_coords(image):
    try:
        gps = {
            GPSTAGS.get(tag, tag): value
            for tag, value in image.getexif().get_ifd(IFD.GPSInfo).items()
        }
        coordinates = []
        for axis, positive, negative, limit in (
            ("Latitude", "N", "S", 90),
            ("Longitude", "E", "W", 180),
        ):
            reference = gps[f"GPS{axis}Ref"]
            if isinstance(reference, bytes):
                reference = reference.decode("ascii")
            if reference not in (positive, negative):
                return None
            degrees, minutes, seconds = map(float, gps[f"GPS{axis}"])
            value = degrees + minutes / 60 + seconds / 3600
            if not (0 <= value <= limit):
                return None
            coordinates.append(-value if reference == negative else value)
        return tuple(coordinates)
    except (AttributeError, KeyError, OSError, TypeError, ValueError, ZeroDivisionError):
        return None


def reference_path(city, image_id):
    return DATASET / city.lower() / "flat" / f"{image_id}.jpg"


def sequence_matches(index, ranked, limit=6):
    matches = []
    for row in ranked:
        image_id = str(index["image_ids"][row])
        path = (
            ROOT / str(index["paths"][row]) if "paths" in index
            else reference_path(str(index["cities"][row]), image_id)
        )
        if path.is_file():
            matches.append(PhotoMatch(
                image_id,
                path,
                float(index["latitudes"][row]),
                float(index["longitudes"][row]),
            ))
        if len(matches) == limit:
            break
    return tuple(matches)


def load_city_catalog(min_population=100_000, include_small_countries=True):
    with (ROOT / "data" / "worldcities.csv").open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    cities = {}
    for row in sorted(rows, key=lambda row: float(row["population"] or 0), reverse=True):
        if not include_small_countries and float(row["population"] or 0) < min_population:
            continue
        candidates = cities.setdefault(row["country"], {})
        if candidates and float(row["population"] or 0) < min_population:
            continue
        if len(candidates) < 150 and row["city"] not in candidates:
            candidates[row["city"]] = Location(
                row["city"], row["country"], float(row["lat"]), float(row["lng"]), row["admin_name"],
                population=int(float(row["population"] or 0)),
            )
    return dict(sorted(cities.items()))


class StreetGeolocator:
    def __init__(self):
        import torch
        from huggingface_hub import snapshot_download
        from transformers import CLIPModel, CLIPProcessor

        from dataset_builder.streetclip_build_index import MODEL_NAME

        torch.set_num_threads(min(4, torch.get_num_threads()))
        # A local directory also prevents Transformers' background conversion request.
        checkpoint = snapshot_download(MODEL_NAME, local_files_only=True)
        self.processor = CLIPProcessor.from_pretrained(checkpoint, local_files_only=True)
        self.model = CLIPModel.from_pretrained(checkpoint, local_files_only=True).eval()
        self.catalog = load_city_catalog()
        self.countries = tuple(self.catalog)
        self.country_features = self.encode_text(self.countries)
        self.legacy_countries = tuple(load_city_catalog(include_small_countries=False))
        self.legacy_features = self.country_features[[self.countries.index(c) for c in self.legacy_countries]]
        self.logit_scale = self.model.logit_scale.exp().item()
        self.city_features = lru_cache(maxsize=256)(self._city_features)
        self.names_features = lru_cache(maxsize=256)(self._names_features)
        self.script_features = lru_cache(maxsize=1)(self._script_features)
        self.scene_prompts = {}
        self.visual_index = load_streetclip_index()
        from models.streetclip_regional import expand_references

        self.multinational_index = expand_references(
            self.visual_index, DATASET / "global_street_references_v1/release.npz"
        )

    def _city_features(self, country):
        return self.encode_text([f"A photo taken in {city}, {country}." for city in self.catalog[country]])

    @cached_property
    def semantic_features(self):
        return {category: self.encode_text(labels) for category, labels in SEMANTIC_FEATURES.items()}

    def _names_features(self, country):
        return self.encode_text(tuple(self.catalog[country]))

    def _script_features(self):
        from models.streetclip_semantics import SCRIPT_CUES

        return self.encode_text([label for label, _ in SCRIPT_CUES])

    def scene_features(self, label, countries):
        import torch

        prompts = [f"A photo of {label} in {country}" for country in countries]
        missing = [prompt for prompt in prompts if prompt not in self.scene_prompts]
        if missing:
            self.scene_prompts.update(zip(missing, self.encode_text(missing), strict=True))
        return torch.stack([self.scene_prompts[prompt] for prompt in prompts])

    def encode_text(self, labels):
        import torch
        from torch.nn.functional import normalize

        with torch.inference_mode():
            chunks = []
            for offset in range(0, len(labels), 64):
                inputs = self.processor(
                    text=list(labels[offset:offset + 64]), return_tensors="pt", padding=True, truncation=True
                )
                features = self.model.get_text_features(**inputs)
                chunks.append(normalize(getattr(features, "pooler_output", features), dim=-1))
            return torch.cat(chunks)

    def locate(self, image, *, promote_joint=False):
        import torch
        from torch.nn.functional import normalize

        with torch.inference_mode():
            features = self.model.get_image_features(
                **self.processor(images=image, return_tensors="pt")
            )
            query = normalize(getattr(features, "pooler_output", features), dim=-1)
            location, vector = self.locate_query(image, query, promote_joint=promote_joint)
            if not promote_joint and os.getenv("GEOLOCATE_STREETCLIP_CITY_RANKING", "1") != "0":
                from models.streetclip_geographic_city import CITY_RANKING_SETTINGS

                location = self.geographic_city_ranking.rank(query, location, CITY_RANKING_SETTINGS)
                location = self.refine_country(query, location)
                location = self.refine_alternatives(query, location)
            return location, vector

    @cached_property
    def geographic_city_ranking(self):
        from models.streetclip_geographic_city import GeographicCityRanking

        return GeographicCityRanking(self)

    @cached_property
    def country_ranking(self):
        from models.streetclip_country_ranking import load_country_ranking

        return load_country_ranking(self)

    @cached_property
    def alternative_ranking(self):
        from models.streetclip_alternatives import AlternativeRanking, load_settings

        settings = load_settings()
        return (AlternativeRanking(self), settings) if settings else None

    def refine_alternatives(self, query, location):
        if (location.method or location.regional_retrieval or len(location.reference_alternatives) >= 2
                or os.getenv("GEOLOCATE_STREETCLIP_ALTERNATIVES", "1") == "0"
                or os.getenv("GEOLOCATE_STREETCLIP_SEMANTICS", "script") != "script"
                or self.alternative_ranking is None):
            return location
        ranker, settings = self.alternative_ranking
        return ranker.rank(location, ranker.evidence(query, location), **settings)

    @cached_property
    def support_settings(self):
        from models.streetclip_support import load_settings

        return load_settings()

    def assess_support(self, vector, location):
        if (os.getenv("GEOLOCATE_STREETCLIP_SUPPORT", "1") == "0"
                or os.getenv("GEOLOCATE_STREETCLIP_SEMANTICS", "script") != "script"
                or os.getenv("GEOLOCATE_STREETCLIP_CITY_RANKING", "1") == "0"
                or not self.support_settings):
            return location
        import torch

        from models.streetclip_support import classify, score_margins

        with torch.inference_mode():
            verdict = classify(score_margins(self, torch.from_numpy(vector)[None], location), self.support_settings)
        return replace(location, country_supported=verdict.get("country"), city_supported=verdict.get("city"))

    @cached_property
    def region_ranking(self):
        from models.streetclip_regions import RegionRanking, load_settings

        settings = load_settings()
        return (RegionRanking(self), settings) if settings else None

    def assess_region(self, vector, location):
        if (location.method or location.regional_retrieval or location.text_evidence
                or os.getenv("GEOLOCATE_STREETCLIP_REGIONS", "1") == "0"
                or os.getenv("GEOLOCATE_STREETCLIP_CITY_RANKING", "1") == "0" or self.region_ranking is None):
            return location
        import torch

        ranker, settings = self.region_ranking
        with torch.inference_mode():
            return ranker.rank(location, ranker.evidence(torch.from_numpy(vector)[None], location), **settings)

    def refine_country(self, query, location):
        if (location.method or location.regional_retrieval
                or os.getenv("GEOLOCATE_STREETCLIP_COUNTRY_RANKING", "1") == "0"
                or os.getenv("GEOLOCATE_STREETCLIP_SEMANTICS", "script") != "script"
                or self.country_ranking is None):
            return location
        ranker, settings = self.country_ranking
        evidence = ranker.evidence(query, location, max_lead=settings["max_lead"])
        return ranker.rank(location, evidence, **settings)

    def locate_query(self, image, query, *, promote_joint=False):
        vector = query[0].cpu().numpy()
        text = self.rank_query(query, promote_joint=promote_joint)
        location = self.verify_image(image, vector, text)
        if not location.method and not promote_joint and os.getenv("GEOLOCATE_STREETCLIP_REGIONAL", "1") != "0":
            location = self.regional_location(vector, location)
            location = self.multinational_location(vector, location)
            location = self.confirm_reference_country(vector, text, location)
        return location, vector

    def confirm_reference_country(self, vector, text, location):
        from models.streetclip_country_confirmation import MIN_LEAD, MIN_SUPPORT, confirm_country
        from models.streetclip_regional import regional_scores

        index = self.multinational_index
        if (location.method or index is None or not index.get("balanced", False)
                or os.getenv("GEOLOCATE_STREETCLIP_COUNTRY_CONFIRMATION", "1") == "0"):
            return location
        names, scores, gaps = regional_scores(index, vector)
        name = names[0]
        country = str(index["countries"][index["cities"] == name][0])
        city = "Hrodna" if name == "Grodno" else str(name)
        place = self.catalog.get(country, {}).get(city)
        return confirm_country(text, location, place, float(scores[0]), float(gaps[0]),
                               MIN_SUPPORT, MIN_LEAD, "gallery")

    def multinational_location(self, vector, location):
        from models.streetclip_regional import regional_city

        catalog = self.multinational_index
        city = regional_city(catalog, vector)
        if city is None:
            return location
        country = str(catalog["countries"][catalog["cities"] == city][0])
        if catalog.get("balanced", False) and country == "Belarus":
            return location
        official = "Hrodna" if city == "Grodno" else city
        place = self.catalog.get(country, {}).get(official)
        if place is None:
            return location
        original = f"{location.city}, {location.country}"
        suggestion = f"{place.city}, {place.country}"
        if location.country != country:
            alternatives = tuple(dict.fromkeys((suggestion, *location.alternatives)))
            reference = (suggestion, *location.reference_alternatives)
            return replace(location, alternatives=alternatives[:2],
                           reference_alternatives=tuple(label for label in alternatives[:2] if label in reference))
        alternatives = tuple(dict.fromkeys((original, *location.alternatives)))
        return replace(place, alternatives=tuple(option for option in alternatives if option != suggestion)[:2],
                       regional_retrieval=True)

    def regional_location(self, vector, location):
        from models.streetclip_regional import regional_city

        match = regional_city(self.visual_index, vector)
        if match is None:
            return location
        city = next((name for name in self.catalog.get("Belarus", {}) if LOCAL_CITY_CODES.get(name.casefold()) == match), None)
        if city is None:
            return location
        if location.country != "Belarus" and os.getenv("GEOLOCATE_STREETCLIP_REGIONAL", "1") != "force":
            suggestion = f"{city}, Belarus"
            alternatives = tuple(dict.fromkeys((suggestion, *location.alternatives)))
            reference = (suggestion, *location.reference_alternatives)
            return replace(location, alternatives=alternatives[:2],
                           reference_alternatives=tuple(label for label in alternatives[:2] if label in reference))
        alternatives = dict.fromkeys((f"{location.city}, {location.country}", *location.alternatives))
        alternatives.pop(f"{city}, Belarus", None)
        return replace(self.catalog["Belarus"][city], alternatives=tuple(alternatives)[:2], regional_retrieval=True)

    def verify_image(self, image, vector, location, *, mask_overlay=True):
        """Only a geometrically verified reference may override the text hypotheses."""
        import numpy as np
        from dataset_builder.dinov2_vlad_retrieval import unique_sequence_ranking
        from models.belarus_geometry import geometric_support, local_features, reference_features
        from models.finetuned_retrieval import verified_position

        index = self.visual_index
        if index is None or not len(index["cities"]):
            return location
        scores = index["embeddings"] @ vector
        ranked = unique_sequence_ranking(scores, index["sequence_ids"])[:16]
        query = local_features(image, bottom_margin=0.06 if mask_overlay else 0.0)
        candidates, support = [], []
        for i in ranked:
            path = reference_path(str(index["cities"][i]), str(index["image_ids"][i]))
            try:
                reference = reference_features(str(index["image_ids"][i]), path)
            except (OSError, ValueError, KeyError):
                continue
            candidates.append(i)
            support.append(geometric_support(query, reference))
        confirmed = verified_position(index, np.asarray(candidates, dtype=int), np.asarray(support), 16., 4.)
        if confirmed is None:
            return location
        city, point, rows = confirmed
        name = next((name for name in self.catalog["Belarus"] if LOCAL_CITY_CODES.get(name.casefold()) == city), city)
        place = self.catalog["Belarus"].get(name, Location(name, "Belarus", *point))
        alternatives = dict.fromkeys((f"{location.city}, {location.country}", *location.alternatives))
        alternatives.pop(f"{name}, Belarus", None)
        return replace(place, latitude=float(point[0]), longitude=float(point[1]), matches=sequence_matches(index, rows),
                       alternatives=tuple(alternatives)[:2], method="StreetCLIP · геометрическая проверка")

    def rank_query(self, query, *, promote_joint=False):
        import torch
        with torch.inference_mode():
            semantics = os.getenv("GEOLOCATE_STREETCLIP_SEMANTICS", "script")
            def probabilities(text_features):
                return ((query @ text_features.T)[0] * self.logit_scale).softmax(dim=0)

            cues = []
            for category, label_features in (self.semantic_features.items() if semantics == "legacy" else ()):
                scores = probabilities(label_features)
                label_index = int(scores.argmax())
                if scores[label_index] > 0.5:
                    cues.append(SEMANTIC_FEATURES[category][label_index])

            def rank_countries(features, names):
                if semantics == "script":
                    from models.streetclip_semantics import script_country_scores

                    return script_country_scores(self, query, features, names)
                scores = probabilities(features)
                for label in cues:
                    top = scores.topk(min(10, len(names))).indices
                    scores[top] *= 1 + probabilities(self.scene_features(label, [names[i] for i in top])) * 0.5
                return scores

            country_scores = rank_countries(self.country_features, self.countries)

            options = []
            for idx in country_scores.topk(min(3, len(self.countries))).indices:
                country = self.countries[int(idx)]
                names = tuple(self.catalog[country])
                # Absolute city logits are comparable across lists of unequal size.
                scores = (query @ self.city_features(country).T)[0] * self.logit_scale
                scores = scores + country_scores[idx].log()
                for city_idx in scores.topk(min(3, len(names))).indices:
                    city = names[int(city_idx)]
                    options.append((float(scores[city_idx]), self.catalog[country][city]))
            options.sort(key=lambda item: item[0], reverse=True)
            winner = options[0][1].country
            names = tuple(self.catalog[winner])
            city_scores = query @ self.names_features(winner).T
            joint = self.catalog[winner][names[int(city_scores.argmax())]]
            legacy = self.legacy_countries[int(rank_countries(self.legacy_features, self.legacy_countries).argmax())]
            old_names = tuple(self.catalog[legacy])
            previous = self.catalog[legacy][old_names[int((query @ self.names_features(legacy).T).argmax())]]
            primary = joint if promote_joint else previous
            fallback = [joint, previous] + [loc for _, loc in options]
            alternatives = tuple(dict.fromkeys(f"{loc.city}, {loc.country}" for loc in fallback if loc != primary))
            return replace(primary, alternatives=alternatives[:2])


def load_streetclip_index():
    import numpy as np

    if not STREETCLIP_INDEX.is_file():
        return None
    with np.load(STREETCLIP_INDEX, allow_pickle=False) as data:
        return {
            field: data[field]
            for field in ("embeddings", "image_ids", "sequence_ids", "cities", "latitudes", "longitudes")
        }


def streetclip_matches(index, query, location):
    import numpy as np

    from dataset_builder.dinov2_vlad_retrieval import unique_sequence_ranking

    city = LOCAL_CITY_CODES.get(location.city.casefold())
    if index is None or location.country != "Belarus" or city is None:
        return ()
    candidates = np.flatnonzero(index["cities"] == city)
    similarities = index["embeddings"] @ query
    ranked = unique_sequence_ranking(similarities[candidates], index["sequence_ids"][candidates])
    return sequence_matches(index, candidates[ranked])

SEMANTIC_FEATURES = {
    "Architecture": [
        "Modern Urban Buildings", "General Residential Area", "Soviet Modernism and Brutalism",
        "Stalinist Empire Architecture", "Post-Soviet Panel Housing (Khrushchyovka)",
        "European Historical Center", "European Gothic Cathedrals", "European Urban Center",
        "Baroque and Rococo Buildings", "Classical Roman/Greek Style", "Modern Glass Skyscrapers",
        "Traditional Japanese Pagodas", "Chinese Imperial Architecture", "Mediterranean White Stucco Houses",
        "American Suburban Residential (Stick-built)", "Industrial/Factory Area", "Wooden Nordic Architecture",
        "Middle Eastern Clay/Adobe Houses", "Latin American Favelas/Slums", "British Terraced Housing",
        "Alpine Chalets", "Colonial Spanish Architecture", "South Asian Temple Architecture"
    ],
    "Writing & Signs": [
        "Latin alphabet signage", "Cyrillic alphabet signs", "Japanese Kanji and Kana",
        "Chinese Hanzi characters", "Korean Hangul script", "Arabic calligraphy signs",
        "Thai or South Asian scripts", "Greek letters", "Hebrew writing", "Vietnamese (Latin with diacritics)",
        "Bengali script", "Hindi Devanagari", "No visible text or blurry signs",
        "Yellow Pedestrian Sign Borders (CIS specific)", "Stop sign in local language",
        "Street name signs on house corners", "Free-standing metal street signs"
    ],
    "Infrastructure": [
        "Standard Paved Street", "Right-hand traffic system", "Left-hand traffic system",
        "Yellow road markings (USA/Canada/South Africa)", "White road markings (Europe/CIS)",
        "Overhead trolleybus or tram wires", "Cobblestone streets", "Asian-style messy overhead power lines",
        "Modern bicycle infrastructure", "Dirt roads and unpaved paths", "Painted tree trunks (common in CIS/Mexico)",
        "Concrete block pavement (Tiles style)", "Chevron road signs (Red-White)", "Chevron road signs (Black-Yellow)"
    ],
    "Nature & Climate": [
        "Urban Area (No Nature)", "Public City Park", "Coniferous forest (Pines, Spruces)",
        "Deciduous forest (Oaks, Birches)", "Tropical palm trees", "Mediterranean cypress and olives",
        "Arid desert and sand", "Snowy winter landscape", "Mountainous alpine terrain",
        "Flat steppe or grasslands", "Coastal sea and ocean views", "Rice terraces and paddies",
        "Red soil/dirt (Common in Brazil/Africa)", "Lush jungle vegetation", "Savanna landscape"
    ],
    "OSINT & Markers": [
        "Concrete A-shaped utility poles (CIS/Soviet)",
        "Concrete poles with holes (Hungary/Poland/Romania)",
        "Wooden utility poles with ladder rungs",
        "Lattice steel electrical towers",
        "Utility poles with painted lower half (White/Black)",
        "European-style plastic road bollards (White with black/red stripe)",
        "Scandinavian-style snow poles (Reflective markers)",
        "Yellow license plates (Rear - UK/Netherlands/Luxembourg)",
        "Blue European license plate strips",
        "Yellow license plates (Front and Rear - NY/Colombia/Israel)",
        "Square-shaped license plates",
        "Double-headed traffic lights (Common in Japan)",
        "Back of road signs painted grey",
        "Back of road signs painted black (Brazil/Mexico)",
        "Specific fire hydrant shapes (US style vs European)",
        "Post-box styles (UK Red Pillar vs US Blue Box)"
    ]
}
