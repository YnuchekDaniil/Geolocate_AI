"""Suggest UNESCO World Heritage sites using the current StreetCLIP embedding."""

import csv
from functools import lru_cache

import numpy as np
import pandas as pd
import torch
from xlrd.biffh import XLRDError

from utils import ROOT, UnescoMatch

CATALOG = ROOT / "data" / "whc-sites-2025.xls"
COUNTRIES = ROOT / "data" / "worldcities.csv"
BACKGROUND = (
    "A photo of an ordinary street with no famous landmark.",
    "A photo of an unidentified building.",
    "A photo of a generic urban skyline.",
    "A photo of a landscape with no recognizable landmark.",
)


def best_site(sites, scores):
    """Return a suggestion only when its name beats other sites and generic scenes."""
    remaining = np.asarray(scores, dtype=float)
    if not sites or len(remaining) != len(sites) + len(BACKGROUND) or not np.isfinite(remaining).all():
        return None
    winner = int(remaining.argmax())
    if winner >= len(sites) or remaining[winner] < .16:
        return None
    rival = np.delete(remaining, winner).max()
    return sites[winner] if remaining[winner] - rival >= .01 else None


class UnescoLookup:
    def __init__(self, encoder, catalog=CATALOG, countries=COUNTRIES):
        self.encoder = encoder
        self.candidates = lru_cache(maxsize=32)(self._candidates)
        with countries.open(encoding="utf-8-sig", newline="") as source:
            self.country_codes = {r["country"].casefold(): r["iso2"].lower() for r in csv.DictReader(source)}
        columns = ["id_no", "site_name_en", "latitude", "longitude", "iso_code"]
        try:
            data = pd.read_excel(catalog, usecols=columns, engine="xlrd").dropna(subset=columns)
        except XLRDError as error:
            raise ValueError(f"Unreadable UNESCO catalog: {catalog.name}") from error
        self.sites = {}
        for row in data.itertuples(index=False):
            latitude, longitude = float(row.latitude), float(row.longitude)
            name = row.site_name_en.strip()
            if name and -90 <= latitude <= 90 and -180 <= longitude <= 180:
                site = UnescoMatch(int(row.id_no), name, latitude, longitude)
                for code in row.iso_code.lower().split(","):
                    self.sites.setdefault(code.strip(), {})[site.site_id] = site

    def _candidates(self, codes):
        catalog = {}
        for code in codes:
            catalog.update(self.sites.get(code, {}))
        sites = tuple(catalog.values())
        if not sites:
            return (), None
        prompts = [f"A photo of {site.name}." for site in sites]
        return sites, self.encoder((*prompts, *BACKGROUND))

    def suggest(self, vector, location):
        names = (location.country, *(label.rsplit(", ", 1)[-1] for label in location.alternatives))
        codes = tuple(sorted({self.country_codes[name.casefold()] for name in names if name.casefold() in self.country_codes}))
        sites, features = self.candidates(codes)
        if not sites:
            return None
        with torch.inference_mode():
            query = torch.as_tensor(vector, dtype=features.dtype, device=features.device)
            scores = (features @ query.reshape(-1)).cpu().numpy()
        return best_site(sites, scores)
