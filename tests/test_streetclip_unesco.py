import unittest

import torch

from models.streetclip_unesco import UnescoLookup, best_site
from utils import Location, UnescoMatch


class StreetClipUnescoTests(unittest.TestCase):
    def test_generic_scene_and_tied_places_do_not_suggest_a_site(self):
        sites = (UnescoMatch(166, "Sydney Opera House", -33.856667, 151.215278),
                 UnescoMatch(987, "Other site", -33., 151.))
        self.assertIsNone(best_site(sites, [.22, .21, .24, .12, .13, .14]))
        self.assertIsNone(best_site(sites, [.22, .215, .19, .12, .13, .14]))
        self.assertEqual(best_site(sites, [.32, .21, .20, .12, .13, .14]), sites[0])

    def test_catalog_matches_an_alternative_country_without_replacing_location(self):
        def encode(prompts):
            return torch.tensor([[.35 if "Sydney Opera House" in p else .12] for p in prompts])

        lookup = UnescoLookup(encode)
        estimate = Location("Auckland", "New Zealand", -36.8, 174.7, alternatives=("Sydney, Australia",))
        site = lookup.suggest([1.], estimate)
        self.assertEqual(site.site_id, 166)
        self.assertEqual(estimate.city, "Auckland")
        self.assertEqual(site.url, "https://whc.unesco.org/en/list/166/")
