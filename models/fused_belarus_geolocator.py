import json
import logging
import os

import numpy as np
import torch

from dataset_builder.dinov2_vlad_retrieval import haversine_m
from models.belarus_geometry_recheck import rejects_earlier_match
from models.belarus_reranker import file_digest
from models.belarus_spatial_cells import EXPERIMENT_SETTINGS as MINSK_CELL_SETTINGS
from models.belarus_spatial_fusion import accepts, candidate_streams, propose
from models.belarus_v2 import INDEX_FIELDS
from models.dense_belarus import nearby_candidates
from models.eigenplaces_belarus import EigenPlaces, WEIGHTS
from models.finetuned_retrieval import (
    RELEASE as APP_BASE, LearnedBelarusGeolocator, base_city_margin, estimate_dense, independent_street_match,
    learned_city, score_geometry,
)
from models.learned_belarus import GeoDescriptor
from models.repeat_drives import GALLERY as REPEAT_GALLERY, geometry_update, shortlist
from utils import DATASET, Location, sequence_matches

STREET_GALLERY = DATASET / "belarus_street_gaps_v1" / "gallery.npz"
RELEASE = DATASET / "belarus_spatial_fusion_v1" / "release.npz"


class FusedBelarusGeolocator(LearnedBelarusGeolocator):
    def __init__(self, release=RELEASE):
        super().__init__()
        with np.load(release, allow_pickle=False) as saved:
            signatures = [file_digest(p) for p in (REPEAT_GALLERY, STREET_GALLERY, WEIGHTS, APP_BASE)]
            if list(saved["release_sigs"]) != signatures:
                raise ValueError("Веса или каталог совместного поиска изменились.")
            with np.load(REPEAT_GALLERY, allow_pickle=False) as repeat, np.load(STREET_GALLERY, allow_pickle=False) as street:
                self.gallery = {key: np.concatenate((self.dense[key], repeat[key], street[key])) for key in INDEX_FIELDS}
                self.repeat_end = len(street["previous_ids"])
                self.repeat_reference = np.concatenate((self.metric_reference, repeat["learned"]))
            if not np.array_equal(saved["ids"], self.gallery["image_ids"]):
                raise ValueError("Совместный поиск рассчитан на другой порядок снимков.")
            self.settings = json.loads(saved["settings"].item())
            self.fusion = {key: saved[key] for key in ("original_ref", "final_ref", "earlier_ref", "rgb", "rgb_mask", "dino_bias", "eigen_bias")}
            self.epoch40, self.epoch120 = GeoDescriptor(), GeoDescriptor()
            for prefix, model in (("epoch40", self.epoch40), ("epoch120", self.epoch120)):
                model.load_state_dict({key: torch.from_numpy(saved[f"{prefix}.{key}"]) for key in model.state_dict()})
                model.eval()
        self.coordinates = np.column_stack((self.gallery["latitudes"], self.gallery["longitudes"]))
        self.extended_words = None
        self.minsk_reranker = None
        if os.getenv("GEOLOCATE_MINSK_RERANK", "0") == "1":
            from models.belarus_minsk_reranker import MinskReranker, RELEASE as MINSK_RELEASE

            if MINSK_RELEASE.is_file():
                try:
                    self.minsk_reranker = MinskReranker()
                except (OSError, KeyError, ValueError) as error:
                    logging.getLogger(__name__).warning("Переранжирование Минска недоступно: %s", error)
        self.spatial_cell_settings = None
        if os.getenv("GEOLOCATE_MINSK_SPATIAL_CELLS", "0") == "1":
            self.spatial_cell_settings = MINSK_CELL_SETTINGS
        self.dense_recheck = None
        self.late_geometry_check = None
        if os.getenv("GEOLOCATE_REQUIRE_GEOMETRY_AGREEMENT", "1") != "0":
            self.late_geometry_check = rejects_earlier_match
        self.reverse_geometry = None
        self.dual_city = None
        self.dual_city_fragments = None
        if os.getenv("GEOLOCATE_DUAL_CITY", "0") == "1":
            from models.belarus_dual_city import DualCity, RELEASE as DUAL_CITY_RELEASE
            from models.belarus_fragment_search import INDEX as DUAL_FRAGMENT_INDEX, FragmentSearch

            if DUAL_CITY_RELEASE.is_file() and DUAL_FRAGMENT_INDEX.is_file():
                try:
                    model = DualCity()
                    self.dual_city_fragments = FragmentSearch()
                    self.dual_city = model
                except (OSError, KeyError, ValueError) as error:
                    logging.getLogger(__name__).warning("Сравнение районов двух городов недоступно: %s", error)
        self.fragment_search = None
        self.fragment_policy = None
        if os.getenv("GEOLOCATE_FRAGMENT_SEARCH", "0") == "1":
            from models.belarus_fragment_search import INDEX as FRAGMENT_INDEX, RELEASE as FRAGMENT_RELEASE, FragmentSearch

            if FRAGMENT_INDEX.is_file() and FRAGMENT_RELEASE.is_file():
                try:
                    self.fragment_search, self.fragment_policy = FragmentSearch.released()
                except (OSError, KeyError, ValueError) as error:
                    logging.getLogger(__name__).warning("Поиск по фрагментам недоступен: %s", error)
        self.geometry_area_evidence = os.getenv("GEOLOCATE_GEOMETRY_AREAS", "0") == "1"
        self.eigen = EigenPlaces()
        from models.coverage_25 import Coverage25Refinement, RELEASE as EXPANDED_RELEASE

        self.coverage_25 = None
        if os.getenv("GEOLOCATE_COVERAGE_25", "1") != "0" and EXPANDED_RELEASE.is_file():
            from models.belarus_spatial_ranking import coordinates

            self.coverage_25 = Coverage25Refinement()
            self.extra_coordinates = coordinates(self.coverage_25.index)
        self.salad = None
        if os.getenv("GEOLOCATE_SALAD", "1") != "0":
            from models.belarus_salad_refinement import SaladRefinement, cache_directory

            if (cache_directory() / "dino_salad.ckpt").is_file():
                try:
                    self.salad = SaladRefinement(self.gallery["image_ids"])
                except (OSError, KeyError, ValueError, RuntimeError) as error:
                    logging.getLogger(__name__).warning("SALAD недоступен: %s", error)
        self.alternative_areas = None
        self.balanced_geometry = None
        if self.salad is not None and self.coverage_25 is not None and os.getenv("GEOLOCATE_BALANCED_GEOMETRY", "0") == "1":
            from models.belarus_balanced_geometry import BalancedGeometry

            self.balanced_geometry = BalancedGeometry(self.gallery, self.coverage_25.index)
        if self.salad is not None and self.coverage_25 is not None and os.getenv("GEOLOCATE_ALTERNATIVE_AREAS", "1") != "0":
            from models.belarus_alternative_areas import AlternativeAreas, RELEASE as AREA_RELEASE

            if AREA_RELEASE.is_file():
                try:
                    self.alternative_areas = AlternativeAreas()
                except (OSError, ValueError, KeyError) as error:
                    logging.getLogger(__name__).warning("Альтернативные зоны недоступны: %s", error)

    def locate_encoded(self, image, vlad, mean, city_hint=None):
        if city_hint is None or os.getenv("GEOLOCATE_GUIDED_REFINEMENT", "1") == "0":
            return super().locate_encoded(image, vlad, mean, city_hint)
        automatic = super().locate_encoded(image, vlad, mean)
        if automatic.city == city_hint:
            return automatic
        return super().locate_encoded(image, vlad, mean, city_hint)

    def locate_sequence(self, images, city_hint=None):
        from dataclasses import replace

        from dataset_builder.dinov2_build_vlad_index import aggregate_vlad
        from models.belarus_sequence_search import combine_locations, released_settings
        from models.belarus_v2 import normalized_mean

        settings = released_settings()
        if str(len(images)) not in settings:
            raise ValueError("Для такого количества кадров нет проверенной настройки поиска")
        patches = self.patch_features(images)
        locations = tuple(self.locate_encoded(image, aggregate_vlad(patch, self.centers), normalized_mean(patch),
                                              city_hint)
                          for image, patch in zip(images, patches, strict=True))
        return replace(combine_locations(locations, settings), sequence_count=len(images))

    def rerank_unverified(self, image, vlad, mean, vector, query, city, point, candidates, evidence, city_hint):
        if city_hint is not None:
            return None
        gallery, assets, config = self.gallery, self.fusion, self.metric_config
        state = self.settings["continuation"]
        raw = 0.65 * (gallery["embeddings"] @ vlad) + 0.35 * (gallery["means"] @ mean)
        base = assets["original_ref"] @ vector
        weight, blend = config["metric_weight"], state["weight"]
        repeat_score = (1 - weight) * raw[:self.repeat_end] + weight * (self.repeat_reference @ vector)
        repeat_gallery = {key: gallery[key][:self.repeat_end] for key in ("sequence_ids", "cities", "latitudes", "longitudes")}
        repeat = shortlist(repeat_gallery, len(self.metric_reference), raw[:self.repeat_end], repeat_score)
        combined = np.concatenate((candidates, repeat))
        support = np.concatenate((evidence, score_geometry(gallery, query, repeat, self.geometry_pool)))
        confirmed = geometry_update(gallery, len(self.metric_reference), combined, support, 16.0, 4.0)
        # The street-gap shortlist uses the earlier checkpoint, as in the frozen comparison.
        inputs = torch.from_numpy(vlad), torch.from_numpy(mean)
        with torch.inference_mode():
            final, final_logits, _ = self.epoch120(*inputs)
            _, original_logits, _ = self.metric(*inputs)
            earlier, _, _ = self.epoch40(*inputs)
        street_score = (1 - weight) * raw + weight * (assets["earlier_ref"] @ earlier.numpy())
        street = shortlist(gallery, self.repeat_end, raw, street_score)
        extra = score_geometry(gallery, query, street, self.geometry_pool)
        all_rows, all_support = np.r_[combined, street], np.r_[support, extra]
        extra_confirmed = geometry_update(gallery, self.repeat_end, all_rows, all_support, 16.0, 4.0)
        if extra_confirmed is not None:
            confirmed = extra_confirmed
        elif confirmed is not None and self.late_geometry_check and self.late_geometry_check(gallery, all_rows, all_support):
            confirmed = None
        if not independent_street_match(image, gallery, confirmed, 16.):
            confirmed = None
        dino = (1 - weight) * raw + (weight - blend) * base + blend * (assets["final_ref"] @ final.numpy())
        salad_score = None
        if confirmed is None:
            guessed = city
            if state["switch_city"]:
                fraction = blend / weight
                logits = fraction * final_logits.numpy() + (1 - fraction) * original_logits.numpy()
                guessed = str(learned_city(base_city_margin(vlad, mean, self.base), logits, config["city_weight"]))
            location, ranked = estimate_dense(gallery, dino, guessed, config)
        else:
            guessed, location, matched = confirmed
            ranked = np.r_[matched, nearby_candidates(gallery, dino, gallery["cities"] == guessed)]
        # The retrieval movement limit applies to approximate points. Applying it
        # after verification would return the old coordinates with a verified flag.
        cap_applies = confirmed is None or os.getenv("GEOLOCATE_PRESERVE_GEOMETRY", "1") == "0"
        if cap_applies and guessed == city and haversine_m(*point, *location) > state["cap"]:
            location = point
            _, ranked = estimate_dense(self.dense, repeat_score[:len(self.metric_reference)], city, config)
        if confirmed is None:
            proposal = self.fused_point(image, location, guessed, dino)
            radius = self.settings["parameters"]["radius"]
            if proposal is not None:
                location, guessed = proposal
            refinement = None
            if self.salad is not None:
                salad_score = self.salad.similarity(image)
                refinement = self.salad.refine(image, gallery, self.coordinates, location, guessed, dino,
                                               similarity=salad_score)
            if refinement is not None:
                location, guessed = refinement
                radius = self.salad.radius
            if proposal is not None or refinement is not None:
                scale = np.array([111195, 111195 * np.cos(np.radians(location[0]))])
                nearby = np.linalg.norm((self.coordinates - location) * scale, axis=1) <= radius
                city_mask = gallery["cities"] == guessed
                ranked = np.r_[nearby_candidates(gallery, dino, city_mask & nearby), nearby_candidates(gallery, dino, city_mask)]
        additional_matches = ()
        extra_series = set()
        areas = ()
        area_photos = ()
        if (self.coverage_25 is not None and confirmed is None and self.salad is not None
                and os.getenv("GEOLOCATE_SALAD_SCALES", "1") != "0"):
            from models.coverage_25 import describe_scores

            score = describe_scores(vlad, mean, self.coverage_25.index)
            if self.balanced_geometry is not None:
                result = self.balanced_geometry.refine(image, query, guessed, dino, salad_score, score,
                                                       all_rows, all_support, self.geometry_pool)
                if result is not None:
                    place, coordinates, matches = result
                    return Location(place, "Belarus", *map(float, coordinates),
                                    matches=sequence_matches(self.balanced_geometry.gallery, matches),
                                    geometrically_verified=True)
            proposed = self.coverage_25.refine(vlad, mean, np.asarray(location), guessed, score=score)
            if proposed is not None:
                location, additional_matches, extra_series = proposed
            extra_index = self.coverage_25.index
            extra_points = self.extra_coordinates
            correction = None
            geometric = []
            city_changed = False
            if self.dual_city is not None and self.dual_city_fragments is not None:
                fragments = self.dual_city_fragments
                sources = ((gallery, self.coordinates, dino), (gallery, self.coordinates, salad_score),
                           (extra_index, extra_points, score),
                           (fragments.gallery, fragments.points, fragments.scores(self.patch_features(image)[0])))
                changed = self.dual_city.refine(sources, guessed, self.coordinates[all_rows], all_support)
                if changed is not None:
                    guessed, correction = changed
                    city_changed = True
            if correction is None and guessed == "Minsk" and (self.minsk_reranker is not None or self.spatial_cell_settings is not None):
                sources = ((gallery, self.coordinates, dino), (gallery, self.coordinates, salad_score),
                           (extra_index, extra_points, score))
                if self.minsk_reranker is not None:
                    correction = self.minsk_reranker.refine(location, sources, self.coordinates[all_rows], all_support)
                else:
                    from models.belarus_spatial_cells import refine

                    correction = refine(location, guessed, sources, self.spatial_cell_settings)
            if correction is not None:
                location = correction
                scale = np.array([111195., 111195. * np.cos(np.radians(location[0]))])
                near = np.linalg.norm((self.coordinates - location) * scale, axis=1) <= 1000
                local = nearby_candidates(gallery, salad_score, near & (gallery["cities"] == guessed))
                if city_changed:
                    ranked = nearby_candidates(gallery, salad_score, gallery["cities"] == guessed)
                ranked = np.r_[local, ranked]
                close = np.linalg.norm((extra_points - location) * scale, axis=1) <= 1000
                extra_rows = nearby_candidates(extra_index, score, close & (extra_index["cities"] == guessed))[:3]
                additional_matches = sequence_matches(extra_index, extra_rows)
                extra_series = set(extra_index["sequence_ids"][extra_rows])
            if self.alternative_areas is not None:
                from models.belarus_alternative_areas import area_matches

                fragment_alternative_match = ()
                appended_matches = ()
                areas = self.alternative_areas.propose(
                    location, guessed, gallery, self.coordinates, dino, salad_score,
                    self.coverage_25.index, self.extra_coordinates, score)
                if self.geometry_area_evidence:
                    from models.belarus_geometry_areas import merge_geometry_areas, supported_areas

                    same = gallery["cities"][all_rows] == guessed
                    relevant = all_rows[same]
                    geometric = supported_areas(self.coordinates[relevant], gallery["sequence_ids"][relevant], all_support[same])
                    areas = merge_geometry_areas(location, areas, geometric)
                if self.fragment_search is not None:
                    from models.belarus_fragment_search import append_areas, offer_area, relocate

                    fragment = self.fragment_search
                    policy = self.fragment_policy
                    scores = fragment.scores(self.patch_features(image)[0])
                    regions = fragment.neighborhoods(scores, guessed, location)
                    if policy["geometry"]:
                        threshold, margin, cap = policy["geometry"]
                        rows = fragment.candidates(scores, guessed, regions)
                        strength = fragment.evidence(rows, query, self.geometry_pool)
                        accepted = fragment.confirm(rows, strength, self.coordinates[all_rows], all_support,
                                                    threshold, margin, anchor=location, cap=cap)
                        if accepted is not None:
                            place, point, matches = accepted
                            return Location(place, "Belarus", *map(float, point),
                                            matches=sequence_matches(fragment.gallery, matches), geometrically_verified=True)
                    if policy["point"]:
                        point = relocate(location, regions, policy["point"])
                        if np.any(point != location):
                            location = point
                            additional_matches = sequence_matches(fragment.gallery, regions[0][-1])
                            extra_series = set(fragment.gallery["sequence_ids"][regions[0][-1]])
                            areas = self.alternative_areas.propose(
                                location, guessed, gallery, self.coordinates, dino, salad_score,
                                extra_index, extra_points, score)
                    if policy["alternative"]:
                        offered = offer_area(location, areas, regions, *policy["alternative"])
                        if offered != areas:
                            fragment_alternative_match = sequence_matches(fragment.gallery, regions[0][-1], limit=1)
                        areas = offered
                    if policy.get("append"):
                        expanded = append_areas(location, areas, regions)
                        added = set(expanded[len(areas):])
                        appended_matches = tuple(next(iter(sequence_matches(fragment.gallery, area[-1], limit=1)), None)
                                                 for area in regions[:2] if tuple(area[0]) in added)
                        areas = expanded
                area_photos = area_matches(areas, guessed, gallery, self.coordinates, dino, salad_score,
                                           self.coverage_25.index, self.extra_coordinates, score)
                if fragment_alternative_match:
                    area_photos = (*fragment_alternative_match, *area_photos[1:])
                if appended_matches:
                    area_photos = (*area_photos[:-len(appended_matches)], *appended_matches)
        captures = {}
        for i in ranked:
            series = gallery["sequence_ids"][i]
            if series not in extra_series:
                captures.setdefault(series, i)
        if confirmed is None and (self.extended_words is not None or self.dense_recheck is not None
                                  or self.reverse_geometry is not None):
            verified = (self.dense_recheck(gallery, len(self.metric_reference), all_rows, all_support, location, guessed)
                        if self.dense_recheck is not None else None)
            reference = gallery
            if verified is None and self.reverse_geometry is not None:
                verified = self.reverse_geometry.find(gallery, query, guessed, location, all_rows, all_support,
                                                      self.geometry_pool)
            if verified is None and self.extended_words is not None:
                verified = self.extended_words.find(query, guessed, location, self.coordinates[all_rows],
                                                    all_support, self.geometry_pool)
                reference = self.extended_words.gallery
            if verified is not None:
                place, point, rows = verified
                matches = sequence_matches(reference, rows)
                return Location(place, "Belarus", float(point[0]), float(point[1]), matches=matches,
                                geometrically_verified=True)
        return Location(guessed, "Belarus", float(location[0]), float(location[1]),
                        matches=(additional_matches + sequence_matches(gallery, captures.values()))[:6],
                        alternative_areas=areas, geometrically_verified=confirmed is not None,
                        alternative_matches=area_photos)

    def fused_point(self, image, point, city, dino):
        parameters = self.settings["parameters"]
        assets = self.fusion
        hub = parameters["hub_weight"]
        eigen = assets["rgb"] @ self.eigen.encode([image])[0]
        candidates = candidate_streams(self.gallery, self.coordinates, point, city, dino - hub * assets["dino_bias"],
                                       eigen - hub * assets["eigen_bias"], assets["rgb_mask"])
        best, rival = propose(*candidates, parameters["radius"], parameters["eigen_weight"])
        guess, new_city, support, gain, eigen_gain, dino_gain = best
        if accepts(gain, eigen_gain, dino_gain, new_city != city, support - rival[2],
                   haversine_m(*point, *guess), self.settings["chosen"]["config"]):
            return guess, new_city
        return None
