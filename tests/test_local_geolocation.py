import unittest

from PIL import Image, ImageOps

from evaluation.belarus import check_isolation, error_summary, read_split, validate_index
from models.geolocator import LocalGeolocator
from utils import reference_path


class BelarusEvaluationTests(unittest.TestCase):
    def test_spatially_held_out_test_split(self):
        test = read_split("test")
        overlaps = check_isolation(test, {name: read_split(name) for name in ("train", "val")})
        self.assertTrue(all(count == 0 for split in overlaps.values() for count in split.values()))

    def test_overlap_is_rejected(self):
        row = read_split("test")[0]
        with self.assertRaisesRegex(ValueError, "overlap in image_id"):
            check_isolation([row], {"train": [row]})

    def test_error_thresholds_include_the_boundary(self):
        summary = error_summary([0, 100, 500, 501])
        self.assertEqual(summary["median_m"], 300)
        self.assertEqual(summary["within"]["100"], 2)
        self.assertEqual(summary["within"]["500"], 3)


class BelarusInferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = LocalGeolocator()

    def test_reference_index_matches_flat_training_split(self):
        validate_index(self.engine.index, read_split("train"))

    def test_inference_and_deduplicated_gallery_in_both_cities(self):
        sequences = dict(zip(self.engine.index["image_ids"], self.engine.index["sequence_ids"]))
        for city, image_id, expected_coordinates in (
            ("Minsk", "1395642024471015", (53.913615, 27.629624)),
            ("Grodno", "1015539486541822", (53.702374, 23.829915)),
        ):
            with self.subTest(city=city), Image.open(reference_path(city, image_id)) as source:
                result = self.engine.locate(ImageOps.exif_transpose(source).convert("RGB"))
                self.assertEqual(result.city, city)
                self.assertAlmostEqual(result.latitude, expected_coordinates[0], places=4)
                self.assertAlmostEqual(result.longitude, expected_coordinates[1], places=4)
                self.assertEqual(len(result.matches), 6)
                self.assertTrue(all(match.path.is_file() and match.image_id != image_id for match in result.matches))
                self.assertEqual(len({sequences[match.image_id] for match in result.matches}), 6)


if __name__ == "__main__":
    unittest.main()
