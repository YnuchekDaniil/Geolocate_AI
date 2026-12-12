import unittest

from PIL import Image

from models.streetclip_full_frame import consensus, full_frame
from utils import Location


class FullFrameTests(unittest.TestCase):
    def test_padding_preserves_both_edges_of_a_wide_image(self):
        image = Image.new("RGB", (20, 10), (200, 15, 20))
        frame = full_frame(image)
        self.assertEqual(frame.size, (20, 20))
        self.assertEqual(frame.getpixel((0, 9)), (200, 15, 20))
        self.assertEqual(frame.getpixel((19, 9)), (200, 15, 20))

    def test_requires_agreement_and_preserves_a_confirmed_place(self):
        first = Location("Paris", "France", 48.8, 2.3)
        rome = Location("Rome", "Italy", 41.9, 12.5)
        milan = Location("Milan", "Italy", 45.4, 9.2)
        self.assertIs(consensus(first, rome, milan), first)
        result = consensus(first, rome, rome)
        self.assertEqual(result.city, "Rome")
        self.assertEqual(result.alternatives, ("Paris, France",))
