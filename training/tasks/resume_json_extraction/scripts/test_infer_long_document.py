import tempfile
import unittest
from pathlib import Path

from PIL import Image

from infer_real_document import stitch_pages_vertically


class LongDocumentStitchTest(unittest.TestCase):
    def test_pages_are_stitched_in_order_with_gap(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = root / "p1.png"
            second = root / "p2.png"
            output = root / "long.png"
            Image.new("RGB", (100, 80), "red").save(first)
            Image.new("RGB", (80, 60), "blue").save(second)

            metadata = stitch_pages_vertically([first, second], output, gap=10)

            self.assertEqual((metadata["width"], metadata["height"]), (100, 150))
            self.assertEqual(metadata["placements"][0]["y"], 0)
            self.assertEqual(metadata["placements"][1]["y"], 90)
            with Image.open(output) as stitched:
                self.assertEqual(stitched.getpixel((10, 10)), (255, 0, 0))
                self.assertEqual(stitched.getpixel((50, 85)), (255, 255, 255))
                self.assertEqual(stitched.getpixel((50, 100)), (0, 0, 255))

    def test_empty_input_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(RuntimeError):
                stitch_pages_vertically([], Path(directory) / "long.png")


if __name__ == "__main__":
    unittest.main()
