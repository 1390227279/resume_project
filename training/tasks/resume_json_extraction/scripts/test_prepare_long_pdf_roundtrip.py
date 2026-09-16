import tempfile
import unittest
from pathlib import Path

import fitz
from PIL import Image, ImageDraw

from prepare_long_pdf_roundtrip import find_page_cuts, write_pdf


class LongPdfFixtureTest(unittest.TestCase):
    def test_whitespace_boundaries_and_pdf_order(self):
        image = Image.new("RGB", (120, 900), "white")
        draw = ImageDraw.Draw(image)
        draw.rectangle((0, 0, 119, 260), fill="black")
        draw.rectangle((0, 340, 119, 560), fill="black")
        draw.rectangle((0, 640, 119, 899), fill="black")
        cuts = find_page_cuts(image, 3, search_radius=80)
        self.assertEqual(len(cuts), 4)
        boundary = image.convert("L").crop((0, cuts[1], 120, cuts[1] + 1))
        self.assertEqual(sum(boundary.get_flattened_data()), 255 * 120)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pdf_path = root / "fixture.pdf"
            scratch = root / "pages"
            scratch.mkdir()
            write_pdf(image, cuts, pdf_path, scratch)
            document = fitz.open(pdf_path)
            try:
                self.assertEqual(document.page_count, 3)
            finally:
                document.close()


if __name__ == "__main__":
    unittest.main()
