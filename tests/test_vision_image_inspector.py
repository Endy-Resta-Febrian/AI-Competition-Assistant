import hashlib
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from src.vision.image_inspector import ImageInspector


class TestImageInspector(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.inspector = ImageInspector()

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_inspects_valid_rgb_image(self):
        path = self.root / "sample.png"
        Image.new("RGB", (64, 32), (10, 20, 30)).save(path)

        result = self.inspector.inspect(path, root=self.root)

        self.assertTrue(result["is_valid"])
        self.assertEqual(result["format"], "PNG")
        self.assertEqual(result["width"], 64)
        self.assertEqual(result["height"], 32)
        self.assertEqual(result["mode"], "RGB")
        self.assertEqual(result["channels"], 3)
        self.assertFalse(result["has_alpha"])
        self.assertEqual(result["relative_path"], "sample.png")
        self.assertAlmostEqual(result["aspect_ratio"], 2.0)
        self.assertIsNone(result["error"])

    def test_detects_alpha_channel(self):
        path = self.root / "transparent.png"
        Image.new("RGBA", (8, 8), (10, 20, 30, 100)).save(path)

        result = self.inspector.inspect(path)

        self.assertTrue(result["is_valid"])
        self.assertTrue(result["has_alpha"])
        self.assertEqual(result["channels"], 4)

    def test_corrupt_image_returns_invalid_result(self):
        path = self.root / "broken.png"
        path.write_bytes(b"this is not a valid image")

        result = self.inspector.inspect(path)

        self.assertFalse(result["is_valid"])
        self.assertIsNotNone(result["error"])

    def test_unsupported_extension_returns_invalid_result(self):
        path = self.root / "notes.txt"
        path.write_text("not an image", encoding="utf-8")

        result = self.inspector.inspect(path)

        self.assertFalse(result["is_valid"])
        self.assertIn("Unsupported image extension", result["error"])

    def test_sha256_matches_file_content(self):
        path = self.root / "hash.png"
        Image.new("RGB", (10, 10), (1, 2, 3)).save(path)

        expected = hashlib.sha256(path.read_bytes()).hexdigest()
        result = self.inspector.inspect(path, compute_hash=True)

        self.assertTrue(result["is_valid"])
        self.assertEqual(result["sha256"], expected)

    def test_missing_file_returns_invalid_result(self):
        result = self.inspector.inspect(self.root / "missing.png")

        self.assertFalse(result["is_valid"])
        self.assertIn("FileNotFoundError", result["error"])


if __name__ == "__main__":
    unittest.main()
