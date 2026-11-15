import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from src.vision.image_quality import ImageQualityAnalyzer


class TestImageQualityAnalyzer(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.analyzer = ImageQualityAnalyzer()

    def tearDown(self):
        self.temp_dir.cleanup()

    def _save_gray(self, name, array):
        path = self.root / name
        Image.fromarray(np.asarray(array, dtype=np.uint8), mode="L").save(path)
        return path

    def test_black_image_reports_dark_and_low_contrast(self):
        path = self._save_gray(
            "black.png",
            np.zeros((64, 64), dtype=np.uint8),
        )

        result = self.analyzer.analyze(path)

        self.assertTrue(result["is_valid"])
        self.assertIn("predominantly_dark", result["quality_flags"])
        self.assertIn("low_contrast", result["quality_flags"])
        self.assertEqual(result["metrics"]["mean_luminance"], 0.0)
        self.assertEqual(result["metrics"]["dark_pixel_fraction"], 1.0)

    def test_white_image_reports_bright(self):
        path = self._save_gray(
            "white.png",
            np.full((64, 64), 255, dtype=np.uint8),
        )

        result = self.analyzer.analyze(path)

        self.assertTrue(result["is_valid"])
        self.assertIn("predominantly_bright", result["quality_flags"])
        self.assertEqual(result["metrics"]["bright_pixel_fraction"], 1.0)

    def test_uniform_image_has_zero_laplacian_variance(self):
        path = self._save_gray(
            "uniform.png",
            np.full((64, 64), 128, dtype=np.uint8),
        )

        result = self.analyzer.analyze(path)

        self.assertEqual(result["metrics"]["laplacian_variance"], 0.0)

    def test_checkerboard_has_higher_sharpness_indicator(self):
        checker = (
            np.indices((64, 64)).sum(axis=0) % 2 * 255
        ).astype(np.uint8)

        checker_path = self._save_gray("checker.png", checker)
        uniform_path = self._save_gray(
            "uniform2.png",
            np.full((64, 64), 128, dtype=np.uint8),
        )

        checker_result = self.analyzer.analyze(checker_path)
        uniform_result = self.analyzer.analyze(uniform_path)

        self.assertGreater(
            checker_result["metrics"]["laplacian_variance"],
            uniform_result["metrics"]["laplacian_variance"],
        )

    def test_max_dimension_limits_analysis_resolution(self):
        path = self._save_gray(
            "large.png",
            np.full((1000, 500), 100, dtype=np.uint8),
        )

        analyzer = ImageQualityAnalyzer(max_dimension=128)
        result = analyzer.analyze(path)

        self.assertEqual(result["width"], 500)
        self.assertEqual(result["height"], 1000)
        self.assertLessEqual(result["analysis_width"], 128)
        self.assertLessEqual(result["analysis_height"], 128)
        self.assertAlmostEqual(result["analysis_scale"], 0.128, places=3)

    def test_grayscale_image_is_supported(self):
        path = self._save_gray(
            "gray.png",
            np.tile(np.arange(64, dtype=np.uint8), (64, 1)),
        )

        result = self.analyzer.analyze(path)

        self.assertTrue(result["is_valid"])
        self.assertIsNotNone(result["metrics"]["mean_luminance"])

    def test_corrupt_file_returns_invalid_result(self):
        path = self.root / "broken.png"
        path.write_bytes(b"not a valid image")

        result = self.analyzer.analyze(path)

        self.assertFalse(result["is_valid"])
        self.assertIsNotNone(result["error"])
        self.assertIsNone(result["metrics"])

    def test_missing_file_returns_invalid_result(self):
        result = self.analyzer.analyze(self.root / "missing.png")

        self.assertFalse(result["is_valid"])
        self.assertIn("FileNotFoundError", result["error"])

    def test_configured_sharpness_threshold_emits_indicator(self):
        path = self._save_gray(
            "flat.png",
            np.full((64, 64), 120, dtype=np.uint8),
        )

        analyzer = ImageQualityAnalyzer(
            min_sharpness_variance=10.0,
        )
        result = analyzer.analyze(path)

        self.assertIn(
            "low_sharpness_indicator",
            result["quality_flags"],
        )

    def test_threshold_configuration_changes_flags(self):
        path = self._save_gray(
            "dark.png",
            np.zeros((64, 64), dtype=np.uint8),
        )

        analyzer = ImageQualityAnalyzer(
            max_dark_fraction=1.0,
            min_contrast_std=0.0,
        )
        result = analyzer.analyze(path)

        self.assertNotIn("predominantly_dark", result["quality_flags"])
        self.assertNotIn("low_contrast", result["quality_flags"])

    def test_source_image_is_not_modified(self):
        path = self._save_gray(
            "preserved.png",
            np.arange(64 * 64, dtype=np.uint8).reshape(64, 64),
        )

        original_bytes = path.read_bytes()
        self.analyzer.analyze(path)

        self.assertEqual(path.read_bytes(), original_bytes)

    def test_invalid_max_dimension_is_rejected(self):
        with self.assertRaises(ValueError):
            ImageQualityAnalyzer(max_dimension=2)

    def test_invalid_fraction_threshold_is_rejected(self):
        with self.assertRaises(ValueError):
            ImageQualityAnalyzer(max_dark_fraction=1.5)

    def test_invalid_sharpness_threshold_is_rejected(self):
        with self.assertRaises(ValueError):
            ImageQualityAnalyzer(min_sharpness_variance=-1)


if __name__ == "__main__":
    unittest.main()
