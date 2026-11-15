import tempfile
import unittest
from pathlib import Path

from PIL import Image

from src.vision.dataset_profiler import VisionDatasetProfiler


class TestVisionDatasetProfiler(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)

        self.profiler = VisionDatasetProfiler(
            min_dimension=32,
            max_aspect_ratio=10.0,
        )

        self._make_image(
            self.root / "train" / "cat" / "cat_a.png",
            size=(64, 48),
            color=(255, 0, 0),
        )

        original = self.root / "train" / "cat" / "cat_a.png"
        duplicate = self.root / "train" / "cat" / "cat_duplicate.png"
        duplicate.parent.mkdir(parents=True, exist_ok=True)
        duplicate.write_bytes(original.read_bytes())

        self._make_image(
            self.root / "train" / "dog" / "dog_a.png",
            size=(48, 48),
            color=(0, 255, 0),
        )

        self._make_image(
            self.root / "val" / "cat" / "cat_val.png",
            size=(12, 8),
            color=(0, 0, 255),
        )

        broken = self.root / "train" / "dog" / "broken.jpg"
        broken.parent.mkdir(parents=True, exist_ok=True)
        broken.write_bytes(b"not a real image")

        labels = self.root / "train" / "dog" / "labels.txt"
        labels.write_text("candidate annotation", encoding="utf-8")

    def tearDown(self):
        self.temp_dir.cleanup()

    @staticmethod
    def _make_image(path, size, color):
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", size, color).save(path)

    def test_profiles_image_and_file_counts(self):
        result = self.profiler.profile(self.root)

        summary = result["summary"]

        self.assertEqual(summary["total_files"], 6)
        self.assertEqual(summary["image_files"], 5)
        self.assertEqual(summary["valid_images"], 4)
        self.assertEqual(summary["corrupt_images"], 1)
        self.assertEqual(summary["non_image_files"], 1)

    def test_reports_format_and_mode_distribution(self):
        result = self.profiler.profile(self.root)

        self.assertEqual(result["summary"]["formats"], {"PNG": 4})
        self.assertEqual(result["summary"]["modes"], {"RGB": 4})
        self.assertEqual(result["summary"]["channels"], {"3": 4})

    def test_folder_names_are_candidate_labels(self):
        result = self.profiler.profile(self.root)

        self.assertEqual(
            result["summary"]["class_directory_candidates"],
            {"cat": 3, "dog": 2},
        )

        self.assertEqual(
            result["summary"]["split_directory_candidates"],
            {"train": 4, "val": 1},
        )

        self.assertEqual(
            result["images"][0]["class_label_candidate"],
            "cat",
        )

    def test_detects_small_images(self):
        result = self.profiler.profile(self.root)

        self.assertEqual(
            result["summary"]["quality_flag_counts"]["very_small"],
            1,
        )

    def test_detects_exact_duplicate_files_when_enabled(self):
        result = self.profiler.profile(self.root, compute_hashes=True)

        groups = result["summary"]["exact_duplicate_groups"]

        self.assertEqual(len(groups), 1)
        self.assertEqual(groups[0]["count"], 2)
        self.assertEqual(
            set(groups[0]["paths"]),
            {
                "train/cat/cat_a.png",
                "train/cat/cat_duplicate.png",
            },
        )

    def test_hashing_is_skipped_by_default(self):
        result = self.profiler.profile(self.root)

        self.assertFalse(result["hashes_computed"])
        self.assertEqual(
            result["summary"]["exact_duplicate_groups"],
            [],
        )
        self.assertTrue(
            any("duplicate detection was skipped" in warning.lower()
                for warning in result["warnings"])
        )

    def test_annotation_files_are_only_candidates(self):
        result = self.profiler.profile(self.root)

        self.assertEqual(
            result["annotation_candidates"],
            ["train/dog/labels.txt"],
        )
        self.assertTrue(
            any("not parsed" in warning.lower()
                for warning in result["warnings"])
        )

    def test_non_recursive_scan_only_checks_root_files(self):
        result = self.profiler.profile(self.root, recursive=False)

        self.assertEqual(result["summary"]["total_files"], 0)
        self.assertEqual(result["summary"]["image_files"], 0)

    def test_missing_dataset_directory_raises(self):
        with self.assertRaises(FileNotFoundError):
            self.profiler.profile(self.root / "missing")

    def test_file_as_dataset_directory_raises(self):
        path = self.root / "ordinary.txt"
        path.write_text("not a directory", encoding="utf-8")

        with self.assertRaises(NotADirectoryError):
            self.profiler.profile(path)

    def test_source_files_are_not_modified(self):
        image_path = self.root / "train" / "cat" / "cat_a.png"
        before = image_path.read_bytes()

        self.profiler.profile(self.root, compute_hashes=True)

        self.assertEqual(image_path.read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
