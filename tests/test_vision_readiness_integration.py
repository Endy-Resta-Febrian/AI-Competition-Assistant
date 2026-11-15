import tempfile
import unittest
from pathlib import Path

from PIL import Image

from src.vision.dataset_pipeline import VisionDatasetPipeline


class TestVisionReadinessIntegration(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.pipeline = VisionDatasetPipeline()

    def tearDown(self):
        self.temp_dir.cleanup()

    @staticmethod
    def _make_image(path, color=(100, 100, 100)):
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (64, 64), color).save(path)
        return path

    def _make_classification_dataset(self):
        for split in ("train", "val"):
            for label in ("cat", "dog"):
                count = 2 if split == "train" else 1

                for index in range(count):
                    self._make_image(
                        self.root / split / label / f"{label}_{index}.png"
                    )

    def test_classification_readiness_is_integrated(self):
        self._make_classification_dataset()

        result = self.pipeline.run(
            self.root,
            task_type="classification",
            label_mapping_confirmed=True,
        )

        self.assertEqual(
            result["task_readiness"]["status"],
            "READY",
        )
        self.assertEqual(
            result["summary"]["training_readiness"],
            "READY",
        )
        self.assertEqual(
            result["task_readiness"]["task_type"],
            "classification",
        )

    def test_unconfirmed_class_mapping_needs_review(self):
        self._make_classification_dataset()

        result = self.pipeline.run(
            self.root,
            task_type="classification",
        )

        self.assertEqual(
            result["summary"]["training_readiness"],
            "NEEDS_REVIEW",
        )

    def test_detection_readiness_is_integrated(self):
        image_dir = self.root / "images"
        label_dir = self.root / "labels"

        self._make_image(
            image_dir / "train" / "cat" / "sample.png"
        )

        label_path = label_dir / "train" / "cat" / "sample.txt"
        label_path.parent.mkdir(parents=True, exist_ok=True)
        label_path.write_text(
            "0 0.5 0.5 0.4 0.4\n",
            encoding="utf-8",
        )

        result = self.pipeline.run(
            self.root,
            annotation_format="yolo",
            annotation_path=label_dir,
            image_dir=image_dir,
            class_names=["cat"],
            task_type="object_detection",
            label_mapping_confirmed=True,
        )

        self.assertTrue(
            result["annotation_validation"]["is_valid"]
        )
        self.assertEqual(
            result["task_readiness"]["status"],
            "READY",
        )

    def test_segmentation_remains_blocked(self):
        self._make_image(self.root / "images" / "sample.png")

        result = self.pipeline.run(
            self.root,
            task_type="segmentation",
            label_mapping_confirmed=True,
        )

        self.assertEqual(
            result["summary"]["training_readiness"],
            "BLOCKED",
        )

    def test_without_task_type_readiness_is_not_assessed(self):
        self._make_image(self.root / "images" / "sample.png")

        result = self.pipeline.run(self.root)

        self.assertIsNone(result["task_readiness"])
        self.assertEqual(
            result["summary"]["training_readiness"],
            "not_assessed",
        )

    def test_label_confirmation_without_task_type_is_rejected(self):
        with self.assertRaises(ValueError):
            self.pipeline.run(
                self.root,
                label_mapping_confirmed=True,
            )

    def test_invalid_label_confirmation_type_is_rejected(self):
        with self.assertRaises(TypeError):
            self.pipeline.run(
                self.root,
                task_type="classification",
                label_mapping_confirmed="yes",
            )


if __name__ == "__main__":
    unittest.main()
