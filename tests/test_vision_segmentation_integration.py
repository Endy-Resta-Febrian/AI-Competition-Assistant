import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from src.vision.dataset_pipeline import VisionDatasetPipeline


class TestVisionSegmentationIntegration(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.pipeline = VisionDatasetPipeline()

    def tearDown(self):
        self.temp_dir.cleanup()

    def _image(self, directory, name="sample.png", size=(32, 32)):
        path = directory / name
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", size, (100, 100, 100)).save(path)
        return path

    def test_yolo_segmentation_can_reach_ready(self):
        images = self.root / "images"
        labels = self.root / "labels"

        self._image(images, "train/cat/sample.png")

        label = labels / "train/cat/sample.txt"
        label.parent.mkdir(parents=True, exist_ok=True)
        label.write_text(
            "0 0.1 0.1 0.9 0.1 0.5 0.9\n",
            encoding="utf-8",
        )

        result = self.pipeline.run(
            images,
            annotation_format="yolo_segmentation",
            annotation_path=labels,
            image_dir=images,
            class_names=["cat"],
            task_type="segmentation",
            label_mapping_confirmed=True,
        )

        self.assertTrue(result["annotation_validation"]["is_valid"])
        self.assertEqual(
            result["summary"]["training_readiness"],
            "READY",
        )

    def test_semantic_masks_can_reach_ready(self):
        images = self.root / "images"
        masks = self.root / "masks"

        self._image(images, "sample.png")

        masks.mkdir()
        values = np.zeros((32, 32), dtype=np.uint8)
        values[:, 16:] = 1
        Image.fromarray(values).save(masks / "sample.png")

        result = self.pipeline.run(
            images,
            annotation_format="semantic_mask",
            annotation_path=masks,
            image_dir=images,
            mask_class_ids=[0, 1],
            task_type="segmentation",
            label_mapping_confirmed=True,
        )

        self.assertTrue(result["annotation_validation"]["is_valid"])
        self.assertEqual(
            result["summary"]["training_readiness"],
            "READY",
        )

    def test_coco_polygon_can_reach_review_if_image_links_unchecked(self):
        images = self.root / "images"
        self._image(images)

        coco = {
            "images": [
                {
                    "id": 1,
                    "file_name": "sample.png",
                    "width": 32,
                    "height": 32,
                }
            ],
            "categories": [{"id": 1, "name": "object"}],
            "annotations": [
                {
                    "id": 1,
                    "image_id": 1,
                    "category_id": 1,
                    "segmentation": [[2, 2, 28, 2, 15, 28]],
                    "area": 338,
                    "iscrowd": 0,
                }
            ],
        }

        path = self.root / "instances.json"
        path.write_text(json.dumps(coco), encoding="utf-8")

        result = self.pipeline.run(
            images,
            annotation_format="coco_segmentation",
            annotation_path=path,
            task_type="segmentation",
            label_mapping_confirmed=True,
        )

        self.assertTrue(result["annotation_validation"]["is_valid"])
        self.assertEqual(
            result["summary"]["training_readiness"],
            "NEEDS_REVIEW",
        )

    def test_compressed_coco_rle_needs_review(self):
        images = self.root / "images"
        self._image(images)

        coco = {
            "images": [
                {
                    "id": 1,
                    "file_name": "sample.png",
                    "width": 32,
                    "height": 32,
                }
            ],
            "categories": [{"id": 1, "name": "object"}],
            "annotations": [
                {
                    "id": 1,
                    "image_id": 1,
                    "category_id": 1,
                    "segmentation": {
                        "size": [32, 32],
                        "counts": "compressed-rle",
                    },
                    "area": 100,
                    "iscrowd": 1,
                }
            ],
        }

        path = self.root / "rle.json"
        path.write_text(json.dumps(coco), encoding="utf-8")

        result = self.pipeline.run(
            images,
            annotation_format="coco_segmentation",
            annotation_path=path,
            task_type="segmentation",
            label_mapping_confirmed=True,
        )

        self.assertEqual(
            result["summary"]["training_readiness"],
            "NEEDS_REVIEW",
        )

    def test_invalid_yolo_polygon_blocks_readiness(self):
        images = self.root / "images"
        labels = self.root / "labels"

        self._image(images, "sample.png")
        labels.mkdir()

        (labels / "sample.txt").write_text(
            "0 0.1 0.1 1.2 0.1 0.5 0.9\n",
            encoding="utf-8",
        )

        result = self.pipeline.run(
            images,
            annotation_format="yolo_segmentation",
            annotation_path=labels,
            image_dir=images,
            task_type="segmentation",
            label_mapping_confirmed=True,
        )

        self.assertEqual(
            result["summary"]["training_readiness"],
            "BLOCKED",
        )

    def test_segmentation_format_rejects_detection_task(self):
        images = self.root / "images"
        self._image(images)

        with self.assertRaises(ValueError):
            self.pipeline.run(
                images,
                annotation_format="yolo_segmentation",
                annotation_path=self.root / "labels",
                task_type="object_detection",
            )

    def test_mask_parameters_are_forwarded(self):
        images = self.root / "images"
        masks = self.root / "masks"

        self._image(images)
        masks.mkdir()

        values = np.zeros((32, 32), dtype=np.uint8)
        values[:, 16:] = 255
        Image.fromarray(values).save(masks / "sample.png")

        result = self.pipeline.run(
            images,
            annotation_format="semantic_mask",
            annotation_path=masks,
            image_dir=images,
            mask_class_ids=[0, 1],
            mask_ignore_index=255,
            task_type="segmentation",
            label_mapping_confirmed=True,
        )

        self.assertEqual(
            result["annotation_validation"]["summary"]["ignore_index"],
            255,
        )

    def test_detection_pipeline_behavior_remains_available(self):
        images = self.root / "images"
        labels = self.root / "labels"

        self._image(images, "sample.png")
        labels.mkdir()

        (labels / "sample.txt").write_text(
            "0 0.5 0.5 0.4 0.4\n",
            encoding="utf-8",
        )

        result = self.pipeline.run(
            images,
            annotation_format="yolo",
            annotation_path=labels,
            image_dir=images,
            class_names=["cat"],
            task_type="object_detection",
            label_mapping_confirmed=True,
        )

        self.assertEqual(
            result["summary"]["training_readiness"],
            "READY",
        )


if __name__ == "__main__":
    unittest.main()
