import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from src.vision.segmentation_validator import SegmentationAnnotationValidator


class TestSegmentationAnnotationValidator(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.validator = SegmentationAnnotationValidator()

    def tearDown(self):
        self.temp_dir.cleanup()

    def _write_yolo(self, text):
        directory = self.root / "labels"
        directory.mkdir(exist_ok=True)
        (directory / "sample.txt").write_text(text, encoding="utf-8")
        return directory

    def test_valid_yolo_polygon(self):
        labels = self._write_yolo(
            "0 0.1 0.1 0.9 0.1 0.9 0.9 0.1 0.9\n"
        )

        result = self.validator.validate_yolo_polygons(
            labels,
            class_names=["cat"],
        )

        self.assertTrue(result["is_valid"])
        self.assertEqual(result["summary"]["valid_polygons"], 1)

    def test_yolo_requires_three_coordinate_pairs(self):
        labels = self._write_yolo("0 0.1 0.1 0.9 0.9\n")

        result = self.validator.validate_yolo_polygons(labels)

        self.assertFalse(result["is_valid"])
        self.assertIn(
            "invalid_polygon_coordinate_count",
            {item["code"] for item in result["issues"]},
        )

    def test_yolo_rejects_odd_coordinate_count(self):
        labels = self._write_yolo("0 0.1 0.1 0.9 0.1 0.9 0.9 0.5\n")

        result = self.validator.validate_yolo_polygons(labels)

        self.assertFalse(result["is_valid"])

    def test_yolo_rejects_out_of_bounds_polygon(self):
        labels = self._write_yolo(
            "0 0.1 0.1 1.1 0.1 0.9 0.9\n"
        )

        result = self.validator.validate_yolo_polygons(labels)

        self.assertFalse(result["is_valid"])
        self.assertIn(
            "polygon_out_of_bounds",
            {item["code"] for item in result["issues"]},
        )

    def test_yolo_rejects_zero_area_polygon(self):
        labels = self._write_yolo(
            "0 0.1 0.1 0.5 0.5 0.9 0.9\n"
        )

        result = self.validator.validate_yolo_polygons(labels)

        self.assertFalse(result["is_valid"])
        self.assertIn(
            "zero_area_polygon",
            {item["code"] for item in result["issues"]},
        )

    def test_yolo_rejects_unknown_class(self):
        labels = self._write_yolo(
            "2 0.1 0.1 0.9 0.1 0.9 0.9\n"
        )

        result = self.validator.validate_yolo_polygons(
            labels,
            class_names=["cat", "dog"],
        )

        self.assertFalse(result["is_valid"])

    def test_yolo_checks_matching_images(self):
        labels = self._write_yolo(
            "0 0.1 0.1 0.9 0.1 0.9 0.9\n"
        )

        images = self.root / "images"
        images.mkdir()
        Image.new("RGB", (50, 50)).save(images / "sample.png")

        result = self.validator.validate_yolo_polygons(
            labels,
            image_dir=images,
        )

        self.assertTrue(result["is_valid"])
        self.assertEqual(result["summary"]["matched_label_files"], 1)

    def test_yolo_missing_label_directory_raises(self):
        with self.assertRaises(FileNotFoundError):
            self.validator.validate_yolo_polygons(
                self.root / "missing"
            )

    @staticmethod
    def _valid_coco():
        return {
            "images": [
                {
                    "id": 1,
                    "file_name": "sample.png",
                    "width": 100,
                    "height": 80,
                }
            ],
            "categories": [
                {"id": 1, "name": "cat"}
            ],
            "annotations": [
                {
                    "id": 1,
                    "image_id": 1,
                    "category_id": 1,
                    "segmentation": [
                        [10, 10, 40, 10, 40, 30, 10, 30]
                    ],
                    "area": 600,
                    "iscrowd": 0,
                }
            ],
        }

    def _write_coco(self, name, data):
        path = self.root / name
        path.write_text(json.dumps(data), encoding="utf-8")
        return path

    def test_valid_coco_polygon(self):
        result = self.validator.validate_coco_polygons(
            self._write_coco("valid.json", self._valid_coco())
        )

        self.assertTrue(result["is_valid"])
        self.assertEqual(result["summary"]["valid_annotations"], 1)

    def test_coco_rejects_polygon_out_of_bounds(self):
        data = self._valid_coco()
        data["annotations"][0]["segmentation"] = [
            [10, 10, 120, 10, 120, 30]
        ]

        result = self.validator.validate_coco_polygons(
            self._write_coco("outside.json", data)
        )

        self.assertFalse(result["is_valid"])

    def test_coco_rejects_unknown_image(self):
        data = self._valid_coco()
        data["annotations"][0]["image_id"] = 99

        result = self.validator.validate_coco_polygons(
            self._write_coco("unknown.json", data)
        )

        self.assertFalse(result["is_valid"])

    def test_coco_rejects_invalid_polygon_length(self):
        data = self._valid_coco()
        data["annotations"][0]["segmentation"] = [[1, 2, 3, 4]]

        result = self.validator.validate_coco_polygons(
            self._write_coco("short.json", data)
        )

        self.assertFalse(result["is_valid"])

    def test_coco_accepts_structurally_valid_uncompressed_rle(self):
        data = self._valid_coco()
        data["images"][0]["width"] = 10
        data["images"][0]["height"] = 10
        data["annotations"][0]["segmentation"] = {
            "size": [10, 10],
            "counts": [0, 20, 80],
        }

        result = self.validator.validate_coco_polygons(
            self._write_coco("rle.json", data)
        )

        self.assertTrue(result["is_valid"])
        self.assertEqual(result["summary"]["valid_annotations"], 1)

    def test_coco_compressed_rle_needs_review_warning(self):
        data = self._valid_coco()
        data["annotations"][0]["segmentation"] = {
            "size": [80, 100],
            "counts": "compressed-rle-data",
        }

        result = self.validator.validate_coco_polygons(
            self._write_coco("compressed.json", data)
        )

        self.assertTrue(result["is_valid"])
        self.assertEqual(
            result["summary"]["unverified_rle_annotations"],
            1,
        )
        self.assertIn(
            "compressed_rle_not_decoded",
            {item["code"] for item in result["issues"]},
        )

    def test_coco_rejects_uncompressed_rle_count_mismatch(self):
        data = self._valid_coco()
        data["images"][0]["width"] = 10
        data["images"][0]["height"] = 10
        data["annotations"][0]["segmentation"] = {
            "size": [10, 10],
            "counts": [0, 20, 70],
        }

        result = self.validator.validate_coco_polygons(
            self._write_coco("bad_rle.json", data)
        )

        self.assertFalse(result["is_valid"])

    def test_coco_invalid_json(self):
        path = self.root / "broken.json"
        path.write_text("{ broken", encoding="utf-8")

        result = self.validator.validate_coco_polygons(path)

        self.assertFalse(result["is_valid"])

    def _mask_dirs(self):
        masks = self.root / "masks"
        images = self.root / "images"
        masks.mkdir(exist_ok=True)
        images.mkdir(exist_ok=True)
        return masks, images

    def test_valid_grayscale_semantic_mask(self):
        masks, _ = self._mask_dirs()
        values = np.zeros((10, 10), dtype=np.uint8)
        values[:, 5:] = 1
        Image.fromarray(values).save(masks / "sample.png")

        result = self.validator.validate_masks(
            masks,
            class_ids=[0, 1],
        )

        self.assertTrue(result["is_valid"])
        self.assertEqual(result["summary"]["class_ids"], [0, 1])
        self.assertEqual(result["summary"]["valid_pixel_count"], 100)
        self.assertEqual(result["summary"]["valid_masks"], 1)
        self.assertEqual(result["summary"]["invalid_masks"], 0)
        self.assertTrue(result["records"][0]["is_valid"])

    def test_mask_ignore_index_is_excluded(self):
        masks, _ = self._mask_dirs()
        values = np.array(
            [[0, 1, 255], [0, 1, 255]],
            dtype=np.uint8,
        )
        Image.fromarray(values).save(masks / "sample.png")

        result = self.validator.validate_masks(
            masks,
            class_ids=[0, 1],
            ignore_index=255,
        )

        self.assertTrue(result["is_valid"])
        self.assertEqual(result["summary"]["valid_pixel_count"], 4)
        self.assertEqual(
            result["records"][0]["ignored_pixel_count"],
            2,
        )

    def test_rgb_mask_requires_explicit_mapping(self):
        masks, _ = self._mask_dirs()
        values = np.zeros((8, 8, 3), dtype=np.uint8)
        values[:, 4:, :] = [255, 0, 0]
        Image.fromarray(values, mode="RGB").save(masks / "sample.png")

        result = self.validator.validate_masks(masks)

        self.assertFalse(result["is_valid"])

    def test_rgb_mask_works_with_explicit_mapping(self):
        masks, _ = self._mask_dirs()
        values = np.zeros((8, 8, 3), dtype=np.uint8)
        values[:, 4:, :] = [255, 0, 0]
        Image.fromarray(values, mode="RGB").save(masks / "sample.png")

        result = self.validator.validate_masks(
            masks,
            color_to_class_id={
                (0, 0, 0): 0,
                (255, 0, 0): 1,
            },
            class_ids=[0, 1],
        )

        self.assertTrue(result["is_valid"])
        self.assertEqual(result["summary"]["class_ids"], [0, 1])

    def test_rgb_mask_rejects_unknown_color(self):
        masks, _ = self._mask_dirs()
        values = np.zeros((8, 8, 3), dtype=np.uint8)
        values[:, 4:, :] = [255, 0, 0]
        Image.fromarray(values, mode="RGB").save(masks / "sample.png")

        result = self.validator.validate_masks(
            masks,
            color_to_class_id={(0, 0, 0): 0},
        )

        self.assertFalse(result["is_valid"])

    def test_mask_rejects_unknown_class_id(self):
        masks, _ = self._mask_dirs()
        values = np.full((8, 8), 2, dtype=np.uint8)
        Image.fromarray(values).save(masks / "sample.png")

        result = self.validator.validate_masks(
            masks,
            class_ids=[0, 1],
        )

        self.assertFalse(result["is_valid"])
        self.assertEqual(result["summary"]["invalid_masks"], 1)
        self.assertFalse(result["records"][0]["is_valid"])

    def test_mask_matches_source_image_dimensions(self):
        masks, images = self._mask_dirs()
        Image.fromarray(np.zeros((8, 8), dtype=np.uint8)).save(
            masks / "sample.png"
        )
        Image.new("RGB", (10, 10)).save(images / "sample.jpg")

        result = self.validator.validate_masks(
            masks,
            image_dir=images,
        )

        self.assertFalse(result["is_valid"])
        self.assertIn(
            "mask_image_dimension_mismatch",
            {item["code"] for item in result["issues"]},
        )

    def test_mask_missing_source_image_is_warning(self):
        masks, images = self._mask_dirs()
        Image.fromarray(np.zeros((8, 8), dtype=np.uint8)).save(
            masks / "sample.png"
        )

        result = self.validator.validate_masks(
            masks,
            image_dir=images,
        )

        self.assertTrue(result["is_valid"])
        self.assertEqual(result["warning_count"], 1)

    def test_mask_source_image_without_mask_is_warning(self):
        masks, images = self._mask_dirs()
        Image.new("RGB", (8, 8)).save(images / "sample.jpg")

        Image.fromarray(np.zeros((8, 8), dtype=np.uint8)).save(
            masks / "another.png"
        )

        result = self.validator.validate_masks(
            masks,
            image_dir=images,
        )

        self.assertTrue(result["is_valid"])
        self.assertIn(
            "image_without_mask",
            {item["code"] for item in result["issues"]},
        )

    def test_mask_rejects_float_mode(self):
        masks, _ = self._mask_dirs()
        Image.fromarray(
            np.ones((8, 8), dtype=np.float32),
            mode="F",
        ).save(masks / "sample.tiff")

        result = self.validator.validate_masks(masks)

        self.assertFalse(result["is_valid"])

    def test_mask_source_bytes_are_not_modified(self):
        masks, _ = self._mask_dirs()
        path = masks / "sample.png"
        Image.fromarray(
            np.arange(64, dtype=np.uint8).reshape(8, 8)
        ).save(path)

        before = path.read_bytes()
        self.validator.validate_masks(masks)
        self.assertEqual(path.read_bytes(), before)

    def test_invalid_class_ids_raise(self):
        masks, _ = self._mask_dirs()

        with self.assertRaises(ValueError):
            self.validator.validate_masks(
                masks,
                class_ids=[0, -1],
            )

    def test_ignore_index_cannot_be_in_class_ids(self):
        masks, _ = self._mask_dirs()

        with self.assertRaises(ValueError):
            self.validator.validate_masks(
                masks,
                class_ids=[0, 255],
                ignore_index=255,
            )

    def test_empty_mask_directory_is_invalid(self):
        masks, _ = self._mask_dirs()

        result = self.validator.validate_masks(masks)

        self.assertFalse(result["is_valid"])

    def test_missing_coco_file_raises(self):
        with self.assertRaises(FileNotFoundError):
            self.validator.validate_coco_polygons(
                self.root / "missing.json"
            )


if __name__ == "__main__":
    unittest.main()
