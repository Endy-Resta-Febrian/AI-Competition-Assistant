import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from src.vision.annotation_validator import AnnotationValidator


class TestAnnotationValidator(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.validator = AnnotationValidator()

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_yolo_valid_normalized_boxes(self):
        labels = self.root / "labels"
        labels.mkdir()
        (labels / "sample.txt").write_text(
            "0 0.5 0.5 0.4 0.4\n"
            "1 0.25 0.25 0.2 0.2\n",
            encoding="utf-8",
        )

        result = self.validator.validate_yolo(
            labels,
            class_names=["cat", "dog"],
        )

        self.assertTrue(result["is_valid"])
        self.assertEqual(result["summary"]["valid_objects"], 2)

    def test_yolo_empty_label_file_is_valid_background(self):
        labels = self.root / "labels"
        labels.mkdir()
        (labels / "background.txt").write_text("", encoding="utf-8")

        result = self.validator.validate_yolo(labels)

        self.assertTrue(result["is_valid"])
        self.assertEqual(result["summary"]["valid_objects"], 0)

    def test_yolo_rejects_wrong_field_count(self):
        labels = self.root / "labels"
        labels.mkdir()
        (labels / "bad.txt").write_text("0 0.5 0.5 0.2\n")

        result = self.validator.validate_yolo(labels)

        self.assertFalse(result["is_valid"])
        self.assertIn(
            "invalid_field_count",
            {issue["code"] for issue in result["issues"]},
        )

    def test_yolo_rejects_out_of_bounds_box(self):
        labels = self.root / "labels"
        labels.mkdir()
        (labels / "bad.txt").write_text("0 0.95 0.5 0.2 0.2\n")

        result = self.validator.validate_yolo(labels)

        self.assertFalse(result["is_valid"])
        self.assertIn(
            "box_out_of_bounds",
            {issue["code"] for issue in result["issues"]},
        )

    def test_yolo_rejects_unknown_class_id(self):
        labels = self.root / "labels"
        labels.mkdir()
        (labels / "bad.txt").write_text("3 0.5 0.5 0.2 0.2\n")

        result = self.validator.validate_yolo(
            labels,
            class_names=["cat", "dog"],
        )

        self.assertFalse(result["is_valid"])
        self.assertIn(
            "unknown_class_id",
            {issue["code"] for issue in result["issues"]},
        )

    def test_yolo_rejects_non_finite_coordinate(self):
        labels = self.root / "labels"
        labels.mkdir()
        (labels / "bad.txt").write_text("0 nan 0.5 0.2 0.2\n")

        result = self.validator.validate_yolo(labels)

        self.assertFalse(result["is_valid"])
        self.assertIn(
            "non_finite_coordinate",
            {issue["code"] for issue in result["issues"]},
        )

    def test_yolo_checks_image_label_matching(self):
        labels = self.root / "labels"
        images = self.root / "images"

        labels.mkdir()
        images.mkdir()

        (labels / "a.txt").write_text("0 0.5 0.5 0.2 0.2\n")
        Image.new("RGB", (32, 32)).save(images / "a.jpg")
        Image.new("RGB", (32, 32)).save(images / "b.jpg")

        result = self.validator.validate_yolo(
            labels,
            image_dir=images,
        )

        self.assertTrue(result["is_valid"])
        self.assertEqual(result["summary"]["matched_label_files"], 1)
        self.assertEqual(result["summary"]["images_without_labels"], 1)
        self.assertTrue(
            any(
                issue["code"] == "image_without_label"
                for issue in result["issues"]
            )
        )

    def test_yolo_missing_label_directory_raises(self):
        with self.assertRaises(FileNotFoundError):
            self.validator.validate_yolo(self.root / "missing")

    def _write_coco(self, name, data):
        path = self.root / name
        path.write_text(json.dumps(data), encoding="utf-8")
        return path

    @staticmethod
    def _valid_coco():
        return {
            "images": [
                {
                    "id": 1,
                    "file_name": "sample.jpg",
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
                    "bbox": [10, 10, 30, 20],
                    "area": 600,
                    "iscrowd": 0,
                }
            ],
        }

    def test_coco_valid_detection_json(self):
        path = self._write_coco("valid.json", self._valid_coco())

        result = self.validator.validate_coco(path)

        self.assertTrue(result["is_valid"])
        self.assertEqual(result["summary"]["valid_annotations"], 1)

    def test_coco_rejects_unknown_image_reference(self):
        data = self._valid_coco()
        data["annotations"][0]["image_id"] = 99
        path = self._write_coco("unknown_image.json", data)

        result = self.validator.validate_coco(path)

        self.assertFalse(result["is_valid"])
        self.assertIn(
            "unknown_image_reference",
            {issue["code"] for issue in result["issues"]},
        )

    def test_coco_rejects_unknown_category(self):
        data = self._valid_coco()
        data["annotations"][0]["category_id"] = 99
        path = self._write_coco("unknown_category.json", data)

        result = self.validator.validate_coco(path)

        self.assertFalse(result["is_valid"])
        self.assertIn(
            "unknown_category_reference",
            {issue["code"] for issue in result["issues"]},
        )

    def test_coco_rejects_bbox_outside_image(self):
        data = self._valid_coco()
        data["annotations"][0]["bbox"] = [90, 10, 30, 20]
        path = self._write_coco("outside.json", data)

        result = self.validator.validate_coco(path)

        self.assertFalse(result["is_valid"])
        self.assertIn(
            "box_out_of_bounds",
            {issue["code"] for issue in result["issues"]},
        )

    def test_coco_rejects_invalid_json(self):
        path = self.root / "broken.json"
        path.write_text("{ invalid json", encoding="utf-8")

        result = self.validator.validate_coco(path)

        self.assertFalse(result["is_valid"])
        self.assertIn(
            "invalid_json",
            {issue["code"] for issue in result["issues"]},
        )

    def test_coco_allows_empty_annotations(self):
        data = self._valid_coco()
        data["annotations"] = []
        path = self._write_coco("empty_annotations.json", data)

        result = self.validator.validate_coco(path)

        self.assertTrue(result["is_valid"])
        self.assertEqual(result["summary"]["valid_annotations"], 0)

    def _write_voc(self, name, box, class_name="cat",
                   width=100, height=80):
        xml = f"""<?xml version="1.0"?>
<annotation>
    <filename>sample.jpg</filename>
    <size>
        <width>{width}</width>
        <height>{height}</height>
        <depth>3</depth>
    </size>
    <object>
        <name>{class_name}</name>
        <pose>Unspecified</pose>
        <truncated>0</truncated>
        <difficult>0</difficult>
        <bndbox>
            <xmin>{box[0]}</xmin>
            <ymin>{box[1]}</ymin>
            <xmax>{box[2]}</xmax>
            <ymax>{box[3]}</ymax>
        </bndbox>
    </object>
</annotation>"""

        directory = self.root / name
        directory.mkdir()
        (directory / "sample.xml").write_text(xml, encoding="utf-8")
        return directory

    def test_voc_valid_xml(self):
        directory = self._write_voc("voc_valid", [10, 10, 50, 50])

        result = self.validator.validate_voc(
            directory,
            class_names=["cat"],
        )

        self.assertTrue(result["is_valid"])
        self.assertEqual(result["summary"]["valid_objects"], 1)

    def test_voc_rejects_invalid_box_geometry(self):
        directory = self._write_voc("voc_geometry", [50, 50, 10, 10])

        result = self.validator.validate_voc(directory)

        self.assertFalse(result["is_valid"])
        self.assertIn(
            "invalid_bbox_geometry",
            {issue["code"] for issue in result["issues"]},
        )

    def test_voc_rejects_bbox_outside_image(self):
        directory = self._write_voc("voc_bounds", [10, 10, 120, 50])

        result = self.validator.validate_voc(directory)

        self.assertFalse(result["is_valid"])
        self.assertIn(
            "bbox_out_of_bounds",
            {issue["code"] for issue in result["issues"]},
        )

    def test_voc_rejects_unknown_class(self):
        directory = self._write_voc("voc_class", [10, 10, 50, 50])

        result = self.validator.validate_voc(
            directory,
            class_names=["dog"],
        )

        self.assertFalse(result["is_valid"])
        self.assertIn(
            "unknown_object_class",
            {issue["code"] for issue in result["issues"]},
        )

    def test_voc_checks_image_dimensions(self):
        directory = self._write_voc("voc_image", [10, 10, 50, 50])
        images = self.root / "voc_images"
        images.mkdir()
        Image.new("RGB", (200, 80)).save(images / "sample.jpg")

        result = self.validator.validate_voc(
            directory,
            image_dir=images,
        )

        self.assertFalse(result["is_valid"])
        self.assertIn(
            "image_dimension_mismatch",
            {issue["code"] for issue in result["issues"]},
        )

    def test_voc_accepts_zero_based_coordinate_option(self):
        directory = self._write_voc("voc_zero", [0, 0, 50, 50])

        validator = AnnotationValidator(voc_coordinate_origin=0)
        result = validator.validate_voc(directory)

        self.assertTrue(result["is_valid"])

    def test_voc_rejects_malformed_xml(self):
        directory = self.root / "voc_broken"
        directory.mkdir()
        (directory / "bad.xml").write_text("<annotation>", encoding="utf-8")

        result = self.validator.validate_voc(directory)

        self.assertFalse(result["is_valid"])
        self.assertIn(
            "invalid_xml",
            {issue["code"] for issue in result["issues"]},
        )

    def test_invalid_voc_coordinate_origin_is_rejected(self):
        with self.assertRaises(ValueError):
            AnnotationValidator(voc_coordinate_origin=2)


if __name__ == "__main__":
    unittest.main()
