import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from src.vision.dataset_pipeline import VisionDatasetPipeline


class TestVisionDatasetPipeline(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.pipeline = VisionDatasetPipeline()

    def tearDown(self):
        self.temp_dir.cleanup()

    @staticmethod
    def _make_image(path, size=(64, 64), color=(100, 100, 100)):
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", size, color).save(path)
        return path

    def test_runs_profile_without_annotation_validation(self):
        self._make_image(self.root / "images" / "sample.png")

        result = self.pipeline.run(self.root)

        self.assertEqual(result["summary"]["image_count"], 1)
        self.assertEqual(
            result["summary"]["annotation_status"],
            "not_requested",
        )
        self.assertIsNone(result["annotation_validation"])
        self.assertEqual(result["summary"]["training_readiness"], "not_assessed")

    def test_integrates_yolo_annotation_validation(self):
        image_dir = self.root / "images"
        label_dir = self.root / "labels"

        self._make_image(image_dir / "train" / "cat" / "cat1.png")

        label_path = label_dir / "train" / "cat" / "cat1.txt"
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
        )

        self.assertEqual(result["summary"]["annotation_status"], "valid")
        self.assertTrue(result["annotation_validation"]["is_valid"])
        self.assertEqual(
            result["annotation_validation"]["summary"]["valid_objects"],
            1,
        )

    def test_invalid_yolo_annotations_are_reported(self):
        label_dir = self.root / "labels"
        label_dir.mkdir()

        (label_dir / "bad.txt").write_text(
            "0 0.95 0.5 0.2 0.2\n",
            encoding="utf-8",
        )

        result = self.pipeline.run(
            self.root,
            annotation_format="yolo",
            annotation_path=label_dir,
        )

        self.assertEqual(result["summary"]["annotation_status"], "invalid")
        self.assertFalse(result["annotation_validation"]["is_valid"])

    def test_integrates_coco_validation(self):
        self._make_image(self.root / "images" / "sample.png")

        coco = {
            "images": [
                {
                    "id": 1,
                    "file_name": "sample.png",
                    "width": 64,
                    "height": 64,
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
                    "bbox": [10, 10, 20, 20],
                    "area": 400,
                    "iscrowd": 0,
                }
            ],
        }

        annotation_path = self.root / "annotations.json"
        annotation_path.write_text(
            json.dumps(coco),
            encoding="utf-8",
        )

        result = self.pipeline.run(
            self.root,
            annotation_format="coco",
            annotation_path=annotation_path,
        )

        self.assertEqual(result["summary"]["annotation_status"], "valid")
        self.assertTrue(result["annotation_validation"]["is_valid"])

    def test_coco_image_check_limitation_is_reported(self):
        coco = {
            "images": [{"id": 1, "file_name": "missing.jpg",
                        "width": 64, "height": 64}],
            "categories": [{"id": 1, "name": "cat"}],
            "annotations": [],
        }

        path = self.root / "annotations.json"
        path.write_text(json.dumps(coco), encoding="utf-8")

        result = self.pipeline.run(
            self.root,
            annotation_format="coco",
            annotation_path=path,
            image_dir=self.root / "images",
        )

        self.assertTrue(result["annotation_validation"]["is_valid"])
        self.assertTrue(
            any("COCO image-file existence is not checked" in warning
                for warning in result["warnings"])
        )

    def test_integrates_pascal_voc_validation(self):
        image_dir = self.root / "images"
        xml_dir = self.root / "annotations"

        self._make_image(
            image_dir / "sample.jpg",
            size=(64, 48),
        )

        xml_dir.mkdir()

        xml = """<annotation>
    <filename>sample.jpg</filename>
    <size>
        <width>64</width>
        <height>48</height>
        <depth>3</depth>
    </size>
    <object>
        <name>cat</name>
        <bndbox>
            <xmin>1</xmin>
            <ymin>1</ymin>
            <xmax>30</xmax>
            <ymax>30</ymax>
        </bndbox>
    </object>
</annotation>"""

        (xml_dir / "sample.xml").write_text(xml, encoding="utf-8")

        result = self.pipeline.run(
            self.root,
            annotation_format="pascal_voc",
            annotation_path=xml_dir,
            image_dir=image_dir,
            class_names=["cat"],
        )

        self.assertEqual(result["summary"]["annotation_status"], "valid")
        self.assertTrue(result["annotation_validation"]["is_valid"])

    def test_quality_analysis_is_optional(self):
        self._make_image(
            self.root / "images" / "dark.png",
            color=(0, 0, 0),
        )

        result = self.pipeline.run(self.root)

        self.assertFalse(
            result["summary"]["quality_analysis_requested"]
        )
        self.assertEqual(result["quality_analysis"], [])

    def test_quality_analysis_can_be_enabled(self):
        self._make_image(
            self.root / "images" / "dark.png",
            color=(0, 0, 0),
        )

        result = self.pipeline.run(
            self.root,
            analyze_quality=True,
        )

        self.assertTrue(
            result["summary"]["quality_analysis_requested"]
        )
        self.assertEqual(
            result["summary"]["quality_images_analyzed"],
            1,
        )
        self.assertIn(
            "predominantly_dark",
            result["quality_analysis"][0]["quality_flags"],
        )

    def test_unknown_annotation_format_raises(self):
        with self.assertRaises(ValueError):
            self.pipeline.run(
                self.root,
                annotation_format="unknown",
                annotation_path=self.root / "labels",
            )

    def test_annotation_path_without_format_raises(self):
        with self.assertRaises(ValueError):
            self.pipeline.run(
                self.root,
                annotation_path=self.root / "labels",
            )

    def test_format_without_annotation_path_raises(self):
        with self.assertRaises(ValueError):
            self.pipeline.run(
                self.root,
                annotation_format="yolo",
            )

    def test_invalid_quality_flag_type_raises(self):
        with self.assertRaises(TypeError):
            self.pipeline.run(
                self.root,
                analyze_quality=1,
            )

    def test_source_images_remain_unchanged(self):
        image_path = self._make_image(
            self.root / "images" / "preserved.png"
        )
        before = image_path.read_bytes()

        self.pipeline.run(
            self.root,
            compute_hashes=True,
            analyze_quality=True,
        )

        self.assertEqual(image_path.read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
