import unittest

from src.vision.task_readiness import VisionTaskReadinessEngine


class TestVisionTaskReadinessEngine(unittest.TestCase):

    def setUp(self):
        self.engine = VisionTaskReadinessEngine()

    @staticmethod
    def _record(label=None, split=None, valid=True):
        return {
            "relative_path": "sample.png",
            "is_valid": valid,
            "class_label_candidate": label,
            "split_candidate": split,
        }

    @staticmethod
    def _pipeline(records, annotation=None):
        return {
            "dataset_profile": {
                "images": records,
                "summary": {
                    "image_files": len(records),
                    "valid_images": sum(
                        item["is_valid"] is True for item in records
                    ),
                    "corrupt_images": sum(
                        item["is_valid"] is not True for item in records
                    ),
                },
            },
            "annotation_validation": annotation,
        }

    def _balanced_classification(self):
        records = [
            self._record("cat", "train"),
            self._record("cat", "train"),
            self._record("dog", "train"),
            self._record("dog", "train"),
            self._record("cat", "val"),
            self._record("dog", "val"),
        ]
        return self._pipeline(records)

    @staticmethod
    def _valid_yolo_annotation():
        return {
            "format": "yolo_detection",
            "is_valid": True,
            "error_count": 0,
            "warning_count": 0,
            "summary": {
                "valid_objects": 4,
                "objects_by_class_id": {
                    "0": 2,
                    "1": 2,
                },
                "class_names_provided": True,
            },
        }

    def test_balanced_confirmed_classification_is_ready(self):
        result = self.engine.evaluate(
            self._balanced_classification(),
            "classification",
            label_mapping_confirmed=True,
        )

        self.assertEqual(result["status"], "READY")
        self.assertEqual(result["summary"]["class_count"], 2)

    def test_unconfirmed_class_mapping_needs_review(self):
        result = self.engine.evaluate(
            self._balanced_classification(),
            "classification",
        )

        self.assertEqual(result["status"], "NEEDS_REVIEW")
        self.assertIn(
            "label_mapping_confirmation",
            {item["name"] for item in result["checks"]
             if item["status"] == "WARNING"},
        )

    def test_missing_class_candidates_blocks_classification(self):
        records = [
            self._record(None, "train"),
            self._record(None, "train"),
        ]

        result = self.engine.evaluate(
            self._pipeline(records),
            "classification",
        )

        self.assertEqual(result["status"], "BLOCKED")

    def test_single_class_blocks_ordinary_classification(self):
        records = [
            self._record("cat", "train"),
            self._record("cat", "train"),
            self._record("cat", "val"),
        ]

        result = self.engine.evaluate(
            self._pipeline(records),
            "classification",
            label_mapping_confirmed=True,
        )

        self.assertEqual(result["status"], "BLOCKED")

    def test_no_valid_images_blocks_classification(self):
        records = [self._record("cat", "train", valid=False)]

        result = self.engine.evaluate(
            self._pipeline(records),
            "classification",
        )

        self.assertEqual(result["status"], "BLOCKED")
        self.assertEqual(result["summary"]["valid_images"], 0)

    def test_low_class_sample_count_needs_review(self):
        records = [
            self._record("cat", "train"),
            self._record("dog", "train"),
            self._record("cat", "val"),
            self._record("dog", "val"),
        ]

        # Two samples per class meet the default minimum of two.
        # Use three here to exercise the low-sample warning branch.
        engine = VisionTaskReadinessEngine(
            minimum_samples_per_class=3
        )

        result = engine.evaluate(
            self._pipeline(records),
            "classification",
            label_mapping_confirmed=True,
        )

        self.assertEqual(result["status"], "NEEDS_REVIEW")
        self.assertIn(
            "minimum_class_samples",
            {
                item["name"]
                for item in result["checks"]
                if item["status"] == "WARNING"
            },
        )

    def test_severe_class_imbalance_needs_review(self):
        records = (
            [self._record("cat", "train") for _ in range(20)]
            + [self._record("dog", "train") for _ in range(2)]
        )

        result = self.engine.evaluate(
            self._pipeline(records),
            "classification",
            label_mapping_confirmed=True,
        )

        self.assertEqual(result["status"], "NEEDS_REVIEW")
        self.assertIn(
            "class_imbalance",
            {item["name"] for item in result["checks"]
             if item["status"] == "WARNING"},
        )

    def test_missing_validation_split_needs_review(self):
        records = [
            self._record("cat", "train"),
            self._record("cat", "train"),
            self._record("dog", "train"),
            self._record("dog", "train"),
        ]

        result = self.engine.evaluate(
            self._pipeline(records),
            "classification",
            label_mapping_confirmed=True,
        )

        self.assertEqual(result["status"], "NEEDS_REVIEW")

    def test_missing_training_split_blocks_when_other_splits_exist(self):
        records = [
            self._record("cat", "val"),
            self._record("dog", "val"),
            self._record("cat", "test"),
            self._record("dog", "test"),
        ]

        result = self.engine.evaluate(
            self._pipeline(records),
            "classification",
            label_mapping_confirmed=True,
        )

        self.assertEqual(result["status"], "BLOCKED")

    def test_class_missing_from_training_split_blocks(self):
        records = [
            self._record("cat", "train"),
            self._record("cat", "train"),
            self._record("dog", "val"),
            self._record("dog", "val"),
        ]

        result = self.engine.evaluate(
            self._pipeline(records),
            "classification",
            label_mapping_confirmed=True,
        )

        self.assertEqual(result["status"], "BLOCKED")

    def test_class_missing_from_validation_needs_review(self):
        records = [
            self._record("cat", "train"),
            self._record("cat", "train"),
            self._record("dog", "train"),
            self._record("dog", "train"),
            self._record("cat", "val"),
        ]

        result = self.engine.evaluate(
            self._pipeline(records),
            "classification",
            label_mapping_confirmed=True,
        )

        self.assertEqual(result["status"], "NEEDS_REVIEW")

    def test_unlabeled_valid_images_need_review(self):
        records = [
            self._record("cat", "train"),
            self._record("cat", "train"),
            self._record("dog", "train"),
            self._record("dog", "train"),
            self._record(None, "train"),
        ]

        result = self.engine.evaluate(
            self._pipeline(records),
            "classification",
            label_mapping_confirmed=True,
        )

        self.assertEqual(result["status"], "NEEDS_REVIEW")

    def test_corrupt_images_need_review_when_other_images_are_valid(self):
        records = [
            self._record("cat", "train"),
            self._record("dog", "train"),
            self._record("cat", "val", valid=False),
        ]

        result = self.engine.evaluate(
            self._pipeline(records),
            "classification",
            label_mapping_confirmed=True,
        )

        self.assertEqual(result["status"], "NEEDS_REVIEW")

    def test_valid_detection_is_ready_when_mapping_confirmed(self):
        result = self.engine.evaluate(
            self._pipeline(
                [self._record(None, None)],
                annotation=self._valid_yolo_annotation(),
            ),
            "object_detection",
            label_mapping_confirmed=True,
        )

        self.assertEqual(result["status"], "READY")
        self.assertEqual(result["summary"]["object_count"], 4)

    def test_detection_without_annotations_is_blocked(self):
        result = self.engine.evaluate(
            self._pipeline([self._record()]),
            "detection",
        )

        self.assertEqual(result["status"], "BLOCKED")

    def test_invalid_detection_annotations_are_blocked(self):
        annotation = self._valid_yolo_annotation()
        annotation["is_valid"] = False
        annotation["error_count"] = 1

        result = self.engine.evaluate(
            self._pipeline([self._record()], annotation),
            "detection",
            label_mapping_confirmed=True,
        )

        self.assertEqual(result["status"], "BLOCKED")

    def test_zero_detection_objects_are_blocked(self):
        annotation = self._valid_yolo_annotation()
        annotation["summary"]["valid_objects"] = 0
        annotation["summary"]["objects_by_class_id"] = {}

        result = self.engine.evaluate(
            self._pipeline([self._record()], annotation),
            "detection",
            label_mapping_confirmed=True,
        )

        self.assertEqual(result["status"], "BLOCKED")

    def test_detection_warning_needs_review(self):
        annotation = self._valid_yolo_annotation()
        annotation["warning_count"] = 1

        result = self.engine.evaluate(
            self._pipeline([self._record()], annotation),
            "detection",
            label_mapping_confirmed=True,
        )

        self.assertEqual(result["status"], "NEEDS_REVIEW")

    def test_unconfirmed_detection_mapping_needs_review(self):
        result = self.engine.evaluate(
            self._pipeline(
                [self._record()],
                annotation=self._valid_yolo_annotation(),
            ),
            "detection",
        )

        self.assertEqual(result["status"], "NEEDS_REVIEW")

    def test_coco_without_per_class_counts_needs_review(self):
        annotation = {
            "format": "coco_detection",
            "is_valid": True,
            "warning_count": 0,
            "summary": {
                "valid_annotations": 4,
                "valid_categories": 2,
            },
        }

        result = self.engine.evaluate(
            self._pipeline([self._record()], annotation),
            "detection",
            label_mapping_confirmed=True,
        )

        self.assertEqual(result["status"], "NEEDS_REVIEW")

    def test_segmentation_is_blocked_without_mask_validator(self):
        result = self.engine.evaluate(
            self._pipeline([self._record()]),
            "segmentation",
            label_mapping_confirmed=True,
        )

        self.assertEqual(result["status"], "BLOCKED")
        self.assertIn(
            "segmentation_annotations",
            {item["name"] for item in result["checks"]},
        )

    def test_task_aliases_are_normalized(self):
        pipeline = self._pipeline(
            [self._record()],
            annotation=self._valid_yolo_annotation(),
        )

        result = self.engine.evaluate(
            pipeline,
            "detection",
            label_mapping_confirmed=True,
        )

        self.assertEqual(result["task_type"], "object_detection")

    def test_unknown_task_type_raises(self):
        with self.assertRaises(ValueError):
            self.engine.evaluate(self._pipeline([]), "pose_estimation")

    def test_non_string_task_type_raises(self):
        with self.assertRaises(TypeError):
            self.engine.evaluate(self._pipeline([]), None)

    def test_invalid_pipeline_structure_raises(self):
        with self.assertRaises(ValueError):
            self.engine.evaluate({}, "classification")

    def test_non_dictionary_image_record_raises(self):
        pipeline = self._pipeline([self._record()])
        pipeline["dataset_profile"]["images"].append("bad")

        with self.assertRaises(ValueError):
            self.engine.evaluate(pipeline, "classification")

    def test_invalid_label_confirmation_type_raises(self):
        with self.assertRaises(TypeError):
            self.engine.evaluate(
                self._balanced_classification(),
                "classification",
                label_mapping_confirmed="yes",
            )

    def test_invalid_constructor_parameters_raise(self):
        with self.assertRaises(ValueError):
            VisionTaskReadinessEngine(minimum_samples_per_class=0)

        with self.assertRaises(ValueError):
            VisionTaskReadinessEngine(severe_imbalance_ratio=1.0)

    def test_result_contains_traceable_checks_and_reasons(self):
        result = self.engine.evaluate(
            self._pipeline([self._record()]),
            "classification",
        )

        self.assertIn("checks", result)
        self.assertIn("blocking_reasons", result)
        self.assertIn("review_reasons", result)
        self.assertIn("recommendations", result)
        self.assertIn("training_readiness", result)


if __name__ == "__main__":
    unittest.main()
