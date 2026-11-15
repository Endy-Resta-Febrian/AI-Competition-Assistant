import unittest

from src.vision.model_recommender import (
    VisionModelRecommendationEngine,
    VisionRuntime,
)


class TestVisionModelRecommendationEngine(unittest.TestCase):
    def setUp(self):
        self.engine = VisionModelRecommendationEngine()
        self.empty_runtime = {
            "python_version": "3.12.8",
            "platform_name": "test",
            "cpu_logical_cores": 16,
            "gpu_name": None,
            "gpu_vram_mb": None,
            "installed_packages": [],
            "cuda_available": None,
        }

    def test_classification_recommends_from_scratch_candidates(self):
        result = self.engine.recommend(
            "classification",
            runtime=self.empty_runtime,
            pretrained_policy="unknown",
        )
        self.assertEqual(result.task_type, "classification")
        self.assertEqual(result.status, "NEEDS_SETUP")
        self.assertTrue(result.recommendations)
        self.assertTrue(
            all(not item.pretrained for item in result.recommendations)
        )

    def test_pretrained_candidates_only_when_allowed(self):
        result = self.engine.recommend(
            "classification",
            runtime=self.empty_runtime,
            pretrained_policy="allowed",
        )
        self.assertTrue(
            any(item.pretrained for item in result.recommendations)
        )

    def test_forbidden_policy_excludes_pretrained_candidates(self):
        result = self.engine.recommend(
            "classification",
            runtime=self.empty_runtime,
            pretrained_policy="forbidden",
        )
        self.assertFalse(
            any(item.pretrained for item in result.recommendations)
        )
        self.assertTrue(
            any("Pretrained dilarang" in item for item in result.warnings)
        )

    def test_unknown_policy_does_not_assume_pretrained_is_allowed(self):
        result = self.engine.recommend(
            "detection",
            runtime=self.empty_runtime,
            pretrained_policy="unknown",
        )
        self.assertFalse(
            any(item.pretrained for item in result.recommendations)
        )
        self.assertTrue(
            any("belum diverifikasi" in item for item in result.warnings)
        )

    def test_detection_includes_yolo_candidate(self):
        result = self.engine.recommend(
            "object_detection",
            annotation_format="yolo",
            runtime=self.empty_runtime,
        )
        self.assertEqual(result.task_type, "detection")
        self.assertTrue(
            any(item.family == "yolo" for item in result.recommendations)
        )

    def test_semantic_mask_recommends_semantic_models(self):
        result = self.engine.recommend(
            "segmentation",
            annotation_format="semantic_mask",
            runtime=self.empty_runtime,
        )
        families = {item.family for item in result.recommendations}
        self.assertIn("unet", families)
        self.assertIn("deeplabv3", families)
        self.assertNotIn("yolo_segmentation", families)

    def test_yolo_segmentation_recommends_instance_model(self):
        result = self.engine.recommend(
            "segmentation",
            annotation_format="yolo_segmentation",
            runtime=self.empty_runtime,
        )
        families = {item.family for item in result.recommendations}
        self.assertIn("yolo_segmentation", families)
        self.assertNotIn("unet", families)

    def test_unspecified_segmentation_requires_review(self):
        result = self.engine.recommend(
            "segmentation",
            runtime=self.empty_runtime,
        )
        self.assertEqual(result.status, "NEEDS_REVIEW")
        self.assertTrue(
            any("semantic mask" in item for item in result.warnings)
        )

    def test_detected_gpu_with_small_vram_adds_warning(self):
        runtime = {
            **self.empty_runtime,
            "gpu_name": "NVIDIA GeForce RTX 3050",
            "gpu_vram_mb": 6144,
        }
        result = self.engine.recommend(
            "classification",
            runtime=runtime,
        )
        self.assertTrue(
            any("VRAM 8 GB atau kurang" in item for item in result.warnings)
        )

    def test_gpu_without_verified_cuda_adds_warning(self):
        runtime = {
            **self.empty_runtime,
            "gpu_name": "NVIDIA GeForce RTX 3050",
            "gpu_vram_mb": 6144,
            "cuda_available": None,
        }
        result = self.engine.recommend(
            "classification",
            runtime=runtime,
        )
        self.assertTrue(
            any("belum dapat diverifikasi" in item for item in result.warnings)
        )

    def test_dataset_blocked_prevents_ready_status(self):
        result = self.engine.recommend(
            "classification",
            dataset_profile={"training_readiness": "BLOCKED"},
            runtime=self.empty_runtime,
        )
        self.assertEqual(result.status, "DATASET_BLOCKED")
        self.assertTrue(result.blockers)

    def test_candidate_runnable_when_dependencies_exist(self):
        runtime = {
            **self.empty_runtime,
            "installed_packages": ["torch", "torchvision"],
        }
        result = self.engine.recommend(
            "classification",
            runtime=runtime,
        )
        self.assertTrue(
            any(item.runnable_now for item in result.recommendations)
        )

    def test_runtime_mapping_accepts_package_dictionary(self):
        runtime = VisionRuntime.from_mapping({
            "installed_packages": {"torch": True, "torchvision": False}
        })
        self.assertTrue(runtime.has_package("torch"))
        self.assertFalse(runtime.has_package("torchvision"))

    def test_invalid_task_is_rejected(self):
        with self.assertRaises(ValueError):
            self.engine.recommend(
                "image_generation",
                runtime=self.empty_runtime,
            )

    def test_invalid_pretrained_policy_is_rejected(self):
        with self.assertRaises(ValueError):
            self.engine.recommend(
                "classification",
                runtime=self.empty_runtime,
                pretrained_policy="maybe",
            )


if __name__ == "__main__":
    unittest.main()
