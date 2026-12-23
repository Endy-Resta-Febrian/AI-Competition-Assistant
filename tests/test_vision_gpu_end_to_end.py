import gc
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from torch.utils.data import Dataset, DataLoader, Subset
from torchvision.models.detection import FasterRCNN

from src.vision.model_factory import VisionModelFactory
from src.vision.training_pipeline import (
    VisionTrainingConfig,
    VisionTrainingPipeline,
)
from src.vision.inference_pipeline import VisionInferencePipeline
from src.vision.evaluation_pipeline import VisionEvaluationPipeline


class ClassificationDataset(Dataset):
    def __init__(self):
        self.images = torch.rand(4, 3, 64, 64)
        self.labels = torch.tensor([0, 0, 1, 1], dtype=torch.long)

        # Simple class-dependent signal for deterministic fixtures.
        self.images[0:2, 0, :, :] += 0.5
        self.images[2:4, 2, :, :] += 0.5
        self.images.clamp_(0.0, 1.0)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return self.images[index], self.labels[index]


class DetectionDataset(Dataset):
    def __init__(self):
        generator = torch.Generator().manual_seed(101)
        self.images = torch.rand(
            4, 3, 64, 64, generator=generator
        )

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        image = self.images[index]

        target = {
            "boxes": torch.tensor(
                [[10.0, 10.0, 50.0, 50.0]],
                dtype=torch.float32,
            ),
            "labels": torch.tensor([1], dtype=torch.int64),
        }

        return image, target


def detection_collate(batch):
    images, targets = zip(*batch)
    return tuple(images), tuple(targets)


class SegmentationDataset(Dataset):
    def __init__(self):
        generator = torch.Generator().manual_seed(202)

        self.images = torch.rand(
            4, 3, 64, 64, generator=generator
        )

        self.masks = torch.zeros(
            4, 64, 64, dtype=torch.long
        )

        self.masks[:, 16:48, 16:48] = 1
        self.masks[:, 0:2, 0:2] = 255

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        return self.images[index], self.masks[index]


class SmallResizeDetectionFactory:
    """
    Uses the real VisionModelFactory.
    Only reduces detection transform size for this GPU smoke test.
    """

    def __init__(self):
        self.factory = VisionModelFactory()

    def create(self, **kwargs):
        model = self.factory.create(**kwargs)

        if not isinstance(model, FasterRCNN):
            raise TypeError("Expected FasterRCNN from the real factory.")

        model.transform.min_size = (64,)
        model.transform.max_size = 96

        return model


class TestVisionGPUEndToEnd(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        if not torch.cuda.is_available():
            raise unittest.SkipTest("CUDA unavailable.")

        cls.device = "cuda:0"
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

        cls.gpu_name = torch.cuda.get_device_name(0)

        print(
            f"\nGPU E2E running on {cls.gpu_name}",
            flush=True,
        )

    @classmethod
    def tearDownClass(cls):
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated(0) / 1024**2

        print(
            f"\nGPU E2E peak allocated memory: {peak:.2f} MB",
            flush=True,
        )

        torch.cuda.empty_cache()
        torch.set_num_threads(cls.previous_threads)

    def setUp(self):
        self.temp_directory = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_directory.name)

        torch.manual_seed(42)
        np.random.seed(42)
        torch.cuda.reset_peak_memory_stats(0)

    def tearDown(self):
        self.temp_directory.cleanup()
        gc.collect()
        torch.cuda.empty_cache()

    def _release_model(self, *objects):
        for item in objects:
            del item
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()

    def test_gpu_training_inference_evaluation_all_tasks(self):

        # =================================================
        # A. CLASSIFICATION
        # =================================================
        classification_data = ClassificationDataset()

        train_loader = DataLoader(
            Subset(classification_data, [0, 2]),
            batch_size=2,
            shuffle=False,
            num_workers=0,
        )

        validation_loader = DataLoader(
            Subset(classification_data, [1, 3]),
            batch_size=2,
            shuffle=False,
            num_workers=0,
        )

        classification_trainer = VisionTrainingPipeline(
            factory=VisionModelFactory()
        )

        classification_checkpoint = self.root / "classification_gpu.pt"

        classification_result = classification_trainer.fit(
            model_id="mobilenet_v3_small",
            num_classes=2,
            train_loader=train_loader,
            val_loader=None,
            config=VisionTrainingConfig(
                task_type="classification",
                epochs=1,
                learning_rate=1e-3,
                device=self.device,
            ),
            checkpoint_path=classification_checkpoint,
            pretrained=False,
        )

        self.assertEqual(classification_result.epochs_completed, 1)
        self.assertTrue(classification_checkpoint.is_file())

        self.assertTrue(
            all(
                parameter.device.type == "cuda"
                for parameter in classification_result.model.parameters()
            )
        )

        inference = VisionInferencePipeline()
        outputs = inference.predict_loader(
            classification_result.model,
            validation_loader,
            task_type="classification",
            device=self.device,
        )

        probabilities = torch.cat(
            [item["probabilities"] for item in outputs],
            dim=0,
        )

        true_labels = torch.cat(
            [labels for _, labels in validation_loader],
            dim=0,
        )

        self.assertEqual(tuple(probabilities.shape), (2, 2))
        self.assertTrue(torch.isfinite(probabilities).all())

        classification_evaluator = VisionEvaluationPipeline()

        classification_report = classification_evaluator.evaluate(
            "classification",
            true_labels,
            {"probabilities": probabilities},
            class_labels=[0, 1],
            audit_fraction=0.5,
        )

        self.assertEqual(
            classification_report["metric_compatibility"]["status"],
            "PASS",
        )

        classification_evaluator.save_report(
            classification_report,
            self.root / "classification_gpu_report.json",
            metadata={
                "device": self.device,
                "model_id": "mobilenet_v3_small",
            },
        )

        del classification_result
        del classification_trainer
        del outputs
        del probabilities
        del true_labels
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()

        # =================================================
        # B. OBJECT DETECTION
        # =================================================
        detection_data = DetectionDataset()

        detection_train_loader = DataLoader(
            Subset(detection_data, [0, 1]),
            batch_size=2,
            shuffle=False,
            num_workers=0,
            collate_fn=detection_collate,
        )

        detection_validation_loader = DataLoader(
            Subset(detection_data, [2, 3]),
            batch_size=2,
            shuffle=False,
            num_workers=0,
            collate_fn=detection_collate,
        )

        detection_trainer = VisionTrainingPipeline(
            factory=SmallResizeDetectionFactory()
        )

        detection_checkpoint = self.root / "detection_gpu.pt"

        detection_result = detection_trainer.fit(
            model_id="fasterrcnn_mobilenet_v3_large_320_fpn",
            num_classes=2,
            train_loader=detection_train_loader,
            config=VisionTrainingConfig(
                task_type="detection",
                epochs=1,
                learning_rate=1e-4,
                device=self.device,
            ),
            checkpoint_path=detection_checkpoint,
            pretrained=False,
        )

        self.assertEqual(detection_result.epochs_completed, 1)
        self.assertTrue(detection_checkpoint.is_file())

        self.assertTrue(
            all(
                parameter.device.type == "cuda"
                for parameter in detection_result.model.parameters()
            )
        )

        detection_inference = VisionInferencePipeline()

        detection_outputs = detection_inference.predict_loader(
            detection_result.model,
            detection_validation_loader,
            task_type="detection",
            device=self.device,
            score_threshold=0.0,
            max_detections=10,
        )

        predicted_records = []
        true_targets = []

        for output in detection_outputs:
            predicted_records.extend(output["predictions"])

        for _, targets in detection_validation_loader:
            true_targets.extend(targets)

        self.assertEqual(len(predicted_records), 2)
        self.assertEqual(len(true_targets), 2)

        for prediction in predicted_records:
            self.assertIn("boxes", prediction)
            self.assertIn("labels", prediction)
            self.assertIn("scores", prediction)

        detection_evaluator = VisionEvaluationPipeline()

        detection_report = detection_evaluator.evaluate(
            "detection",
            true_targets,
            {"predictions": predicted_records},
            iou_threshold=0.5,
            score_threshold=0.0,
            class_ids=[1],
        )

        self.assertEqual(
            detection_report["metric_compatibility"]["status"],
            "PASS",
        )

        detection_evaluator.save_report(
            detection_report,
            self.root / "detection_gpu_report.json",
            metadata={
                "device": self.device,
                "model_id": "fasterrcnn_mobilenet_v3_large_320_fpn",
            },
        )

        del detection_result
        del detection_trainer
        del detection_outputs
        del predicted_records
        del true_targets
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()

        # =================================================
        # C. SEMANTIC SEGMENTATION
        # =================================================
        segmentation_data = SegmentationDataset()

        segmentation_train_loader = DataLoader(
            Subset(segmentation_data, [0, 1]),
            batch_size=2,
            shuffle=False,
            num_workers=0,
        )

        segmentation_validation_loader = DataLoader(
            Subset(segmentation_data, [2, 3]),
            batch_size=2,
            shuffle=False,
            num_workers=0,
        )

        segmentation_trainer = VisionTrainingPipeline(
            factory=VisionModelFactory()
        )

        segmentation_checkpoint = self.root / "segmentation_gpu.pt"

        segmentation_result = segmentation_trainer.fit(
            model_id="tiny_unet",
            num_classes=2,
            train_loader=segmentation_train_loader,
            val_loader=None,
            config=VisionTrainingConfig(
                task_type="segmentation",
                epochs=1,
                learning_rate=1e-3,
                device=self.device,
                ignore_index=255,
            ),
            checkpoint_path=segmentation_checkpoint,
            pretrained=False,
        )

        self.assertEqual(segmentation_result.epochs_completed, 1)
        self.assertTrue(segmentation_checkpoint.is_file())

        self.assertTrue(
            all(
                parameter.device.type == "cuda"
                for parameter in segmentation_result.model.parameters()
            )
        )

        segmentation_inference = VisionInferencePipeline()

        segmentation_outputs = segmentation_inference.predict_loader(
            segmentation_result.model,
            segmentation_validation_loader,
            task_type="segmentation",
            device=self.device,
        )

        predicted_masks = torch.cat(
            [
                item["predicted_masks"]
                for item in segmentation_outputs
            ],
            dim=0,
        )

        true_masks = torch.cat(
            [
                masks
                for _, masks in segmentation_validation_loader
            ],
            dim=0,
        )

        self.assertEqual(tuple(predicted_masks.shape), (2, 64, 64))

        segmentation_evaluator = VisionEvaluationPipeline()

        segmentation_report = segmentation_evaluator.evaluate(
            "segmentation",
            true_masks,
            {"predicted_masks": predicted_masks},
            ignore_index=255,
        )

        self.assertEqual(
            segmentation_report["metric_compatibility"]["status"],
            "PASS",
        )
        self.assertGreater(
            segmentation_report["metrics"]["valid_pixels"],
            0,
        )

        segmentation_evaluator.save_report(
            segmentation_report,
            self.root / "segmentation_gpu_report.json",
            metadata={
                "device": self.device,
                "model_id": "tiny_unet",
                "ignore_index": 255,
            },
        )

        # =================================================
        # D. Validate artifacts from all three tasks
        # =================================================
        expected_reports = [
            "classification_gpu_report.json",
            "detection_gpu_report.json",
            "segmentation_gpu_report.json",
        ]

        for name in expected_reports:
            report_path = self.root / name
            self.assertTrue(report_path.is_file())

            with report_path.open("r", encoding="utf-8") as handle:
                payload = json.load(handle)

            self.assertIn("evaluation", payload)
            self.assertIn("metadata", payload)

        expected_checkpoints = [
            classification_checkpoint,
            detection_checkpoint,
            segmentation_checkpoint,
        ]

        for path in expected_checkpoints:
            self.assertTrue(path.is_file())
            self.assertGreater(path.stat().st_size, 0)

        torch.cuda.synchronize()

        print(
            "\nGPU E2E completed for classification, "
            "detection, and segmentation.",
            flush=True,
        )


if __name__ == "__main__":
    unittest.main()
