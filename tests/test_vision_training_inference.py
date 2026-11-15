import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.vision.training_pipeline import (
    VisionTrainingConfig,
    VisionTrainingPipeline,
)
from src.vision.inference_pipeline import VisionInferencePipeline


class TinyClassifier(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(4, num_classes),
        )

    def forward(self, x):
        return self.net(x)


class TinySegmenter(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.conv = nn.Conv2d(1, num_classes, kernel_size=1)

    def forward(self, x):
        return self.conv(x)


class TinyDetector(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(1.0))
        self.num_classes = num_classes

    def forward(self, images, targets=None):
        if self.training:
            if targets is None:
                raise ValueError("targets required in training mode")
            return {"loss_classifier": self.scale.square()}

        outputs = []
        for _ in images:
            outputs.append({
                "boxes": torch.tensor(
                    [[0.0, 0.0, 10.0, 10.0],
                     [1.0, 1.0, 8.0, 8.0]],
                    device=self.scale.device,
                ),
                "labels": torch.tensor([1, 2], device=self.scale.device),
                "scores": torch.tensor([0.95, 0.20], device=self.scale.device),
            })
        return outputs


class FakeFactory:
    def create(self, model_id, num_classes, device="auto", pretrained=False):
        if pretrained:
            raise ValueError("Pretrained disabled.")
        if model_id == "tiny_classifier":
            model = TinyClassifier(num_classes)
        elif model_id == "tiny_segmenter":
            model = TinySegmenter(num_classes)
        elif model_id == "tiny_detector":
            model = TinyDetector(num_classes)
        else:
            raise KeyError(model_id)
        return model.to(device)


def classification_loader(n=8):
    x = torch.randn(n, 1, 2, 2)
    y = torch.randint(0, 3, (n,))
    return DataLoader(TensorDataset(x, y), batch_size=4)


def segmentation_loader(n=4):
    x = torch.randn(n, 1, 8, 8)
    y = torch.randint(0, 3, (n, 8, 8))
    return DataLoader(TensorDataset(x, y), batch_size=2)


def detection_collate(batch):
    images = [item[0] for item in batch]
    targets = [item[1] for item in batch]
    return images, targets


def detection_loader():
    samples = []
    for _ in range(4):
        image = torch.rand(3, 32, 32)
        target = {
            "boxes": torch.tensor([[2.0, 2.0, 20.0, 20.0]]),
            "labels": torch.tensor([1]),
        }
        samples.append((image, target))
    return DataLoader(
        samples,
        batch_size=2,
        collate_fn=detection_collate,
    )


class TestVisionTrainingConfig(unittest.TestCase):
    def test_invalid_epoch_count(self):
        with self.assertRaises(ValueError):
            VisionTrainingConfig(task_type="classification", epochs=0)

    def test_invalid_learning_rate(self):
        with self.assertRaises(ValueError):
            VisionTrainingConfig(task_type="classification", learning_rate=-1)

    def test_invalid_weight_decay(self):
        with self.assertRaises(ValueError):
            VisionTrainingConfig(task_type="classification", weight_decay=-1)

    def test_invalid_gradient_clip(self):
        with self.assertRaises(ValueError):
            VisionTrainingConfig(
                task_type="classification",
                gradient_clip_norm=0,
            )

    def test_invalid_patience(self):
        with self.assertRaises(ValueError):
            VisionTrainingConfig(
                task_type="classification",
                early_stopping_patience=0,
            )


class TestVisionTrainingPipeline(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.pipeline = VisionTrainingPipeline(factory=FakeFactory())

    def test_classification_training_and_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "classifier.pt"

            result = self.pipeline.fit(
                model_id="tiny_classifier",
                num_classes=3,
                train_loader=classification_loader(),
                val_loader=classification_loader(4),
                config=VisionTrainingConfig(
                    task_type="classification",
                    epochs=2,
                    device="cpu",
                ),
                checkpoint_path=checkpoint,
            )

            self.assertEqual(result.epochs_completed, 2)
            self.assertEqual(len(result.history), 2)
            self.assertIsNotNone(result.best_validation_metric)
            self.assertTrue(checkpoint.is_file())

            payload = torch.load(
                checkpoint,
                map_location="cpu",
                weights_only=False,
            )
            self.assertEqual(payload["model_id"], "tiny_classifier")
            self.assertIn("model_state_dict", payload)

    def test_segmentation_training(self):
        result = self.pipeline.fit(
            model_id="tiny_segmenter",
            num_classes=3,
            train_loader=segmentation_loader(),
            val_loader=segmentation_loader(),
            config=VisionTrainingConfig(
                task_type="segmentation",
                epochs=1,
                device="cpu",
            ),
        )
        self.assertEqual(result.task_type, "segmentation")
        self.assertEqual(result.epochs_completed, 1)

    def test_detection_training(self):
        result = self.pipeline.fit(
            model_id="tiny_detector",
            num_classes=3,
            train_loader=detection_loader(),
            config=VisionTrainingConfig(
                task_type="detection",
                epochs=1,
                device="cpu",
            ),
        )
        self.assertEqual(result.task_type, "detection")
        self.assertEqual(result.epochs_completed, 1)

    def test_detection_validation_callback(self):
        result = self.pipeline.fit(
            model_id="tiny_detector",
            num_classes=3,
            train_loader=detection_loader(),
            val_loader=detection_loader(),
            validation_fn=lambda model, loader, device: 0.25,
            config=VisionTrainingConfig(
                task_type="detection",
                epochs=2,
                device="cpu",
                early_stopping_patience=2,
            ),
        )
        self.assertEqual(result.best_validation_metric, 0.25)
        self.assertEqual(result.best_epoch, 1)

    def test_detection_without_callback_emits_warning(self):
        result = self.pipeline.fit(
            model_id="tiny_detector",
            num_classes=3,
            train_loader=detection_loader(),
            val_loader=detection_loader(),
            config=VisionTrainingConfig(
                task_type="detection",
                epochs=1,
                device="cpu",
            ),
        )
        self.assertTrue(result.warnings)

    def test_empty_training_loader_is_rejected(self):
        with self.assertRaises(ValueError):
            self.pipeline.fit(
                model_id="tiny_classifier",
                num_classes=3,
                train_loader=[],
                config=VisionTrainingConfig(
                    task_type="classification",
                    epochs=1,
                    device="cpu",
                ),
            )

    def test_float_classification_labels_are_rejected(self):
        loader = DataLoader(
            TensorDataset(
                torch.randn(4, 1, 2, 2),
                torch.randn(4),
            ),
            batch_size=2,
        )
        with self.assertRaises(TypeError):
            self.pipeline.fit(
                model_id="tiny_classifier",
                num_classes=3,
                train_loader=loader,
                config=VisionTrainingConfig(
                    task_type="classification",
                    epochs=1,
                    device="cpu",
                ),
            )

    def test_validation_callback_requires_validation_loader(self):
        with self.assertRaises(ValueError):
            self.pipeline.fit(
                model_id="tiny_detector",
                num_classes=3,
                train_loader=detection_loader(),
                validation_fn=lambda model, loader, device: 0.2,
                config=VisionTrainingConfig(
                    task_type="detection",
                    epochs=1,
                    device="cpu",
                ),
            )

    def test_invalid_task_is_rejected(self):
        with self.assertRaises(ValueError):
            self.pipeline.fit(
                model_id="tiny_classifier",
                num_classes=3,
                train_loader=classification_loader(),
                config=VisionTrainingConfig(
                    task_type="image_generation",
                    epochs=1,
                    device="cpu",
                ),
            )


class TestVisionInferencePipeline(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(9)
        self.factory = FakeFactory()
        self.inference = VisionInferencePipeline()

    def test_classification_prediction(self):
        model = self.factory.create(
            "tiny_classifier",
            3,
            device="cpu",
        )
        batch = (torch.randn(2, 1, 2, 2), torch.tensor([0, 1]))

        result = self.inference.predict_batch(
            model,
            batch,
            task_type="classification",
            device="cpu",
        )

        self.assertEqual(tuple(result["logits"].shape), (2, 3))
        self.assertEqual(tuple(result["probabilities"].shape), (2, 3))
        self.assertEqual(tuple(result["predicted_classes"].shape), (2,))

    def test_segmentation_prediction(self):
        model = self.factory.create(
            "tiny_segmenter",
            3,
            device="cpu",
        )
        result = self.inference.predict_batch(
            model,
            torch.randn(2, 1, 8, 8),
            task_type="segmentation",
            device="cpu",
        )

        self.assertEqual(
            tuple(result["predicted_masks"].shape),
            (2, 8, 8),
        )

    def test_detection_score_filter(self):
        model = self.factory.create(
            "tiny_detector",
            3,
            device="cpu",
        )
        model.eval()

        result = self.inference.predict_batch(
            model,
            detection_loader().__iter__().__next__(),
            task_type="detection",
            device="cpu",
            score_threshold=0.5,
        )

        predictions = result["predictions"]
        self.assertEqual(len(predictions), 2)
        self.assertEqual(predictions[0]["scores"].numel(), 1)
        self.assertAlmostEqual(
            float(predictions[0]["scores"][0]),
            0.95,
            places=5,
        )

    def test_detection_max_detections(self):
        model = self.factory.create("tiny_detector", 3, device="cpu")
        batch = detection_loader().__iter__().__next__()

        result = self.inference.predict_batch(
            model,
            batch,
            task_type="detection",
            device="cpu",
            max_detections=1,
        )
        self.assertEqual(result["predictions"][0]["scores"].numel(), 1)

    def test_inference_restores_training_mode(self):
        model = self.factory.create("tiny_classifier", 3, device="cpu")
        model.train()

        self.inference.predict_batch(
            model,
            torch.randn(2, 1, 2, 2),
            task_type="classification",
            device="cpu",
        )
        self.assertTrue(model.training)

    def test_predict_loader(self):
        model = self.factory.create("tiny_classifier", 3, device="cpu")
        results = self.inference.predict_loader(
            model,
            classification_loader(),
            task_type="classification",
            device="cpu",
        )
        self.assertEqual(len(results), 2)

    def test_invalid_score_threshold(self):
        model = self.factory.create("tiny_detector", 3, device="cpu")
        with self.assertRaises(ValueError):
            self.inference.predict_batch(
                model,
                detection_loader().__iter__().__next__(),
                task_type="detection",
                device="cpu",
                score_threshold=1.5,
            )

    def test_detection_options_rejected_for_classification(self):
        model = self.factory.create("tiny_classifier", 3, device="cpu")
        with self.assertRaises(ValueError):
            self.inference.predict_batch(
                model,
                torch.randn(1, 1, 2, 2),
                task_type="classification",
                device="cpu",
                score_threshold=0.5,
            )

    def test_empty_inference_loader_is_rejected(self):
        model = self.factory.create("tiny_classifier", 3, device="cpu")
        with self.assertRaises(ValueError):
            self.inference.predict_loader(
                model,
                [],
                task_type="classification",
                device="cpu",
            )


if __name__ == "__main__":
    unittest.main()
