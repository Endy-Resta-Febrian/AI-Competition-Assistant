import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader, Dataset, Subset

from src.vision.dataset_pipeline import VisionDatasetPipeline
from src.vision.model_factory import VisionModelFactory
from src.vision.training_pipeline import (
    VisionTrainingConfig,
    VisionTrainingPipeline,
)
from src.vision.inference_pipeline import VisionInferencePipeline
from src.vision.evaluation_pipeline import VisionEvaluationPipeline


class DirectoryImageDataset(Dataset):
    """
    Minimal test-only adapter for a class-folder image dataset.

    Folder names define class labels in sorted order.
    This adapter is intentionally local to the E2E test.
    """

    def __init__(self, root, image_size=64):
        self.root = Path(root)
        self.image_size = image_size

        self.classes = sorted(
            item.name for item in self.root.iterdir()
            if item.is_dir()
        )

        if len(self.classes) < 2:
            raise ValueError("At least two class folders are required.")

        self.class_to_idx = {
            name: index for index, name in enumerate(self.classes)
        }

        self.samples = []

        for class_name in self.classes:
            class_dir = self.root / class_name

            for path in sorted(class_dir.iterdir()):
                if path.suffix.lower() in {
                    ".png", ".jpg", ".jpeg", ".bmp"
                }:
                    self.samples.append(
                        (path, self.class_to_idx[class_name])
                    )

        if not self.samples:
            raise ValueError("No supported images were found.")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]

        with Image.open(path) as image:
            image = image.convert("RGB").resize(
                (self.image_size, self.image_size)
            )
            array = np.asarray(
                image,
                dtype=np.float32,
            ).copy()

        tensor = torch.from_numpy(
            array.transpose(2, 0, 1).copy()
        ) / 255.0

        return tensor, torch.tensor(label, dtype=torch.long)


class TestVisionEndToEndClassification(unittest.TestCase):

    def setUp(self):
        self.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

        self.temp_directory = tempfile.TemporaryDirectory()
        self.temp_root = Path(self.temp_directory.name)
        self.dataset_root = self.temp_root / "dataset"
        self.dataset_root.mkdir(parents=True)

        self._create_synthetic_image_folder()

    def tearDown(self):
        self.temp_directory.cleanup()
        torch.set_num_threads(self.previous_threads)

    def _create_synthetic_image_folder(self):
        class_specs = {
            "class_a": (205, 45, 45),
            "class_b": (45, 45, 205),
        }

        for class_name, base_color in class_specs.items():
            class_dir = self.dataset_root / class_name
            class_dir.mkdir()

            for sample_index in range(4):
                image = Image.new(
                    "RGB",
                    (64, 64),
                    color=base_color,
                )

                draw = ImageDraw.Draw(image)
                offset = sample_index * 3

                draw.rectangle(
                    (
                        8 + offset,
                        8,
                        36 + offset,
                        36,
                    ),
                    fill=(240, 220, 80),
                )

                image.save(
                    class_dir / f"sample_{sample_index}.png"
                )

    def test_full_classification_pipeline(self):
        torch.manual_seed(42)
        np.random.seed(42)

        # -------------------------------------------------
        # 1. Dataset profiling using the actual vision pipeline
        # -------------------------------------------------
        dataset_pipeline = VisionDatasetPipeline()

        profile = dataset_pipeline.run(
            dataset_dir=self.dataset_root,
            recursive=True,
            compute_hashes=False,
        )

        self.assertEqual(
            profile["summary"]["image_count"],
            8,
        )
        self.assertEqual(
            profile["summary"]["valid_image_count"],
            8,
        )

        # -------------------------------------------------
        # 2. Build actual image-folder DataLoaders
        # -------------------------------------------------
        dataset = DirectoryImageDataset(self.dataset_root)

        self.assertEqual(dataset.classes, ["class_a", "class_b"])
        self.assertEqual(len(dataset), 8)

        # Each class contributes three training samples and
        # one validation sample.
        train_indices = [0, 1, 2, 4, 5, 6]
        validation_indices = [3, 7]

        train_loader = DataLoader(
            Subset(dataset, train_indices),
            batch_size=2,
            shuffle=False,
            num_workers=0,
        )

        validation_loader = DataLoader(
            Subset(dataset, validation_indices),
            batch_size=2,
            shuffle=False,
            num_workers=0,
        )

        # -------------------------------------------------
        # 3. Actual model factory and training pipeline
        # -------------------------------------------------
        factory = VisionModelFactory()

        training_pipeline = VisionTrainingPipeline(
            factory=factory,
        )

        checkpoint_path = self.temp_root / "mobilenet_classifier.pt"

        training_result = training_pipeline.fit(
            model_id="mobilenet_v3_small",
            num_classes=2,
            train_loader=train_loader,
            val_loader=validation_loader,
            config=VisionTrainingConfig(
                task_type="classification",
                epochs=1,
                learning_rate=1e-3,
                device="cpu",
            ),
            checkpoint_path=checkpoint_path,
            pretrained=False,
        )

        self.assertEqual(
            training_result.model_id,
            "mobilenet_v3_small",
        )
        self.assertEqual(
            training_result.task_type,
            "classification",
        )
        self.assertEqual(
            training_result.epochs_completed,
            1,
        )
        self.assertEqual(len(training_result.history), 1)

        self.assertTrue(checkpoint_path.is_file())
        self.assertGreater(checkpoint_path.stat().st_size, 0)

        # -------------------------------------------------
        # 4. Actual inference pipeline
        # -------------------------------------------------
        inference_pipeline = VisionInferencePipeline()

        prediction_batches = inference_pipeline.predict_loader(
            model=training_result.model,
            data_loader=validation_loader,
            task_type="classification",
            device="cpu",
        )

        self.assertGreater(len(prediction_batches), 0)

        probabilities = torch.cat(
            [
                batch["probabilities"]
                for batch in prediction_batches
            ],
            dim=0,
        )

        true_labels = torch.cat(
            [
                labels
                for _, labels in validation_loader
            ],
            dim=0,
        )

        self.assertEqual(tuple(probabilities.shape), (2, 2))
        self.assertEqual(tuple(true_labels.shape), (2,))
        self.assertTrue(torch.isfinite(probabilities).all())

        self.assertTrue(
            torch.allclose(
                probabilities.sum(dim=1),
                torch.ones(2),
                atol=1e-5,
            )
        )

        # -------------------------------------------------
        # 5. Actual evaluation pipeline
        # -------------------------------------------------
        evaluation_pipeline = VisionEvaluationPipeline()

        evaluation_result = evaluation_pipeline.evaluate(
            task_type="classification",
            y_true=true_labels,
            predictions={
                "probabilities": probabilities,
            },
            class_labels=[0, 1],
            audit_fraction=0.5,
        )

        self.assertEqual(
            evaluation_result["task_type"],
            "classification",
        )
        self.assertEqual(
            evaluation_result["evaluator_name"],
            "binary_classification",
        )
        self.assertEqual(
            evaluation_result["sample_count"],
            2,
        )
        self.assertEqual(
            evaluation_result["metric_compatibility"]["status"],
            "PASS",
        )

        self.assertIn(
            "roc_auc",
            evaluation_result["metrics"],
        )

        # -------------------------------------------------
        # 6. Atomic JSON report export
        # -------------------------------------------------
        report_path = self.temp_root / "evaluation_report.json"

        saved_path = evaluation_pipeline.save_report(
            evaluation_result,
            report_path,
            metadata={
                "model_id": training_result.model_id,
                "task_type": training_result.task_type,
                "epochs_completed": training_result.epochs_completed,
                "training_samples": len(train_indices),
                "validation_samples": len(validation_indices),
                "dataset_type": "synthetic_image_folder",
            },
        )

        self.assertTrue(saved_path.is_file())

        with saved_path.open("r", encoding="utf-8") as handle:
            report = json.load(handle)

        self.assertEqual(
            report["evaluation"]["sample_count"],
            2,
        )
        self.assertEqual(
            report["metadata"]["model_id"],
            "mobilenet_v3_small",
        )
        self.assertEqual(
            report["metadata"]["epochs_completed"],
            1,
        )


if __name__ == "__main__":
    unittest.main()
