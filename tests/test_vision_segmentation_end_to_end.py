import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch.utils.data import Dataset, DataLoader, Subset

from src.vision.dataset_pipeline import VisionDatasetPipeline
from src.vision.model_factory import VisionModelFactory
from src.vision.training_pipeline import (
    VisionTrainingConfig,
    VisionTrainingPipeline,
)
from src.vision.inference_pipeline import VisionInferencePipeline
from src.vision.evaluation_pipeline import VisionEvaluationPipeline


class SemanticMaskDataset(Dataset):
    """
    Test-only adapter for paired RGB images and integer semantic masks.

    Mask values:
      0   = background
      1   = foreground
      255 = ignored pixels
    """

    def __init__(self, image_dir, mask_dir, image_size=64):
        self.image_dir = Path(image_dir)
        self.mask_dir = Path(mask_dir)
        self.image_size = image_size

        self.image_paths = sorted(self.image_dir.rglob("*.png"))

        if not self.image_paths:
            raise ValueError("No PNG images found.")

        self.samples = []

        for image_path in self.image_paths:
            relative = image_path.relative_to(self.image_dir)
            mask_path = self.mask_dir / relative

            if not mask_path.is_file():
                raise FileNotFoundError(
                    f"Matching mask not found: {mask_path}"
                )

            self.samples.append((image_path, mask_path))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        image_path, mask_path = self.samples[index]

        with Image.open(image_path) as image:
            image = image.convert("RGB").resize(
                (self.image_size, self.image_size),
                resample=Image.Resampling.BILINEAR,
            )
            image_array = np.asarray(
                image,
                dtype=np.float32,
            ).copy()

        with Image.open(mask_path) as mask:
            mask = mask.convert("L")
            mask_array = np.asarray(mask, dtype=np.uint8).copy()

        if mask_array.shape != (self.image_size, self.image_size):
            raise ValueError(
                f"Unexpected mask shape: {mask_array.shape}"
            )

        image_tensor = torch.from_numpy(
            image_array.transpose(2, 0, 1).copy()
        ) / 255.0

        mask_tensor = torch.from_numpy(
            mask_array.astype(np.int64, copy=True)
        )

        return image_tensor, mask_tensor


class TestVisionSegmentationEndToEnd(unittest.TestCase):

    def setUp(self):
        self.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

        self.temp_directory = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_directory.name)

        self.image_root = self.root / "images"
        self.mask_root = self.root / "masks"

        self._create_dataset()

    def tearDown(self):
        self.temp_directory.cleanup()
        torch.set_num_threads(self.previous_threads)

    def _create_dataset(self):
        image_dir = self.image_root / "train" / "scene"
        mask_dir = self.mask_root / "train" / "scene"

        image_dir.mkdir(parents=True)
        mask_dir.mkdir(parents=True)

        for index in range(4):
            image = Image.new(
                "RGB",
                (64, 64),
                color=(45 + index * 15, 70, 110),
            )

            draw = ImageDraw.Draw(image)
            draw.rectangle(
                (16, 16, 47, 47),
                fill=(220, 180 + index * 5, 70),
            )

            image.save(image_dir / f"sample_{index}.png")

            mask = np.zeros((64, 64), dtype=np.uint8)

            # Foreground region.
            mask[16:48, 16:48] = 1

            # Ignored pixels.
            mask[0:2, 0:2] = 255

            Image.fromarray(mask).save(
                mask_dir / f"sample_{index}.png"
            )

    def test_full_semantic_segmentation_pipeline(self):
        torch.manual_seed(42)
        np.random.seed(42)

        # -------------------------------------------------
        # 1. Actual dataset profiling and semantic-mask validation
        # -------------------------------------------------
        dataset_pipeline = VisionDatasetPipeline()

        profile = dataset_pipeline.run(
            dataset_dir=self.image_root,
            annotation_format="semantic_mask",
            annotation_path=self.mask_root,
            image_dir=self.image_root,
            task_type="segmentation",
            label_mapping_confirmed=True,
            mask_class_ids=[0, 1],
            mask_ignore_index=255,
        )

        self.assertEqual(
            profile["summary"]["image_count"],
            4,
        )
        self.assertEqual(
            profile["summary"]["valid_image_count"],
            4,
        )
        self.assertEqual(
            profile["summary"]["annotation_status"],
            "valid",
        )

        annotation = profile["annotation_validation"]

        self.assertTrue(annotation["is_valid"])
        self.assertEqual(
            annotation["summary"]["mask_files"],
            4,
        )
        self.assertEqual(
            annotation["summary"]["valid_masks"],
            4,
        )
        self.assertEqual(
            annotation["summary"]["invalid_masks"],
            0,
        )

        self.assertIsNotNone(profile["task_readiness"])
        self.assertEqual(
            profile["summary"]["training_readiness"],
            profile["task_readiness"]["status"],
        )

        # -------------------------------------------------
        # 2. Build actual semantic-mask DataLoaders
        # -------------------------------------------------
        dataset = SemanticMaskDataset(
            self.image_root,
            self.mask_root,
        )

        self.assertEqual(len(dataset), 4)

        sample_image, sample_mask = dataset[0]

        self.assertEqual(
            tuple(sample_image.shape),
            (3, 64, 64),
        )
        self.assertEqual(
            tuple(sample_mask.shape),
            (64, 64),
        )
        self.assertTrue(
            set(torch.unique(sample_mask).tolist()).issubset(
                {0, 1, 255}
            )
        )

        train_loader = DataLoader(
            Subset(dataset, [0, 1]),
            batch_size=2,
            shuffle=False,
            num_workers=0,
        )

        validation_loader = DataLoader(
            Subset(dataset, [2, 3]),
            batch_size=2,
            shuffle=False,
            num_workers=0,
        )

        # -------------------------------------------------
        # 3. Actual Tiny U-Net model factory and training
        # -------------------------------------------------
        factory = VisionModelFactory()

        training_pipeline = VisionTrainingPipeline(
            factory=factory,
        )

        checkpoint_path = self.root / "tiny_unet_checkpoint.pt"

        training_result = training_pipeline.fit(
            model_id="tiny_unet",
            num_classes=2,
            train_loader=train_loader,
            val_loader=validation_loader,
            config=VisionTrainingConfig(
                task_type="segmentation",
                epochs=1,
                learning_rate=1e-3,
                device="cpu",
                ignore_index=255,
            ),
            checkpoint_path=checkpoint_path,
            pretrained=False,
        )

        self.assertEqual(
            training_result.model_id,
            "tiny_unet",
        )
        self.assertEqual(
            training_result.task_type,
            "segmentation",
        )
        self.assertEqual(
            training_result.epochs_completed,
            1,
        )
        self.assertEqual(len(training_result.history), 1)
        self.assertIsNotNone(
            training_result.best_validation_metric
        )

        self.assertTrue(checkpoint_path.is_file())
        self.assertGreater(checkpoint_path.stat().st_size, 0)

        # -------------------------------------------------
        # 4. Actual segmentation inference
        # -------------------------------------------------
        inference_pipeline = VisionInferencePipeline()

        prediction_batches = inference_pipeline.predict_loader(
            model=training_result.model,
            data_loader=validation_loader,
            task_type="segmentation",
            device="cpu",
        )

        self.assertEqual(len(prediction_batches), 1)

        predicted_masks = torch.cat(
            [
                item["predicted_masks"]
                for item in prediction_batches
            ],
            dim=0,
        )

        true_masks = torch.cat(
            [
                masks
                for _, masks in validation_loader
            ],
            dim=0,
        )

        self.assertEqual(
            tuple(predicted_masks.shape),
            (2, 64, 64),
        )
        self.assertEqual(
            tuple(true_masks.shape),
            (2, 64, 64),
        )
        self.assertTrue(
            torch.isfinite(predicted_masks.float()).all()
        )

        # Model predictions must be valid class IDs.
        predicted_classes = set(
            torch.unique(predicted_masks).tolist()
        )
        self.assertTrue(
            predicted_classes.issubset({0, 1})
        )

        # -------------------------------------------------
        # 5. Actual segmentation evaluation
        # -------------------------------------------------
        evaluation_pipeline = VisionEvaluationPipeline()

        evaluation_result = evaluation_pipeline.evaluate(
            task_type="segmentation",
            y_true=true_masks,
            predictions={
                "predicted_masks": predicted_masks,
            },
            ignore_index=255,
        )

        self.assertEqual(
            evaluation_result["task_type"],
            "segmentation",
        )
        self.assertEqual(
            evaluation_result["evaluator_name"],
            "segmentation",
        )
        self.assertEqual(
            evaluation_result["sample_count"],
            2,
        )
        self.assertEqual(
            evaluation_result["metric_compatibility"]["status"],
            "PASS",
        )

        metrics = evaluation_result["metrics"]

        self.assertIn("micro_iou", metrics)
        self.assertGreaterEqual(metrics["micro_iou"], 0.0)
        self.assertLessEqual(metrics["micro_iou"], 1.0)
        self.assertGreater(metrics["valid_pixels"], 0)
        self.assertGreater(metrics["ignored_pixels"], 0)

        # Two masks contain 4 ignored pixels each.
        self.assertEqual(metrics["ignored_pixels"], 8)

        # -------------------------------------------------
        # 6. JSON report export
        # -------------------------------------------------
        report_path = self.root / "segmentation_report.json"

        saved_path = evaluation_pipeline.save_report(
            evaluation_result,
            report_path,
            metadata={
                "model_id": training_result.model_id,
                "task_type": "segmentation",
                "epochs_completed": training_result.epochs_completed,
                "dataset_type": "synthetic_semantic_masks",
                "training_samples": 2,
                "validation_samples": 2,
                "class_ids": [0, 1],
                "ignore_index": 255,
                "metric": "micro_iou",
            },
        )

        self.assertTrue(saved_path.is_file())

        with saved_path.open("r", encoding="utf-8") as handle:
            report = json.load(handle)

        self.assertEqual(
            report["evaluation"]["task_type"],
            "segmentation",
        )
        self.assertEqual(
            report["evaluation"]["sample_count"],
            2,
        )
        self.assertEqual(
            report["metadata"]["model_id"],
            "tiny_unet",
        )
        self.assertEqual(
            report["metadata"]["ignore_index"],
            255,
        )


if __name__ == "__main__":
    unittest.main()
