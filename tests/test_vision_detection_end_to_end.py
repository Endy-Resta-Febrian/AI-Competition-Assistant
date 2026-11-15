import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from PIL import Image, ImageDraw
from torch.utils.data import Dataset, DataLoader, Subset

from torchvision.models.detection import FasterRCNN

from src.vision.dataset_pipeline import VisionDatasetPipeline
from src.vision.model_factory import VisionModelFactory
from src.vision.training_pipeline import (
    VisionTrainingConfig,
    VisionTrainingPipeline,
)
from src.vision.inference_pipeline import VisionInferencePipeline
from src.vision.evaluation_pipeline import VisionEvaluationPipeline


class YoloDetectionDataset(Dataset):
    """
    Minimal test-only YOLO dataset adapter.

    YOLO class IDs start at zero.
    Faster R-CNN reserves zero for background.
    Therefore, foreground labels are shifted by +1.
    """

    def __init__(self, image_dir, label_dir, image_size=64):
        self.image_dir = Path(image_dir)
        self.label_dir = Path(label_dir)
        self.image_size = image_size

        self.image_paths = sorted(self.image_dir.rglob("*.png"))

        if not self.image_paths:
            raise ValueError("No PNG images found.")

        self.samples = []

        for image_path in self.image_paths:
            relative_path = image_path.relative_to(self.image_dir)
            label_path = self.label_dir / relative_path.with_suffix(".txt")

            if not label_path.is_file():
                raise FileNotFoundError(label_path)

            self.samples.append((image_path, label_path))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        image_path, label_path = self.samples[index]

        with Image.open(image_path) as image:
            image = image.convert("RGB").resize(
                (self.image_size, self.image_size)
            )
            array = np.asarray(image, dtype=np.float32).copy()

        height, width = array.shape[:2]

        image_tensor = torch.from_numpy(
            array.transpose(2, 0, 1).copy()
        ) / 255.0

        boxes = []
        labels = []

        lines = [
            line.strip()
            for line in label_path.read_text(
                encoding="utf-8"
            ).splitlines()
            if line.strip()
        ]

        for line in lines:
            values = line.split()

            if len(values) != 5:
                raise ValueError(
                    f"Invalid YOLO annotation in {label_path}"
                )

            yolo_class_id = int(values[0])
            cx, cy, box_width, box_height = map(
                float, values[1:]
            )

            x1 = (cx - box_width / 2) * width
            y1 = (cy - box_height / 2) * height
            x2 = (cx + box_width / 2) * width
            y2 = (cy + box_height / 2) * height

            boxes.append([x1, y1, x2, y2])

            # YOLO class 0 -> Faster R-CNN foreground class 1.
            labels.append(yolo_class_id + 1)

        target = {
            "boxes": torch.tensor(
                boxes,
                dtype=torch.float32,
            ).reshape(-1, 4),
            "labels": torch.tensor(
                labels,
                dtype=torch.int64,
            ),
        }

        return image_tensor, target


def detection_collate(batch):
    images, targets = zip(*batch)
    return tuple(images), tuple(targets)


class SmallResizeFactory:
    """
    Delegates creation to the real model factory.
    Only reduces image resizing for a lightweight CPU smoke test.
    """

    def __init__(self):
        self.base_factory = VisionModelFactory()

    def create(self, **kwargs):
        model = self.base_factory.create(**kwargs)

        if not isinstance(model, FasterRCNN):
            raise TypeError(
                "Expected an actual TorchVision FasterRCNN model."
            )

        model.transform.min_size = (64,)
        model.transform.max_size = 96

        return model


class TestVisionDetectionEndToEnd(unittest.TestCase):

    def setUp(self):
        self.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

        self.temp_directory = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_directory.name)

        self.image_root = self.root / "images"
        self.label_root = self.root / "labels"

        self._create_dataset()

    def tearDown(self):
        self.temp_directory.cleanup()
        torch.set_num_threads(self.previous_threads)

    def _create_dataset(self):
        image_dir = self.image_root / "train" / "object"
        label_dir = self.label_root / "train" / "object"

        image_dir.mkdir(parents=True)
        label_dir.mkdir(parents=True)

        for index in range(4):
            image = Image.new(
                "RGB",
                (64, 64),
                color=(
                    40 + index * 20,
                    80 + index * 10,
                    120,
                ),
            )

            draw = ImageDraw.Draw(image)
            draw.rectangle(
                (16, 16, 48, 48),
                fill=(230, 190, 70),
            )

            image_path = image_dir / f"sample_{index}.png"
            image.save(image_path)

            label_path = label_dir / f"sample_{index}.txt"

            # One foreground class using YOLO class ID 0.
            label_path.write_text(
                "0 0.5 0.5 0.5 0.5\n",
                encoding="utf-8",
            )

    def test_full_detection_pipeline(self):
        torch.manual_seed(42)
        np.random.seed(42)

        # -------------------------------------------------
        # 1. Actual dataset profiling and YOLO validation
        # -------------------------------------------------
        dataset_pipeline = VisionDatasetPipeline()

        profile = dataset_pipeline.run(
            dataset_dir=self.image_root,
            annotation_format="yolo",
            annotation_path=self.label_root,
            image_dir=self.image_root,
            class_names=["object"],
            task_type="object_detection",
            label_mapping_confirmed=True,
        )

        self.assertEqual(
            profile["summary"]["image_count"],
            4,
        )
        self.assertEqual(
            profile["summary"]["valid_image_count"],
            4,
        )
        self.assertTrue(
            profile["annotation_validation"]["is_valid"]
        )
        self.assertEqual(
            profile["annotation_validation"]["summary"]["valid_objects"],
            4,
        )
        self.assertEqual(
            profile["task_readiness"]["status"],
            "READY",
        )

        # -------------------------------------------------
        # 2. Actual YOLO DataLoader adapter
        # -------------------------------------------------
        dataset = YoloDetectionDataset(
            self.image_root,
            self.label_root,
        )

        self.assertEqual(len(dataset), 4)

        sample_image, sample_target = dataset[0]

        self.assertEqual(tuple(sample_image.shape), (3, 64, 64))
        self.assertEqual(tuple(sample_target["boxes"].shape), (1, 4))

        # Explicitly verify foreground label conversion.
        self.assertEqual(
            int(sample_target["labels"][0]),
            1,
        )

        train_loader = DataLoader(
            Subset(dataset, [0, 1]),
            batch_size=2,
            shuffle=False,
            num_workers=0,
            collate_fn=detection_collate,
        )

        evaluation_loader = DataLoader(
            Subset(dataset, [2, 3]),
            batch_size=2,
            shuffle=False,
            num_workers=0,
            collate_fn=detection_collate,
        )

        # -------------------------------------------------
        # 3. Actual Faster R-CNN factory and training
        # -------------------------------------------------
        training_pipeline = VisionTrainingPipeline(
            factory=SmallResizeFactory(),
        )

        checkpoint_path = self.root / "faster_rcnn_checkpoint.pt"

        training_result = training_pipeline.fit(
            model_id="fasterrcnn_mobilenet_v3_large_320_fpn",
            num_classes=2,
            train_loader=train_loader,
            val_loader=None,
            config=VisionTrainingConfig(
                task_type="detection",
                epochs=1,
                learning_rate=1e-4,
                device="cpu",
            ),
            checkpoint_path=checkpoint_path,
            pretrained=False,
        )

        self.assertEqual(
            training_result.task_type,
            "detection",
        )
        self.assertEqual(
            training_result.model_id,
            "fasterrcnn_mobilenet_v3_large_320_fpn",
        )
        self.assertEqual(
            training_result.epochs_completed,
            1,
        )
        self.assertEqual(len(training_result.history), 1)

        self.assertIsInstance(
            training_result.model,
            FasterRCNN,
        )

        self.assertTrue(checkpoint_path.is_file())
        self.assertGreater(checkpoint_path.stat().st_size, 0)

        # -------------------------------------------------
        # 4. Actual detection inference
        # -------------------------------------------------
        inference_pipeline = VisionInferencePipeline()

        prediction_batches = inference_pipeline.predict_loader(
            model=training_result.model,
            data_loader=evaluation_loader,
            task_type="detection",
            device="cpu",
            score_threshold=0.0,
            max_detections=10,
        )

        self.assertEqual(len(prediction_batches), 1)
        self.assertIn(
            "predictions",
            prediction_batches[0],
        )

        predicted_records = prediction_batches[0]["predictions"]

        self.assertEqual(len(predicted_records), 2)

        for prediction in predicted_records:
            self.assertIn("boxes", prediction)
            self.assertIn("labels", prediction)
            self.assertIn("scores", prediction)

            self.assertEqual(
                prediction["boxes"].ndim,
                2,
            )
            self.assertEqual(
                prediction["boxes"].shape[1],
                4,
            )
            self.assertEqual(
                prediction["labels"].ndim,
                1,
            )
            self.assertEqual(
                prediction["scores"].ndim,
                1,
            )

        # -------------------------------------------------
        # 5. Gather ground-truth targets
        # -------------------------------------------------
        ground_truth_targets = []

        for _, batch_targets in evaluation_loader:
            ground_truth_targets.extend(batch_targets)

        self.assertEqual(len(ground_truth_targets), 2)

        # -------------------------------------------------
        # 6. Actual detection evaluation
        # -------------------------------------------------
        evaluation_pipeline = VisionEvaluationPipeline()

        evaluation_result = evaluation_pipeline.evaluate(
            task_type="detection",
            y_true=ground_truth_targets,
            predictions={
                "predictions": predicted_records,
            },
            iou_threshold=0.5,
            score_threshold=0.0,
            class_ids=[1],
        )

        self.assertEqual(
            evaluation_result["task_type"],
            "detection",
        )
        self.assertEqual(
            evaluation_result["evaluator_name"],
            "object_detection",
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

        self.assertIn(
            "mean_average_precision_at_iou",
            metrics,
        )
        self.assertIn("precision_at_iou", metrics)
        self.assertIn("recall_at_iou", metrics)
        self.assertIn("f1_at_iou", metrics)

        self.assertFalse(
            metrics["coco_map_equivalent"]
        )

        # -------------------------------------------------
        # 7. JSON evaluation report
        # -------------------------------------------------
        report_path = self.root / "detection_report.json"

        saved_path = evaluation_pipeline.save_report(
            evaluation_result,
            report_path,
            metadata={
                "model_id": training_result.model_id,
                "task_type": "detection",
                "epochs_completed": training_result.epochs_completed,
                "dataset_type": "synthetic_yolo",
                "training_samples": 2,
                "evaluation_samples": 2,
                "class_mapping": {
                    "yolo_class_0": "faster_rcnn_class_1",
                },
            },
        )

        self.assertTrue(saved_path.is_file())

        with saved_path.open("r", encoding="utf-8") as handle:
            report = json.load(handle)

        self.assertEqual(
            report["evaluation"]["task_type"],
            "detection",
        )
        self.assertEqual(
            report["evaluation"]["sample_count"],
            2,
        )
        self.assertEqual(
            report["metadata"]["model_id"],
            "fasterrcnn_mobilenet_v3_large_320_fpn",
        )


if __name__ == "__main__":
    unittest.main()
