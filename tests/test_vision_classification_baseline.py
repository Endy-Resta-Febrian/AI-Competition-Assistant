"""Classification baseline, best-epoch restore and the pretrained policy."""
import contextlib
import csv
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch
from PIL import Image

from src.vision import classification_baseline as cb
from src.vision.model_factory import VisionModelFactory
from src.vision.training_pipeline import VisionTrainingConfig, VisionTrainingPipeline

COLORS = {"Aman": (60, 160, 60), "Rusak": (170, 60, 60), "Lainnya": (60, 60, 170)}


def write_dataset(root, train=(44, 12, 6), valid=(18, 5, 3), test=2):
    """Imbalanced colour classes (about 70% Aman) with noise."""
    rng = np.random.default_rng(0)
    rows = []
    for split, sizes in (("train", train), ("validation", valid)):
        for (label, color), n in zip(COLORS.items(), sizes):
            for i in range(n):
                name = f"{split}_{label}_{i}.png"
                pixels = rng.normal(color, 25, (40, 50, 3)).clip(0, 255).astype(np.uint8)
                Image.fromarray(pixels).save(root / name)
                rows.append({"filename": name, "label": label, "split": split, "group_id": name})
    rows += [{"filename": f"missing{i}.png", "label": "Aman", "split": "test", "group_id": f"t{i}"}
             for i in range(test)]
    return write_manifest(root / "split.csv", rows), rows


def write_manifest(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, rows[0])
        writer.writeheader()
        writer.writerows(rows)
    return path


class BaselineTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def run_quiet(self, *args, **kwargs):
        with contextlib.redirect_stdout(io.StringIO()):
            return cb.run_classification_baseline(*args, **kwargs)

    def test_beats_the_majority_class(self):
        manifest, _ = write_dataset(self.root)
        out = self.root / "run"
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            report = cb.run_classification_baseline(manifest, out, cb.ClassificationBaselineConfig(
                model_id="resnet18", epochs=5, batch_size=16, image_size=32,
                num_workers=0, device="cpu"), image_root=self.root)
        # Epoch lines show the score itself, not the minimized 1 - score.
        lines = [x for x in printed.getvalue().splitlines() if x.startswith("Epoch ")]
        shown = [float(x.rsplit("validation macro_f1=", 1)[1]) for x in lines]
        np.testing.assert_allclose(
            shown, [h["validation_metric"] for h in report["history"]], atol=1e-4)
        self.assertEqual(max(shown), shown[report["best_epoch"] - 1])
        self.assertEqual(report["majority_class"], "Aman")
        self.assertTrue(report["beats_majority"]["macro_f1"], report["model"])
        self.assertTrue(report["beats_majority"]["accuracy"], report["model"])
        self.assertEqual(report["other_images_not_opened"], 2)
        for name in ("model_best.pt", "report.json", "summary.txt", "validation_predictions.csv"):
            self.assertTrue((out / name).is_file(), name)
        best = report["history"][report["best_epoch"] - 1]["validation_metric"]
        self.assertAlmostEqual(best, report["model"]["macro_f1"])
        json.loads((out / "report.json").read_text(encoding="utf-8"))
        with self.assertRaises(FileExistsError):
            self.run_quiet(manifest, out)

    def test_reviewed_labels_change_train_only(self):
        manifest, _ = write_dataset(self.root)
        labels = self.root / "final.csv"
        write_manifest(labels, [
            {"image": "sub\\train_Aman_0.png", "label": "Rusak"},
            {"image": "train_Aman_1.png", "label": "Aman"},
            {"image": "validation_Aman_0.png", "label": "Rusak"},
        ])
        train, valid, _ = cb.load_manifest(manifest, self.root)
        changed, info = cb.apply_train_labels(train, valid, labels)
        self.assertEqual(info["changes"], {"Aman -> Rusak": 1})
        self.assertEqual(info["train_images_matched"], 2)
        self.assertEqual(info["validation_changes_ignored"], 1)
        self.assertEqual(sum(a != b for a, b in zip(train, changed)), 1)
        write_manifest(labels, [{"image": "train_Aman_0.png", "label": "rusak"}])
        with self.assertRaisesRegex(ValueError, "Unknown labels"):
            cb.apply_train_labels(train, valid, labels)
        write_manifest(labels, [{"image": "other.png", "label": "Rusak"}])
        with self.assertRaisesRegex(ValueError, "No image"):
            cb.apply_train_labels(train, valid, labels)

    def test_training_uses_and_reports_reviewed_labels(self):
        manifest, _ = write_dataset(self.root)
        labels = self.root / "final.csv"
        write_manifest(labels, [{"image": "train_Aman_0.png", "label": "Rusak"}])
        report = self.run_quiet(manifest, self.root / "run", cb.ClassificationBaselineConfig(
            model_id="resnet18", epochs=1, batch_size=16, image_size=32,
            num_workers=0, device="cpu"), image_root=self.root, train_labels=labels)
        self.assertEqual(report["train_class_counts"]["Aman"], 43)
        self.assertEqual(report["train_class_counts"]["Rusak"], 13)
        self.assertIn("Aman -> Rusak: 1", cb.summary_text(report))

    def test_a_group_on_both_sides_is_refused(self):
        manifest, rows = write_dataset(self.root, (2, 2, 2), (1, 1, 1))
        rows[-3]["group_id"] = rows[0]["group_id"]
        write_manifest(manifest, rows)
        with self.assertRaisesRegex(ValueError, "group_id"):
            cb.load_manifest(manifest, self.root)

    def test_scores_and_weights(self):
        s = cb.scores([0, 0, 0, 1], [0, 0, 0, 0], ["a", "b"])
        self.assertEqual(s["accuracy"], 0.75)
        self.assertAlmostEqual(s["macro_f1"], (6 / 7) / 2)
        rows = [{"label": "a", "group_id": "g"}] * 2 + [{"label": "a", "group_id": "h"},
                                                       {"label": "b", "group_id": "i"}]
        weights, share = cb.sample_weights(rows, ["a", "b"], 1.0)
        self.assertEqual(share, {"a": 0.5, "b": 0.5})
        self.assertEqual(weights, [0.125, 0.125, 0.25, 0.5])


class TrainingTest(unittest.TestCase):
    def fit(self, values, **options):
        class Factory:
            def create(self, **kwargs):
                torch.manual_seed(0)
                return torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(12, 2))
        seen = []

        def validate(model, loader, device):
            seen.append(model[1].weight.detach().clone())
            return values[len(seen) - 1]

        loader = [(torch.rand(4, 3, 2, 2), torch.tensor([0, 1, 0, 1]))]
        with contextlib.redirect_stdout(io.StringIO()):
            result = VisionTrainingPipeline(Factory()).fit(
                "x", 2, loader, loader, VisionTrainingConfig(
                    "classification", epochs=3, learning_rate=0.1, device="cpu", **options),
                validation_fn=validate)
        return result, seen

    def test_the_best_epoch_is_returned(self):
        result, seen = self.fit([0.5, 0.1, 0.9])
        self.assertEqual(result.best_epoch, 2)
        self.assertTrue(torch.equal(result.model[1].weight, seen[1]))
        result, seen = self.fit([0.5, 0.1, 0.9], restore_best=False)
        self.assertTrue(torch.equal(result.model[1].weight, seen[2]))

    def test_cosine_schedule_with_warmup(self):
        result, _ = self.fit([1, 1, 1], lr_schedule="cosine", warmup_epochs=1)
        rates = [h["learning_rate"] for h in result.history]
        self.assertAlmostEqual(rates[0], 0.05)
        self.assertAlmostEqual(rates[1], 0.1)
        self.assertLess(rates[2], 0.1)


class PretrainedPolicyTest(unittest.TestCase):
    def test_needs_an_explicit_allowed(self):
        for policy in ("unknown", "forbidden"):
            with self.assertRaises(ValueError):
                VisionModelFactory(pretrained_policy=policy).create(
                    "resnet18", 3, "cpu", pretrained=True)
        with self.assertRaises(ValueError):
            VisionModelFactory(pretrained_policy="allowed").create(
                "tiny_unet", 3, "cpu", pretrained=True)

    def test_loads_the_weights_and_replaces_the_head(self):
        from torchvision import models
        for name, enum in (("resnet18", models.ResNet18_Weights),
                           ("mobilenet_v3_small", models.MobileNet_V3_Small_Weights)):
            source = getattr(models, name)(weights=None)
            with mock.patch.object(enum, "get_state_dict", return_value=source.state_dict()) as load:
                model = VisionModelFactory(pretrained_policy="allowed").create(
                    name, 3, "cpu", pretrained=True)
            load.assert_called_once()
            self.assertEqual(model(torch.rand(2, 3, 64, 64)).shape, (2, 3))
            first = next(iter(source.state_dict()))
            self.assertTrue(torch.equal(model.state_dict()[first], source.state_dict()[first]))


if __name__ == "__main__":
    unittest.main()
