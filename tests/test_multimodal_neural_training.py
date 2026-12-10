"""Phase 9.5 tests that need PyTorch (skipped cleanly without it)."""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.multimodal import (
    MultimodalFusionConfig,
    NeuralFusionClassifier,
    NeuralFusionConfig,
    build_modality_inputs,
    load_neural_fusion_classifier,
    run_multimodal_fusion,
    run_neural_fusion,
)
from tests.test_multimodal_fusion import write_feature_folder

HAS_TORCH = importlib.util.find_spec("torch") is not None

FAST = {"epochs": 40, "batch_size": 16, "hidden_dim": 32, "embed_dim": 16,
        "device": "cpu", "num_threads": 1, "early_stopping_patience": 8}


@unittest.skipUnless(HAS_TORCH, "PyTorch not installed")
class NeuralFusionTrainingTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)
        self.folder = write_feature_folder(self.base / "features")
        self.table = pd.read_csv(self.folder / "features.csv")
        self.manifest = json.loads(
            (self.folder / "feature_manifest.json").read_text())
        self.train = (self.table["split"] == "train").to_numpy()

    def tearDown(self):
        self.tmp.cleanup()

    def inputs(self):
        return build_modality_inputs(self.table, self.manifest, self.train)

    def test_each_fusion_learns_and_handles_missing_rows(self):
        inputs = self.inputs()
        train_rows = np.flatnonzero(self.train)
        labels = self.table.loc[self.train, "label"].tolist()
        valid_rows = np.flatnonzero((self.table["split"] == "valid")
                                    .to_numpy())
        y_valid = self.table.loc[valid_rows, "label"].to_numpy()
        for fusion in ("concat", "gated", "attention"):
            with self.subTest(fusion=fusion):
                model = NeuralFusionClassifier(
                    fusion, NeuralFusionConfig(**FAST))
                model.fit(inputs.subset(train_rows), labels)
                probs = model.predict_proba(inputs.subset(valid_rows))
                self.assertEqual(probs.shape, (len(valid_rows), 3))
                np.testing.assert_allclose(probs.sum(axis=1), 1.0,
                                           atol=1e-5)
                accuracy = (np.array(model.classes_)[probs.argmax(1)]
                            == y_valid).mean()
                self.assertGreater(accuracy, 0.6)
                empty = inputs.subset(valid_rows)
                for modality in empty.modalities:
                    empty = empty.with_missing(modality)
                probs = model.predict_proba(empty)
                self.assertTrue(np.isfinite(probs).all())
                self.assertEqual(model.training_["fit_rows"]
                                 + model.training_["holdout_rows"], 60)
                model.release()

    def test_save_load_and_determinism(self):
        inputs = self.inputs()
        train_rows = np.flatnonzero(self.train)
        labels = self.table.loc[self.train, "label"].tolist()
        config = NeuralFusionConfig(**FAST)
        first = NeuralFusionClassifier("attention", config).fit(
            inputs.subset(train_rows), labels)
        second = NeuralFusionClassifier("attention", config).fit(
            inputs.subset(train_rows), labels)
        np.testing.assert_allclose(first.predict_proba(inputs),
                                   second.predict_proba(inputs), atol=1e-5)
        folder = first.save(self.base / "model", inputs.normalizer)
        loaded, normalizer = load_neural_fusion_classifier(folder)
        np.testing.assert_allclose(loaded.predict_proba(inputs),
                                   first.predict_proba(inputs), atol=1e-5)
        self.assertEqual(normalizer["fitted_on"], "train")

    def test_end_to_end_with_baseline_and_leakage_check(self):
        run_multimodal_fusion(self.folder, self.base / "b94",
                              MultimodalFusionConfig(
                                  models=("logistic_regression",),
                                  oof_folds=3, ablation=False))
        config = NeuralFusionConfig(**FAST)
        result = run_neural_fusion(self.folder, self.base / "n95", config,
                                   baseline_dir=self.base / "b94")
        names = set(result.results["experiment"])
        self.assertTrue({"majority", "neural:concat", "neural:gated",
                         "neural:attention", "missing:text:concat"} <= names)
        self.assertEqual(result.report["selected_on"], "valid")
        self.assertEqual(result.report["fitted_on"], "train")
        self.assertIsNotNone(result.report["baseline_comparison"])
        self.assertTrue(Path(result.paths["comparison_csv"]).is_file())
        self.assertEqual(len(result.test_predictions), 12)
        for fusion in ("concat", "gated", "attention"):
            self.assertTrue((self.base / "n95" / "models" / fusion /
                             "neural_fusion_weights.pt").is_file())

        def shuffle(frame, manifest):
            valid = frame["split"] == "valid"
            frame.loc[valid, "label"] = frame.loc[valid, "label"].iloc[::-1]
            return frame, manifest

        other = write_feature_folder(self.base / "f2", edit=shuffle)
        again = run_neural_fusion(other, self.base / "n95b",
                                  NeuralFusionConfig(**{**FAST,
                                                        "fusions": ("gated",)}))
        gated = run_neural_fusion(self.folder, self.base / "n95c",
                                  NeuralFusionConfig(**{**FAST,
                                                        "fusions": ("gated",)}))
        prob_cols = [c for c in gated.test_predictions.columns
                     if c.startswith("prob_")]
        np.testing.assert_allclose(
            again.test_predictions[prob_cols].to_numpy(),
            gated.test_predictions[prob_cols].to_numpy(), atol=1e-5)


if __name__ == "__main__":
    unittest.main()
