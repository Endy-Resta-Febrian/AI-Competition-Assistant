"""Phase 9.5 tests that do NOT need PyTorch (config, inputs, masks)."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

from src.multimodal import (
    MultimodalFusionConfig,
    MultimodalNeuralDependencyError,
    MultimodalNeuralError,
    NeuralFusionConfig,
    apply_modality_dropout,
    build_modality_inputs,
    compare_with_fusion_baseline,
    grouped_holdout,
    load_fusion_baseline,
    masked_softmax,
    run_multimodal_fusion,
    run_neural_fusion,
)
from src.multimodal import multimodal_neural as mmn
from tests.test_multimodal_fusion import write_feature_folder


def missing_torch():
    raise MultimodalNeuralDependencyError("no torch")


def read_folder(folder):
    table = pd.read_csv(folder / "features.csv")
    manifest = json.loads((folder / "feature_manifest.json").read_text())
    return table, manifest


class ConfigTest(unittest.TestCase):
    def test_defaults_roundtrip_and_validation(self):
        config = NeuralFusionConfig()
        self.assertEqual(config.fusions, ("concat", "gated", "attention"))
        data = config.to_dict()
        json.dumps(data)
        self.assertEqual(NeuralFusionConfig.from_dict(data), config)
        self.assertEqual(NeuralFusionConfig(device=" CUDA:0 ").device,
                         "cuda:0")
        bad = [
            {"fusions": ()},
            {"fusions": ("concat", "concat")},
            {"fusions": ("transformer",)},
            {"device": "tpu"},
            {"hidden_dim": 2},
            {"embed_dim": 30, "attention_heads": 4},
            {"encoder_layers": 0},
            {"dropout": 1.0},
            {"modality_dropout": 0.95},
            {"learning_rate": 0},
            {"holdout_fraction": 0.5},
            {"monitor": "accuracy"},
            {"class_weight": "auto"},
            {"use_amp": 1},
            {"seed": -1},
            {"num_threads": 0},
            {"epochs": True},
        ]
        for kwargs in bad:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(MultimodalNeuralError):
                    NeuralFusionConfig(**kwargs)

    def test_torch_lookup_is_lazy(self):
        with mock.patch.object(mmn, "_import_torch", missing_torch):
            self.assertFalse(mmn.torch_available())


class InputsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)
        self.folder = write_feature_folder(self.base / "f")
        self.table, self.manifest = read_folder(self.folder)
        self.train = (self.table["split"] == "train").to_numpy()

    def tearDown(self):
        self.tmp.cleanup()

    def test_train_only_standardisation_and_missing_rows(self):
        inputs = build_modality_inputs(self.table, self.manifest, self.train)
        self.assertEqual(inputs.modalities,
                         ["text", "image", "audio", "tabular"])
        self.assertEqual(inputs.input_dims, [5, 5, 5, 3])
        self.assertEqual(inputs.presence.shape, (90, 4))
        self.assertEqual(inputs.presence[80].tolist(), [0, 0, 0, 1])
        self.assertFalse(inputs.blocks["text"][5].any())
        text = inputs.blocks["text"]
        present = self.train & (inputs.presence[:, 0] > 0.5)
        np.testing.assert_allclose(text[present][:, :3].mean(axis=0), 0,
                                   atol=1e-5)
        np.testing.assert_allclose(text[present][:, :3].std(axis=0), 1,
                                   atol=1e-4)
        self.assertEqual(inputs.normalizer["modalities"]["text"]
                         ["train_rows_present"], 59)
        for block in inputs.blocks.values():
            self.assertEqual(block.dtype, np.float32)
            self.assertTrue(np.isfinite(block).all())

        changed = self.table.copy()
        rows = changed["split"] != "train"
        changed.loc[rows, "text__caption__tfidf_0000"] = 1e6
        changed.loc[3, "audio__clip__mfcc_00_mean"] = np.nan
        again = build_modality_inputs(changed, self.manifest, self.train)
        self.assertEqual(
            again.normalizer["modalities"]["text"],
            inputs.normalizer["modalities"]["text"])
        self.assertEqual(again.blocks["audio"][3, 0], 0.0)

        reused = build_modality_inputs(self.table, self.manifest,
                                       self.train, normalizer=inputs.normalizer)
        np.testing.assert_array_equal(reused.blocks["image"],
                                      inputs.blocks["image"])
        no_masks = build_modality_inputs(self.table, self.manifest,
                                         self.train, include_masks=False)
        self.assertEqual(no_masks.input_dims, [3, 3, 4, 1])
        with self.assertRaises(MultimodalNeuralError):
            build_modality_inputs(self.table, self.manifest, self.train,
                                  include_masks=False,
                                  normalizer=inputs.normalizer)

    def test_subset_and_with_missing(self):
        inputs = build_modality_inputs(self.table, self.manifest, self.train)
        sub = inputs.subset([0, 1, 2])
        self.assertEqual(sub.presence.shape, (3, 4))
        self.assertEqual(sub.blocks["audio"].shape, (3, 5))
        blank = inputs.with_missing("text")
        self.assertFalse(blank.presence[:, 0].any())
        self.assertFalse(blank.blocks["text"].any())
        self.assertTrue(inputs.presence[:, 0].any())


class MaskLogicTest(unittest.TestCase):
    def test_modality_dropout(self):
        rng = np.random.default_rng(0)
        presence = np.ones((2000, 4), dtype=np.float32)
        presence[:500, 1] = 0
        presence[500:510] = 0
        np.testing.assert_array_equal(
            apply_modality_dropout(presence, 0.0, rng), presence)
        dropped = apply_modality_dropout(presence, 0.5, rng)
        self.assertFalse((dropped > presence).any())
        had = presence.sum(axis=1) > 0
        self.assertTrue((dropped[had].sum(axis=1) >= 1).all())
        self.assertFalse(dropped[500:510].any())
        rate = 1 - dropped[510:].sum() / presence[510:].sum()
        self.assertGreater(rate, 0.35)
        self.assertLess(rate, 0.55)
        single = np.array([[0, 1, 0]], dtype=np.float32)
        for _ in range(20):
            np.testing.assert_array_equal(
                apply_modality_dropout(single, 0.9, rng), single)

    def test_masked_softmax(self):
        scores = np.array([[1.0, 5.0, 2.0], [0.0, 0.0, 0.0], [3.0, 1.0, 9.0]])
        mask = np.array([[1, 0, 1], [0, 0, 0], [0, 0, 1]])
        weights = masked_softmax(scores, mask)
        np.testing.assert_allclose(weights.sum(axis=1), 1.0)
        self.assertEqual(weights[0, 1], 0.0)
        self.assertAlmostEqual(weights[0, 2], np.exp(2) / (np.exp(1) + np.exp(2)))
        np.testing.assert_allclose(weights[1], [1 / 3] * 3)
        np.testing.assert_allclose(weights[2], [0, 0, 1])

    def test_grouped_holdout(self):
        labels = np.array(["a", "b", "c"] * 20)
        groups = np.repeat(np.arange(30), 2)
        fit, hold, stratified = grouped_holdout(labels, groups, 0.2, 1)
        self.assertTrue(stratified)
        self.assertEqual(len(fit) + len(hold), 60)
        self.assertFalse(set(groups[fit]) & set(groups[hold]))
        self.assertEqual(set(labels[hold]), {"a", "b", "c"})
        fit, hold, _ = grouped_holdout(labels, groups, 0.0, 1)
        self.assertEqual(len(hold), 0)
        self.assertEqual(len(fit), 60)


class RunWithoutTorchTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)
        self.folder = write_feature_folder(self.base / "f")

    def tearDown(self):
        self.tmp.cleanup()

    def test_dependency_error_before_any_output(self):
        with mock.patch.object(mmn, "_import_torch", missing_torch):
            with self.assertRaises(MultimodalNeuralDependencyError):
                run_neural_fusion(self.folder, self.base / "out")
            self.assertFalse((self.base / "out").exists())
            stderr = io.StringIO()
            with redirect_stderr(stderr):
                code = mmn.main([str(self.folder), "--output",
                                 str(self.base / "cli")])
            self.assertEqual(code, 2)
            self.assertIn("no torch", stderr.getvalue())
            self.assertFalse((self.base / "cli").exists())

    def test_input_checks_come_first(self):
        with mock.patch.object(mmn, "_import_torch", missing_torch):
            with self.assertRaises(MultimodalNeuralError):
                run_neural_fusion(self.folder, self.folder / "inside")
            with self.assertRaises(MultimodalNeuralError):
                run_neural_fusion(self.base / "nope", self.base / "o")
            with self.assertRaises(MultimodalNeuralError):
                run_neural_fusion(self.folder, self.base / "o",
                                  primary_metric="auc")
            with self.assertRaises(TypeError):
                run_neural_fusion(self.folder, self.base / "o", {})
            with self.assertRaises(FileNotFoundError):
                run_neural_fusion(self.folder, self.base / "o",
                                  baseline_dir=self.base / "missing")

            def no_valid(frame, manifest):
                frame.loc[frame["split"] == "valid", "split"] = "train"
                return frame, manifest

            folder = write_feature_folder(self.base / "nv", edit=no_valid)
            with self.assertRaises(MultimodalNeuralError):
                run_neural_fusion(folder, self.base / "o")

    def test_compare_with_phase_9_4(self):
        run_multimodal_fusion(self.folder, self.base / "b94",
                              MultimodalFusionConfig(
                                  models=("logistic_regression",),
                                  oof_folds=3, ablation=False))
        report, results = load_fusion_baseline(self.base / "b94")
        neural = pd.DataFrame([
            {"experiment": "neural:concat", "kind": "neural",
             "macro_f1": 0.5},
            {"experiment": "neural:gated", "kind": "neural",
             "macro_f1": 0.9}])
        table, summary = compare_with_fusion_baseline(
            neural, report, results, "macro_f1")
        self.assertEqual(set(table["phase"]), {"9.4", "9.5"})
        self.assertNotIn("missing:text", set(table["experiment"]))
        self.assertTrue(table["macro_f1"].is_monotonic_decreasing)
        self.assertEqual(summary["best_neural"], 0.9)
        best = results[results["kind"] != "missing_robustness"][
            "macro_f1"].max()
        self.assertAlmostEqual(summary["neural_minus_classical"], 0.9 - best)
        with self.assertRaises(MultimodalNeuralError):
            compare_with_fusion_baseline(neural, report, results, "accuracy")


if __name__ == "__main__":
    unittest.main()
