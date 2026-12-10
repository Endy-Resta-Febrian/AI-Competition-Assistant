import importlib.util
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import numpy as np
import pandas as pd

from src.video import (
    VideoTemporalClassifier,
    VideoTemporalConfig,
    load_sequence_inputs,
    load_video_temporal_classifier,
    run_video_temporal,
    save_video_temporal_artifacts,
)
from src.video import video_temporal
from src.video.video_baseline import main as baseline_main
from src.video.video_temporal import main
from tests.test_video_temporal_core import write_sequence_folder


HAS_TORCH = importlib.util.find_spec("torch") is not None


def toy_sequences(n=24, length=6, dim=4, seed=0):
    rng = np.random.RandomState(seed)
    seqs, labels = [], []
    for index in range(n):
        label = "up" if index % 2 else "down"
        trend = np.linspace(-1, 1, length) * (1 if label == "up" else -1)
        seqs.append((rng.normal(0, 0.3, (length, dim))
                     + trend[:, None]).astype(np.float32))
        labels.append(label)
    return seqs, labels


@unittest.skipUnless(HAS_TORCH, "PyTorch not installed")
class TemporalClassifierTest(unittest.TestCase):
    def test_models_learn_temporal_direction(self):
        seqs, labels = toy_sequences()
        for model in ("gru", "tcn"):
            with self.subTest(model=model):
                config = VideoTemporalConfig(model=model, epochs=25,
                                             device="cpu",
                                             holdout_fraction=0.0)
                classifier = VideoTemporalClassifier(config).fit(seqs, labels)
                accuracy = (classifier.predict(seqs)
                            == np.array(labels)).mean()
                self.assertGreaterEqual(accuracy, 0.9)
                proba = classifier.predict_proba(seqs[:3])
                np.testing.assert_allclose(proba.sum(axis=1), 1.0, rtol=1e-5)
                self.assertEqual(classifier.training_["epochs_run"], 25)
                self.assertFalse(classifier.training_["early_stopping"])
                classifier.release()

    def test_early_stopping_and_augmentation(self):
        seqs, labels = toy_sequences(n=30)
        config = VideoTemporalConfig(epochs=200, device="cpu",
                                     early_stopping_patience=3,
                                     augment_noise_std=0.1,
                                     augment_frame_dropout=0.2, seed=1)
        classifier = VideoTemporalClassifier(config).fit(seqs, labels)
        training = classifier.training_
        self.assertTrue(training["early_stopping"])
        self.assertGreater(training["holdout_clips"], 0)
        self.assertLess(training["epochs_run"], 200)
        self.assertTrue(training["augmentation"]["enabled"])
        self.assertIn("holdout_loss", classifier.history_[0])
        classifier.release()

    def test_variable_length_and_errors(self):
        seqs, labels = toy_sequences(n=8)
        seqs[0] = seqs[0][:3]
        classifier = VideoTemporalClassifier(VideoTemporalConfig(
            epochs=2, device="cpu")).fit(seqs, labels)
        self.assertEqual(classifier.max_len_, 6)
        self.assertTrue(any("Fewer than 4" in w or "fewer than" in w
                            for w in classifier.fit_warnings_))
        with self.assertRaises(ValueError):
            classifier.predict([np.zeros((6, 9), np.float32)])
        classifier.release()
        with self.assertRaises(RuntimeError):
            classifier.predict(seqs)
        with self.assertRaises(ValueError):
            VideoTemporalClassifier().fit(seqs, ["a"] * 8)
        with self.assertRaises(ValueError):
            VideoTemporalClassifier().fit(seqs, labels[:-1] + [""])

    def test_single_model_in_memory(self):
        seqs, labels = toy_sequences(n=8)
        config = VideoTemporalConfig(epochs=1, device="cpu")
        first = VideoTemporalClassifier(config).fit(seqs, labels)
        second = VideoTemporalClassifier(config).fit(seqs, labels)
        self.assertTrue(first.released)
        self.assertIs(video_temporal._ACTIVE["classifier"], second)
        second.release()
        self.assertIsNone(video_temporal._ACTIVE["classifier"])

    def test_save_load_and_init_weights(self):
        seqs, labels = toy_sequences()
        config = VideoTemporalConfig(model="tcn", epochs=5, device="cpu")
        classifier = VideoTemporalClassifier(config).fit(seqs, labels)
        expected = classifier.predict_proba(seqs)
        with tempfile.TemporaryDirectory() as tmp:
            paths = classifier.save(Path(tmp) / "model")
            meta = json.loads(Path(paths["metadata"]).read_text())
            self.assertEqual(meta["phase"], "8.5")
            with self.assertRaises(FileExistsError):
                classifier.save(Path(tmp) / "model")
            loaded = load_video_temporal_classifier(Path(tmp) / "model")
            np.testing.assert_allclose(loaded.predict_proba(seqs), expected,
                                       rtol=1e-5, atol=1e-6)
            loaded.release()
            warm = VideoTemporalClassifier(VideoTemporalConfig(
                model="tcn", epochs=1, device="cpu",
                init_weights_path=str(Path(tmp) / "model"))).fit(seqs, labels)
            self.assertGreater(warm.init_weights_["loaded_tensors"], 0)
            warm.release()


@unittest.skipUnless(HAS_TORCH, "PyTorch not installed")
class TemporalRunTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)
        self.features = write_sequence_folder(self.base / "features",
                                              n_train=24, n_valid=8)

    def tearDown(self):
        self.tmp.cleanup()

    def test_run_report_and_artifacts(self):
        config = VideoTemporalConfig(epochs=20, device="cpu",
                                     holdout_fraction=0.0)
        result = run_video_temporal(self.features, config, keep_model=True)
        report = result.report
        self.assertEqual(report["phase"], "8.5")
        self.assertEqual(report["model"], "temporal_gru")
        self.assertEqual(report["rows"], {"valid": 8, "test": 3})
        self.assertEqual(report["features"]["config_id"], "cfg1")
        self.assertFalse(report["leakage_guards"]["test_labels_used"])
        self.assertFalse(report["downloads"])
        self.assertGreaterEqual(
            report["validation"]["metrics"]["accuracy"], 0.75)
        self.assertEqual(len(result.test_predictions), 3)
        out = self.base / "out"
        paths = save_video_temporal_artifacts(result, out, save_model=True)
        for key in ("report", "history", "valid_predictions",
                    "test_predictions"):
            self.assertTrue(Path(paths[key]).is_file())
        self.assertTrue((out / "model" / "model_state.pt").is_file())
        result.classifier.release()
        with self.assertRaises(RuntimeError):
            save_video_temporal_artifacts(result, self.base / "o2",
                                          save_model=True)

    def test_test_labels_ignored(self):
        config = VideoTemporalConfig(epochs=3, device="cpu")
        first = run_video_temporal(self.features, config)
        table = pd.read_csv(self.features / "features.csv",
                            keep_default_na=False)
        table.loc[table["split"] == "test", "label"] = "up"
        table.to_csv(self.features / "features.csv", index=False)
        second = run_video_temporal(self.features, config)
        self.assertEqual(
            first.test_predictions["prediction"].tolist(),
            second.test_predictions["prediction"].tolist())
        self.assertTrue(any("blanked" in w
                            for w in second.report["warnings"]))

    def test_cli_with_baseline(self):
        with redirect_stdout(io.StringIO()):
            self.assertEqual(baseline_main([
                str(self.features), "--output", str(self.base / "bl"),
                "--models", "logistic_regression"]), 0)
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            code = main([str(self.features), "--output",
                         str(self.base / "cli"), "--model", "tcn",
                         "--epochs", "5", "--device", "cpu",
                         "--baseline", str(self.base / "bl")])
        self.assertEqual(code, 0)
        self.assertIn("Compared with Phase 8.4", buffer.getvalue())
        comparison = json.loads((self.base / "cli" /
                                 "comparison_with_baseline.json").read_text())
        self.assertTrue(comparison["comparable"], comparison["warnings"])
        self.assertEqual(comparison["baseline_model"], "logistic_regression")
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            busy = main([str(self.features), "--output",
                         str(self.base / "cli"), "--device", "cpu"])
        self.assertEqual(busy, 2)

    def test_embeddings_are_used(self):
        folder = write_sequence_folder(self.base / "emb", emb_dim=3)
        data = load_sequence_inputs(folder)
        result = run_video_temporal(data, VideoTemporalConfig(
            epochs=2, device="cpu"))
        self.assertEqual(result.report["input"]["input_dim"], 8)
        self.assertIn("embeddings", result.report["input"]["representation"])


if __name__ == "__main__":
    unittest.main()
