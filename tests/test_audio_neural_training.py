"""Phase 7.5 - training, inference and end-to-end tests (need PyTorch).

Skipped when torch is not installed; the CUDA test is skipped without a
GPU. Inputs are synthetic tones / synthetic spectrograms, so these tests
check behaviour and leakage guards, not real-world accuracy.
"""

import contextlib
import io
import json
import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np

from src.audio import audio_neural
from src.audio.audio_baseline import load_feature_table, run_audio_baselines, save_audio_baseline_artifacts
from src.audio.audio_features import AudioFeatureConfig, extract_audio_features
from src.audio.audio_neural import (
    AudioNeuralClassifier,
    AudioNeuralConfig,
    compare_with_audio_baseline,
    estimate_cnn_parameters,
    load_audio_baseline_report,
    load_audio_neural_classifier,
    load_log_mel_inputs,
    run_audio_neural,
    save_audio_neural_artifacts,
    torch_available,
)
from src.audio.audio_preprocessor import AudioPreprocessingConfig, prepare_audio_dataset

TORCH = torch_available()
CUDA = False
if TORCH:
    import torch

    CUDA = bool(torch.cuda.is_available())


def write_tone(path, frequency, seed, duration=0.4, sample_rate=8000):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    t = np.arange(int(duration * sample_rate)) / sample_rate
    signal = 0.3 * np.sin(2 * np.pi * frequency * t) + 0.03 * rng.standard_normal(t.size)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes((np.clip(signal, -1, 1) * 32767).astype("<i2").tobytes())


def synthetic_specs(n_per_class=6, n_mels=8, frames=12, seed=0):
    """Class 'a' energy in low bands, class 'b' in high bands."""
    rng = np.random.default_rng(seed)
    specs, labels = [], []
    for label, band in (("a", slice(0, 3)), ("b", slice(5, 8))):
        for _ in range(n_per_class):
            spec = rng.normal(-60.0, 2.0, (n_mels, frames)).astype(np.float32)
            spec[band] += 40.0
            specs.append(spec)
            labels.append(label)
    return specs, labels


FAST = dict(device="cpu", epochs=6, batch_size=4, channels=(4, 8), seed=3)


@unittest.skipUnless(TORCH, "PyTorch is not installed")
class AudioNeuralClassifierTest(unittest.TestCase):
    def tearDown(self):
        active = audio_neural._ACTIVE["classifier"]
        if active is not None:
            active.release()

    def test_fit_predict_and_parameter_estimate(self):
        specs, labels = synthetic_specs()
        classifier = AudioNeuralClassifier(AudioNeuralConfig(**dict(FAST, epochs=15)))
        classifier.fit(specs, labels)
        proba = classifier.predict_proba(specs)
        self.assertEqual(proba.shape, (12, 2))
        np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-5)
        self.assertEqual(list(classifier.classes_), ["a", "b"])
        self.assertGreaterEqual((classifier.predict(specs) == np.array(labels)).mean(), 0.9)
        counted = sum(p.numel() for p in classifier.model_.parameters())
        self.assertEqual(counted, estimate_cnn_parameters(classifier.config, 2))
        self.assertEqual(classifier.resources_["parameters"], counted)
        self.assertEqual(classifier.resources_["device"], "cpu")

    def test_same_seed_is_deterministic(self):
        specs, labels = synthetic_specs()
        first = AudioNeuralClassifier(AudioNeuralConfig(**FAST)).fit(specs, labels)
        proba_first = first.predict_proba(specs)
        history_first = [h["train_loss"] for h in first.history_]
        second = AudioNeuralClassifier(AudioNeuralConfig(**FAST)).fit(specs, labels)
        np.testing.assert_allclose(second.predict_proba(specs), proba_first, atol=1e-5)
        np.testing.assert_allclose([h["train_loss"] for h in second.history_], history_first,
                                   atol=1e-5)

    def test_early_stopping_uses_train_holdout_grouped_by_file(self):
        specs, labels = synthetic_specs(n_per_class=8)
        keys = [f"f{i // 2}" for i in range(len(specs))]  # two segments per file
        config = AudioNeuralConfig(**dict(FAST, epochs=40), early_stopping_patience=2,
                                   holdout_fraction=0.25, learning_rate=0.05)
        classifier = AudioNeuralClassifier(config).fit(specs, labels, file_keys=keys)
        training = classifier.training_
        self.assertTrue(training["early_stopping"])
        self.assertEqual(training["holdout_segments"] % 2, 0)  # whole files only
        self.assertEqual(training["holdout_files"] * 2, training["holdout_segments"])
        self.assertEqual(training["fit_segments"] + training["holdout_segments"], len(specs))
        self.assertLessEqual(training["best_epoch"], training["epochs_run"])
        if training["stopped_early"]:
            self.assertLess(training["epochs_run"], 40)
        self.assertIn("holdout_loss", classifier.history_[0])

    def test_no_holdout_runs_all_epochs(self):
        specs, labels = synthetic_specs()
        classifier = AudioNeuralClassifier(AudioNeuralConfig(**FAST, holdout_fraction=0.0))
        classifier.fit(specs, labels)
        self.assertEqual(classifier.training_["epochs_run"], FAST["epochs"])
        self.assertFalse(classifier.training_["early_stopping"])
        self.assertNotIn("holdout_loss", classifier.history_[0])

    def test_augmentation_only_changes_training_batches(self):
        specs, labels = synthetic_specs()
        config = AudioNeuralConfig(**FAST, augment_time_shift=0.25, augment_noise_std=0.5)
        classifier = AudioNeuralClassifier(config).fit(specs, labels)
        self.assertTrue(classifier.training_["augmentation"]["enabled"])
        # inference is deterministic: no augmentation at predict time
        np.testing.assert_array_equal(classifier.predict_proba(specs),
                                      classifier.predict_proba(specs))
        batch = np.zeros((2, 3, 8), dtype=np.float32)
        batch[:, :, 0] = 1.0
        shifted = classifier._augment(batch.copy(), np.random.default_rng(0))
        self.assertEqual(shifted.shape, batch.shape)
        self.assertFalse(np.array_equal(shifted, batch))

    def test_normalisation_and_cropping(self):
        specs, labels = synthetic_specs(frames=10)
        specs[0] = np.concatenate([specs[0], specs[0]], axis=1)  # 20 frames
        config = AudioNeuralConfig(**FAST, max_frames=10)
        classifier = AudioNeuralClassifier(config).fit(specs, labels)
        self.assertEqual(classifier.max_frames_, 10)
        self.assertTrue(any("cropped" in w for w in classifier.fit_warnings_))
        self.assertEqual(classifier.band_mean_.shape, (8,))
        self.assertTrue(np.all(classifier.band_std_ > 0))
        short = [specs[1][:, :4]]
        prepared = classifier._prepare(short)
        self.assertEqual(prepared.shape, (1, 8, 10))
        self.assertTrue(np.all(prepared[0, :, 4:] == 0.0))

    def test_invalid_fit_inputs(self):
        specs, labels = synthetic_specs()
        classifier = AudioNeuralClassifier(AudioNeuralConfig(**FAST))
        with self.assertRaises(ValueError):
            classifier.fit(specs, ["a"] * len(specs))
        with self.assertRaises(ValueError):
            classifier.fit(specs, labels[:-1])
        with self.assertRaises(ValueError):
            classifier.fit(specs, labels[:-1] + [""])
        with self.assertRaises(ValueError):
            classifier.fit([np.zeros(5)] * 4, ["a", "b", "a", "b"])
        with self.assertRaises(RuntimeError):
            classifier.predict(specs)

    def test_one_model_in_memory_and_release(self):
        specs, labels = synthetic_specs()
        first = AudioNeuralClassifier(AudioNeuralConfig(**FAST)).fit(specs, labels)
        second = AudioNeuralClassifier(AudioNeuralConfig(**FAST)).fit(specs, labels)
        self.assertTrue(first.released)
        self.assertIsNone(first.model_)
        self.assertTrue(any("released" in w for w in second.fit_warnings_))
        with self.assertRaises(RuntimeError):
            first.predict(specs)
        second.release()
        self.assertIsNone(audio_neural._ACTIVE["classifier"])
        with self.assertRaises(RuntimeError):
            second.fit(specs, labels)

    def test_save_load_and_local_init_weights(self):
        specs, labels = synthetic_specs()
        classifier = AudioNeuralClassifier(AudioNeuralConfig(**FAST)).fit(specs, labels)
        expected = classifier.predict_proba(specs)
        with tempfile.TemporaryDirectory() as tmp:
            paths = classifier.save(Path(tmp) / "model")
            self.assertTrue(Path(paths["weights"]).is_file())
            with self.assertRaises(FileExistsError):
                classifier.save(Path(tmp) / "model")
            loaded = load_audio_neural_classifier(Path(tmp) / "model")
            self.assertTrue(classifier.released)  # one model in memory
            np.testing.assert_allclose(loaded.predict_proba(specs), expected, atol=1e-5)
            loaded.release()
            config = AudioNeuralConfig(**dict(FAST, epochs=1),
                                       init_weights_path=str(Path(tmp) / "model"))
            warm = AudioNeuralClassifier(config).fit(specs, labels)
            self.assertGreater(warm.init_weights_["loaded_tensors"], 0)
            self.assertEqual(warm.init_weights_["skipped_tensors"], [])
            three = labels[:-2] + ["c", "c"]
            warm3 = AudioNeuralClassifier(config).fit(specs, three)
            self.assertIn("classifier.weight", warm3.init_weights_["skipped_tensors"])
            missing = AudioNeuralConfig(**FAST, init_weights_path=str(Path(tmp) / "none.pt"))
            with self.assertRaises(FileNotFoundError):
                AudioNeuralClassifier(missing).fit(specs, labels)

    def test_cuda_request_without_gpu_fails_clearly(self):
        if CUDA:
            self.skipTest("CUDA is available on this machine")
        specs, labels = synthetic_specs()
        with self.assertRaises(RuntimeError):
            AudioNeuralClassifier(AudioNeuralConfig(**dict(FAST, device="cuda"))).fit(specs, labels)

    @unittest.skipUnless(CUDA, "CUDA is not available")
    def test_cuda_training_reports_memory(self):
        specs, labels = synthetic_specs()
        classifier = AudioNeuralClassifier(AudioNeuralConfig(**dict(FAST, device="cuda")))
        classifier.fit(specs, labels)
        self.assertTrue(classifier.resources_["device"].startswith("cuda"))
        self.assertIsNotNone(classifier.resources_["free_cuda_memory_mb"])
        self.assertIn("peak_cuda_memory_mb", classifier.resources_)
        classifier.release()


CLASSES = {"low": 250.0, "mid": 1000.0, "high": 3000.0}


@unittest.skipUnless(TORCH, "PyTorch is not installed")
class AudioNeuralEndToEndTest(unittest.TestCase):
    """Synthetic WAV -> 7.2 -> 7.3 -> 7.4 baseline and 7.5 CNN on the same split."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        base = Path(cls.tmp.name)
        cls.base = base
        seed = 0
        for label, frequency in CLASSES.items():
            for index in range(8):
                seed += 1
                write_tone(base / "data" / "train" / label / f"{label}_{index}.wav",
                           frequency * (1 + 0.03 * index), seed)
            for index in range(3):
                seed += 1
                write_tone(base / "data" / "valid" / label / f"{label}_v{index}.wav",
                           frequency * (1.01 + 0.04 * index), seed)
        for index, frequency in enumerate(CLASSES.values()):
            write_tone(base / "data" / "test" / f"t{index}.wav", frequency * 1.02, 100 + index)
        prepare_audio_dataset(base / "data", base / "prepared",
                              config=AudioPreprocessingConfig(target_sample_rate=8000,
                                                              target_duration_seconds=0.4),
                              seed=1)
        extract_audio_features(base / "prepared", base / "features",
                               config=AudioFeatureConfig(n_fft=256, hop_length=128,
                                                         n_mels=24, n_mfcc=10))
        table, names, state = load_feature_table(base / "features")
        results, comparison = run_audio_baselines(
            table, names, models=("logistic_regression",), feature_state=state)
        save_audio_baseline_artifacts(results, comparison, base / "baseline")
        cls.data = load_log_mel_inputs(base / "features")
        cls.config = AudioNeuralConfig(device="cpu", epochs=30, batch_size=8, seed=1,
                                       augment_time_shift=0.1, augment_noise_std=0.05)
        cls.result = run_audio_neural(cls.data, cls.config)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_cnn_separates_tones_on_valid(self):
        report = self.result.report
        self.assertEqual(report["phase"], "7.5")
        self.assertEqual(report["model"], "small_cnn")
        self.assertEqual(report["evaluation_level"], "file")
        self.assertGreaterEqual(report["validation"]["metrics"]["accuracy"], 0.66)
        self.assertEqual(sorted(report["classes"]), sorted(CLASSES))
        self.assertEqual(report["rows"]["valid"], 9)
        self.assertEqual(set(report["validation"]["confusion_matrix"]["labels"]), set(CLASSES))
        self.assertIn("per_class", report["validation"])
        self.assertEqual(report["seed"], 1)
        self.assertEqual(report["config"]["epochs"], 30)
        self.assertFalse(report["downloads"])
        self.assertIn("training_mb", report["resources"])
        self.assertTrue(report["history"])
        json.dumps(report)

    def test_leakage_guards_and_test_labels(self):
        report = self.result.report
        guards = report["leakage_guards"]
        self.assertEqual(guards["fit_on"], "train")
        self.assertEqual(guards["early_stopping_on"], "holdout from train")
        self.assertEqual(guards["valid_used_for"], "evaluation only")
        self.assertFalse(guards["test_labels_used"])
        training = report["training"]
        self.assertEqual(training["fit_segments"] + training["holdout_segments"],
                         report["segments"]["train"])
        self.assertEqual(report["test"]["rows"], 3)
        self.assertNotIn("label", self.result.test_predictions.columns)
        self.assertTrue(self.result.classifier.released)

    def test_test_labels_are_never_read(self):
        data = load_log_mel_inputs(self.base / "features")
        test_rows = data.table["split"] == "test"
        data.table.loc[test_rows, "label"] = "high"
        result = run_audio_neural(data, self.config)
        self.assertEqual(result.report["test"]["labels_blanked"], int(test_rows.sum()))
        pd_cols = ["prediction"]
        np.testing.assert_array_equal(result.test_predictions[pd_cols].to_numpy(),
                                      self.result.test_predictions[pd_cols].to_numpy())

    def test_comparison_with_baseline_on_same_split(self):
        baseline = load_audio_baseline_report(self.base / "baseline")
        comparison = compare_with_audio_baseline(baseline, self.result.report)
        self.assertTrue(comparison["comparable"], comparison["warnings"])
        self.assertEqual({row["metric"] for row in comparison["metrics"]},
                         {"accuracy", "macro_f1", "weighted_f1"})
        self.assertIn("pretraining", comparison["note"])

    def test_artifacts_and_no_overwrite(self):
        out = self.base / "artifacts_run"
        paths = save_audio_neural_artifacts(self.result, out)
        for key in ("report", "history", "valid_predictions", "test_predictions"):
            self.assertTrue(Path(paths[key]).is_file(), key)
        with self.assertRaises(FileExistsError):
            save_audio_neural_artifacts(self.result, out)
        with self.assertRaises(RuntimeError):
            save_audio_neural_artifacts(self.result, self.base / "with_model", save_model=True)

    def test_cli_end_to_end_with_baseline_and_saved_model(self):
        out = self.base / "cli"
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            code = audio_neural.main([
                str(self.base / "features"), "--output", str(out),
                "--baseline", str(self.base / "baseline"), "--epochs", "4",
                "--batch-size", "8", "--device", "cpu", "--channels", "8,16",
                "--save-model", "--metrics", "macro_f1,accuracy"])
        self.assertEqual(code, 0, stdout.getvalue())
        self.assertIn("Compared with Phase 7.4", stdout.getvalue())
        for name in ("neural_report.json", "training_history.csv", "valid_predictions.csv",
                     "test_predictions.csv", "comparison_with_baseline.json",
                     "model/model_state.pt", "model/model_metadata.json"):
            self.assertTrue((out / name).is_file(), name)
        self.assertIsNone(audio_neural._ACTIVE["classifier"])
        loaded = load_audio_neural_classifier(out / "model")
        self.assertEqual(len(loaded.predict(self.data.spectrograms[:2])), 2)
        loaded.release()


if __name__ == "__main__":
    unittest.main()
