"""Phase 7.5 - neural audio model parts that do NOT need PyTorch.

Config validation, resource estimates, log-mel input loading from a
Phase 7.3 folder, comparison with a Phase 7.4 report, and the clear error
raised when torch is missing.
"""

import contextlib
import io
import json
import tempfile
import unittest
import wave
from pathlib import Path
from unittest import mock

import numpy as np

from src.audio import audio_neural
from src.audio.audio_features import AudioFeatureConfig, extract_audio_features
from src.audio.audio_neural import (
    AudioNeuralConfig,
    AudioNeuralDependencyError,
    check_audio_neural_dependencies,
    compare_with_audio_baseline,
    estimate_cnn_memory_mb,
    estimate_cnn_parameters,
    load_audio_baseline_report,
    load_log_mel_inputs,
)
from src.audio.audio_preprocessor import AudioPreprocessingConfig, prepare_audio_dataset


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


def snapshot(root):
    return {p.relative_to(root).as_posix(): p.read_bytes()
            for p in sorted(Path(root).rglob("*")) if p.is_file()}


def report(rows=9, level="file", config_id="abc", distribution=None, **metrics):
    return {
        "phase": "7.4", "model": "logistic_regression",
        "rows": {"valid": rows}, "segments": {"valid": rows},
        "evaluation_level": level, "target_column": "label",
        "label_distribution": {"valid": distribution or {"a": 5, "b": 4}},
        "features": {"config_id": config_id},
        "validation": {"metrics": metrics or {"accuracy": 0.8, "macro_f1": 0.7}},
    }


class AudioNeuralConfigTest(unittest.TestCase):
    def test_defaults_are_json_serializable(self):
        config = AudioNeuralConfig()
        data = config.to_dict()
        self.assertEqual(data["model"], "small_cnn")
        self.assertEqual(data["channels"], [16, 32, 64])
        json.dumps(data)
        self.assertEqual(AudioNeuralConfig.from_dict(data), config)
        self.assertFalse(config.augmentation_enabled)
        self.assertEqual(config.resolved_eval_batch_size, config.batch_size)

    def test_invalid_values_are_rejected(self):
        bad = [
            {"seed": -1}, {"seed": 1.5}, {"device": "tpu"}, {"device": "cuda:x"},
            {"epochs": 0}, {"batch_size": True}, {"eval_batch_size": 0},
            {"learning_rate": 0}, {"learning_rate": float("nan")},
            {"weight_decay": -1}, {"channels": ()}, {"channels": (16, 0)},
            {"channels": (8,) * 7}, {"dropout": 1.0}, {"holdout_fraction": 0.5},
            {"monitor": "auc"}, {"class_weight": "inverse"},
            {"augment_time_shift": 0.6}, {"augment_noise_std": -0.1},
            {"max_memory_fraction": 0}, {"use_amp": 1}, {"max_frames": 0},
            {"early_stopping_patience": 0},
            {"init_weights_path": "https://example.com/model.pt"},
            {"init_weights_path": " "},
        ]
        for kwargs in bad:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    AudioNeuralConfig(**kwargs)

    def test_device_is_normalised_and_augmentation_flag(self):
        config = AudioNeuralConfig(device=" CUDA:0 ", augment_noise_std=0.1)
        self.assertEqual(config.device, "cuda:0")
        self.assertTrue(config.augmentation_enabled)
        self.assertEqual(AudioNeuralConfig(channels=[8, 8]).channels, (8, 8))


class AudioNeuralEstimateTest(unittest.TestCase):
    def test_parameter_count_formula(self):
        config = AudioNeuralConfig(channels=(4, 8))
        expected = (1 * 4 * 9 + 4 + 8) + (4 * 8 * 9 + 8 + 16) + (8 * 3 + 3)
        self.assertEqual(estimate_cnn_parameters(config, 3), expected)
        with self.assertRaises(ValueError):
            estimate_cnn_parameters(config, 1)

    def test_memory_estimate_grows_with_batch_and_input(self):
        small = estimate_cnn_memory_mb(AudioNeuralConfig(batch_size=8), 3, 40, 100, n_rows=10)
        large = estimate_cnn_memory_mb(AudioNeuralConfig(batch_size=64), 3, 40, 400, n_rows=10)
        self.assertGreater(large["training_mb"], small["training_mb"])
        self.assertGreater(small["training_mb"], 0)
        self.assertGreater(small["training_mb"], small["inference_mb"] * 0.5)
        self.assertAlmostEqual(small["dataset_ram_mb"], round(10 * 40 * 100 * 4 / 1024 ** 2, 2))
        amp = estimate_cnn_memory_mb(AudioNeuralConfig(batch_size=64, use_amp=True), 3, 40, 400)
        self.assertLess(amp["training_mb"], large["training_mb"])


class AudioNeuralDependencyTest(unittest.TestCase):
    def test_missing_torch_gives_clear_error(self):
        with mock.patch.dict("sys.modules", {"torch": None}):
            self.assertFalse(audio_neural.torch_available())
            with self.assertRaises(AudioNeuralDependencyError) as caught:
                audio_neural._import_torch()
            self.assertIn("not installed", str(caught.exception))
            self.assertIn("Nothing is installed", str(caught.exception))
            status = check_audio_neural_dependencies()
            self.assertFalse(status["torch"])
            self.assertIn("PyTorch", status["message"])
            classifier = audio_neural.AudioNeuralClassifier(AudioNeuralConfig())
            with self.assertRaises(AudioNeuralDependencyError):
                classifier.fit([np.zeros((4, 5))] * 4, ["a", "b", "a", "b"])

    def test_dependency_report_never_raises(self):
        status = check_audio_neural_dependencies()
        self.assertIn("torch", status)
        self.assertIn("cuda_available", status)

    def test_importing_package_does_not_import_torch(self):
        import subprocess
        import sys
        code = ("import sys, src.audio, src.audio.audio_neural; "
                "print('torch' in sys.modules)")
        output = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                                cwd=str(Path(__file__).resolve().parents[1]), check=True)
        self.assertEqual(output.stdout.strip(), "False")


class AudioNeuralComparisonTest(unittest.TestCase):
    def test_comparison_rows_and_winner(self):
        neural = dict(report(accuracy=0.9, macro_f1=0.6), phase="7.5", model="small_cnn")
        result = compare_with_audio_baseline(report(), neural)
        self.assertTrue(result["comparable"])
        rows = {row["metric"]: row for row in result["metrics"]}
        self.assertEqual(rows["accuracy"]["better"], "neural")
        self.assertEqual(rows["macro_f1"]["better"], "baseline")
        self.assertAlmostEqual(rows["accuracy"]["difference"], 0.1)
        self.assertEqual(result["split"], "valid")

    def test_mismatch_is_not_comparable(self):
        cases = [report(rows=8), report(level="segment"), report(config_id="other"),
                 report(distribution={"a": 9})]
        for other in cases:
            with self.subTest(other=other):
                result = compare_with_audio_baseline(report(), other)
                self.assertFalse(result["comparable"])
                self.assertTrue(result["warnings"])

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            compare_with_audio_baseline({}, report())
        with self.assertRaises(ValueError):
            compare_with_audio_baseline(report(), report(), metrics=["balanced_accuracy"])
        with self.assertRaises(ValueError):
            compare_with_audio_baseline(report(accuracy=1.0), report(macro_f1=1.0))

    def test_load_baseline_report_from_folder(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            for name, value in (("majority", 0.3), ("random_forest", 0.9), ("linear_svc", 0.8)):
                (base / name).mkdir()
                (base / name / "baseline_report.json").write_text(
                    json.dumps(dict(report(macro_f1=value), model=name)), encoding="utf-8")
            comparison = {"recommendation": {"model": None}, "ranking": [
                {"model": "random_forest", "is_reference": False},
                {"model": "linear_svc", "is_reference": False},
                {"model": "majority", "is_reference": True}]}
            (base / "comparison.json").write_text(json.dumps(comparison), encoding="utf-8")
            self.assertEqual(load_audio_baseline_report(base)["model"], "random_forest")
            comparison["recommendation"]["model"] = "linear_svc"
            (base / "comparison.json").write_text(json.dumps(comparison), encoding="utf-8")
            self.assertEqual(load_audio_baseline_report(base)["model"], "linear_svc")
            self.assertEqual(load_audio_baseline_report(base, model="majority")["model"], "majority")
            single = base / "random_forest" / "baseline_report.json"
            self.assertEqual(load_audio_baseline_report(single)["model"], "random_forest")
            with self.assertRaises(FileNotFoundError):
                load_audio_baseline_report(base, model="lightgbm")
            with self.assertRaises(FileNotFoundError):
                load_audio_baseline_report(base / "missing")


class AudioLogMelInputTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        base = Path(cls.tmp.name)
        cls.base = base
        seed = 0
        for label, frequency in (("low", 300.0), ("high", 2500.0)):
            for index in range(3):
                seed += 1
                write_tone(base / "data" / "train" / label / f"{label}_{index}.wav",
                           frequency, seed)
            seed += 1
            write_tone(base / "data" / "valid" / label / f"{label}_v.wav", frequency, seed)
        write_tone(base / "data" / "test" / "t0.wav", 300.0, 99)
        prepare_audio_dataset(base / "data", base / "prepared",
                              config=AudioPreprocessingConfig(target_sample_rate=8000,
                                                              target_duration_seconds=0.4),
                              seed=1)
        cls.feature_config = AudioFeatureConfig(n_fft=256, hop_length=128, n_mels=16, n_mfcc=8)
        extract_audio_features(base / "prepared", base / "plain", config=cls.feature_config)
        extract_audio_features(base / "prepared", base / "cached", config=cls.feature_config,
                               cache=True, save_frames=True)
        cls.prepared_snapshot = snapshot(base / "prepared")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_recompute_matches_saved_frames_and_cache(self):
        recomputed = load_log_mel_inputs(self.base / "plain")
        self.assertEqual(recomputed.sources["recompute"], len(recomputed))
        from_frames = load_log_mel_inputs(self.base / "cached", frame_source="frames")
        from_cache = load_log_mel_inputs(self.base / "cached", frame_source="cache")
        auto = load_log_mel_inputs(self.base / "cached")
        self.assertEqual(from_frames.sources["frames"], len(from_frames))
        self.assertEqual(from_cache.sources["cache"], len(from_cache))
        self.assertEqual(auto.sources["frames"], len(auto))
        self.assertEqual(len(recomputed), 9)
        self.assertEqual(recomputed.n_mels, 16)
        for left, mid, right in zip(recomputed.spectrograms, from_frames.spectrograms,
                                    from_cache.spectrograms):
            self.assertEqual(left.shape[0], 16)
            np.testing.assert_allclose(left, mid, rtol=1e-4, atol=1e-3)
            np.testing.assert_allclose(left, right, rtol=1e-4, atol=1e-3)
        self.assertEqual(snapshot(self.base / "prepared"), self.prepared_snapshot)

    def test_rows_align_with_features_csv_and_test_labels_blank(self):
        data = load_log_mel_inputs(self.base / "plain")
        self.assertEqual(sorted(set(data.table["split"])), ["test", "train", "valid"])
        test_labels = data.table.loc[data.table["split"] == "test", "label"]
        self.assertTrue((test_labels == "").all())
        self.assertIn("config_id", data.feature_state)
        self.assertEqual(data.warnings, [])

    def test_missing_sources_and_bad_options(self):
        with self.assertRaises(ValueError):
            load_log_mel_inputs(self.base / "plain", frame_source="mp3")
        with self.assertRaises(FileNotFoundError):
            load_log_mel_inputs(self.base / "plain", frame_source="cache")
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "features"
            target.mkdir()
            for name in ("features.csv", "feature_names.json"):
                (target / name).write_bytes((self.base / "plain" / name).read_bytes())
            with self.assertRaises(ValueError):
                load_log_mel_inputs(target)


class AudioNeuralCliWithoutTorchTest(unittest.TestCase):
    def test_cli_reports_missing_torch(self):
        with tempfile.TemporaryDirectory() as tmp:
            stderr = io.StringIO()
            with mock.patch.dict("sys.modules", {"torch": None}), \
                    contextlib.redirect_stderr(stderr):
                code = audio_neural.main([tmp, "--output", str(Path(tmp) / "out")])
            self.assertEqual(code, 2)
            self.assertIn("PyTorch", stderr.getvalue())

    def test_cli_rejects_non_empty_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out"
            out.mkdir()
            (out / "keep.txt").write_text("x", encoding="utf-8")
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr):
                code = audio_neural.main([tmp, "--output", str(out)])
            self.assertEqual(code, 2)
            self.assertIn("not empty", stderr.getvalue())
            self.assertEqual((out / "keep.txt").read_text(encoding="utf-8"), "x")


if __name__ == "__main__":
    unittest.main()
