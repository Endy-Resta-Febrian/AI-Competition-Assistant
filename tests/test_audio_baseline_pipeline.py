"""Phase 7.4 - end-to-end test: synthetic WAV -> 7.2 -> 7.3 -> 7.4 baseline.

Classes are pure tones of different frequencies with a little noise, so a
baseline must separate them. This checks the hand-off between phases, not
real-world accuracy.
"""

import contextlib
import io
import json
import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np
import pandas as pd

from src.audio.audio_baseline import (
    load_feature_table,
    main,
    run_audio_baselines,
)
from src.audio.audio_features import AudioFeatureConfig, extract_audio_features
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


CLASSES = {"low": 250.0, "mid": 1000.0, "high": 3000.0}


class AudioBaselineEndToEndTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        base = Path(cls.tmp.name)
        cls.base = base
        root = base / "data"
        seed = 0
        for label, frequency in CLASSES.items():
            for index in range(8):
                seed += 1
                write_tone(root / "train" / label / f"{label}_{index}.wav",
                           frequency * (1 + 0.03 * index), seed)
            for index in range(3):
                seed += 1
                write_tone(root / "valid" / label / f"{label}_v{index}.wav",
                           frequency * (1.01 + 0.04 * index), seed)
        for index, frequency in enumerate(CLASSES.values()):
            write_tone(root / "test" / f"t{index}.wav", frequency * 1.02, 100 + index)
        prepared = prepare_audio_dataset(
            root, base / "prepared",
            config=AudioPreprocessingConfig(target_sample_rate=8000,
                                            target_duration_seconds=0.4),
            seed=1)
        cls.n_files = len(prepared.processed)
        extract_audio_features(base / "prepared", base / "features",
                               config=AudioFeatureConfig(n_fft=256, hop_length=128,
                                                         n_mels=24, n_mfcc=10))
        cls.features_snapshot = snapshot(base / "features")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_baselines_separate_tones(self):
        table, names, state = load_feature_table(self.base / "features")
        self.assertEqual(set(table["split"]), {"train", "valid", "test"})
        results, comparison = run_audio_baselines(
            table, names, metrics=("macro_f1", "accuracy"), feature_state=state)
        by_model = {r.report["model"]: r for r in results}
        for model in ("logistic_regression", "random_forest"):
            metrics = by_model[model].report["validation"]["metrics"]
            self.assertGreaterEqual(metrics["macro_f1"], 0.9, model)
        self.assertLess(by_model["majority"].report["validation"]["metrics"]["macro_f1"], 0.5)
        self.assertTrue(comparison["recommendation"]["beats_reference"])
        report = by_model["logistic_regression"].report
        self.assertEqual(report["features"]["phase"], "7.3")
        self.assertEqual(report["features"]["config_id"], state["config_id"])
        self.assertEqual(report["rows"]["test"], 3)
        self.assertEqual(report["classes"], ["high", "low", "mid"])
        test_predictions = by_model["logistic_regression"].test_predictions
        self.assertEqual(len(test_predictions), 3)
        self.assertNotIn("label", test_predictions.columns)

    def test_cli_writes_reports_and_keeps_inputs(self):
        output = self.base / "baseline_cli"
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            code = main([str(self.base / "features"), "--output", str(output),
                         "--models", "logistic_regression,random_forest",
                         "--metrics", "accuracy,macro_f1", "--seed", "5"])
        self.assertEqual(code, 0)
        text = stdout.getvalue()
        self.assertIn("Recommendation:", text)
        self.assertIn("(reference)", text)
        comparison = json.loads((output / "comparison.json").read_text(encoding="utf-8"))
        self.assertEqual(comparison["primary_metric"], "accuracy")
        self.assertEqual(len(comparison["ranking"]), 3)
        report = json.loads((output / "random_forest" / "baseline_report.json")
                            .read_text(encoding="utf-8"))
        self.assertEqual(report["seed"], 5)
        self.assertEqual(report["config"]["seed"], 5)
        self.assertIn("confusion_matrix", report["validation"])
        valid = pd.read_csv(output / "random_forest" / "valid_predictions.csv")
        self.assertIn("correct", valid.columns)
        self.assertEqual(snapshot(self.base / "features"), self.features_snapshot)
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            again = main([str(self.base / "features"), "--output", str(output)])
        self.assertEqual(again, 2)
        self.assertIn("not empty", stderr.getvalue())

    def test_cli_rejects_bad_options(self):
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            code = main([str(self.base / "features"), "--output",
                         str(self.base / "bad_cli"), "--models", "xgboost"])
        self.assertEqual(code, 2)
        with contextlib.redirect_stderr(io.StringIO()):
            code = main([str(self.base / "missing"), "--output", str(self.base / "x")])
        self.assertEqual(code, 2)


if __name__ == "__main__":
    unittest.main()
