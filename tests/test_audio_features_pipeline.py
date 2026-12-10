"""Phase 7.3 - dataset-level tests for extract_audio_features.

Synthetic WAV files in temporary folders; Phase 7.2 output folders are
created with prepare_audio_dataset so the real hand-off is exercised.
"""

import contextlib
import csv
import io
import json
import shutil
import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np
import pandas as pd

from src.audio.audio_features import (
    AudioFeatureConfig,
    AudioFeatureExtractor,
    extract_audio_features,
    main,
)
from src.audio.audio_preprocessor import (
    AudioPreprocessingConfig,
    prepare_audio_dataset,
)


def write_wav(path, duration=0.4, sample_rate=8000, amplitude=0.3,
              frequency=440.0, channels=1, seed=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frames = int(round(duration * sample_rate))
    t = np.arange(frames) / sample_rate
    signal = amplitude * np.sin(2 * np.pi * frequency * t)
    if seed is not None:
        signal = signal + 0.05 * np.random.default_rng(seed).standard_normal(frames)
    signal = np.repeat(signal[:, None], channels, axis=1).reshape(-1)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(channels)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes((np.clip(signal, -1, 1) * 32767).astype("<i2").tobytes())
    return path


def snapshot(root):
    return {
        p.relative_to(root).as_posix(): (p.stat().st_size, p.stat().st_mtime_ns,
                                         p.read_bytes())
        for p in sorted(Path(root).rglob("*")) if p.is_file()
    }


SMALL = AudioFeatureConfig(n_fft=256, hop_length=128, n_mels=24, n_mfcc=10)


class FeaturesFromPreparedDatasetTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.base = Path(cls.tmp.name)
        root = cls.base / "data"
        for index in range(5):
            write_wav(root / "train" / "low" / f"l{index}.wav",
                      frequency=300 + 20 * index, seed=index)
            write_wav(root / "train" / "high" / f"h{index}.wav",
                      frequency=2500 + 40 * index, seed=10 + index)
        for index in range(3):
            write_wav(root / "test" / f"t{index}.wav",
                      frequency=500 + 900 * index, seed=20 + index)
        cls.prepared = prepare_audio_dataset(
            root, cls.base / "prepared",
            config=AudioPreprocessingConfig(target_sample_rate=8000,
                                            target_duration_seconds=0.4),
            seed=3)
        cls.prepared_snapshot = snapshot(cls.base / "prepared")
        cls.result = extract_audio_features(cls.base / "prepared",
                                            cls.base / "features",
                                            config=SMALL)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_table_shape_and_columns(self):
        result = self.result
        expected_rows = len(self.prepared.processed)
        self.assertGreater(expected_rows, 10)
        self.assertEqual(len(result.features), expected_rows)
        names = AudioFeatureExtractor(SMALL).feature_names()
        self.assertEqual(result.feature_names, names)
        self.assertEqual(list(result.features.columns[-len(names):]), names)
        self.assertTrue(np.all(np.isfinite(result.features[names].to_numpy())))
        on_disk = pd.read_csv(Path(result.output_dir) / "features.csv",
                              keep_default_na=False)
        self.assertEqual(on_disk.shape, result.features.shape)
        with np.load(Path(result.output_dir) / "feature_matrix.npz") as data:
            self.assertEqual(data["X"].shape, (expected_rows, len(names)))
            self.assertEqual(list(data["feature_names"]), names)

    def test_splits_labels_and_no_test_labels(self):
        table = self.result.features
        self.assertEqual(set(table["split"]), {"train", "valid", "test"})
        test_rows = table[table["split"] == "test"]
        self.assertEqual(len(test_rows), 3)
        self.assertTrue((test_rows["label"].astype(str) == "").all())
        train_labels = set(table.loc[table["split"] == "train", "label"])
        self.assertEqual(train_labels, {"low", "high"})
        state = json.loads((Path(self.result.output_dir) / "feature_state.json")
                           .read_text(encoding="utf-8"))
        self.assertEqual(state["phase"], "7.3")
        self.assertEqual(state["source_kind"], "phase7_2_output")
        self.assertEqual(state["config"]["n_mels"], 24)
        self.assertEqual(state["config_id"], SMALL.config_id)
        self.assertIn("numpy", state["versions"])
        self.assertEqual(state["n_failures"], 0)

    def test_features_separate_low_and_high_tones(self):
        table = self.result.features
        train = table[table["split"] != "test"]
        low = train.loc[train["label"] == "low", "spectral_centroid_mean"]
        high = train.loc[train["label"] == "high", "spectral_centroid_mean"]
        self.assertLess(low.max(), high.min())

    def test_scaler_fitted_on_train_only(self):
        table = self.result.features
        names = self.result.feature_names
        train = table[table["split"] == "train"][names].to_numpy(dtype=float)
        scaler = self.result.scaler
        self.assertEqual(scaler["fitted_on"], "train")
        self.assertEqual(scaler["n_rows"], train.shape[0])
        np.testing.assert_allclose(scaler["mean"], train.mean(axis=0))
        everything = table[names].to_numpy(dtype=float).mean(axis=0)
        self.assertFalse(np.allclose(scaler["mean"], everything))
        saved = json.loads((Path(self.result.output_dir) / "feature_scaler.json")
                           .read_text(encoding="utf-8"))
        np.testing.assert_allclose(saved["std"], train.std(axis=0))

    def test_inputs_untouched_and_audit_log(self):
        self.assertTrue(self.result.originals_unchanged)
        self.assertEqual(snapshot(self.base / "prepared"), self.prepared_snapshot)
        lines = (Path(self.result.output_dir) / "audit_log.jsonl").read_text(
            encoding="utf-8").splitlines()
        events = [json.loads(line) for line in lines]
        self.assertEqual(events[0]["action"], "config")
        computed = [e for e in events if e["action"] == "features_computed"]
        self.assertEqual(len(computed), len(self.result.features))

    def test_deterministic_rerun_and_cache(self):
        out_a = self.base / "det_a"
        out_b = self.base / "det_b"
        cache = self.base / "cache"
        first = extract_audio_features(self.base / "prepared", out_a,
                                       config=SMALL, cache=True, cache_dir=cache)
        self.assertEqual(first.state["cache"]["misses"], len(first.features))
        cached_files = sorted(cache.glob("*.npz"))
        self.assertEqual(len(cached_files), len({*first.features["sha256"]}))
        self.assertTrue(all(SMALL.config_id in p.name for p in cached_files))
        second = extract_audio_features(self.base / "prepared", out_b,
                                        config=SMALL, cache=True, cache_dir=cache)
        self.assertEqual(second.state["cache"]["hits"], len(second.features))
        names = first.feature_names
        np.testing.assert_array_equal(first.features[names].to_numpy(),
                                      second.features[names].to_numpy())
        np.testing.assert_array_equal(first.features[names].to_numpy(),
                                      self.result.features[names].to_numpy())
        self.assertEqual((out_a / "features.csv").read_bytes(),
                         (out_b / "features.csv").read_bytes())

    def test_output_dir_rules(self):
        with self.assertRaises(FileExistsError):
            extract_audio_features(self.base / "prepared", self.base / "features",
                                   config=SMALL)
        with self.assertRaises(ValueError):
            extract_audio_features(self.base / "prepared",
                                   self.base / "prepared" / "feat", config=SMALL)


class FailureAndSourceKindsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)
        self.root = self.base / "audio"
        write_wav(self.root / "a.wav", frequency=400)
        write_wav(self.root / "b.wav", frequency=1200, sample_rate=16000,
                  channels=2)
        (self.root / "broken.wav").write_bytes(b"RIFF" + b"\x00" * 4 + b"WAVEjunk")
        (self.root / "fake.flac").write_bytes(b"not really flac")
        self.before = snapshot(self.root)

    def tearDown(self):
        self.tmp.cleanup()

    def test_folder_source_quarantines_failures(self):
        result = extract_audio_features(
            self.root, self.base / "out",
            config=AudioFeatureConfig(sample_rate=8000, n_fft=256,
                                      hop_length=128, n_mels=20, n_mfcc=8))
        self.assertEqual(len(result.features), 2)
        self.assertEqual(set(result.features["sample_rate"]), {8000})
        self.assertEqual(len(result.failures), 2)
        reasons = dict(zip(result.failures["relative_path"],
                           result.failures["reason"]))
        self.assertEqual(reasons["broken.wav"], "decode_failed")
        self.assertIn(reasons["fake.flac"], {"dependency_missing", "decode_failed"})
        for path in result.failures["quarantine_path"]:
            self.assertTrue(Path(path).is_file())
            self.assertTrue(str(path).startswith(str(self.base / "out")))
        self.assertTrue(result.originals_unchanged)
        self.assertEqual(snapshot(self.root), self.before)
        with (self.base / "out" / "feature_failures.csv").open(
                encoding="utf-8", newline="") as handle:
            self.assertEqual(len(list(csv.DictReader(handle))), 2)
        self.assertIsNone(result.scaler)

    def test_csv_manifest_with_missing_file_and_test_labels(self):
        manifest = self.base / "meta" / "train.csv"
        manifest.parent.mkdir()
        pd.DataFrame({
            "file": ["a.wav", "b.wav", "gone.wav"],
            "target": ["x", "y", "x"],
            "fold": ["train", "test", "train"],
        }).to_csv(manifest, index=False)
        result = extract_audio_features(
            manifest, self.base / "out_csv", config=SMALL,
            path_column="file", label_column="target", split_column="fold",
            audio_root=self.root)
        self.assertEqual(result.state["source_kind"], "csv_manifest")
        self.assertEqual(list(result.features["label"]), ["x", ""])
        self.assertEqual(result.state["test_labels_ignored"], 1)
        self.assertEqual(list(result.failures["reason"]), ["missing"])
        self.assertEqual(result.scaler["n_rows"], 1)
        text = (self.base / "out_csv" / "features.csv").read_text(encoding="utf-8")
        self.assertNotIn(",y,", text)

    def test_cli(self):
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            code = main([str(self.root), "--output", str(self.base / "cli"),
                         "--sample-rate", "8000", "--n-fft", "256",
                         "--hop-length", "128", "--n-mels", "20",
                         "--n-mfcc", "8", "--delta2", "--stats", "mean,std,max",
                         "--cache", "--save-frames"])
        self.assertEqual(code, 0)
        self.assertIn("Features: 2 rows", stdout.getvalue())
        state = json.loads((self.base / "cli" / "feature_state.json")
                           .read_text(encoding="utf-8"))
        self.assertEqual(state["config"]["stats"], ["mean", "std", "max"])
        self.assertTrue(state["config"]["include_delta2"])
        self.assertEqual(len(list((self.base / "cli" / "frames").glob("*.npz"))), 2)
        self.assertEqual(len(list((self.base / "cli" / "cache").glob("*.npz"))), 2)
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            code = main([str(self.root), "--output", str(self.base / "cli")])
        self.assertEqual(code, 2)
        self.assertIn("not empty", stderr.getvalue())
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(main([str(self.root), "--output",
                                   str(self.base / "cli_bad"),
                                   "--n-mfcc", "99"]), 2)
        shutil.rmtree(self.base / "cli")


if __name__ == "__main__":
    unittest.main()
