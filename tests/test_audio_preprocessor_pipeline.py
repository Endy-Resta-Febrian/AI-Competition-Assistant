import csv
import io
import json
import tempfile
import unittest
import wave
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import numpy as np

from src.audio import (
    AudioPreprocessingConfig,
    load_audio_dataset,
    prepare_audio_dataset,
    split_audio_train_valid,
)
from src.audio.audio_inspector import available_audio_backends
from src.audio.audio_preprocessor import main


def write_wav(path, duration=0.4, sample_rate=8000, amplitude=0.3,
              frequency=440.0, channels=1):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frames = int(round(duration * sample_rate))
    t = np.arange(frames) / sample_rate
    signal = amplitude * np.sin(2 * np.pi * frequency * t)
    signal = np.repeat(signal[:, None], channels, axis=1).reshape(-1)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(channels)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes((signal * 32767).astype("<i2").tobytes())
    return path


def snapshot(root):
    return {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in sorted(root.rglob("*")) if path.is_file()
    }


def read_csv(path):
    with Path(path).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


class SplitTest(unittest.TestCase):
    def _records(self, n_per_class=10, duplicates=0):
        records = []
        row = 0
        for label in ("a", "b"):
            for index in range(n_per_class):
                records.append({"row": row, "label": label,
                                "sha256": f"{label}{index}"})
                row += 1
        for index in range(duplicates):
            records.append({"row": row, "label": "a", "sha256": "a0"})
            row += 1
        return records

    def test_reproducible_stratified_split_records_seed(self):
        records = self._records()
        first = split_audio_train_valid(records, valid_size=0.2, seed=7)
        second = split_audio_train_valid(records, valid_size=0.2, seed=7)
        self.assertEqual(first.valid_rows, second.valid_rows)
        self.assertEqual(first.seed, 7)
        self.assertTrue(first.stratified)
        self.assertEqual(first.to_dict()["seed"], 7)
        self.assertEqual(first.class_distribution["valid"], {"a": 2, "b": 2})
        other = split_audio_train_valid(records, valid_size=0.2, seed=8)
        self.assertNotEqual(first.valid_rows, other.valid_rows)

    def test_duplicates_stay_in_one_split(self):
        records = self._records(duplicates=3)
        for seed in range(5):
            result = split_audio_train_valid(records, seed=seed)
            self.assertTrue(result.grouped)
            self.assertEqual(result.groups_crossing_splits, 0)
            self.assertEqual(result.duplicate_rows_grouped, 3)
            duplicate_rows = {0, 20, 21, 22}
            train = set(result.train_rows)
            self.assertIn(len(duplicate_rows & train), (0, 4))

    def test_unlabeled_and_validation(self):
        records = [{"row": i, "label": None, "sha256": str(i)}
                   for i in range(10)]
        result = split_audio_train_valid(records, seed=1)
        self.assertFalse(result.stratified)
        self.assertEqual(result.strategy, "shuffle_split")
        with self.assertRaises(ValueError):
            split_audio_train_valid(records, valid_size=1.5)
        with self.assertRaises(TypeError):
            split_audio_train_valid(records, seed="1")
        with self.assertRaises(ValueError):
            split_audio_train_valid(records[:1])
        with self.assertRaises(ValueError):
            split_audio_train_valid(records, stratify=True)


class PrepareAudioDatasetTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)
        self.root = self.base / "data"
        for index in range(6):
            write_wav(self.root / "dog" / f"d{index}.wav",
                      frequency=300 + 25 * index)
            write_wav(self.root / "cat" / f"c{index}.wav",
                      frequency=900 + 25 * index, sample_rate=16000,
                      channels=2, duration=0.6)
        (self.root / "dog" / "d0_copy.wav").write_bytes(
            (self.root / "dog" / "d0.wav").read_bytes())
        (self.root / "dog" / "corrupt.wav").write_bytes(b"garbage" * 30)
        (self.root / "dog" / "zero.wav").write_bytes(b"")
        write_wav(self.root / "cat" / "silent.wav", amplitude=0.0)
        write_wav(self.root / "bird" / "b0.wav").write_bytes(
            (self.root / "cat" / "c0.wav").read_bytes())
        self.before = snapshot(self.root)

    def tearDown(self):
        self.tmp.cleanup()

    def _prepare(self, name="out", **kwargs):
        kwargs.setdefault("config", AudioPreprocessingConfig(
            target_sample_rate=8000, target_duration_seconds=0.5))
        return prepare_audio_dataset(self.root, self.base / name, **kwargs)

    def test_end_to_end_outputs_and_originals_untouched(self):
        prepared = self._prepare(seed=11)
        self.assertTrue(prepared.originals_unchanged)
        self.assertEqual(snapshot(self.root), self.before)
        out = Path(prepared.output_dir)
        for key in ("processed_manifest", "split_manifest",
                    "quarantine_manifest", "state_json", "audit_log"):
            self.assertTrue(Path(prepared.paths[key]).is_file(), key)
        processed = read_csv(prepared.paths["processed_manifest"])
        self.assertEqual(len(processed), len(prepared.processed))
        for row in processed:
            path = out / row["output_path"]
            self.assertTrue(path.is_file())
            self.assertFalse(str(path.resolve()).startswith(
                str(self.root.resolve())))
            with wave.open(str(path), "rb") as handle:
                self.assertEqual(handle.getframerate(), 8000)
                self.assertEqual(handle.getnchannels(), 1)
                self.assertEqual(handle.getnframes(), 4000)
        state = json.loads(Path(prepared.paths["state_json"]).read_text())
        self.assertEqual(state["seed"], 11)
        self.assertEqual(state["split"]["seed"], 11)
        self.assertEqual(state["preprocessor"]["state"]["fitted_on"], "train")
        self.assertFalse(state["preprocessor"]["state"]["uses_labels"])
        self.assertTrue(state["originals_unchanged"])

    def test_quarantine_copies_problem_files(self):
        prepared = self._prepare()
        quarantine = read_csv(prepared.paths["quarantine_manifest"])
        reasons = {row["relative_path"]: row["reasons"] for row in quarantine}
        self.assertIn("corrupt", reasons["dog/corrupt.wav"])
        self.assertIn("empty", reasons["dog/zero.wav"])
        self.assertIn("silent", reasons["cat/silent.wav"])
        self.assertIn("cross_label_duplicate", reasons["bird/b0.wav"])
        self.assertIn("cross_label_duplicate", reasons["cat/c0.wav"])
        self.assertNotIn("dog/d0_copy.wav", reasons)
        for row in quarantine:
            self.assertEqual(row["copied"], "True")
            self.assertTrue(Path(row["quarantine_path"]).is_file())
            self.assertTrue(Path(row["original_path"]).is_file())
        processed_paths = set(prepared.processed["relative_path"])
        self.assertFalse(processed_paths & set(reasons))
        self.assertEqual(snapshot(self.root), self.before)

    def test_exact_duplicates_grouped_or_quarantined(self):
        prepared = self._prepare()
        manifest = prepared.split_manifest.set_index("relative_path")
        self.assertEqual(manifest.loc["dog/d0.wav", "split"],
                         manifest.loc["dog/d0_copy.wav", "split"])
        self.assertTrue(prepared.split["grouped"])
        self.assertEqual(prepared.split["groups_crossing_splits"], 0)
        dropped = self._prepare("out2", quarantine_exact_duplicates=True)
        reasons = set(dropped.quarantine["relative_path"])
        self.assertIn("dog/d0_copy.wav", reasons)
        self.assertNotIn("dog/d0.wav", reasons)

    def test_seed_reproducibility(self):
        first = self._prepare("a", seed=3).split_manifest
        second = self._prepare("b", seed=3).split_manifest
        self.assertEqual(first.to_dict("records"), second.to_dict("records"))

    def test_audit_log_jsonl(self):
        prepared = self._prepare()
        lines = Path(prepared.paths["audit_log"]).read_text(
            encoding="utf-8").splitlines()
        events = [json.loads(line) for line in lines]
        actions = {f"{e['step']}:{e['action']}" for e in events}
        for expected in ("profile:dataset_profiled",
                         "quarantine:file_quarantined",
                         "split:train_valid_split",
                         "fit:preprocessor_fitted",
                         "transform:file_processed",
                         "integrity:originals_checked"):
            self.assertIn(expected, actions)
        self.assertEqual([e["event_id"] for e in events],
                         list(range(1, len(events) + 1)))
        self.assertEqual(len(prepared.audit_log), len(events))

    def test_output_dir_rules(self):
        with self.assertRaises(ValueError):
            prepare_audio_dataset(self.root, self.root / "inside")
        busy = self.base / "busy"
        busy.mkdir()
        (busy / "keep.txt").write_text("x")
        with self.assertRaises(FileExistsError):
            prepare_audio_dataset(self.root, busy)
        self.assertEqual((busy / "keep.txt").read_text(), "x")
        self.assertEqual(snapshot(self.root), self.before)

    def test_fit_uses_train_only_auto_parameters(self):
        root = self.base / "split_data"
        for index in range(4):
            write_wav(root / "train" / "a" / f"a{index}.wav",
                      frequency=300 + 30 * index, sample_rate=8000)
            write_wav(root / "train" / "b" / f"b{index}.wav",
                      frequency=700 + 30 * index, sample_rate=8000)
        for index in range(2):
            write_wav(root / "valid" / "a" / f"va{index}.wav",
                      sample_rate=22050, duration=3.0, frequency=500)
            write_wav(root / "test" / "secret_label" / f"t{index}.wav",
                      sample_rate=44100, duration=5.0, frequency=600)
        config = AudioPreprocessingConfig(
            target_sample_rate="auto", target_duration_seconds="auto",
            duration_percentile=100.0,
        )
        prepared = prepare_audio_dataset(root, self.base / "o", config=config)
        state = prepared.state["preprocessor"]["state"]
        self.assertEqual(state["target_sample_rate"], 8000)
        self.assertLess(state["target_duration_seconds"], 0.5)
        self.assertEqual(state["fit_files"], 8)
        self.assertEqual(prepared.split["strategy"], "predefined")
        self.assertEqual(prepared.state["counts"]["valid_files"], 2)
        self.assertEqual(prepared.state["counts"]["test_files"], 2)
        self.assertEqual(prepared.state["test_labels_ignored"], 2)
        out = Path(prepared.output_dir)
        text = "".join(
            path.read_text(encoding="utf-8")
            for path in out.iterdir() if path.suffix in (".csv", ".json")
        )
        self.assertNotIn("secret_label", text.replace(
            "test/secret_label/", ""))
        test_rows = prepared.processed[prepared.processed["split"] == "test"]
        self.assertTrue(test_rows["label"].isna().all())
        self.assertFalse(any("secret_label" in p
                             for p in test_rows["output_path"]))

    def test_manifest_source_with_split_column(self):
        rows = []
        for index in range(6):
            name = f"clip{index}.wav"
            write_wav(self.base / "m" / name, frequency=200 + 40 * index)
            rows.append(f"{name},{'x' if index % 2 else 'y'},"
                        f"{'test' if index == 5 else 'train'}")
        manifest = self.base / "m" / "meta.csv"
        manifest.write_text("path,label,split\n" + "\n".join(rows) + "\n",
                            encoding="utf-8")
        dataset = load_audio_dataset(manifest, split_column="split")
        prepared = prepare_audio_dataset(
            dataset, self.base / "mo", stratify=False, valid_size=0.25,
            config=AudioPreprocessingConfig(length_mode="none",
                                            target_sample_rate=None),
        )
        counts = prepared.state["counts"]
        self.assertEqual(counts["test_files"], 1)
        self.assertEqual(counts["train_files"] + counts["valid_files"], 5)
        self.assertEqual(prepared.state["test_labels_ignored"], 1)
        self.assertTrue(prepared.originals_unchanged)
        rates = set(prepared.processed["sample_rate"])
        self.assertEqual(rates, {8000})

    @unittest.skipIf(any(available_audio_backends().values()),
                     "an optional audio backend is installed")
    def test_flac_without_backend_is_quarantined(self):
        from tests.test_audio_preprocessor_signal import write_fake_flac
        write_fake_flac(self.root / "dog" / "f.flac", sample_rate=8000)
        prepared = self._prepare()
        row = prepared.quarantine.set_index("relative_path").loc[
            "dog/f.flac"]
        self.assertEqual(row["reasons"], "dependency_missing")
        self.assertTrue(any("soundfile" in w for w in prepared.warnings))

    def test_cli(self):
        out = self.base / "cli"
        stdout = io.StringIO()
        with redirect_stdout(stdout):
            code = main([str(self.root), "--output", str(out),
                         "--target-sr", "8000", "--duration", "0.5",
                         "--seed", "5"])
        self.assertEqual(code, 0)
        self.assertIn("seed         : 5", stdout.getvalue())
        self.assertTrue((out / "audit_log.jsonl").is_file())
        stderr = io.StringIO()
        with redirect_stderr(stderr), redirect_stdout(io.StringIO()):
            code = main([str(self.root), "--output", str(out)])
        self.assertEqual(code, 2)
        self.assertIn("not empty", stderr.getvalue())
        self.assertEqual(snapshot(self.root), self.before)


if __name__ == "__main__":
    unittest.main()
