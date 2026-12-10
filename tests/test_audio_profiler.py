import csv
import io
import json
import tempfile
import unittest
import wave
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

from src.audio import (
    AudioProfiler,
    load_audio_dataset,
    profile_audio_dataset,
    quarantine_audio_files,
    save_audio_profile,
    select_usable_records,
)
from src.audio.audio_profiler import main


def write_wav(path, duration=0.3, sample_rate=8000, amplitude=0.3,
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


class AudioProfilerTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)
        self.root = self.base / "data"
        for index in range(6):
            write_wav(self.root / "dog" / f"d{index}.wav",
                      frequency=300 + 20 * index)
        write_wav(self.root / "cat" / "c0.wav", frequency=900)
        write_wav(self.root / "cat" / "c1.wav", frequency=950,
                  sample_rate=16000, channels=2)
        # problems
        write_wav(self.root / "cat" / "short.wav", duration=0.02,
                  frequency=1000)
        write_wav(self.root / "cat" / "silent.wav", amplitude=0.0)
        (self.root / "cat" / "corrupt.wav").write_bytes(b"garbage" * 20)
        (self.root / "cat" / "zero.wav").write_bytes(b"")
        # exact duplicate inside the same class
        (self.root / "dog" / "d0_copy.wav").write_bytes(
            (self.root / "dog" / "d0.wav").read_bytes()
        )
        # identical file with a different label
        (self.root / "bird" / "b0.wav").parent.mkdir(parents=True)
        (self.root / "bird" / "b0.wav").write_bytes(
            (self.root / "cat" / "c0.wav").read_bytes()
        )
        self.before = snapshot(self.root)

    def tearDown(self):
        self.tmp.cleanup()

    def _profile(self, **kwargs):
        return profile_audio_dataset(self.root, profiler=AudioProfiler(**kwargs))

    def test_status_metadata_and_duration(self):
        report = self._profile()
        self.assertEqual(report["summary"]["total_entries"], 14)
        self.assertEqual(report["status_counts"]["ok"], 12)
        self.assertEqual(report["status_counts"]["corrupt"], 1)
        self.assertEqual(report["status_counts"]["empty"], 1)
        self.assertEqual(report["metadata"]["sample_rates"],
                         {"8000": 11, "16000": 1})
        self.assertEqual(report["metadata"]["channels"], {"1": 11, "2": 1})
        self.assertTrue(report["metadata"]["mixed_sample_rates"])
        self.assertTrue(report["metadata"]["mixed_channels"])
        self.assertEqual(report["metadata"]["bit_depths"], {"16": 12})
        overall = report["duration"]["overall"]
        self.assertEqual(overall["count"], 12)
        self.assertAlmostEqual(overall["min"], 0.02)
        self.assertAlmostEqual(overall["max"], 0.3)
        self.assertIn("dog", report["duration"]["per_label"])
        self.assertEqual(report["duration"]["per_label"]["dog"]["count"], 7)

    def test_quality_flags(self):
        report = self._profile()
        by_path = {r["relative_path"]: r for r in report["files"]}
        self.assertIn("too_short", by_path["cat/short.wav"]["flags"])
        self.assertIn("silent", by_path["cat/silent.wav"]["flags"])
        self.assertNotIn("silent", by_path["dog/d1.wav"]["flags"])
        report = self._profile(max_duration_seconds=0.25)
        by_path = {r["relative_path"]: r for r in report["files"]}
        self.assertIn("too_long", by_path["dog/d1.wav"]["flags"])
        self.assertNotIn("too_long", by_path["dog/d1.wav"]["quarantine_reasons"])

    def test_label_distribution_and_imbalance(self):
        report = self._profile(imbalance_ratio_threshold=3.0)
        labels = report["labels"]
        self.assertEqual(labels["counts"], {"dog": 7, "cat": 6, "bird": 1})
        self.assertEqual(labels["n_classes"], 3)
        self.assertEqual(labels["majority_class"], "dog")
        self.assertEqual(labels["minority_class"], "bird")
        self.assertAlmostEqual(labels["imbalance_ratio"], 7.0)
        self.assertTrue(labels["is_imbalanced"])
        self.assertEqual(labels["classes_below_min_samples"], ["bird"])
        self.assertAlmostEqual(sum(labels["proportions"].values()), 1.0)
        self.assertEqual(labels["usable_counts"]["cat"], 4)

    def test_exact_and_cross_label_duplicates(self):
        report = self._profile()
        duplicates = report["duplicates"]
        self.assertEqual(duplicates["duplicate_groups"], 2)
        self.assertEqual(duplicates["redundant_copies"], 2)
        self.assertEqual(duplicates["cross_label_groups"], 1)
        by_path = {r["relative_path"]: r for r in report["files"]}
        self.assertNotIn("exact_duplicate", by_path["dog/d0.wav"]["flags"])
        self.assertIn("exact_duplicate", by_path["dog/d0_copy.wav"]["flags"])
        self.assertIn("cross_label_duplicate", by_path["bird/b0.wav"]["flags"])
        self.assertIn("cross_label_duplicate", by_path["cat/c0.wav"]["flags"])
        same = [g for g in duplicates["groups"] if not g["cross_label"]][0]
        self.assertEqual(same["kept"], "dog/d0.wav")

    def test_cross_split_duplicates(self):
        root = self.base / "split"
        write_wav(root / "train" / "a" / "x.wav")
        write_wav(root / "train" / "b" / "y.wav", frequency=700)
        (root / "valid" / "a").mkdir(parents=True)
        (root / "valid" / "a" / "x.wav").write_bytes(
            (root / "train" / "a" / "x.wav").read_bytes()
        )
        report = profile_audio_dataset(root)
        self.assertEqual(report["duplicates"]["cross_split_groups"], 1)
        self.assertEqual(report["labels"]["by_split"]["train"],
                         {"a": 1, "b": 1})
        self.assertTrue(any("leakage" in w
                            for w in report["readiness"]["warnings"]))

    def test_quarantine_candidates_and_usable_records(self):
        report = self._profile()
        candidates = {
            c["relative_path"]: c["reasons"]
            for c in report["quarantine_candidates"]
        }
        self.assertEqual(candidates["cat/corrupt.wav"], ["corrupt"])
        self.assertEqual(candidates["cat/zero.wav"], ["empty"])
        self.assertEqual(candidates["cat/short.wav"], ["too_short"])
        self.assertEqual(candidates["cat/silent.wav"], ["silent"])
        self.assertEqual(candidates["dog/d0_copy.wav"], ["exact_duplicate"])
        self.assertIn("bird/b0.wav", candidates)
        self.assertNotIn("dog/d0.wav", candidates)
        usable = select_usable_records(report)
        self.assertEqual(len(usable), report["summary"]["usable_files"])
        self.assertEqual(len(usable), 7)
        self.assertEqual(report["readiness"]["status"], "needs_review")

    def test_report_is_json_serializable_and_files_unchanged(self):
        report = self._profile()
        json.dumps(report)
        self.assertEqual(snapshot(self.root), self.before)

    def test_save_profile_outputs(self):
        report = self._profile()
        out = self.base / "out"
        paths = save_audio_profile(report, out)
        loaded = json.loads(Path(paths["profile_json"]).read_text("utf-8"))
        self.assertEqual(loaded["summary"], report["summary"])
        with open(paths["files_csv"], encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), 14)
        with open(paths["quarantine_candidates_csv"], encoding="utf-8",
                  newline="") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), len(report["quarantine_candidates"]))

    def test_quarantine_copies_and_keeps_originals(self):
        report = self._profile()
        out = self.base / "quarantine"
        result = quarantine_audio_files(report, out)
        self.assertFalse(result["originals_modified"])
        self.assertEqual(result["listed"], len(report["quarantine_candidates"]))
        self.assertEqual(result["copied"], result["listed"])
        self.assertTrue((out / "files" / "cat" / "corrupt.wav").is_file())
        self.assertEqual(snapshot(self.root), self.before)
        with open(result["manifest_csv"], encoding="utf-8",
                  newline="") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), result["listed"])
        only = quarantine_audio_files(report, self.base / "q2",
                                      reasons=["corrupt"])
        self.assertEqual(only["listed"], 1)

    def test_quarantine_refuses_folder_inside_dataset(self):
        report = self._profile()
        with self.assertRaises(ValueError):
            quarantine_audio_files(report, self.root / "quarantine")
        with self.assertRaises(ValueError):
            quarantine_audio_files(report, self.base / "q",
                                   reasons=["bogus"])

    def test_manifest_with_missing_files(self):
        manifest = self.base / "m.csv"
        manifest.write_text(
            "path,label\ndata/dog/d1.wav,dog\ndata/dog/none.wav,dog\n"
            ",cat\ndata/cat/c1.wav,cat\n",
            encoding="utf-8",
        )
        report = profile_audio_dataset(manifest)
        self.assertEqual(report["status_counts"]["missing"], 2)
        self.assertEqual(report["summary"]["usable_files"], 2)
        self.assertTrue(report["loader_issues"])
        result = quarantine_audio_files(report, self.base / "qm")
        self.assertEqual(result["copied"], 0)
        self.assertEqual(result["listed"], 2)

    def test_single_class_is_not_ready(self):
        root = self.base / "one"
        write_wav(root / "only" / "a.wav")
        write_wav(root / "only" / "b.wav", frequency=600)
        report = profile_audio_dataset(root)
        self.assertEqual(report["readiness"]["status"], "not_ready")

    def test_clean_dataset_is_ready(self):
        root = self.base / "clean"
        for index in range(3):
            write_wav(root / "a" / f"{index}.wav", frequency=300 + index * 40)
            write_wav(root / "b" / f"{index}.wav", frequency=800 + index * 40)
        report = profile_audio_dataset(root)
        self.assertEqual(report["readiness"]["status"], "ready")
        self.assertEqual(report["quarantine_candidates"], [])

    def test_profiler_argument_validation(self):
        with self.assertRaises(ValueError):
            AudioProfiler(min_duration_seconds=-1)
        with self.assertRaises(ValueError):
            AudioProfiler(min_duration_seconds=1, max_duration_seconds=0.5)
        with self.assertRaises(ValueError):
            AudioProfiler(silence_threshold_dbfs=3)
        with self.assertRaises(ValueError):
            AudioProfiler(imbalance_ratio_threshold=1)
        with self.assertRaises(TypeError):
            AudioProfiler().profile("not a dataset")
        dataset = load_audio_dataset(self.root)
        with self.assertRaises(ValueError):
            profile_audio_dataset(dataset, path_column="x")

    def test_cli_writes_outputs(self):
        out = self.base / "cli"
        quarantine = self.base / "cliq"
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            code = main([str(self.root), "--output", str(out),
                         "--quarantine-dir", str(quarantine)])
        self.assertEqual(code, 0)
        self.assertIn("readiness", buffer.getvalue())
        self.assertTrue((out / "audio_profile.json").is_file())
        self.assertTrue((quarantine / "quarantine_manifest.csv").is_file())
        self.assertEqual(snapshot(self.root), self.before)


if __name__ == "__main__":
    unittest.main()
