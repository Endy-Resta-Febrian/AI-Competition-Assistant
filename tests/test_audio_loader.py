import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np
import pandas as pd

from src.audio.audio_loader import AudioDataset, load_audio_dataset


def write_wav(path, duration=0.2, sample_rate=8000, amplitude=0.3,
              frequency=440.0):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frames = int(round(duration * sample_rate))
    t = np.arange(frames) / sample_rate
    data = (amplitude * np.sin(2 * np.pi * frequency * t) * 32767).astype(
        "<i2"
    ).tobytes()
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(data)
    return path


class AudioLoaderFolderTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name) / "data"

    def tearDown(self):
        self.tmp.cleanup()

    def test_labels_from_class_folders(self):
        write_wav(self.root / "dog" / "a.wav")
        write_wav(self.root / "dog" / "b.wav", frequency=500)
        write_wav(self.root / "cat" / "c.wav", frequency=600)
        (self.root / "notes.txt").write_text("ignore me")
        dataset = load_audio_dataset(self.root)
        self.assertIsInstance(dataset, AudioDataset)
        self.assertEqual(dataset.source_kind, "folder")
        self.assertEqual(dataset.file_count, 3)
        self.assertEqual(dataset.label_column, "label")
        self.assertIsNone(dataset.split_column)
        self.assertEqual(dataset.labels, ["cat", "dog"])
        self.assertEqual(dataset.ignored_files, 1)
        self.assertEqual(
            list(dataset.dataframe["relative_path"]),
            ["cat/c.wav", "dog/a.wav", "dog/b.wav"],
        )
        self.assertTrue(dataset.dataframe["file_exists"].all())
        roles = {
            item["column"]: item["semantic_role"]
            for item in dataset.schema_profile["columns"]
        }
        self.assertEqual(roles["label"], "target")
        self.assertEqual(roles["relative_path"], "identifier")

    def test_split_folders_are_detected(self):
        write_wav(self.root / "train" / "yes" / "a.wav")
        write_wav(self.root / "train" / "no" / "b.wav")
        write_wav(self.root / "valid" / "yes" / "c.wav")
        write_wav(self.root / "test" / "d.wav")
        dataset = load_audio_dataset(self.root)
        frame = dataset.dataframe.set_index("relative_path")
        self.assertEqual(dataset.split_column, "split")
        self.assertEqual(frame.loc["train/yes/a.wav", "label"], "yes")
        self.assertEqual(frame.loc["valid/yes/c.wav", "split"], "valid")
        self.assertTrue(pd.isna(frame.loc["test/d.wav", "label"]))
        self.assertEqual(frame.loc["test/d.wav", "split"], "test")
        issues = [item["issue"] for item in dataset.issues]
        self.assertIn("no_label_folder", issues)

    def test_unsupported_audio_extensions_are_indexed_but_flagged(self):
        write_wav(self.root / "a" / "x.wav")
        (self.root / "a" / "y.m4a").write_bytes(b"\x00" * 10)
        dataset = load_audio_dataset(self.root)
        frame = dataset.dataframe.set_index("relative_path")
        self.assertFalse(frame.loc["a/y.m4a", "supported_extension"])
        self.assertTrue(frame.loc["a/x.wav", "supported_extension"])

    def test_label_from_folder_can_be_disabled(self):
        write_wav(self.root / "a" / "x.wav")
        dataset = load_audio_dataset(self.root, label_from_folder=False)
        self.assertIsNone(dataset.label_column)
        self.assertEqual(dataset.labels, [])

    def test_folder_without_audio_raises(self):
        self.root.mkdir(parents=True)
        (self.root / "readme.txt").write_text("x")
        with self.assertRaises(ValueError):
            load_audio_dataset(self.root)

    def test_missing_source_raises(self):
        with self.assertRaises(FileNotFoundError):
            load_audio_dataset(self.root / "missing")


class AudioLoaderManifestTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        write_wav(self.root / "clips" / "a.wav")
        write_wav(self.root / "clips" / "b.wav", frequency=550)

    def tearDown(self):
        self.tmp.cleanup()

    def _manifest(self, text, name="manifest.csv"):
        path = self.root / name
        path.write_text(text, encoding="utf-8")
        return path

    def test_manifest_with_default_label_column(self):
        manifest = self._manifest(
            "path,label,speaker\nclips/a.wav,yes,s1\nclips/b.wav,no,s2\n"
        )
        dataset = load_audio_dataset(manifest)
        self.assertEqual(dataset.source_kind, "manifest")
        self.assertEqual(dataset.label_column, "label")
        self.assertEqual(dataset.labels, ["no", "yes"])
        self.assertIn("speaker", dataset.dataframe.columns)
        self.assertTrue(dataset.dataframe["file_exists"].all())
        self.assertEqual(dataset.issues, [])
        self.assertEqual(dataset.root_dir, str(self.root.resolve()))

    def test_custom_columns_semicolon_and_backslashes(self):
        manifest = self._manifest(
            "file;target;fold\nclips\\a.wav;1;train\nclips/b.wav;0;valid\n"
        )
        dataset = load_audio_dataset(
            manifest, path_column="file", label_column="target",
            split_column="fold",
        )
        self.assertEqual(dataset.label_column, "target")
        self.assertEqual(dataset.split_column, "fold")
        self.assertTrue(dataset.dataframe["file_exists"].all())
        self.assertEqual(
            list(dataset.dataframe["relative_path"]),
            ["clips/a.wav", "clips/b.wav"],
        )

    def test_audio_root_and_absolute_paths(self):
        other = Path(self.tmp.name) / "meta"
        other.mkdir()
        manifest = other / "m.csv"
        absolute = (self.root / "clips" / "b.wav").resolve()
        manifest.write_text(
            f"path\nclips/a.wav\n{absolute.as_posix()}\n", encoding="utf-8"
        )
        dataset = load_audio_dataset(manifest, audio_root=self.root)
        self.assertTrue(dataset.dataframe["file_exists"].all())
        self.assertIsNone(dataset.label_column)

    def test_missing_files_empty_paths_and_duplicates_are_issues(self):
        manifest = self._manifest(
            "path,label\nclips/a.wav,yes\nclips/zzz.wav,no\n,no\n"
            "clips/a.wav,yes\nclips/b.wav,\nclips/c.aiff,no\n"
        )
        dataset = load_audio_dataset(manifest)
        issues = sorted({item["issue"] for item in dataset.issues})
        self.assertEqual(issues, [
            "duplicate_manifest_entry", "empty_path", "missing_file",
            "missing_label", "unsupported_extension",
        ])
        self.assertEqual(dataset.file_count, 6)
        self.assertEqual(int(dataset.dataframe["file_exists"].sum()), 3)

    def test_manifest_validation_errors(self):
        with self.assertRaises(ValueError):
            load_audio_dataset(self._manifest("", "empty.csv"))
        with self.assertRaises(ValueError):
            load_audio_dataset(self._manifest("file\nclips/a.wav\n", "x.csv"))
        with self.assertRaises(ValueError):
            load_audio_dataset(
                self._manifest("path\nclips/a.wav\n", "y.csv"),
                label_column="nope",
            )
        with self.assertRaises(ValueError):
            load_audio_dataset(
                self._manifest("path,audio_path\nclips/a.wav,x\n", "z.csv")
            )
        with self.assertRaises(ValueError):
            json_manifest = self.root / "m.json"
            json_manifest.write_text("{}")
            load_audio_dataset(json_manifest)
        with self.assertRaises(NotADirectoryError):
            load_audio_dataset(
                self._manifest("path\nclips/a.wav\n", "w.csv"),
                audio_root=self.root / "nope",
            )

    def test_loader_does_not_modify_files(self):
        manifest = self._manifest("path,label\nclips/a.wav,yes\n")
        before = (self.root / "clips" / "a.wav").read_bytes()
        manifest_before = manifest.read_bytes()
        load_audio_dataset(manifest)
        self.assertEqual((self.root / "clips" / "a.wav").read_bytes(), before)
        self.assertEqual(manifest.read_bytes(), manifest_before)


if __name__ == "__main__":
    unittest.main()
