import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.video import (
    write_synthetic_avi,
    write_synthetic_mkv,
    write_synthetic_mp4,
)
from src.video.video_loader import VideoDataset, load_video_dataset


def write_clip(path, seed=0):
    return write_synthetic_avi(path, width=8, height=8, num_frames=3,
                               seed=seed)


class VideoLoaderFolderTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name) / "data"

    def tearDown(self):
        self.tmp.cleanup()

    def test_labels_from_class_folders(self):
        write_clip(self.root / "dog" / "a.avi")
        write_clip(self.root / "dog" / "b.avi", seed=1)
        write_clip(self.root / "cat" / "c.avi", seed=1)
        (self.root / "notes.txt").write_text("ignore me")
        dataset = load_video_dataset(self.root)
        self.assertIsInstance(dataset, VideoDataset)
        self.assertEqual(dataset.source_kind, "folder")
        self.assertEqual(dataset.file_count, 3)
        self.assertEqual(dataset.label_column, "label")
        self.assertIsNone(dataset.split_column)
        self.assertEqual(dataset.labels, ["cat", "dog"])
        self.assertEqual(dataset.ignored_files, 1)
        self.assertEqual(
            list(dataset.dataframe["relative_path"]),
            ["cat/c.avi", "dog/a.avi", "dog/b.avi"],
        )
        self.assertTrue(dataset.dataframe["file_exists"].all())
        roles = {
            item["column"]: item["semantic_role"]
            for item in dataset.schema_profile["columns"]
        }
        self.assertEqual(roles["label"], "target")
        self.assertEqual(roles["relative_path"], "identifier")

    def test_split_folders_are_detected(self):
        write_clip(self.root / "train" / "yes" / "a.avi")
        write_clip(self.root / "train" / "no" / "b.avi")
        write_clip(self.root / "valid" / "yes" / "c.avi")
        write_clip(self.root / "test" / "d.avi")
        dataset = load_video_dataset(self.root)
        frame = dataset.dataframe.set_index("relative_path")
        self.assertEqual(dataset.split_column, "split")
        self.assertEqual(frame.loc["train/yes/a.avi", "label"], "yes")
        self.assertEqual(frame.loc["valid/yes/c.avi", "split"], "valid")
        self.assertTrue(pd.isna(frame.loc["test/d.avi", "label"]))
        self.assertEqual(frame.loc["test/d.avi", "split"], "test")
        issues = [item["issue"] for item in dataset.issues]
        self.assertIn("no_label_folder", issues)

    def test_unsupported_video_extensions_are_indexed_but_flagged(self):
        write_clip(self.root / "a" / "x.avi")
        (self.root / "a" / "y.gif").write_bytes(b"\x00" * 10)
        dataset = load_video_dataset(self.root)
        frame = dataset.dataframe.set_index("relative_path")
        self.assertFalse(frame.loc["a/y.gif", "supported_extension"])
        self.assertTrue(frame.loc["a/x.avi", "supported_extension"])

    def test_all_native_containers_and_upper_case_extensions(self):
        write_synthetic_mp4(self.root / "run" / "a.MP4")
        write_synthetic_mp4(self.root / "run" / "b.mov", brand="qt  ")
        write_synthetic_mkv(self.root / "walk" / "c.mkv")
        write_synthetic_mkv(self.root / "walk" / "d.webm", doc_type="webm")
        (self.root / "walk" / "e.mpg").write_bytes(b"\x00\x00\x01\xba")
        (self.root / "walk" / "thumb.jpg").write_bytes(b"\xff\xd8")
        dataset = load_video_dataset(self.root)
        frame = dataset.dataframe.set_index("relative_path")
        self.assertEqual(dataset.file_count, 5)
        self.assertEqual(dataset.ignored_files, 1)
        self.assertEqual(frame.loc["run/a.MP4", "extension"], ".mp4")
        self.assertTrue(frame["supported_extension"].all())
        self.assertEqual(dataset.labels, ["run", "walk"])

    def test_label_from_folder_can_be_disabled(self):
        write_clip(self.root / "a" / "x.avi")
        dataset = load_video_dataset(self.root, label_from_folder=False)
        self.assertIsNone(dataset.label_column)
        self.assertEqual(dataset.labels, [])

    def test_folder_without_video_raises(self):
        self.root.mkdir(parents=True)
        (self.root / "readme.txt").write_text("x")
        with self.assertRaises(ValueError):
            load_video_dataset(self.root)

    def test_missing_source_raises(self):
        with self.assertRaises(FileNotFoundError):
            load_video_dataset(self.root / "missing")


class VideoLoaderManifestTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        write_clip(self.root / "clips" / "a.avi")
        write_clip(self.root / "clips" / "b.avi", seed=1)

    def tearDown(self):
        self.tmp.cleanup()

    def _manifest(self, text, name="manifest.csv"):
        path = self.root / name
        path.write_text(text, encoding="utf-8")
        return path

    def test_manifest_with_default_label_column(self):
        manifest = self._manifest(
            "path,label,speaker\nclips/a.avi,yes,s1\nclips/b.avi,no,s2\n"
        )
        dataset = load_video_dataset(manifest)
        self.assertEqual(dataset.source_kind, "manifest")
        self.assertEqual(dataset.label_column, "label")
        self.assertEqual(dataset.labels, ["no", "yes"])
        self.assertIn("speaker", dataset.dataframe.columns)
        self.assertTrue(dataset.dataframe["file_exists"].all())
        self.assertEqual(dataset.issues, [])
        self.assertEqual(dataset.root_dir, str(self.root.resolve()))

    def test_custom_columns_semicolon_and_backslashes(self):
        manifest = self._manifest(
            "file;target;fold\nclips\\a.avi;1;train\nclips/b.avi;0;valid\n"
        )
        dataset = load_video_dataset(
            manifest, path_column="file", label_column="target",
            split_column="fold",
        )
        self.assertEqual(dataset.label_column, "target")
        self.assertEqual(dataset.split_column, "fold")
        self.assertTrue(dataset.dataframe["file_exists"].all())
        self.assertEqual(
            list(dataset.dataframe["relative_path"]),
            ["clips/a.avi", "clips/b.avi"],
        )

    def test_video_root_and_absolute_paths(self):
        other = Path(self.tmp.name) / "meta"
        other.mkdir()
        manifest = other / "m.csv"
        absolute = (self.root / "clips" / "b.avi").resolve()
        manifest.write_text(
            f"path\nclips/a.avi\n{absolute.as_posix()}\n", encoding="utf-8"
        )
        dataset = load_video_dataset(manifest, video_root=self.root)
        self.assertTrue(dataset.dataframe["file_exists"].all())
        self.assertIsNone(dataset.label_column)

    def test_missing_files_empty_paths_and_duplicates_are_issues(self):
        manifest = self._manifest(
            "path,label\nclips/a.avi,yes\nclips/zzz.avi,no\n,no\n"
            "clips/a.avi,yes\nclips/b.avi,\nclips/c.vob,no\n"
        )
        dataset = load_video_dataset(manifest)
        issues = sorted({item["issue"] for item in dataset.issues})
        self.assertEqual(issues, [
            "duplicate_manifest_entry", "empty_path", "missing_file",
            "missing_label", "unsupported_extension",
        ])
        self.assertEqual(dataset.file_count, 6)
        self.assertEqual(int(dataset.dataframe["file_exists"].sum()), 3)

    def test_manifest_validation_errors(self):
        with self.assertRaises(ValueError):
            load_video_dataset(self._manifest("", "empty.csv"))
        with self.assertRaises(ValueError):
            load_video_dataset(self._manifest("file\nclips/a.avi\n", "x.csv"))
        with self.assertRaises(ValueError):
            load_video_dataset(
                self._manifest("path\nclips/a.avi\n", "y.csv"),
                label_column="nope",
            )
        with self.assertRaises(ValueError):
            load_video_dataset(
                self._manifest("path,video_path\nclips/a.avi,x\n", "z.csv")
            )
        with self.assertRaises(ValueError):
            json_manifest = self.root / "m.json"
            json_manifest.write_text("{}")
            load_video_dataset(json_manifest)
        with self.assertRaises(NotADirectoryError):
            load_video_dataset(
                self._manifest("path\nclips/a.avi\n", "w.csv"),
                video_root=self.root / "nope",
            )

    def test_loader_does_not_modify_files(self):
        manifest = self._manifest("path,label\nclips/a.avi,yes\n")
        before = (self.root / "clips" / "a.avi").read_bytes()
        manifest_before = manifest.read_bytes()
        load_video_dataset(manifest)
        self.assertEqual((self.root / "clips" / "a.avi").read_bytes(), before)
        self.assertEqual(manifest.read_bytes(), manifest_before)


if __name__ == "__main__":
    unittest.main()
