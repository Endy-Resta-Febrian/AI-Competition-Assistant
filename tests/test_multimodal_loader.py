import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from src.audio.audio_preprocessor import write_wav
from src.multimodal import (
    MultimodalDataset,
    infer_modality_columns,
    load_multimodal_dataset,
    modality_for_extension,
)
from src.video import write_synthetic_avi


def write_image(path, value=0):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (8, 6), (value, 10, 20)).save(path)


def write_audio(path, seed=0):
    samples = np.sin(np.arange(400) * 0.05 * (seed + 1)) * 0.3
    write_wav(path, samples, 8000)


def write_video(path, seed=0):
    write_synthetic_avi(path, width=8, height=8, num_frames=3, seed=seed)


def snapshot(root):
    return {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in sorted(root.rglob("*")) if path.is_file()
    }


class ModalityHelpersTest(unittest.TestCase):
    def test_modality_for_extension(self):
        self.assertEqual(modality_for_extension(".PNG"), "image")
        self.assertEqual(modality_for_extension(".gif"), "image")
        self.assertEqual(modality_for_extension(".wav"), "audio")
        self.assertEqual(modality_for_extension(".mp4"), "video")
        self.assertEqual(modality_for_extension(".webm"), "video")
        self.assertEqual(modality_for_extension(".txt"), "text")
        self.assertEqual(modality_for_extension(".json"), "tabular")
        self.assertEqual(modality_for_extension(".heic"), "image")
        self.assertIsNone(modality_for_extension(".xyz"))
        self.assertIsNone(modality_for_extension(""))

    def test_infer_modality_columns(self):
        frame = pd.DataFrame({
            "photo": ["a/1.jpg", "a/2.png", None],
            "snd": ["x.wav", "y.flac", "z.mp3"],
            "clip": ["v.mp4", None, None],
            "caption": ["red", "blue", "green"],
            "opinion_raw": [
                "this product is great and works well",
                "terrible quality, broke after one day",
                "okay for the price but nothing special",
            ],
            "notes_file": ["n1.txt", "n2.txt", "n3.md"],
            "price": ["1.5", "2", "3"],
            "colour": ["r", "g", "b"],
            "label": ["a", "b", "a"],
        })
        mapping, reasons = infer_modality_columns(frame, exclude=["label"])
        self.assertEqual(mapping["image"], ("photo",))
        self.assertEqual(mapping["audio"], ("snd",))
        self.assertEqual(mapping["video"], ("clip",))
        self.assertEqual(
            set(mapping["text"]), {"caption", "opinion_raw", "notes_file"})
        self.assertEqual(set(mapping["tabular"]), {"price", "colour"})
        self.assertNotIn("label", reasons)
        self.assertEqual(reasons["opinion_raw"]["rule"], "long_strings")
        self.assertEqual(reasons["caption"]["rule"], "column_name")
        self.assertEqual(reasons["photo"]["rule"], "file_extension")


class MultimodalManifestLoaderTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)
        self.root = self.base / "data"
        write_image(self.root / "img" / "a.png", 10)
        write_image(self.root / "img" / "b.jpg", 20)
        write_audio(self.root / "aud" / "a.wav")
        write_video(self.root / "vid" / "a.avi")
        (self.root / "txt").mkdir(parents=True)
        (self.root / "txt" / "b.txt").write_text(
            "text stored in a file", encoding="utf-8")
        self.manifest = self.root / "manifest.csv"
        pd.DataFrame({
            "id": ["s1", "s2", "s3", "s4"],
            "caption": ["a red square", "txt/b.txt", None, "fourth"],
            "image": ["img/a.png", "img/b.jpg", "img/missing.png", None],
            "audio": ["aud/a.wav", None, None, "aud/a.wav"],
            "video": ["vid/a.avi", None, "vid/a.txt", None],
            "age": ["3", "4", None, "5"],
            "city": ["x", "y", "x", None],
            "label": ["cat", "dog", None, "cat"],
            "split": ["train", "train", "valid", "test"],
        }).to_csv(self.manifest, index=False)

    def tearDown(self):
        self.tmp.cleanup()

    def load(self, **kwargs):
        mapping = {
            "text": "caption", "image": ["image"], "audio": "audio",
            "video": "video", "tabular": ["age", "city"],
        }
        return load_multimodal_dataset(
            self.manifest, modality_columns=mapping, **kwargs)

    def test_explicit_mapping_builds_samples_and_assets(self):
        before = snapshot(self.root)
        dataset = self.load()
        self.assertIsInstance(dataset, MultimodalDataset)
        self.assertEqual(dataset.source_kind, "manifest")
        self.assertEqual(dataset.sample_count, 4)
        self.assertEqual(dataset.id_column, "id")
        self.assertEqual(dataset.label_column, "label")
        self.assertEqual(dataset.split_column, "split")
        self.assertEqual(dataset.labels, ["cat", "dog"])
        self.assertEqual(
            dataset.modalities,
            ["text", "image", "audio", "video", "tabular"])
        self.assertEqual(list(dataset.dataframe["sample_id"]),
                         ["s1", "s2", "s3", "s4"])
        self.assertTrue(
            pd.api.types.is_numeric_dtype(dataset.dataframe["age"]))
        self.assertEqual(dataset.modality_inference["mode"], "explicit")
        # 4 samples x 4 non-tabular columns
        self.assertEqual(len(dataset.assets), 16)
        assets = dataset.assets.set_index(["sample_id", "column"])
        self.assertTrue(assets.loc[("s1", "caption"), "inline"])
        self.assertFalse(assets.loc[("s2", "caption"), "inline"])
        self.assertTrue(assets.loc[("s2", "caption"), "file_exists"])
        self.assertFalse(assets.loc[("s3", "caption"), "present"])
        self.assertFalse(assets.loc[("s3", "image"), "file_exists"])
        self.assertEqual(assets.loc[("s1", "image"), "relative_path"],
                         "img/a.png")
        self.assertFalse(assets.loc[("s3", "video"), "supported_extension"])
        issues = {(i["issue"], i.get("sample_id")) for i in dataset.issues}
        self.assertIn(("missing_file", "s3"), issues)
        self.assertIn(("unsupported_extension", "s3"), issues)
        self.assertIn(("missing_label", "s3"), issues)
        self.assertEqual(before, snapshot(self.root))

    def test_inferred_mapping_matches_explicit_one(self):
        dataset = load_multimodal_dataset(self.manifest)
        self.assertEqual(dataset.modality_inference["mode"], "inferred")
        self.assertEqual(dataset.columns_for("image"), ["image"])
        self.assertEqual(dataset.columns_for("audio"), ["audio"])
        self.assertEqual(dataset.columns_for("video"), ["video"])
        self.assertEqual(dataset.columns_for("text"), ["caption"])
        self.assertEqual(set(dataset.columns_for("tabular")), {"age", "city"})

    def test_generated_ids_and_duplicate_ids(self):
        frame = pd.read_csv(self.manifest, dtype=str)
        frame = frame.drop(columns=["id"])
        frame.to_csv(self.manifest, index=False)
        dataset = self.load()
        self.assertEqual(dataset.id_column, "sample_id")
        self.assertEqual(dataset.dataframe["sample_id"].iloc[2], "row_2")

        frame["key"] = ["k1", "k1", "k2", "k3"]
        frame.to_csv(self.manifest, index=False)
        dataset = self.load(id_column="key")
        issues = [i for i in dataset.issues
                  if i["issue"] == "duplicate_sample_id"]
        self.assertEqual(len(issues), 1)
        self.assertEqual(issues[0]["row"], 1)

    def test_data_root_and_absolute_paths(self):
        other = self.base / "manifests"
        other.mkdir()
        frame = pd.read_csv(self.manifest, dtype=str)
        frame.loc[0, "image"] = str((self.root / "img" / "a.png").resolve())
        path = other / "m.csv"
        frame.to_csv(path, index=False)
        dataset = load_multimodal_dataset(
            path, data_root=self.root,
            modality_columns={"image": "image", "audio": "audio"},
        )
        assets = dataset.assets.set_index(["sample_id", "column"])
        self.assertTrue(assets.loc[("s1", "image"), "file_exists"])
        self.assertTrue(assets.loc[("s2", "image"), "file_exists"])
        self.assertEqual(dataset.modalities, ["image", "audio"])
        with self.assertRaises(NotADirectoryError):
            load_multimodal_dataset(path, data_root=self.base / "nope")

    def test_windows_separators_are_accepted(self):
        frame = pd.read_csv(self.manifest, dtype=str)
        frame.loc[0, "image"] = "img\\a.png"
        frame.to_csv(self.manifest, index=False)
        dataset = self.load()
        assets = dataset.assets.set_index(["sample_id", "column"])
        self.assertTrue(assets.loc[("s1", "image"), "file_exists"])

    def test_validation_errors(self):
        with self.assertRaises(ValueError):
            load_multimodal_dataset(
                self.manifest, modality_columns={"smell": "image"})
        with self.assertRaises(ValueError):
            load_multimodal_dataset(
                self.manifest, modality_columns={"image": "nope"})
        with self.assertRaises(ValueError):
            load_multimodal_dataset(
                self.manifest,
                modality_columns={"image": "image", "video": "image"})
        with self.assertRaises(ValueError):
            load_multimodal_dataset(
                self.manifest, modality_columns={"text": "label"})
        with self.assertRaises(ValueError):
            load_multimodal_dataset(self.manifest, label_column="nope")
        with self.assertRaises(ValueError):
            load_multimodal_dataset(
                self.manifest, label_column="split", split_column="split")
        with self.assertRaises(FileNotFoundError):
            load_multimodal_dataset(self.base / "missing.csv")
        bad = self.base / "m.tsv"
        bad.write_text("a\tb\n1\t2\n")
        with self.assertRaises(ValueError):
            load_multimodal_dataset(bad)
        empty = self.base / "empty.csv"
        empty.write_text("")
        with self.assertRaises(ValueError):
            load_multimodal_dataset(empty)
        header_only = self.base / "header.csv"
        header_only.write_text("image,label\n")
        with self.assertRaises(ValueError):
            load_multimodal_dataset(header_only)

    def test_semicolon_manifest(self):
        path = self.root / "semi.csv"
        path.write_text(
            "id;image;label\ns1;img/a.png;cat\ns2;img/b.jpg;dog\n",
            encoding="utf-8")
        dataset = load_multimodal_dataset(path)
        self.assertEqual(dataset.columns_for("image"), ["image"])
        self.assertEqual(dataset.labels, ["cat", "dog"])

    def test_schema_profile_roles(self):
        dataset = self.load()
        roles = {
            item["column"]: item["semantic_role"]
            for item in dataset.schema_profile["columns"]
        }
        self.assertEqual(roles["label"], "target")
        self.assertEqual(roles["sample_id"], "identifier")
        self.assertEqual(roles["image"], "identifier")


class MultimodalFolderLoaderTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name) / "data"

    def tearDown(self):
        self.tmp.cleanup()

    def sample(self, relative, image=True, audio=False, video=False,
               text=None, meta=None, seed=0):
        folder = self.root / relative
        folder.mkdir(parents=True, exist_ok=True)
        if image:
            write_image(folder / "image.png", seed)
        if audio:
            write_audio(folder / "audio.wav", seed)
        if video:
            write_video(folder / "clip.avi", seed)
        if text is not None:
            (folder / "text.txt").write_text(text, encoding="utf-8")
        if meta is not None:
            (folder / "meta.json").write_text(json.dumps(meta))
        return folder

    def test_split_label_and_modalities_from_folders(self):
        self.sample("train/cat/s1", audio=True, text="meow",
                    meta={"age": 2, "colour": "black"})
        self.sample("train/dog/s2", video=True, text="woof",
                    meta={"age": 5}, seed=1)
        self.sample("valid/dog/s3", text="bark", seed=2)
        self.sample("test/s4", meta={"label": "cat"}, seed=3)
        (self.root / "README.md").write_text("not a sample")
        (self.root / "train" / "cat" / "s1" / "notes.xyz").write_text("x")
        before = snapshot(self.root)
        dataset = load_multimodal_dataset(self.root)
        self.assertEqual(dataset.source_kind, "folder")
        self.assertEqual(dataset.sample_count, 4)
        self.assertEqual(dataset.id_column, "sample_id")
        self.assertEqual(dataset.label_column, "label")
        self.assertEqual(dataset.split_column, "split")
        self.assertEqual(
            dataset.modalities,
            ["text", "image", "audio", "video", "tabular"])
        self.assertEqual(dataset.columns_for("tabular"), ["age", "colour"])
        frame = dataset.dataframe.set_index("sample_id")
        self.assertEqual(frame.loc["train/cat/s1", "label"], "cat")
        self.assertEqual(frame.loc["train/cat/s1", "split"], "train")
        self.assertEqual(frame.loc["test/s4", "label"], "cat")
        self.assertEqual(frame.loc["test/s4", "split"], "test")
        self.assertEqual(frame.loc["train/dog/s2", "video"],
                         "train/dog/s2/clip.avi")
        self.assertTrue(pd.isna(frame.loc["valid/dog/s3", "audio"]))
        self.assertEqual(frame.loc["train/dog/s2", "age"], 5)
        self.assertEqual(dataset.ignored_files, 2)
        issues = [i["issue"] for i in dataset.issues]
        self.assertIn("file_outside_sample_folder", issues)
        self.assertEqual(before, snapshot(self.root))

    def test_class_folders_without_split(self):
        self.sample("cat/a")
        self.sample("dog/b", seed=1)
        dataset = load_multimodal_dataset(self.root)
        self.assertIsNone(dataset.split_column)
        self.assertEqual(dataset.labels, ["cat", "dog"])
        dataset = load_multimodal_dataset(self.root, label_from_folder=False)
        self.assertIsNone(dataset.label_column)

    def test_multiple_files_of_one_modality(self):
        folder = self.sample("cat/a")
        write_image(folder / "back.png", 99)
        write_image(folder / "front.png", 98)
        dataset = load_multimodal_dataset(self.root)
        self.assertEqual(dataset.columns_for("image"),
                         ["image", "image_2", "image_3"])
        row = dataset.dataframe.iloc[0]
        self.assertEqual(row["image"], "cat/a/image.png")
        self.assertEqual(row["image_2"], "cat/a/back.png")
        issues = [i["issue"] for i in dataset.issues]
        self.assertIn("multiple_files_for_modality", issues)

    def test_json_edge_cases(self):
        folder = self.sample("cat/a", meta={
            "label": "dog", "nested": {"x": 1}, "text": "clash", "w": 1.5})
        dataset = load_multimodal_dataset(self.root)
        row = dataset.dataframe.iloc[0]
        self.assertEqual(row["label"], "cat")
        self.assertEqual(row["tabular_text"], "clash")
        self.assertNotIn("nested", dataset.dataframe.columns)
        issues = [i["issue"] for i in dataset.issues]
        self.assertIn("label_conflict", issues)
        self.assertIn("nested_tabular_values_skipped", issues)
        (folder / "meta.json").write_text("[1, 2]")
        dataset = load_multimodal_dataset(self.root)
        issues = [i["issue"] for i in dataset.issues]
        self.assertIn("unreadable_tabular_file", issues)

    def test_nested_and_deep_folders_are_reported(self):
        self.sample("cat/a")
        self.sample("cat/a/inner", seed=1)
        self.sample("dog/x/y/b", seed=2)
        dataset = load_multimodal_dataset(self.root)
        issues = [i["issue"] for i in dataset.issues]
        self.assertIn("nested_sample_folders", issues)
        self.assertIn("deep_nesting", issues)
        frame = dataset.dataframe.set_index("sample_id")
        self.assertEqual(frame.loc["dog/x/y/b", "label"], "dog")

    def test_folder_errors(self):
        self.root.mkdir(parents=True)
        (self.root / "a.png").write_bytes(b"x")
        with self.assertRaises(ValueError):
            load_multimodal_dataset(self.root)
        self.sample("cat/a")
        with self.assertRaises(ValueError):
            load_multimodal_dataset(
                self.root, modality_columns={"image": "x"})
        with self.assertRaises(ValueError):
            load_multimodal_dataset(self.root, data_root=self.root)


if __name__ == "__main__":
    unittest.main()
