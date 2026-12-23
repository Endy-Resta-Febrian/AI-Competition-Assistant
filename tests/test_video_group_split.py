"""Group-aware (for example per person) train/valid split for video."""
import csv
import importlib.util
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

from src.audio.audio_preprocessor import split_audio_train_valid
from src.video import (
    VideoFrameConfig,
    load_video_dataset,
    prepare_video_frames,
    video_frames,
    write_synthetic_avi,
)
from src.video.video_pipeline import main as pipeline_main
from src.video.video_preprocessor import main as frames_main
from src.video.video_temporal import _group_holdout

HAS_TORCH = importlib.util.find_spec("torch") is not None
NO_DECODERS = {"av": False, "cv2": False, "ffmpeg": False, "builtin": True}
LABELS = ("cheat", "normal")


def make_subjects(root, subjects=6, clips=2, split=""):
    """``class/subject_N/clip`` with every subject in both classes."""
    seed = 0
    for label in LABELS:
        for subject in range(subjects):
            for clip in range(clips):
                seed += 1
                write_synthetic_avi(
                    root / split / label / f"subject_{subject}" / f"side_{clip}.avi",
                    width=24, height=16, num_frames=10, seed=seed)
    return root


class GroupSplitHelperTest(unittest.TestCase):
    def records(self, subjects=8, clips=4):
        return [{"row": i, "label": LABELS[i % 2], "sha256": f"h{i}",
                 "group": f"s{i // clips}"} for i in range(subjects * clips)]

    def test_no_group_on_both_sides_for_many_seeds(self):
        records = self.records()
        group = {r["row"]: r["group"] for r in records}
        leaked_without_groups = 0
        for seed in range(10):
            result = split_audio_train_valid(records, seed=seed, group_key="group")
            train = {group[r] for r in result.train_rows}
            valid = {group[r] for r in result.valid_rows}
            self.assertFalse(train & valid)
            self.assertTrue(result.grouped and result.stratified)
            self.assertEqual(result.groups_crossing_splits, 0)
            self.assertEqual(result.group_count, 8)
            plain = split_audio_train_valid(records, seed=seed)
            leaked_without_groups += bool(
                {group[r] for r in plain.train_rows}
                & {group[r] for r in plain.valid_rows})
        self.assertEqual(leaked_without_groups, 10)

    def test_identical_files_join_their_groups(self):
        records = self.records(subjects=4)
        records[0]["sha256"] = records[-1]["sha256"]       # s0 and s3
        for seed in range(8):
            result = split_audio_train_valid(records, seed=seed, group_key="group")
            sides = {records[r]["group"]: "train" for r in result.train_rows}
            sides.update({records[r]["group"]: "valid" for r in result.valid_rows})
            self.assertEqual(sides["s0"], sides["s3"])
            self.assertEqual(result.group_count, 3)

    def test_missing_or_single_group_is_an_error(self):
        records = self.records()
        records[3]["group"] = " "
        with self.assertRaisesRegex(ValueError, "Row 3 has no 'group'"):
            split_audio_train_valid(records, group_key="group")
        single = [dict(r, group="only") for r in self.records()]
        with self.assertRaisesRegex(ValueError, "at least two"):
            split_audio_train_valid(single, group_key="group")

    def test_class_of_one_group_is_reported(self):
        records = self.records(subjects=4)
        for record in records:
            record["label"] = "rare" if record["group"] == "s0" else "common"
        notes = [w for seed in range(8) for w in split_audio_train_valid(
            records, seed=seed, group_key="group").warnings]
        self.assertTrue(any(w.startswith("classes_missing_in_train") for w in notes))

    def test_early_stopping_holdout_uses_whole_groups(self):
        records = self.records()
        keys = [f"k{r['row']}" for r in records]
        held, _ = _group_holdout(keys, [r["label"] for r in records],
                                 [r["group"] for r in records], 0.15, 1)
        inside = {r["group"] for k, r in zip(keys, records) if k in held}
        outside = {r["group"] for k, r in zip(keys, records) if k not in held}
        self.assertTrue(inside and outside)
        self.assertFalse(inside & outside)


class GroupedVideoTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.base = Path(cls._tmp.name)
        cls.root = make_subjects(cls.base / "data")

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def setUp(self):
        patcher = mock.patch.object(video_frames, "available_video_decoders",
                                    return_value=NO_DECODERS)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.config = VideoFrameConfig(frame_size=16, num_frames=4)

    def assert_separated(self, table):
        sides = table.groupby("group")["split"].nunique()
        self.assertEqual(len(sides), 6)
        self.assertEqual(set(sides), {1})
        self.assertEqual(set(table["split"]), {"train", "valid"})

    def test_folder_groups(self):
        result = prepare_video_frames(self.root, self.base / "folder",
                                      config=self.config, group_from_folder=True)
        self.assert_separated(result.split_manifest)
        self.assert_separated(pd.read_csv(result.paths["frames_manifest"]))
        self.assertEqual(sum(result.split["groups"].values()), 6)
        self.assertFalse(any("groups" in w for w in result.warnings))

    def test_ungrouped_folder_warns_and_keeps_the_old_split(self):
        result = prepare_video_frames(self.root, self.base / "plain",
                                      config=self.config)
        self.assertTrue(any("possible_groups_ignored" in w for w in result.warnings))
        self.assertEqual(result.split["strategy"], "stratified_shuffle_split")
        self.assertIsNone(result.split["group_column"])

    def test_manifest_group_column(self):
        manifest = self.base / "clips.csv"
        with manifest.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["path", "label", "person"])
            for path in sorted(self.root.rglob("*.avi")):
                writer.writerow([path.relative_to(self.base).as_posix(),
                                 path.parts[-3], path.parts[-2]])
        with redirect_stdout(io.StringIO()) as out:
            code = frames_main([str(manifest), "--output", str(self.base / "m"),
                                "--frame-size", "16", "--num-frames", "4",
                                "--group-column", "person"])
        self.assertEqual(code, 0)
        self.assertIn("groups {'train'", out.getvalue())
        self.assert_separated(pd.read_csv(self.base / "m" / "split_manifest.csv"))
        with self.assertRaisesRegex(ValueError, "does not exist"):
            load_video_dataset(manifest, group_column="nobody")
        with self.assertRaisesRegex(ValueError, "cannot be the path"):
            load_video_dataset(manifest, group_column="label")
        with self.assertRaises(ValueError):
            load_video_dataset(manifest, group_from_folder=True)
        with self.assertRaises(ValueError):
            load_video_dataset(self.root, group_column="person")

    def test_predefined_split_with_a_shared_person_warns(self):
        root = make_subjects(self.base / "fixed", subjects=2, clips=1, split="train")
        make_subjects(root, subjects=1, clips=2, split="valid")
        result = prepare_video_frames(root, self.base / "fixed_out",
                                      config=self.config, group_from_folder=True)
        self.assertEqual(result.split["strategy"], "predefined")
        self.assertIn("groups_cross_predefined_splits: 1", result.warnings)

    def test_folder_without_groups_is_an_error(self):
        root = self.base / "flat"
        write_synthetic_avi(root / "a" / "x.avi", num_frames=10)
        with self.assertRaisesRegex(ValueError, "found no folder"):
            load_video_dataset(root, group_from_folder=True)

    def test_pipeline_keeps_groups_apart_to_the_temporal_model(self):
        out = self.base / "pipe"
        args = ["--frame-size", "16", "--num-frames", "4", "--models",
                "logistic_regression", "--epochs", "2", "--device", "cpu",
                "--group-from-folder"]
        with redirect_stdout(io.StringIO()) as text:
            code = pipeline_main([str(self.root), "--output", str(out),
                                  "--temporal", "on" if HAS_TORCH else "off"] + args)
        self.assertEqual(code, 0)
        self.assertIn("Train/valid split: by group", text.getvalue())
        self.assert_separated(pd.read_csv(out / "features" / "features.csv"))
        report = json.loads((out / "pipeline_report.json").read_text(encoding="utf-8"))
        self.assertTrue(report["split"]["grouped"])
        self.assertEqual(report["split"]["groups_in_both"], 0)
        if HAS_TORCH:
            found = [p.read_text(encoding="utf-8") for p in (out / "temporal").rglob("*.json")]
            self.assertTrue(any("grouped by group" in t for t in found))
        # the split of an existing cache cannot be changed afterwards
        with redirect_stderr(io.StringIO()) as err:
            code = pipeline_main([str(out / "features"), "--output",
                                  str(self.base / "again")] + args)
        self.assertEqual(code, 2)
        self.assertIn("already fixed", err.getvalue())


if __name__ == "__main__":
    unittest.main()
