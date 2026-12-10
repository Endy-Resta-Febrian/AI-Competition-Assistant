import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
from PIL import Image

from src.audio.audio_preprocessor import write_wav
from src.multimodal import (
    MultimodalPreprocessingConfig,
    MultimodalPreprocessingError,
    align_modality_tables,
    load_multimodal_dataset,
    load_prepared_multimodal,
    load_sample_arrays,
    normalize_sample_id,
    prepare_multimodal_dataset,
    write_aligned_manifest,
)
from src.multimodal import multimodal_preprocessor as mmp
from src.multimodal.multimodal_preprocessor import main
from src.video import VideoDecoderMissingError, write_synthetic_avi

RATE = 8000


def write_image(path, value=0):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (10, 6), (value, 10, 20)).save(path)


def write_audio(path, seconds=1.0, seed=0, ramp=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    count = int(round(seconds * RATE))
    if ramp:
        samples = np.linspace(0.0, 0.9, count) * (1.0 - 0.01 * seed)
    else:
        samples = np.sin(np.arange(count) * 0.05 * (seed + 1)) * 0.3
    if path.exists():
        path.unlink()
    write_wav(path, samples, RATE)


def write_video(path, seed=0, num_frames=10, fps=10.0):
    path.parent.mkdir(parents=True, exist_ok=True)
    write_synthetic_avi(path, width=8, height=8, num_frames=num_frames,
                        fps=fps, seed=seed)


def snapshot(root):
    return {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in sorted(root.rglob("*")) if path.is_file()
    }


MAPPING = {
    "text": "caption", "image": "image", "audio": "audio",
    "video": "video", "tabular": ["age", "colour"],
}
LOADER = {"modality_columns": MAPPING, "id_column": "id",
          "label_column": "label", "split_column": "split"}


def small_config(**overrides):
    values = {"image_size": 16, "video_num_frames": 4,
              "video_frame_size": 16, "compress": False}
    values.update(overrides)
    return MultimodalPreprocessingConfig(**values)


class Fixture(unittest.TestCase):
    """Twelve synthetic samples: ten train, two test (no tests here)."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)
        self.root = self.base / "data"
        self.rows = []
        for index in range(12):
            write_image(self.root / "img" / f"i{index}.png", index * 20)
            write_audio(self.root / "aud" / f"a{index}.wav", seed=index)
            write_video(self.root / "vid" / f"v{index}.avi", seed=index)
            self.rows.append({
                "id": f"s{index}",
                "caption": f"  Caption   number {index} ",
                "image": f"img/i{index}.png",
                "audio": f"aud/a{index}.wav",
                "video": f"vid/v{index}.avi",
                "age": str(index),
                "colour": "red" if index % 3 else "blue",
                "label": "cat" if index % 2 else "dog",
                "split": "test" if index >= 10 else "train",
            })

    def tearDown(self):
        self.tmp.cleanup()

    def manifest(self, edit=None, name="manifest.csv"):
        rows = [dict(r) for r in self.rows]
        if edit:
            edit(rows)
        path = self.root / name
        pd.DataFrame(rows).to_csv(path, index=False)
        return path

    def run_prepare(self, config=None, edit=None, out="out", **kwargs):
        loader = dict(LOADER)
        loader.update(kwargs)
        return prepare_multimodal_dataset(
            self.manifest(edit), self.base / out,
            config or small_config(), **loader)


class SampleIdAlignmentTest(unittest.TestCase):
    def test_normalize_sample_id(self):
        self.assertEqual(normalize_sample_id("  A1 "), "A1")
        self.assertEqual(normalize_sample_id("  A1 ", "none"), "  A1 ")
        self.assertEqual(normalize_sample_id(" A1 ", "casefold"), "a1")
        self.assertEqual(normalize_sample_id("x\\y/clip_01.wav", "stem"),
                         "clip_01")
        self.assertIsNone(normalize_sample_id(""))
        self.assertIsNone(normalize_sample_id(float("nan")))
        with self.assertRaises(ValueError):
            normalize_sample_id("a", "lower")

    def test_outer_and_inner_join(self):
        text = pd.DataFrame({"id": ["a", "b", "c", "c"],
                             "caption": ["x", "y", "z", "dup"],
                             "label": ["cat", "dog", "cat", "cat"],
                             "score": ["1", "2", "3", "3"]})
        audio = pd.DataFrame({"file": ["B", "C", "D", ""],
                              "audio": ["b.wav", "c.wav", "d.wav", "e.wav"],
                              "label": ["dog", "dog", "cat", "cat"],
                              "score": ["9", "9", "9", "9"]})
        aligned, report = align_modality_tables(
            {"text": text, "audio": audio},
            id_column={"text": "id", "audio": "file"},
            id_normalization="casefold")
        self.assertEqual(aligned["sample_id"].tolist(), ["a", "b", "c", "d"])
        self.assertEqual(aligned["source_text"].tolist(),
                         [True, True, True, False])
        self.assertEqual(aligned["source_audio"].tolist(),
                         [False, True, True, True])
        self.assertIn("text__score", aligned.columns)
        self.assertIn("audio__score", aligned.columns)
        self.assertEqual(report["renamed_columns"]["text.score"],
                         "text__score")
        self.assertEqual(report["sources"]["text"]["duplicate_ids"], ["c"])
        self.assertEqual(report["sources"]["audio"]["blank_ids"], 1)
        self.assertEqual(report["sources"]["audio"]["ids_missing_here"], 1)
        conflicts = [c["sample_id"] for c in report["conflicts"]]
        self.assertEqual(conflicts, ["c"])
        self.assertEqual(aligned.loc[aligned["sample_id"] == "c",
                                     "caption"].item(), "z")
        self.assertEqual(report["complete_samples"], 2)

        inner, report = align_modality_tables(
            {"text": text, "audio": audio},
            id_column={"text": "id", "audio": "file"},
            how="inner", id_normalization="casefold")
        self.assertEqual(inner["sample_id"].tolist(), ["b", "c"])
        self.assertEqual(report["aligned_samples"], 2)

    def test_collisions_errors_and_manifest_roundtrip(self):
        left = pd.DataFrame({"id": ["A", "a"], "caption": ["x", "y"]})
        right = pd.DataFrame({"id": ["a"], "image": ["i.png"]})
        _, report = align_modality_tables(
            {"left": left, "right": right}, id_normalization="casefold")
        self.assertEqual(
            report["sources"]["left"]["normalisation_collisions"],
            {"a": ["A", "a"]})
        with self.assertRaises(MultimodalPreprocessingError):
            align_modality_tables({"left": left})
        with self.assertRaises(MultimodalPreprocessingError):
            align_modality_tables({"left": left, "right": right},
                                  id_column="missing")
        with self.assertRaises(ValueError):
            align_modality_tables({"left": left, "right": right}, how="left")
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "left.csv"
            left.to_csv(csv_path, index=False)
            aligned, _ = align_modality_tables(
                {"left": csv_path, "right": right})
            target = write_aligned_manifest(aligned, Path(tmp) / "m.csv")
            self.assertTrue(target.is_file())
            with self.assertRaises(FileExistsError):
                write_aligned_manifest(aligned, target)


class ConfigTest(unittest.TestCase):
    def test_validation(self):
        config = MultimodalPreprocessingConfig()
        self.assertEqual(config.missing_policy["image"], "mask")
        self.assertEqual(config.missing_policy["text"], "impute")
        json.dumps(config.to_dict())
        bad = [
            {"missing_policy": {"image": "impute"}},
            {"missing_policy": {"smell": "drop"}},
            {"missing_policy": {"text": "guess"}},
            {"broken_asset_policy": "ignore"},
            {"required_modalities": ("smell",)},
            {"min_modalities": 0},
            {"valid_size": 1.0},
            {"image_size": 4},
            {"image_resize_mode": "none"},
            {"video_num_frames": 0},
            {"av_window_seconds": 0},
            {"av_mismatch_policy": "ignore"},
        ]
        for kwargs in bad:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises((ValueError, TypeError)):
                    MultimodalPreprocessingConfig(**kwargs)


class PrepareTest(Fixture):
    def test_end_to_end_outputs_shapes_and_leakage_rules(self):
        before = snapshot(self.root)
        self.manifest()
        before = snapshot(self.root)
        prepared = prepare_multimodal_dataset(
            self.root / "manifest.csv", self.base / "out", small_config(),
            **LOADER)
        self.assertEqual(snapshot(self.root), before)
        self.assertTrue(prepared.originals_unchanged)
        out = Path(prepared.output_dir)
        for name in ("samples.csv", "dropped.csv", "split_manifest.csv",
                     "preprocess_state.json", "audit_log.jsonl"):
            self.assertTrue((out / name).is_file(), name)
        samples = prepared.samples
        self.assertEqual(len(samples), 12)
        counts = samples["split"].value_counts().to_dict()
        self.assertEqual(counts, {"train": 8, "valid": 2, "test": 2})
        test = samples[samples["split"] == "test"]
        self.assertTrue(test["label"].isna().all())
        self.assertEqual(samples.loc[0, "caption"], "Caption number 0")

        shapes = set()
        for path in samples["arrays_path"]:
            arrays = load_sample_arrays(out, path)
            self.assertEqual(arrays["image"].shape, (16, 16, 3))
            self.assertEqual(arrays["video"].shape, (4, 16, 16, 3))
            self.assertEqual(arrays["video__timestamps"].shape, (4,))
            shapes.add((arrays["audio"].shape,
                        arrays["av__audio__video"].shape))
        self.assertEqual(shapes, {((16000,), (4, 8000))})

        state = prepared.state
        self.assertEqual(state["phase"], "9.2")
        self.assertEqual(state["state"]["fitted_on"], "train")
        self.assertFalse(state["state"]["uses_labels"])
        self.assertEqual(state["split"]["groups_crossing_splits"], 0)
        age = state["state"]["columns"]["age"]
        train_ages = [int(s[1:]) for s in samples.loc[
            samples["split"] == "train", "sample_id"]]
        self.assertAlmostEqual(age["median"], float(np.median(train_ages)))
        image_stats = state["state"]["columns"]["image"]
        self.assertEqual(image_stats["train_channel_stats"]["pixels"],
                         8 * 16 * 16)

        frame, saved_state = load_prepared_multimodal(out)
        self.assertEqual(frame["sample_id"].tolist(),
                         samples["sample_id"].tolist())
        self.assertEqual(saved_state["counts"]["kept"], 12)
        with self.assertRaises(ValueError):
            load_sample_arrays(out, "../data/manifest.csv")
        with self.assertRaises(FileExistsError):
            prepare_multimodal_dataset(self.root / "manifest.csv", out,
                                       small_config(), **LOADER)

    def test_missing_policies_impute_mask_and_drop(self):
        def edit(rows):
            rows[1]["caption"] = ""
            rows[2]["image"] = ""
            rows[3]["age"] = ""
            rows[3]["colour"] = ""
            rows[10]["caption"] = ""
            rows[11]["age"] = "1000"

        prepared = self.run_prepare(edit=edit)
        samples = prepared.samples.set_index("sample_id")
        self.assertEqual(samples.loc["s1", "caption"], "[NO_TEXT]")
        self.assertEqual(samples.loc["s1", "column_mask_caption"], 0)
        self.assertEqual(samples.loc["s1", "modality_mask_text"], 0)
        self.assertEqual(samples.loc["s2", "column_mask_image"], 0)
        arrays = load_sample_arrays(prepared.output_dir,
                                    samples.loc["s2", "arrays_path"])
        self.assertFalse(arrays["image"].any())
        median = prepared.state["state"]["columns"]["age"]["median"]
        self.assertEqual(samples.loc["s3", "age"], median)
        self.assertEqual(samples.loc["s3", "column_mask_age"], 0)
        self.assertEqual(samples.loc["s3", "colour"], "red")
        self.assertEqual(samples.loc["s11", "age"], 1000.0)
        self.assertLess(median, 100)

        masked = self.run_prepare(
            small_config(missing_policy={"text": "mask", "tabular": "mask"}),
            edit=edit, out="out_mask").samples.set_index("sample_id")
        self.assertTrue(pd.isna(masked.loc["s1", "caption"])
                        or masked.loc["s1", "caption"] == "")
        self.assertTrue(pd.isna(masked.loc["s3", "age"]))

        dropped = self.run_prepare(
            small_config(missing_policy={"text": "drop", "image": "drop"}),
            edit=edit, out="out_drop")
        reasons = dict(zip(dropped.dropped["sample_id"],
                           dropped.dropped["reasons"]))
        self.assertEqual(reasons, {"s1": "missing_text",
                                   "s2": "missing_image"})
        kept = dropped.samples.set_index("sample_id")
        self.assertIn("s10", kept.index)
        self.assertIn("test_kept:missing_text", kept.loc["s10", "flags"])
        self.assertIn("test_rows_kept_despite_policy", dropped.warnings)
        manifest = dropped.split_manifest.set_index("sample_id")
        self.assertFalse(manifest.loc["s1", "kept"])

    def test_required_and_min_modalities(self):
        def edit(rows):
            rows[4]["audio"] = ""
            for key in ("caption", "image", "audio", "video", "age",
                        "colour"):
                rows[5][key] = ""
            rows[5]["caption"] = "only text"

        prepared = self.run_prepare(
            small_config(required_modalities=("audio",), min_modalities=2),
            edit=edit)
        reasons = dict(zip(prepared.dropped["sample_id"],
                           prepared.dropped["reasons"]))
        self.assertIn("s4", reasons)
        self.assertIn("missing_required_modality", reasons["s4"])
        self.assertIn("s5", reasons)

    def test_broken_assets_quarantine_or_as_missing(self):
        (self.root / "img" / "broken.png").write_bytes(b"not an image")
        (self.root / "img" / "broken_test.png").write_bytes(b"")

        def edit(rows):
            rows[6]["image"] = "img/broken.png"
            rows[10]["image"] = "img/broken_test.png"

        prepared = self.run_prepare(edit=edit)
        reasons = dict(zip(prepared.dropped["sample_id"],
                           prepared.dropped["reasons"]))
        self.assertEqual(list(reasons), ["s6"])
        self.assertIn("corrupt_file", reasons["s6"])
        quarantine = Path(prepared.output_dir) / "quarantine"
        self.assertTrue(any(quarantine.rglob("broken.png")))
        self.assertTrue((self.root / "img" / "broken.png").is_file())
        test_row = prepared.samples.set_index("sample_id").loc["s10"]
        self.assertEqual(test_row["column_mask_image"], 0)
        self.assertIn("empty_file", test_row["flags"])

        lenient = self.run_prepare(
            small_config(broken_asset_policy="as_missing"), edit=edit,
            out="out_lenient")
        self.assertEqual(len(lenient.dropped), 0)
        row = lenient.samples.set_index("sample_id").loc["s6"]
        self.assertEqual(row["column_mask_image"], 0)
        self.assertEqual(row["modality_mask_image"], 0)

    def test_shared_content_stays_in_one_split(self):
        def edit(rows):
            for index in (0, 2, 4, 6):
                rows[index]["image"] = "img/i0.png"

        prepared = self.run_prepare(edit=edit)
        manifest = prepared.split_manifest.set_index("sample_id")
        groups = manifest.loc[["s0", "s2", "s4", "s6"], "group_id"]
        self.assertEqual(groups.nunique(), 1)
        splits = manifest.loc[["s0", "s2", "s4", "s6"], "split"]
        self.assertEqual(splits.nunique(), 1)
        self.assertEqual(prepared.state["split"]["groups_crossing_splits"], 0)

    def test_predefined_splits_and_cross_split_warning(self):
        def edit(rows):
            rows[8]["split"] = "validation"
            rows[9]["split"] = "dev"
            rows[9]["image"] = "img/i0.png"

        prepared = self.run_prepare(edit=edit)
        self.assertEqual(prepared.state["split"]["strategy"], "predefined")
        self.assertEqual(
            prepared.samples["split"].value_counts().to_dict(),
            {"train": 8, "valid": 2, "test": 2})
        self.assertIn("content_shared_across_predefined_splits",
                      prepared.warnings)

        def bad(rows):
            rows[0]["split"] = "holdout"

        with self.assertRaises(MultimodalPreprocessingError):
            self.run_prepare(edit=bad, out="out_bad")
        self.assertFalse((self.base / "out_bad").exists())

    def test_folder_output_must_be_outside_root(self):
        folder = self.base / "folder_data"
        for index, split in enumerate(("train", "train", "train", "test")):
            sample = folder / split / f"s{index}"
            write_image(sample / "image.png", index * 40)
            (sample / "text.txt").write_text(f"text {index}",
                                             encoding="utf-8")
        dataset = load_multimodal_dataset(folder, label_from_folder=False)
        with self.assertRaises(MultimodalPreprocessingError):
            prepare_multimodal_dataset(dataset, folder / "out",
                                       small_config())
        prepared = prepare_multimodal_dataset(dataset, self.base / "fout",
                                              small_config())
        self.assertEqual(len(prepared.samples), 4)
        with self.assertRaises(ValueError):
            prepare_multimodal_dataset(dataset, self.base / "x",
                                       small_config(), id_column="id")

    def test_video_decoder_missing_is_treated_as_missing(self):
        def missing(*args, **kwargs):
            raise VideoDecoderMissingError("no decoder")

        with mock.patch.object(mmp, "decode_clip", side_effect=missing):
            prepared = self.run_prepare()
        samples = prepared.samples
        self.assertEqual(len(samples), 12)
        self.assertTrue((samples["column_mask_video"] == 0).all())
        self.assertTrue(samples["flags"].str.contains(
            "video:decoder_missing").all())
        self.assertTrue(samples["av_coverage"].isna().all())

        with mock.patch.object(mmp, "decode_clip", side_effect=missing):
            strict = self.run_prepare(
                small_config(missing_policy={"video": "drop"}), out="o2")
        self.assertEqual(sorted(strict.samples["sample_id"]),
                         ["s10", "s11"])


class AudioVideoSyncTest(Fixture):
    def test_windows_follow_frame_timestamps(self):
        for index in range(12):
            write_audio(self.root / "aud" / f"a{index}.wav", ramp=True,
                        seed=index)
        config = small_config(
            audio_config=mmp.AudioPreprocessingConfig(
                target_sample_rate=RATE, length_mode="fixed",
                target_duration_seconds=1.0),
            av_window_seconds=0.1)
        prepared = self.run_prepare(config)
        row = prepared.samples.iloc[0]
        seed = int(row["sample_id"][1:])
        arrays = load_sample_arrays(prepared.output_dir, row["arrays_path"])
        windows = arrays["av__audio__video"]
        stamps = arrays["video__timestamps"]
        self.assertEqual(windows.shape, (4, 800))
        ramp = (np.linspace(0.0, 0.9, RATE) * (1.0 - 0.01 * seed)).astype(
            np.float32)
        for window, stamp in zip(windows, stamps):
            centre = int(round(stamp * RATE))
            self.assertAlmostEqual(float(window[400]), float(ramp[centre]),
                                   places=4)
        self.assertLessEqual(row["av_duration_gap_seconds"], 1e-6)
        self.assertGreater(row["av_coverage"], 0.8)

        def offset(rows):
            for item in rows:
                item["offset"] = "0.2"

        shifted = self.run_prepare(
            small_config(audio_config=config.audio_config,
                         av_window_seconds=0.1, av_offset_column="offset"),
            edit=offset, out="out_offset")
        row = shifted.samples.iloc[0]
        seed = int(row["sample_id"][1:])
        ramp = (np.linspace(0.0, 0.9, RATE) * (1.0 - 0.01 * seed)).astype(
            np.float32)
        arrays = load_sample_arrays(shifted.output_dir, row["arrays_path"])
        first = int(round((arrays["video__timestamps"][0] + 0.2) * RATE))
        self.assertAlmostEqual(float(arrays["av__audio__video"][0][400]),
                               float(ramp[first]), places=4)
        self.assertEqual(
            shifted.state["state"]["av_sync"]["offset_column"], "offset")

    def test_duration_mismatch_flag_and_drop(self):
        write_audio(self.root / "aud" / "a3.wav", seconds=3.0)
        write_audio(self.root / "aud" / "a11.wav", seconds=3.0)
        flagged = self.run_prepare().samples.set_index("sample_id")
        self.assertIn("av_duration_mismatch", flagged.loc["s3", "flags"])
        self.assertAlmostEqual(flagged.loc["s3", "av_duration_gap_seconds"],
                               2.0, places=3)
        self.assertNotIn("av_duration_mismatch", flagged.loc["s2", "flags"])

        strict = self.run_prepare(small_config(av_mismatch_policy="drop"),
                                  out="out_strict")
        self.assertEqual(strict.dropped["sample_id"].tolist(), ["s3"])
        kept = strict.samples.set_index("sample_id")
        self.assertIn("av_duration_mismatch", kept.loc["s11", "flags"])

        no_sync = self.run_prepare(small_config(av_sync=False), out="o3")
        arrays = load_sample_arrays(no_sync.output_dir,
                                    no_sync.samples.iloc[0]["arrays_path"])
        self.assertNotIn("av__audio__video", arrays)


class CliTest(Fixture):
    def test_main(self):
        manifest = self.manifest()
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            code = main([
                str(manifest), "--output", str(self.base / "cli"),
                "--modality", "text=caption", "--modality", "image=image",
                "--modality", "audio=audio", "--modality", "video=video",
                "--modality", "tabular=age,colour",
                "--id-column", "id", "--label-column", "label",
                "--split-column", "split", "--missing", "text=mask",
                "--image-size", "16", "--video-frames", "2",
                "--video-size", "16", "--audio-rate", "8000",
                "--audio-seconds", "0.5", "--av-window", "0.2",
            ])
        self.assertEqual(code, 0)
        output = buffer.getvalue()
        self.assertIn("Multimodal preprocessing (Phase 9.2)", output)
        self.assertIn("12 kept", output)
        state = json.loads((self.base / "cli" / "preprocess_state.json")
                           .read_text(encoding="utf-8"))
        self.assertEqual(state["config"]["missing_policy"]["text"], "mask")
        with self.assertRaises(ValueError):
            mmp._policy_args(["text"])


if __name__ == "__main__":
    unittest.main()
