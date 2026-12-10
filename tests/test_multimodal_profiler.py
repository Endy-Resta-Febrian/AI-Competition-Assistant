import csv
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
    MultimodalProfiler,
    load_multimodal_dataset,
    profile_multimodal_dataset,
    quarantine_multimodal_samples,
    save_multimodal_profile,
    select_usable_samples,
)
from src.multimodal.multimodal_profiler import main
from src.video import write_synthetic_avi, write_synthetic_mp4


def write_image(path, value=0):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (8, 6), (value, 10, 20)).save(path)


def write_audio(path, seed=0):
    samples = np.sin(np.arange(400) * 0.05 * (seed + 1)) * 0.3
    write_wav(path, samples, 8000)


def snapshot(root):
    return {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in sorted(root.rglob("*")) if path.is_file()
    }


MAPPING = {
    "text": "caption", "image": "image", "audio": "audio",
    "video": "video", "tabular": ["age"],
}


class MultimodalFixture(unittest.TestCase):
    """Shared synthetic manifest (no tests of its own)."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)
        self.root = self.base / "data"
        for index in range(6):
            write_image(self.root / "img" / f"i{index}.png", index * 30)
            write_audio(self.root / "aud" / f"a{index}.wav", index)
        write_synthetic_avi(self.root / "vid" / "v0.avi", width=8,
                            height=8, num_frames=3, seed=0)
        write_synthetic_avi(self.root / "vid" / "v1.avi", width=8,
                            height=8, num_frames=3, seed=1)
        write_synthetic_mp4(self.root / "vid" / "audio_only.mp4",
                            no_video=True, with_audio=True)
        (self.root / "img" / "broken.png").write_bytes(b"not an image")
        (self.root / "img" / "empty.png").write_bytes(b"")
        (self.root / "txt").mkdir()
        (self.root / "txt" / "t.txt").write_text(
            "  Same   Caption ", encoding="utf-8")
        (self.root / "txt" / "bad.txt").write_bytes(b"\xff\xfe\xfa bad")
        rows = [
            # id, caption, image, audio, video, age, label, split
            ("s0", "a cat on a mat", "img/i0.png", "aud/a0.wav",
             "vid/v0.avi", "3", "cat", "train"),
            ("s1", "a dog in a park", "img/i1.png", "aud/a1.wav",
             "vid/v1.avi", "4", "dog", "train"),
            # caption duplicates s2/s3 (file vs inline, normalised)
            ("s2", "same caption", "img/i2.png", "aud/a2.wav", None,
             "5", "cat", "train"),
            ("s3", "txt/t.txt", "img/i3.png", None, None, "6", "dog",
             "test"),
            # broken assets
            ("s4", "broken image", "img/broken.png", "aud/a4.wav", None,
             "7", "cat", "train"),
            ("s5", "missing image", "img/nope.png", None,
             "vid/audio_only.mp4", None, "dog", "train"),
            ("s6", "txt/bad.txt", "img/empty.png", None, None, None,
             "cat", "valid"),
            # image i1 reused by another sample in another split
            ("s7", "reused image", "img/i1.png", "aud/a5.wav", None,
             "8", "dog", "valid"),
            # exact duplicate sample of s0 (same label) and a
            # cross-label duplicate of s1
            ("s8", "a cat on a mat", "img/i0.png", "aud/a0.wav",
             "vid/v0.avi", "3", "cat", "train"),
            ("s9", "a dog in a park", "img/i1.png", "aud/a1.wav",
             "vid/v1.avi", "4", "cat", "train"),
        ]
        self.manifest = self.root / "manifest.csv"
        pd.DataFrame(rows, columns=[
            "id", "caption", "image", "audio", "video", "age", "label",
            "split"]).to_csv(self.manifest, index=False)
        self.profiler = MultimodalProfiler(min_group_size=1)

    def tearDown(self):
        self.tmp.cleanup()

    def report(self, profiler=None):
        return profile_multimodal_dataset(
            self.manifest, profiler=profiler or self.profiler,
            modality_columns=MAPPING)

    def by_id(self, report):
        return {s["sample_id"]: s for s in report["samples"]}


class MultimodalProfilerTest(MultimodalFixture):
    def test_report_is_json_serialisable_and_read_only(self):
        before = snapshot(self.root)
        report = self.report()
        json.dumps(report)
        self.assertEqual(report["report_version"], "9.1")
        self.assertEqual(report["summary"]["total_samples"], 10)
        self.assertEqual(before, snapshot(self.root))

    def test_asset_statuses_and_broken_paths(self):
        report = self.report()
        assets = {
            (a["sample_id"], a["column"]): a for a in report["assets"]}
        self.assertEqual(assets[("s0", "image")]["status"], "ok")
        self.assertEqual(assets[("s0", "image")]["details"]["width"], 8)
        self.assertEqual(assets[("s0", "audio")]["status"], "ok")
        self.assertEqual(assets[("s0", "video")]["status"], "ok")
        self.assertEqual(assets[("s0", "caption")]["details"]["source"],
                         "inline")
        self.assertEqual(assets[("s3", "caption")]["details"]["source"],
                         "file")
        self.assertEqual(assets[("s4", "image")]["status"], "corrupt")
        self.assertEqual(assets[("s5", "image")]["status"], "missing")
        self.assertEqual(assets[("s5", "video")]["status"],
                         "no_video_stream")
        self.assertEqual(assets[("s6", "image")]["status"], "empty")
        self.assertEqual(assets[("s6", "caption")]["status"], "corrupt")
        self.assertEqual(assets[("s2", "video")]["status"], "absent")
        broken = {(b["sample_id"], b["column"])
                  for b in report["broken_assets"]}
        self.assertEqual(broken, {
            ("s4", "image"), ("s5", "image"), ("s5", "video"),
            ("s6", "image"), ("s6", "caption")})
        self.assertEqual(report["asset_status_counts"]["missing"], 1)
        self.assertEqual(report["summary"]["broken_assets"], 5)

    def test_availability_and_missing_rates(self):
        report = self.report()
        image = report["columns"]["image"]
        self.assertAlmostEqual(image["missing_rate"], 0.0)
        self.assertAlmostEqual(image["broken_rate"], 0.3)
        self.assertAlmostEqual(image["availability_rate"], 0.7)
        video = report["columns"]["video"]
        self.assertAlmostEqual(video["missing_rate"], 0.5)
        self.assertAlmostEqual(video["availability_rate"], 0.4)
        age = report["columns"]["age"]
        self.assertAlmostEqual(age["missing_rate"], 0.2)
        self.assertEqual(age["modality"], "tabular")
        self.assertAlmostEqual(
            image["availability_by_split"]["valid"], 0.5)
        modality = report["modalities"]["audio"]
        self.assertEqual(modality["samples_available"], 7)
        self.assertEqual(
            set(report["modalities"]),
            {"text", "image", "audio", "video", "tabular"})

    def test_modality_combinations(self):
        report = self.report()
        samples = self.by_id(report)
        self.assertEqual(samples["s0"]["combination"],
                         "text+image+audio+video+tabular")
        self.assertEqual(samples["s3"]["combination"],
                         "text+image+tabular")
        self.assertEqual(samples["s6"]["combination"], "none")
        counts = report["combinations"]["counts"]
        self.assertEqual(counts["text+image+audio+video+tabular"], 4)
        self.assertEqual(sum(counts.values()), 10)
        self.assertEqual(report["summary"]["complete_samples"], 4)
        self.assertIn("train", report["combinations"]["by_split"])

    def test_cross_sample_duplicates_and_leakage(self):
        report = self.report()
        groups = report["duplicates"]["asset_groups"]
        text_group = next(
            g for g in groups if g["kind"] == "text"
            and set(g["sample_ids"]) == {"s2", "s3"})
        self.assertTrue(text_group["cross_split"])
        self.assertTrue(text_group["cross_label"])
        image_group = next(
            g for g in groups if "img/i1.png" in g["relative_paths"])
        self.assertEqual(set(image_group["sample_ids"]),
                         {"s1", "s7", "s9"})
        self.assertTrue(image_group["cross_split"])
        leakage = report["leakage"]
        self.assertGreaterEqual(leakage["cross_split_asset_groups"], 2)
        self.assertIn("image", leakage["cross_split_asset_groups_by_modality"])
        samples = self.by_id(report)
        self.assertIn("shares_asset_across_splits", samples["s7"]["flags"])

    def test_duplicate_samples(self):
        report = self.report()
        groups = report["duplicates"]["sample_groups"]
        same = next(g for g in groups if g["sample_ids"] == ["s0", "s8"])
        self.assertFalse(same["cross_label"])
        self.assertEqual(same["kept"], "s0")
        cross = next(g for g in groups if g["sample_ids"] == ["s1", "s9"])
        self.assertTrue(cross["cross_label"])
        self.assertIsNone(cross["kept"])
        samples = self.by_id(report)
        self.assertIn("exact_duplicate_sample",
                      samples["s8"]["quarantine_reasons"])
        self.assertNotIn("exact_duplicate_sample",
                         samples["s0"]["quarantine_reasons"])
        self.assertIn("cross_label_duplicate",
                      samples["s1"]["quarantine_reasons"])
        self.assertIn("cross_label_duplicate",
                      samples["s9"]["quarantine_reasons"])

    def test_cross_modality_duplicate(self):
        frame = pd.read_csv(self.manifest, dtype=str)
        frame.loc[2, "video"] = "img/i2.png"
        frame.to_csv(self.manifest, index=False)
        report = self.report()
        self.assertGreaterEqual(
            report["duplicates"]["cross_modality_asset_groups"], 1)
        self.assertTrue(any(
            "cross_modality" in w or "different modalities" in w
            for w in report["readiness"]["warnings"]))

    def test_labels_and_imbalance(self):
        report = self.report()
        labels = report["labels"]
        self.assertEqual(labels["counts"], {"cat": 6, "dog": 4})
        self.assertEqual(labels["n_classes"], 2)
        self.assertAlmostEqual(labels["imbalance_ratio"], 1.5)
        self.assertFalse(labels["is_imbalanced"])
        self.assertEqual(labels["by_split"]["test"], {"dog": 1})

    def test_quarantine_reasons_and_usable(self):
        report = self.report()
        samples = self.by_id(report)
        self.assertEqual(samples["s4"]["quarantine_reasons"],
                         ["corrupt_file"])
        self.assertEqual(samples["s5"]["quarantine_reasons"],
                         ["missing_file", "no_video_stream"])
        self.assertIn("too_few_modalities",
                      samples["s6"]["quarantine_reasons"])
        usable = {s["sample_id"] for s in select_usable_samples(report)}
        self.assertEqual(usable, {"s0", "s2", "s3", "s7"})
        self.assertEqual(report["summary"]["usable_samples"], 4)

    def test_required_modalities(self):
        report = self.report(MultimodalProfiler(
            required_modalities=["video"], min_group_size=1))
        samples = self.by_id(report)
        self.assertIn("missing_required_modality",
                      samples["s2"]["quarantine_reasons"])
        self.assertEqual(samples["s2"]["missing_required_modalities"],
                         ["video"])
        with self.assertRaises(ValueError):
            MultimodalProfiler(required_modalities=["smell"])

    def test_label_and_split_dependent_missingness(self):
        report = self.report()
        leakage = report["leakage"]
        # audio: cat 5/6 available, dog 2/4 available
        audio = next(i for i in leakage["label_dependent_missingness"]
                     if i["column"] == "audio")
        self.assertAlmostEqual(audio["gap"], 5 / 6 - 0.5)
        split_items = {i["column"]: i
                       for i in leakage["split_dependent_missingness"]}
        self.assertIn("test", split_items["audio"]["unavailable_in_splits"])
        # with the default min_group_size=5 the tiny groups are skipped
        default = self.report(MultimodalProfiler())
        self.assertEqual(
            default["leakage"]["label_dependent_missingness"], [])

    def test_readiness(self):
        report = self.report()
        self.assertEqual(report["readiness"]["status"], "needs_review")
        warnings = " ".join(report["readiness"]["warnings"])
        self.assertIn("quarantine", warnings)
        self.assertIn("leakage", warnings)
        self.assertIn("modality combinations", warnings)

        clean = self.base / "clean.csv"
        pd.DataFrame({
            "id": ["a", "b", "c", "d"],
            "image": [f"data/img/i{i}.png" for i in range(4)],
            "label": ["x", "y", "x", "y"],
        }).to_csv(clean, index=False)
        report = profile_multimodal_dataset(
            clean, profiler=MultimodalProfiler(min_group_size=1))
        self.assertEqual(report["readiness"]["status"], "ready")

        one_class = self.base / "one.csv"
        pd.DataFrame({
            "image": ["data/img/i0.png", "data/img/i1.png"],
            "label": ["x", "x"],
        }).to_csv(one_class, index=False)
        report = profile_multimodal_dataset(one_class)
        self.assertEqual(report["readiness"]["status"], "not_ready")

        broken = self.base / "broken.csv"
        pd.DataFrame({
            "image": ["data/img/broken.png", "data/img/nope.png"],
            "label": ["x", "y"],
        }).to_csv(broken, index=False)
        report = profile_multimodal_dataset(
            broken, profiler=MultimodalProfiler(
                required_modalities=["image"]))
        self.assertEqual(report["readiness"]["status"], "not_ready")
        self.assertIn("No usable samples.", report["readiness"]["blocking"])

    def test_dependency_missing_is_not_quarantined(self):
        frame = pd.read_csv(self.manifest, dtype=str)
        (self.root / "aud" / "x.mp3").write_bytes(b"ID3" + b"\x00" * 64)
        frame.loc[3, "audio"] = "aud/x.mp3"
        frame.to_csv(self.manifest, index=False)
        with mock.patch(
                "src.audio.audio_inspector._try_import", return_value=None):
            report = self.report()
        assets = {
            (a["sample_id"], a["column"]): a for a in report["assets"]}
        self.assertEqual(assets[("s3", "audio")]["status"],
                         "dependency_missing")
        samples = self.by_id(report)
        self.assertEqual(samples["s3"]["quarantine_reasons"], [])
        self.assertEqual(samples["s3"]["dependency_missing_assets"],
                         ["audio"])
        self.assertTrue(any("backend" in w
                            for w in report["readiness"]["warnings"]))

    def test_no_hash_disables_file_duplicates(self):
        report = self.report(MultimodalProfiler(
            compute_hash=False, min_group_size=1))
        kinds = {g["kind"] for g in report["duplicates"]["asset_groups"]}
        self.assertEqual(kinds, {"text"})

    def test_folder_dataset(self):
        folder = self.base / "folder"
        for index, (split, label) in enumerate(
                [("train", "cat"), ("train", "dog"), ("test", None)]):
            parts = [split] + ([label] if label else []) + [f"s{index}"]
            sample = folder.joinpath(*parts)
            write_image(sample / "image.png", index)
            (sample / "text.txt").write_text(f"text {index}")
            if index != 2:
                write_audio(sample / "audio.wav", index)
        before = snapshot(folder)
        report = profile_multimodal_dataset(
            folder, profiler=MultimodalProfiler(min_group_size=1))
        self.assertEqual(report["source"]["source_kind"], "folder")
        self.assertEqual(report["summary"]["total_samples"], 3)
        split_items = {i["column"]: i for i in
                       report["leakage"]["split_dependent_missingness"]}
        self.assertEqual(split_items["audio"]["unavailable_in_splits"],
                         ["test"])
        self.assertEqual(before, snapshot(folder))

    def test_profile_argument_validation(self):
        with self.assertRaises(TypeError):
            MultimodalProfiler().profile("not a dataset")
        dataset = load_multimodal_dataset(
            self.manifest, modality_columns=MAPPING)
        with self.assertRaises(ValueError):
            profile_multimodal_dataset(dataset, label_column="label")
        for kwargs in ({"min_modalities": 0}, {"max_missing_rate": 2},
                       {"missingness_gap_threshold": 0},
                       {"min_group_size": 0},
                       {"imbalance_ratio_threshold": 1},
                       {"min_samples_per_class": 0}):
            with self.assertRaises(ValueError):
                MultimodalProfiler(**kwargs)


class MultimodalPersistenceTest(MultimodalFixture):
    """Saving, quarantine, and CLI."""

    def test_save_profile(self):
        report = self.report()
        paths = save_multimodal_profile(report, self.base / "out")
        data = json.loads(Path(paths["profile_json"]).read_text("utf-8"))
        self.assertEqual(data["summary"]["total_samples"], 10)
        with open(paths["samples_csv"], encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), 10)
        with open(paths["assets_csv"], encoding="utf-8") as handle:
            assets = list(csv.DictReader(handle))
        self.assertEqual(len(assets), 40)
        with open(paths["quarantine_candidates_csv"],
                  encoding="utf-8") as handle:
            candidates = list(csv.DictReader(handle))
        self.assertEqual(len(candidates),
                         report["summary"]["quarantine_candidates"])

    def test_quarantine_copies_only(self):
        before = snapshot(self.root)
        report = self.report()
        result = quarantine_multimodal_samples(report, self.base / "q")
        self.assertFalse(result["originals_modified"])
        self.assertEqual(before, snapshot(self.root))
        self.assertEqual(result["samples_listed"],
                         report["summary"]["quarantine_candidates"])
        copied = self.base / "q" / "files" / "img" / "broken.png"
        self.assertTrue(copied.is_file())
        self.assertTrue((self.root / "img" / "broken.png").is_file())
        with open(result["manifest_csv"], encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        missing = [r for r in rows if r["original_path"].endswith(
            "nope.png")]
        self.assertEqual(missing[0]["copied"], "False")
        sample_files = sorted((self.base / "q" / "samples").glob("*.json"))
        self.assertEqual(len(sample_files), result["samples_listed"])
        record = json.loads(sample_files[0].read_text("utf-8"))
        self.assertIn("tabular_values", record)

    def test_quarantine_reason_filter(self):
        report = self.report()
        result = quarantine_multimodal_samples(
            report, self.base / "q", reasons=["corrupt_file"])
        # s4 (corrupt image) and s6 (undecodable text file)
        self.assertEqual(result["samples_listed"], 2)
        with self.assertRaises(ValueError):
            quarantine_multimodal_samples(
                report, self.base / "q2", reasons=["nope"])

    def test_quarantine_inside_folder_root_is_refused(self):
        folder = self.base / "folder"
        write_image(folder / "cat" / "a" / "image.png")
        (folder / "dog" / "b").mkdir(parents=True)
        (folder / "dog" / "b" / "image.png").write_bytes(b"bad")
        report = profile_multimodal_dataset(folder)
        with self.assertRaises(ValueError):
            quarantine_multimodal_samples(report, folder / "quarantine")

    def test_cli(self):
        out = self.base / "cli"
        stdout = io.StringIO()
        with redirect_stdout(stdout):
            code = main([
                str(self.manifest), "--output", str(out),
                "--modality", "text=caption", "--modality", "image=image",
                "--modality", "audio=audio", "--modality", "video=video",
                "--modality", "tabular=age",
                "--required", "image",
                "--quarantine-dir", str(self.base / "cli_q"),
            ])
        self.assertEqual(code, 0)
        text = stdout.getvalue()
        self.assertIn("Multimodal dataset profile (Phase 9.1)", text)
        self.assertIn("originals unchanged", text)
        self.assertTrue((out / "multimodal_profile.json").is_file())
        self.assertTrue(
            (self.base / "cli_q" / "quarantine_manifest.csv").is_file())
        with self.assertRaises(SystemExit), redirect_stdout(io.StringIO()):
            import contextlib
            with contextlib.redirect_stderr(io.StringIO()):
                main([str(self.root), "--output", str(out),
                      "--modality", "image=x"])


if __name__ == "__main__":
    unittest.main()
