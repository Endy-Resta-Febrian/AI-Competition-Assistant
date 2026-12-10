import csv
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from src.video import (
    VideoProfiler,
    load_video_dataset,
    profile_video_dataset,
    quarantine_video_files,
    save_video_profile,
    select_usable_records,
    write_synthetic_avi,
    write_synthetic_mkv,
    write_synthetic_mp4,
)
from src.video.video_profiler import main


def snapshot(root):
    return {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in sorted(root.rglob("*")) if path.is_file()
    }


class VideoProfilerTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)
        self.root = self.base / "data"
        for index in range(5):
            write_synthetic_avi(self.root / "walk" / f"w{index}.avi",
                                width=40, height=32, fps=10,
                                num_frames=20, seed=index)
        write_synthetic_mp4(self.root / "run" / "r0.mp4", width=64,
                            height=48, fps=25, num_frames=50)
        write_synthetic_mp4(self.root / "run" / "r1.mp4", width=64,
                            height=48, fps=25, num_frames=60,
                            rotation=90, with_audio=True)
        write_synthetic_mkv(self.root / "run" / "r2.mkv", width=64,
                            height=48, fps=25, duration_seconds=1.2)
        # problems
        write_synthetic_avi(self.root / "run" / "short.avi", width=32,
                            height=24, fps=10, num_frames=3, seed=50)
        write_synthetic_mp4(self.root / "run" / "tiny.mp4", width=16,
                            height=12, fps=3, num_frames=12)
        write_synthetic_mp4(self.root / "run" / "audio_only.mp4",
                            no_video=True, with_audio=True)
        (self.root / "run" / "broken.mp4").write_bytes(b"not a video" * 20)
        # exact duplicate inside one class, and a cross-label duplicate
        (self.root / "walk" / "w0_copy.avi").write_bytes(
            (self.root / "walk" / "w0.avi").read_bytes())
        (self.root / "run" / "w1_as_run.avi").write_bytes(
            (self.root / "walk" / "w1.avi").read_bytes())
        (self.root / "notes.txt").write_text("not a video")

    def tearDown(self):
        self.tmp.cleanup()

    def _report(self, **kwargs):
        return profile_video_dataset(self.root, profiler=VideoProfiler(
            **kwargs))

    def test_status_and_quality_flags(self):
        report = self._report()
        files = {r["relative_path"]: r for r in report["files"]}
        self.assertEqual(report["report_version"], "8.1")
        self.assertEqual(report["summary"]["total_entries"], 14)
        self.assertEqual(report["status_counts"]["no_video_stream"], 1)
        self.assertEqual(report["status_counts"]["corrupt"], 1)
        self.assertEqual(report["source"]["ignored_non_video_files"], 1)
        self.assertIn("too_short", files["run/short.avi"]["flags"])
        self.assertIn("too_few_frames", files["run/short.avi"]["flags"])
        self.assertIn("low_resolution", files["run/tiny.mp4"]["flags"])
        self.assertIn("low_fps", files["run/tiny.mp4"]["flags"])
        self.assertIn("rotated", files["run/r1.mp4"]["flags"])
        self.assertEqual(files["walk/w0.avi"]["flags"], ["duplicate"])
        self.assertIn("exact_duplicate", files["walk/w0_copy.avi"]["flags"])
        self.assertIn("cross_label_duplicate",
                      files["run/w1_as_run.avi"]["flags"])
        self.assertIn("cross_label_duplicate", files["walk/w1.avi"]["flags"])

    def test_metadata_and_statistics(self):
        report = self._report()
        metadata = report["metadata"]
        self.assertEqual(metadata["containers"]["avi"], 8)
        self.assertIn("rawvideo", metadata["video_codecs"])
        self.assertTrue(metadata["mixed_resolutions"])
        self.assertTrue(metadata["mixed_fps"])
        self.assertEqual(metadata["rotated_files"], 1)
        self.assertEqual(metadata["display_resolutions"]["48x64"], 1)
        self.assertEqual(metadata["orientation"]["portrait"], 1)
        self.assertEqual(metadata["has_audio"]["True"], 1)
        self.assertEqual(report["duration"]["overall"]["count"], 12)
        self.assertEqual(report["frames"]["overall"]["max"], 60.0)
        self.assertIn("walk", report["frames"]["per_label"])
        self.assertGreater(report["summary"]["total_frames"], 0)
        json.dumps(report)

    def test_labels_and_quarantine_candidates(self):
        report = self._report()
        labels = report["labels"]
        self.assertEqual(labels["n_classes"], 2)
        self.assertEqual(labels["counts"]["run"], 8)
        self.assertEqual(labels["counts"]["walk"], 6)
        reasons = {c["relative_path"]: c["reasons"]
                   for c in report["quarantine_candidates"]}
        self.assertEqual(reasons["run/broken.mp4"], ["corrupt"])
        self.assertEqual(reasons["run/audio_only.mp4"], ["no_video_stream"])
        self.assertIn("too_short", reasons["run/short.avi"])
        self.assertEqual(reasons["walk/w0_copy.avi"], ["exact_duplicate"])
        self.assertNotIn("walk/w0.avi", reasons)
        self.assertNotIn("run/tiny.mp4", reasons)
        self.assertEqual(report["duplicates"]["duplicate_groups"], 2)
        self.assertEqual(report["duplicates"]["cross_label_groups"], 1)
        usable = {r["relative_path"] for r in select_usable_records(report)}
        self.assertEqual(len(usable), report["summary"]["usable_files"])
        self.assertIn("walk/w0.avi", usable)
        self.assertNotIn("run/broken.mp4", usable)

    def test_sampling_hint_and_readiness(self):
        report = self._report()
        hint = report["sampling_hint"]
        self.assertEqual(hint["min_frames"], 12)
        self.assertEqual(hint["suggested_frames_per_clip"], 8)
        self.assertEqual(hint["coverage"]["8"], 1.0)
        self.assertLess(hint["coverage"]["32"], 1.0)
        readiness = report["readiness"]
        self.assertEqual(readiness["status"], "needs_review")
        text = " ".join(readiness["warnings"])
        self.assertIn("quarantine", text)
        self.assertIn("different labels", text)
        self.assertIn("rotation", text)
        self.assertIn("frame rates", text)
        self.assertIn("low resolution", text)

    def test_cross_split_duplicate_and_single_class_blocking(self):
        root = self.base / "splits"
        write_synthetic_avi(root / "train" / "a" / "x.avi", num_frames=20)
        (root / "test" / "a").mkdir(parents=True)
        (root / "test" / "a" / "x.avi").write_bytes(
            (root / "train" / "a" / "x.avi").read_bytes())
        report = profile_video_dataset(root)
        self.assertEqual(report["duplicates"]["cross_split_groups"], 1)
        self.assertEqual(report["readiness"]["status"], "not_ready")
        self.assertIn("Only one label class found.",
                      report["readiness"]["blocking"])
        self.assertTrue(any("leakage" in w
                            for w in report["readiness"]["warnings"]))

    def test_clean_dataset_is_ready(self):
        root = self.base / "clean"
        for index in range(2):
            write_synthetic_avi(root / "a" / f"{index}.avi", width=40,
                                height=32, num_frames=20, seed=index)
            write_synthetic_avi(root / "b" / f"{index}.avi", width=40,
                                height=32, num_frames=20, seed=10 + index)
        report = profile_video_dataset(root)
        self.assertEqual(report["readiness"]["status"], "ready")
        self.assertEqual(report["sampling_hint"]["suggested_frames_per_clip"],
                         16)

    def test_manifest_profile(self):
        manifest = self.base / "manifest.csv"
        manifest.write_text(
            "path,label,fold\ndata/walk/w2.avi,walk,train\n"
            "data/run/r0.mp4,run,valid\ndata/run/gone.mp4,run,train\n",
            encoding="utf-8")
        report = profile_video_dataset(manifest, split_column="fold")
        self.assertEqual(report["source"]["source_kind"], "manifest")
        self.assertEqual(report["status_counts"]["missing"], 1)
        self.assertEqual(report["labels"]["by_split"]["valid"], {"run": 1})
        self.assertEqual(
            {i["issue"] for i in report["loader_issues"]}, {"missing_file"})

    def test_save_and_quarantine_are_copy_only(self):
        before = snapshot(self.root)
        report = self._report()
        paths = save_video_profile(report, self.base / "out")
        loaded = json.loads(Path(paths["profile_json"]).read_text("utf-8"))
        self.assertEqual(loaded["summary"], report["summary"])
        with open(paths["files_csv"], encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), 14)
        self.assertIn("display_width", rows[0])
        result = quarantine_video_files(report, self.base / "quarantine")
        self.assertFalse(result["originals_modified"])
        self.assertEqual(result["listed"],
                         report["summary"]["quarantine_candidates"])
        self.assertTrue((self.base / "quarantine" / "files" / "run" /
                         "broken.mp4").is_file())
        self.assertEqual(snapshot(self.root), before)
        only = quarantine_video_files(report, self.base / "q2",
                                      reasons=["corrupt"])
        self.assertEqual(only["listed"], 1)

    def test_quarantine_guards(self):
        report = self._report()
        with self.assertRaises(ValueError):
            quarantine_video_files(report, self.root / "q")
        with self.assertRaises(ValueError):
            quarantine_video_files(report, self.base / "q",
                                   reasons=["blurry"])

    def test_invalid_configuration(self):
        for kwargs in ({"min_duration_seconds": -1},
                       {"max_duration_seconds": 0},
                       {"min_duration_seconds": 2, "max_duration_seconds": 1},
                       {"min_frames": 0}, {"min_side_pixels": 0},
                       {"min_fps": 0}, {"imbalance_ratio_threshold": 1},
                       {"min_samples_per_class": 0}):
            with self.assertRaises(ValueError):
                VideoProfiler(**kwargs)
        with self.assertRaises(TypeError):
            VideoProfiler().profile("not a dataset")
        with self.assertRaises(ValueError):
            profile_video_dataset(load_video_dataset(self.root),
                                  label_column="x")

    def test_cli(self):
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            code = main([str(self.root), "--output", str(self.base / "cli"),
                         "--quarantine-dir", str(self.base / "cq"),
                         "--max-duration", "5"])
        self.assertEqual(code, 0)
        text = buffer.getvalue()
        self.assertIn("Video dataset profile (Phase 8.1)", text)
        self.assertIn("frames/clip", text)
        self.assertTrue((self.base / "cli" / "video_profile.json").is_file())
        self.assertTrue((self.base / "cq" /
                         "quarantine_manifest.csv").is_file())


if __name__ == "__main__":
    unittest.main()
