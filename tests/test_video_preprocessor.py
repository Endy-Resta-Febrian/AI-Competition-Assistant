import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

import numpy as np

from src.video import (
    VideoFrameConfig,
    VideoProfiler,
    load_clip_frames,
    load_frame_manifest,
    prepare_video_frames,
    synthetic_frames,
    write_synthetic_avi,
    write_synthetic_mp4,
)
from src.video import video_frames
from src.video.video_preprocessor import main, resolve_num_frames


NO_DECODERS = {"av": False, "cv2": False, "ffmpeg": False, "builtin": True}


def snapshot(root):
    return {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in sorted(root.rglob("*")) if path.is_file()
    }


class VideoFramePreparationTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)
        self.root = self.base / "data"
        for index in range(5):
            write_synthetic_avi(self.root / "walk" / f"w{index}.avi",
                                width=40, height=32, num_frames=20,
                                seed=index)
            write_synthetic_avi(self.root / "run" / f"r{index}.avi",
                                width=48, height=32, num_frames=24,
                                seed=20 + index, codec="mjpeg")
        # duplicate pair: must stay in one split
        (self.root / "walk" / "w0_copy.avi").write_bytes(
            (self.root / "walk" / "w0.avi").read_bytes())
        # problems
        write_synthetic_avi(self.root / "run" / "black.avi",
                            frames=np.zeros((12, 32, 40, 3), np.uint8))
        write_synthetic_avi(self.root / "walk" / "frozen.avi",
                            frames=synthetic_frames(12, 40, 32, static=True))
        write_synthetic_mp4(self.root / "run" / "needs_decoder.mp4",
                            num_frames=20)
        (self.root / "run" / "broken.avi").write_bytes(b"x" * 300)

    def tearDown(self):
        self.tmp.cleanup()

    def _prepare(self, name="out", config=None, **kwargs):
        with mock.patch.object(video_frames, "available_video_decoders",
                               return_value=NO_DECODERS):
            return prepare_video_frames(
                self.root, self.base / name,
                config=config or VideoFrameConfig(frame_size=32), **kwargs)

    def test_end_to_end_outputs(self):
        before = snapshot(self.root)
        result = self._prepare()
        state = result.state
        self.assertEqual(state["phase"], "8.2")
        self.assertEqual(state["num_frames"], 8)
        self.assertEqual(state["frame_shape"], [8, 32, 32, 3])
        self.assertEqual(state["decoders_used"], {"builtin": 12})
        self.assertTrue(result.originals_unchanged)
        self.assertEqual(snapshot(self.root), before)
        for key in ("frames_manifest", "split_manifest",
                    "quarantine_manifest", "state_json", "audit_log"):
            self.assertTrue(Path(result.paths[key]).is_file(), key)
        reasons = dict(zip(result.quarantine["relative_path"],
                           result.quarantine["reasons"]))
        self.assertEqual(reasons["run/black.avi"], "black_video")
        self.assertEqual(reasons["run/needs_decoder.mp4"], "decoder_missing")
        self.assertEqual(reasons["run/broken.avi"], "corrupt")
        self.assertNotIn("walk/frozen.avi", reasons)
        frozen = result.frames.set_index("relative_path").loc[
            "walk/frozen.avi"]
        self.assertIn("frozen_video", frozen["flags"])
        self.assertTrue(any("pip install av" in w for w in result.warnings))
        self.assertTrue(
            (self.base / "out" / "quarantine" / "files" / "run" /
             "black.avi").is_file())

    def test_split_is_grouped_and_stats_are_train_only(self):
        result = self._prepare()
        splits = dict(zip(result.split_manifest["relative_path"],
                          result.split_manifest["split"]))
        self.assertEqual(splits["walk/w0.avi"], splits["walk/w0_copy.avi"])
        self.assertEqual(result.split["groups_crossing_splits"], 0)
        self.assertEqual(result.state["seed"], 42)
        stats = result.state["train_channel_stats"]
        self.assertEqual(stats["train_clips"],
                         result.state["counts"]["train_clips"])
        self.assertEqual(len(stats["mean_rgb"]), 3)
        train = result.frames[result.frames["split"] == "train"]
        stacked = np.concatenate([
            load_clip_frames(result.output_dir, path)["frames"]
            for path in train["frames_path"]
        ]).reshape(-1, 3) / 255.0
        np.testing.assert_allclose(stats["mean_rgb"], stacked.mean(axis=0),
                                   atol=1e-9)
        again = self._prepare("out2")
        self.assertEqual(list(again.split_manifest["split"]),
                         list(result.split_manifest["split"]))

    def test_cache_round_trip(self):
        result = self._prepare()
        frame, state = load_frame_manifest(result.output_dir)
        self.assertEqual(len(frame), len(result.frames))
        clip = load_clip_frames(result.output_dir, frame["frames_path"][0])
        self.assertEqual(clip["frames"].shape, (8, 32, 32, 3))
        self.assertEqual(clip["frames"].dtype, np.uint8)
        self.assertEqual(len(clip["timestamps"]), 8)
        self.assertEqual(state["num_frames"], 8)
        with self.assertRaises(ValueError):
            load_clip_frames(result.output_dir, "../outside.npz")
        with self.assertRaises(FileNotFoundError):
            load_frame_manifest(self.base)

    def test_test_split_labels_are_dropped(self):
        root = self.base / "splits"
        for index in range(3):
            write_synthetic_avi(root / "train" / "a" / f"{index}.avi",
                                num_frames=10, seed=index)
            write_synthetic_avi(root / "train" / "b" / f"{index}.avi",
                                num_frames=10, seed=10 + index)
        write_synthetic_avi(root / "valid" / "a" / "v.avi", num_frames=10,
                            seed=30)
        write_synthetic_avi(root / "valid" / "b" / "v.avi", num_frames=10,
                            seed=31)
        write_synthetic_avi(root / "test" / "secret" / "t.avi",
                            num_frames=10, seed=40)
        result = prepare_video_frames(
            root, self.base / "split_out",
            config=VideoFrameConfig(num_frames=4, frame_size=16))
        self.assertEqual(result.split["strategy"], "predefined")
        test_rows = result.frames[result.frames["split"] == "test"]
        self.assertEqual(len(test_rows), 1)
        self.assertTrue(test_rows["label"].isna().all())
        self.assertEqual(result.state["test_labels_ignored"], 1)
        split_text = Path(result.paths["split_manifest"]).read_text("utf-8")
        test_line = [line for line in split_text.splitlines()
                     if ",test," in line][0]
        self.assertNotIn("secret,", test_line.split(",test,")[1])
        self.assertTrue(test_rows["frames_path"].iloc[0].startswith(
            "frames/test/"))

    def test_resolve_num_frames_uses_train_metadata(self):
        config = VideoFrameConfig()
        self.assertEqual(resolve_num_frames(config, [
            {"num_frames": 40}, {"num_frames": 33}])[0], 32)
        self.assertEqual(resolve_num_frames(config, [
            {"num_frames": 12}])[0], 8)
        self.assertEqual(resolve_num_frames(config, [
            {"num_frames": 5}])[0], 5)
        self.assertEqual(resolve_num_frames(config, [{}])[0], 16)
        fixed = VideoFrameConfig(num_frames=6)
        self.assertEqual(resolve_num_frames(fixed, [])[0], 6)

    def test_guards_and_config_validation(self):
        with self.assertRaises(ValueError):
            prepare_video_frames(self.root, self.root / "inside")
        busy = self.base / "busy"
        busy.mkdir()
        (busy / "x.txt").write_text("x")
        with self.assertRaises(FileExistsError):
            prepare_video_frames(self.root, busy)
        with self.assertRaises(ValueError):
            prepare_video_frames(self.root, self.base / "q",
                                 quarantine_reasons=["blurry"])
        for kwargs in ({"num_frames": 0}, {"num_frames": "many"},
                       {"sampling": "random"}, {"frame_size": 4},
                       {"resize_mode": "zoom"}, {"decoder": "x"},
                       {"frame_size": (32,)}):
            with self.assertRaises(ValueError):
                VideoFrameConfig(**kwargs)
        with self.assertRaises(TypeError):
            prepare_video_frames(self.root, self.base / "t", config={})

    def test_no_decodable_training_clip_explains_install(self):
        root = self.base / "mp4only"
        for offset, label in enumerate(("a", "b")):
            for index in range(3):
                write_synthetic_mp4(root / label / f"{index}.mp4",
                                    width=40 + 8 * offset,
                                    num_frames=20 + index)
        with mock.patch.object(video_frames, "available_video_decoders",
                               return_value=NO_DECODERS):
            with self.assertRaises(ValueError) as ctx:
                prepare_video_frames(root, self.base / "mp4_out")
        self.assertIn("pip install av", str(ctx.exception))

    def test_exact_duplicate_quarantine_option_and_cli(self):
        result = self._prepare(
            "dup", quarantine_reasons=(
                "missing", "empty", "corrupt", "exact_duplicate"),
            profiler=VideoProfiler(min_frames=8))
        self.assertIn("walk/w0_copy.avi",
                      set(result.quarantine["relative_path"]))
        buffer = io.StringIO()
        with mock.patch.object(video_frames, "available_video_decoders",
                               return_value=NO_DECODERS), \
                redirect_stdout(buffer):
            code = main([str(self.root), "--output", str(self.base / "cli"),
                         "--num-frames", "4", "--frame-size", "16",
                         "--quarantine-frozen"])
        self.assertEqual(code, 0)
        self.assertIn("Video frame extraction (Phase 8.2)",
                      buffer.getvalue())
        state = json.loads((self.base / "cli" / "frames_state.json")
                           .read_text("utf-8"))
        self.assertEqual(state["num_frames"], 4)
        quarantine = (self.base / "cli" / "quarantine_manifest.csv"
                      ).read_text("utf-8")
        self.assertIn("frozen_video", quarantine)


if __name__ == "__main__":
    unittest.main()
