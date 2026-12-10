import shutil
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest import mock

import numpy as np

from src.video import (
    VideoDecodeError,
    VideoDecoderMissingError,
    available_video_decoders,
    decode_clip,
    frame_statistics,
    resize_frame,
    rotate_frame,
    select_frames,
    synthetic_frames,
    target_times,
    write_synthetic_avi,
    write_synthetic_mkv,
    write_synthetic_mp4,
)
from src.video import video_frames


HAS_AV = find_spec("av") is not None
HAS_CV2 = find_spec("cv2") is not None
HAS_FFMPEG = shutil.which("ffmpeg") is not None


def smooth_frames(count, height, width):
    """Smooth gradients (JPEG-friendly), distinct per frame."""
    y = np.linspace(0, 1, height)[:, None]
    x = np.linspace(0, 1, width)[None, :]
    frames = []
    for index in range(count):
        shift = index / max(count, 1)
        red = (x + shift) % 1.0
        green = np.broadcast_to(y, (height, width))
        blue = np.full((height, width), 0.2 + 0.6 * shift)
        frame = np.stack([red * np.ones_like(green), green, blue], axis=-1)
        frames.append((frame * 255).astype(np.uint8))
    return np.stack(frames)


class SamplingTest(unittest.TestCase):
    def test_uniform_and_center_targets(self):
        self.assertEqual(target_times(1.0, 4),
                         [0.125, 0.375, 0.625, 0.875])
        center = target_times(10.0, 4, mode="center", fps=10)
        self.assertAlmostEqual(center[0], 4.85)
        self.assertAlmostEqual(center[-1], 5.15)
        self.assertEqual(target_times(0, 3), [0.0, 0.0, 0.0])
        with self.assertRaises(ValueError):
            target_times(1.0, 0)
        with self.assertRaises(ValueError):
            target_times(1.0, 2, mode="random")

    def test_select_frames_picks_frame_on_screen(self):
        frames = [(i, i * 0.1, f"f{i}") for i in range(10)]
        chosen = select_frames(iter(frames), [0.125, 0.375, 0.625, 0.875])
        self.assertEqual([c[1] for c in chosen], [1, 3, 6, 8])

    def test_select_frames_variable_rate_and_offset(self):
        times = [5.0, 5.1, 5.5, 5.55, 5.6, 6.5]
        frames = [(i, t, i) for i, t in enumerate(times)]
        chosen = select_frames(iter(frames), [0.05, 0.52, 1.4])
        self.assertEqual([c[1] for c in chosen], [0, 2, 4])

    def test_select_frames_stops_early_and_repeats_last(self):
        consumed = []

        def generator():
            for i in range(100):
                consumed.append(i)
                yield i, i * 0.1, i

        chosen = select_frames(generator(), [0.05, 0.25])
        self.assertEqual([c[1] for c in chosen], [0, 2])
        self.assertLess(len(consumed), 10)
        short = [(0, 0.0, "a"), (1, 0.1, "b")]
        chosen = select_frames(iter(short), [0.05, 0.5, 0.9])
        self.assertEqual([c[1] for c in chosen], [0, 1, 1])
        with self.assertRaises(VideoDecodeError):
            select_frames(iter([]), [0.1])


class TransformTest(unittest.TestCase):
    def test_rotate(self):
        frame = np.arange(2 * 3 * 3, dtype=np.uint8).reshape(2, 3, 3)
        rotated = rotate_frame(frame, 90)
        self.assertEqual(rotated.shape, (3, 2, 3))
        np.testing.assert_array_equal(rotated, np.rot90(frame, k=-1))
        np.testing.assert_array_equal(rotate_frame(frame, 180),
                                      frame[::-1, ::-1])
        self.assertIs(rotate_frame(frame, 0), frame)
        with self.assertRaises(ValueError):
            rotate_frame(frame, 45)

    def test_resize_modes(self):
        frame = np.full((20, 40, 3), 200, dtype=np.uint8)
        box = resize_frame(frame, 32, "letterbox")
        self.assertEqual(box.shape, (32, 32, 3))
        self.assertEqual(int(box[0, 16, 0]), 0)
        self.assertEqual(int(box[16, 16, 0]), 200)
        crop = resize_frame(frame, (16, 16), "center_crop")
        self.assertEqual(crop.shape, (16, 16, 3))
        self.assertTrue((crop == 200).all())
        self.assertEqual(resize_frame(frame, (10, 30), "stretch").shape,
                         (10, 30, 3))
        self.assertIs(resize_frame(frame, 32, "none"), frame)
        with self.assertRaises(ValueError):
            resize_frame(frame, 32, "zoom")

    def test_frame_statistics(self):
        black = np.zeros((3, 4, 4, 3), dtype=np.uint8)
        stats = frame_statistics(black)
        self.assertTrue(stats["all_black"])
        self.assertTrue(stats["frozen"])
        moving = synthetic_frames(3, 4, 4)
        stats = frame_statistics(moving)
        self.assertFalse(stats["frozen"])
        self.assertEqual(stats["black_frames"], 0)
        self.assertGreater(stats["mean_motion"], 0)
        self.assertIsNone(frame_statistics(moving[:1])["mean_motion"])


class BuiltinDecodeTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_raw_avi_exact_frames_top_down_and_bottom_up(self):
        reference = synthetic_frames(10, 30, 22)
        for bottom_up in (False, True):
            path = write_synthetic_avi(self.root / f"r{bottom_up}.avi",
                                       frames=reference, fps=10,
                                       bottom_up=bottom_up)
            clip = decode_clip(path, num_frames=4, size=None,
                               resize_mode="none", decoder="builtin")
            self.assertEqual(clip.decoder, "builtin")
            self.assertEqual(clip.source_indices, [1, 3, 6, 8])
            np.testing.assert_array_equal(clip.frames,
                                          reference[[1, 3, 6, 8]])
            self.assertEqual(clip.original_size, (22, 30))

    def test_mjpeg_avi(self):
        reference = smooth_frames(8, 32, 48)
        path = write_synthetic_avi(self.root / "m.avi", frames=reference,
                                   fps=8, codec="mjpeg")
        clip = decode_clip(path, num_frames=8, size=None,
                           resize_mode="none", decoder="builtin")
        self.assertEqual(clip.source_indices, list(range(8)))
        error = np.abs(clip.frames.astype(int) - reference.astype(int))
        self.assertLess(float(error.mean()), 4.0)

    def test_auto_uses_builtin_for_avi_and_applies_options(self):
        path = write_synthetic_avi(self.root / "a.avi", width=40, height=20,
                                   num_frames=20, fps=10)
        clip = decode_clip(path, num_frames=8, size=16)
        self.assertEqual(clip.decoder, "builtin")
        self.assertEqual(clip.frames.shape, (8, 16, 16, 3))
        self.assertEqual(clip.frames.dtype, np.uint8)
        rotated = decode_clip(path, num_frames=2, size=None,
                              resize_mode="none", rotation=90)
        self.assertEqual(rotated.frames.shape, (2, 40, 20, 3))
        self.assertIn("rotation_applied", rotated.flags)
        center = decode_clip(path, num_frames=4, sampling="center",
                             size=None, resize_mode="none")
        self.assertEqual(center.source_indices, [8, 9, 10, 11])

    def test_flags_repeat_black_frozen(self):
        path = write_synthetic_avi(self.root / "few.avi", num_frames=3)
        clip = decode_clip(path, num_frames=6, size=None, resize_mode="none")
        self.assertIn("frames_repeated", clip.flags)
        black = write_synthetic_avi(
            self.root / "black.avi",
            frames=np.zeros((5, 8, 8, 3), dtype=np.uint8))
        clip = decode_clip(black, num_frames=3, size=None,
                           resize_mode="none")
        self.assertIn("black_video", clip.flags)
        self.assertIn("frozen_video", clip.flags)
        static = write_synthetic_avi(
            self.root / "static.avi",
            frames=synthetic_frames(5, 8, 8, static=True))
        clip = decode_clip(static, num_frames=3, size=None,
                           resize_mode="none")
        self.assertIn("frozen_video", clip.flags)
        self.assertNotIn("black_video", clip.flags)
        self.assertEqual(clip.to_dict()["shape"], [3, 8, 8, 3])

    def test_truncated_raw_avi_still_decodes_available_frames(self):
        path = write_synthetic_avi(self.root / "cut.avi", num_frames=30,
                                   truncate=True)
        clip = decode_clip(path, num_frames=4, decoder="builtin", size=None,
                           resize_mode="none")
        self.assertLessEqual(max(clip.source_indices), 29)

    def test_missing_decoder_and_bad_status(self):
        mp4 = write_synthetic_mp4(self.root / "a.mp4")
        none = {"av": False, "cv2": False, "ffmpeg": False, "builtin": True}
        with mock.patch.object(video_frames, "available_video_decoders",
                               return_value=none):
            with self.assertRaises(VideoDecoderMissingError) as ctx:
                decode_clip(mp4, num_frames=2)
            self.assertIn("pip install av", str(ctx.exception))
            with self.assertRaises(VideoDecoderMissingError):
                decode_clip(mp4, num_frames=2, decoder="av")
        with self.assertRaises(VideoDecoderMissingError):
            decode_clip(write_synthetic_mkv(self.root / "a.mkv"),
                        num_frames=2, decoder="builtin")
        broken = self.root / "broken.avi"
        broken.write_bytes(b"not a video" * 10)
        with self.assertRaises(VideoDecodeError):
            decode_clip(broken, num_frames=2)
        with self.assertRaises(ValueError):
            decode_clip(mp4, num_frames=2, decoder="gstreamer")

    def test_available_decoders_keys(self):
        available = available_video_decoders()
        self.assertEqual(set(available), {"av", "cv2", "ffmpeg", "builtin"})
        self.assertTrue(available["builtin"])


class OptionalDecoderTest(unittest.TestCase):
    """Real optional decoders on an uncompressed AVI (skipped if absent)."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.reference = synthetic_frames(10, 32, 24)
        self.path = write_synthetic_avi(self.root / "raw.avi",
                                        frames=self.reference, fps=10)

    def tearDown(self):
        self.tmp.cleanup()

    def _check(self, decoder):
        clip = decode_clip(self.path, num_frames=4, size=None,
                           resize_mode="none", decoder=decoder)
        self.assertEqual(clip.decoder, decoder)
        self.assertEqual(clip.source_indices, [1, 3, 6, 8])
        np.testing.assert_array_equal(clip.frames,
                                      self.reference[[1, 3, 6, 8]])

    @unittest.skipUnless(HAS_AV, "PyAV (av) is not installed")
    def test_pyav_decoder(self):
        self._check("av")

    @unittest.skipUnless(HAS_CV2, "OpenCV (cv2) is not installed")
    def test_opencv_decoder(self):
        self._check("cv2")

    @unittest.skipUnless(HAS_FFMPEG, "ffmpeg executable is not on PATH")
    def test_ffmpeg_decoder(self):
        self._check("ffmpeg")


if __name__ == "__main__":
    unittest.main()
