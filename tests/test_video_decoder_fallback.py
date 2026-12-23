"""Decoder fallback and the FFmpeg pipe."""
import subprocess
import sys
import threading
import unittest
from unittest import mock

import numpy as np

from src.video import video_frames as vf

RECORD = {"status": "ok", "duration_seconds": 1.0, "fps": 10, "container": "mp4",
          "rotation": 0, "width": 8, "height": 8}
ALL = {"av": True, "cv2": True, "ffmpeg": False, "builtin": True}


def broken(path):
    raise vf.VideoDecodeError("boom")
    yield  # pragma: no cover


def working(path):
    for index in range(10):
        yield index, index / 10, np.full((8, 8, 3), index * 20, np.uint8)


class FallbackTest(unittest.TestCase):
    def decode(self, av, cv2, **kwargs):
        with mock.patch.object(vf, "available_video_decoders", return_value=ALL), \
                mock.patch.object(vf, "_av_frames", av), \
                mock.patch.object(vf, "_cv2_frames", cv2):
            return vf.decode_clip("x.mp4", num_frames=4, size=8, record=RECORD, **kwargs)

    def test_auto_tries_the_next_decoder(self):
        self.assertEqual(self.decode(broken, working).decoder, "cv2")

    def test_all_failing_is_a_decode_error_naming_each(self):
        with self.assertRaises(vf.VideoDecodeError) as caught:
            self.decode(broken, broken)
        self.assertIn("av: boom", str(caught.exception))
        self.assertIn("cv2: boom", str(caught.exception))

    def test_a_chosen_decoder_does_not_fall_back(self):
        with self.assertRaises(vf.VideoDecodeError):
            self.decode(broken, working, decoder="av")


class FfmpegPipeTest(unittest.TestCase):
    def frames(self, script):
        """Run ``_ffmpeg_frames`` against a Python stand-in for ffmpeg."""
        popen = subprocess.Popen

        def fake(command, **kwargs):
            return popen([sys.executable, "-c", script], **kwargs)

        result = {}

        def work():
            try:
                result["frames"] = list(vf._ffmpeg_frames("x", 8, 8, 10))
            except Exception as exc:  # noqa: BLE001
                result["error"] = exc

        with mock.patch.object(vf.shutil, "which", return_value="ffmpeg"), \
                mock.patch.object(vf.subprocess, "Popen", fake):
            thread = threading.Thread(target=work, daemon=True)
            thread.start()
            thread.join(30)
        self.assertFalse(thread.is_alive(), "ffmpeg reader hung")
        return result

    def test_much_error_output_does_not_block(self):
        result = self.frames(
            "import sys; sys.stderr.write('e' * 300000); sys.stderr.flush(); "
            "sys.stdout.buffer.write(bytes(8 * 8 * 3 * 10))")
        self.assertEqual(len(result["frames"]), 10)

    def test_no_frame_reports_the_end_of_the_log(self):
        result = self.frames(
            "import sys; sys.stderr.write('x' * 5000 + 'LAST LINE'); sys.exit(1)")
        self.assertIsInstance(result["error"], vf.VideoDecodeError)
        self.assertIn("LAST LINE", str(result["error"]))


if __name__ == "__main__":
    unittest.main()
