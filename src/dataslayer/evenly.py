"""The 16 frames of step ``frames``, taken while step ``pose`` decodes the video.

Decoding is the slow part of a video, so the pose step picks these frames up on
its way. They are the same pixels that ``decode_clip`` gives. Whenever that is
not certain, ``frames()`` returns None and the frames step decodes the video itself.

Runs in ``.venv_pose``: only numpy, OpenCV and Pillow (all part of MediaPipe).
"""
import importlib.util
from functools import lru_cache
from pathlib import Path

import numpy as np


@lru_cache(maxsize=1)
def _inspector():
    """``src.video.video_inspector`` without its package, which needs pandas."""
    path = Path(__file__).resolve().parents[1] / "video" / "video_inspector.py"
    spec = importlib.util.spec_from_file_location("_video_inspector", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class EvenFrames:
    """Offer every decoded frame in order; keeps the one on screen at each target time."""

    def __init__(self, path, capture, count, size):
        import cv2
        self.size, self.chosen, self.targets = size, [], None
        inspector = _inspector()
        record = inspector.inspect_video_file(path, compute_hash=False)
        duration, fps = record.get("duration_seconds"), record.get("fps")
        if (record["status"] != inspector.STATUS_OK or record["backend"] != "builtin_iso" or not duration or not fps
                or capture.getBackendName() != "FFMPEG"
                or int(capture.get(cv2.CAP_PROP_ORIENTATION_META)) % 360 != int(record["rotation"] or 0) % 360):
            return
        # OpenCV 4.11 leaves a turned video as it is stored, later versions turn it.
        self.turns = 0 if capture.get(cv2.CAP_PROP_ORIENTATION_AUTO) else int(record["rotation"] or 0) // 90
        track = next(t for t in inspector.parse_iso_media(path)["tracks"] if t.get("handler") == "vide")
        self.timescale = track.get("timescale")
        if not self.timescale:
            return
        step = duration / count
        self.targets = [(i + 0.5) * step for i in range(count)]     # as target_times()
        self.ahead = 1.5 / fps
        self.previous = None

    @property
    def wanting(self):
        return self.targets is not None and len(self.chosen) < len(self.targets)

    def offer(self, milliseconds, retrieve):
        """``retrieve()`` converts the current frame; it is called only when the frame may be needed."""
        if not self.wanting:
            return
        # Whole ticks, so that a frame exactly on a target time counts as in decode_clip.
        time = round(milliseconds / 1000 * self.timescale) / self.timescale
        while self.wanting and time > self.targets[len(self.chosen)]:
            if self.previous is None:       # an irregular frame rate: the frame was not kept
                self.targets = None
                return
            self.chosen.append(self.previous)
        self.previous = None
        if self.wanting and self.targets[len(self.chosen)] < time + self.ahead:
            self.previous = self._small(retrieve())
            if self.previous is None:
                self.targets = None

    def _small(self, frame):
        import cv2
        from PIL import Image
        if frame is None:
            return None
        frame = np.ascontiguousarray(np.rot90(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), -self.turns))
        image = Image.fromarray(frame)
        return np.asarray(image.resize((self.size[1], self.size[0]), Image.Resampling.BILINEAR))

    def frames(self):
        if self.targets is None or self.wanting:
            return None
        return np.stack(self.chosen)
