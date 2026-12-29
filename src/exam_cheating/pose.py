"""Step 1: body pose at 4 frames per second (MediaPipe, CPU).

Runs in ``.venv_pose``: MediaPipe 0.10.21 needs an older numpy than the rest of
the project. Each video becomes an array (80, 33, 5): x, y, z, visibility and a
flag that is 1 for frames that exist. Coordinates are NaN when nobody is seen.
A folder of pictures has no known frame rate: every picture is used, up to 80.

The same pass over a video also saves the 16 frames of step ``frames``, so that
no video is decoded twice.
"""
from functools import lru_cache, partial
from pathlib import Path

import numpy as np

from src.exam_cheating import frames as frames_step
from src.exam_cheating.evenly import EvenFrames
from src.exam_cheating.videos import array_name, extract_arrays, pictures, save_array, spread

NUM_FRAMES = 80
SAMPLE_FPS = 4.0
WIDTH = 640
INDEX = "index_pose_rapat.csv"


def shrink(frame):
    import cv2
    height, width = frame.shape[:2]
    return cv2.resize(frame, (WIDTH, int(height * WIDTH / width)))


def read_pictures(folder):
    import cv2
    files = pictures(folder)
    if len(files) > NUM_FRAMES:
        files = [files[i] for i in spread(len(files), NUM_FRAMES)]
    frames = []
    for file in files:              # imdecode, because imread fails on some Windows paths
        frame = cv2.imdecode(np.fromfile(file, np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            raise RuntimeError(f"{file.name} cannot be read")
        frames.append(shrink(frame))
    return frames


def read_video(path, even=None):
    """(pose frames, the ``even`` = (count, size) frames of the whole clip or None).

    Reads in order (safe for HEVC) and keeps one frame every 1/SAMPLE_FPS seconds.
    Frames are made small at once: 80 frames of a 4K video take 2 GB.
    """
    import cv2
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError("OpenCV cannot open the video")
    # A phone stores a turned video as it was filmed, with a flag. OpenCV 4.11 ignores the flag by default.
    capture.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
    fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, int(round(fps / SAMPLE_FPS)))
    taker = EvenFrames(path, capture, *even) if even else None
    frames, index = [], 0
    while (len(frames) < NUM_FRAMES or (taker and taker.wanting)) and capture.grab():
        current = None
        if index % step == 0 and len(frames) < NUM_FRAMES:
            ok, current = capture.retrieve()
            if ok:
                frames.append(shrink(current))
            else:
                current = None
        if taker:
            taker.offer(capture.get(cv2.CAP_PROP_POS_MSEC),
                        lambda: current if current is not None else capture.retrieve()[1])
        index += 1
    capture.release()
    if not frames:
        raise RuntimeError("no frame could be read")
    return frames, taker.frames() if taker else None


def read_frames(path):
    return read_pictures(path) if Path(path).is_dir() else read_video(path)[0]


def detection_rate(array):
    if array is None:
        return {"tingkat_deteksi": ""}
    real = array[:, 0, 4] > 0
    rate = float(np.isfinite(array[real, 0, 0]).mean()) if real.any() else 0.0
    return {"tingkat_deteksi": f"{rate:.2f}"}


@lru_cache(maxsize=1)
def _detector():
    """One detector per process."""
    import mediapipe as mp
    return mp.solutions.pose.Pose(static_image_mode=True, model_complexity=1, min_detection_confidence=0.5)


def landmarks(frames):
    import cv2
    array = np.full((NUM_FRAMES, 33, 5), np.nan, dtype=np.float32)
    array[:, :, 4] = 0.0
    array[:len(frames), :, 4] = 1.0
    for i, frame in enumerate(frames):
        found = _detector().process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).pose_landmarks
        if found:
            array[i, :, :4] = [[p.x, p.y, p.z, p.visibility] for p in found.landmark]
    return array


def make_pose(path, root=None, frames_dir=None):
    """Pose array of one clip; saves the frames of step ``frames`` in ``frames_dir`` when they are not there yet."""
    if Path(path).is_dir():
        return landmarks(read_pictures(path))
    target = Path(frames_dir) / array_name(path, root) if frames_dir else None
    if target is None or target.exists():
        return landmarks(read_video(path)[0])
    frames, even = read_video(path, (frames_step.NUM_FRAMES, frames_step.SIZE))
    if even is not None:
        save_array(target, even)
    return landmarks(frames)


def extract(root, out_dir, split, limit=0, say=print, workers=1, frames_dir=None):
    import mediapipe  # noqa: F401 - a missing package stops here, not once per video

    if frames_dir:
        Path(frames_dir).mkdir(parents=True, exist_ok=True)
    rows = extract_arrays(root, out_dir, split, partial(make_pose, root=root, frames_dir=frames_dir), INDEX, limit,
                          detection_rate, say, workers)
    good = [r for r in rows if r["status"] == "ok"]
    seen = sum(float(r["tingkat_deteksi"]) > 0 for r in good)
    say(f"Videos with a detected person: {seen}/{len(good)}")
    if seen < len(good) / 2:
        say("WARNING: too few detections; do not use these pose features.")
    return rows
