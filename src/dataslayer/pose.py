"""Step 2: body pose at 4 frames per second (MediaPipe, CPU).

Runs in ``.venv_pose``: MediaPipe 0.10.21 needs an older numpy than the rest of
the project. Each video becomes an array (80, 33, 5): x, y, z, visibility and a
flag that is 1 for frames that exist. Coordinates are NaN when nobody is seen.
"""
import numpy as np

from src.dataslayer.videos import extract_arrays

NUM_FRAMES = 80
SAMPLE_FPS = 4.0
WIDTH = 640
INDEX = "index_pose_rapat.csv"


def read_frames(path):
    """Read in order (safe for HEVC) and keep one frame every 1/SAMPLE_FPS seconds."""
    import cv2
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError("OpenCV cannot open the video")
    fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, int(round(fps / SAMPLE_FPS)))
    frames, index = [], 0
    while len(frames) < NUM_FRAMES and capture.grab():
        if index % step == 0:
            ok, frame = capture.retrieve()
            if ok:
                frames.append(frame)
        index += 1
    capture.release()
    if not frames:
        raise RuntimeError("no frame could be read")
    return frames


def detection_rate(array):
    if array is None:
        return {"tingkat_deteksi": ""}
    real = array[:, 0, 4] > 0
    rate = float(np.isfinite(array[real, 0, 0]).mean()) if real.any() else 0.0
    return {"tingkat_deteksi": f"{rate:.2f}"}


def extract(root, out_dir, split, limit=0, say=print):
    import cv2
    import mediapipe as mp

    detector = mp.solutions.pose.Pose(static_image_mode=True, model_complexity=1,
                                      min_detection_confidence=0.5)

    def make(path):
        frames = read_frames(path)
        array = np.full((NUM_FRAMES, 33, 5), np.nan, dtype=np.float32)
        array[:, :, 4] = 0.0
        array[:len(frames), :, 4] = 1.0
        for i, frame in enumerate(frames):
            height, width = frame.shape[:2]
            small = cv2.resize(frame, (WIDTH, int(height * WIDTH / width)))
            found = detector.process(cv2.cvtColor(small, cv2.COLOR_BGR2RGB)).pose_landmarks
            if found:
                array[i, :, :4] = [[p.x, p.y, p.z, p.visibility] for p in found.landmark]
        return array

    rows = extract_arrays(root, out_dir, split, make, INDEX, limit, detection_rate, say)
    good = [r for r in rows if r["status"] == "ok"]
    seen = sum(float(r["tingkat_deteksi"]) > 0 for r in good)
    say(f"Videos with a detected person: {seen}/{len(good)}")
    if seen < len(good) / 2:
        say("WARNING: too few detections; do not use these pose features.")
    return rows
