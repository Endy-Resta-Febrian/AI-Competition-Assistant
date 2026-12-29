"""Step 2: 16 frames (180 x 320) per clip, spread evenly over its duration.

Run it after ``pose``: that step already saves these frames while it decodes a
video, and only what is missing is decoded here.
"""
from pathlib import Path

from src.exam_cheating.videos import extract_arrays, pictures, spread

NUM_FRAMES = 16
SIZE = (180, 320)          # 16:9, so no black bars
INDEX = "index.csv"


def read_pictures(folder):
    import numpy as np
    from PIL import Image, ImageOps

    from src.video.video_frames import resize_frame
    files, frames = pictures(folder), []
    for i in spread(len(files), NUM_FRAMES):
        with Image.open(files[i]) as image:
            frames.append(resize_frame(np.asarray(ImageOps.exif_transpose(image).convert("RGB")), SIZE, "stretch"))
    return np.stack(frames)


def read_frames(path):
    if Path(path).is_dir():
        return read_pictures(path)
    from src.video.video_frames import decode_clip
    return decode_clip(path, num_frames=NUM_FRAMES, sampling="uniform", size=SIZE,
                       resize_mode="stretch").frames


def extract(root, out_dir, split, limit=0, say=print, workers=1):
    return extract_arrays(root, out_dir, split, read_frames, INDEX, limit, say=say, workers=workers)
