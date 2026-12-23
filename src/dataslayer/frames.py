"""Step 1: 16 frames (180 x 320) per video, spread evenly over its duration."""
from src.dataslayer.videos import extract_arrays

NUM_FRAMES = 16
SIZE = (180, 320)          # 16:9, so no black bars
INDEX = "index.csv"


def read_frames(path):
    from src.video.video_frames import decode_clip
    return decode_clip(path, num_frames=NUM_FRAMES, sampling="uniform", size=SIZE,
                       resize_mode="stretch").frames


def extract(root, out_dir, split, limit=0, say=print):
    return extract_arrays(root, out_dir, split, read_frames, INDEX, limit, say=say)
