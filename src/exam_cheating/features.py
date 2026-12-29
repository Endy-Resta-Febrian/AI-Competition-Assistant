"""Per-video features from the saved frames, poses and embeddings.

The file name of a training video contains the action, which gives the class
away. No feature uses it.

MediaPipe points: 0 nose, 7/8 ears, 11/12 shoulders, 13/14 elbows, 15/16
wrists, 23/24 hips (left/right).
"""
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from src.exam_cheating import clip as clip_step
from src.exam_cheating import frames as frames_step
from src.exam_cheating import pose as pose_step
from src.exam_cheating.videos import VIDEO, spread, video_key

NOSE, L_EAR, R_EAR, L_SH, R_SH, L_EL, R_EL, L_WR, R_WR, L_HIP, R_HIP = 0, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24
DT = 1.0 / pose_step.SAMPLE_FPS     # seconds per pose step
CLIP_STEPS = 16                     # pose steps per clip when its frame rate is unknown
MAX_GAP = 2                         # missed steps inside one event (0.5 s)
MIN_STEPS = 8
GRID = (3, 4)
BLOCKS = ("motion", "pose", "clip")
META = ["video", "kelas", "subjek", "sudut", "aksi", "jenis"]


# -------------------------------------------------------------------- motion

def _grid(image):
    height, width = image.shape
    rows, cols = GRID
    return {f"{r}{c}": float(image[r * height // rows:(r + 1) * height // rows,
                                   c * width // cols:(c + 1) * width // cols].mean())
            for r in range(rows) for c in range(cols)}


def motion_features(frames):
    """Change between frames and against the median frame, whole image and 3 x 4 cells."""
    gray = frames.astype(np.float32).mean(axis=3)
    change = np.abs(np.diff(gray, axis=0))
    step = change.mean(axis=(1, 2))
    front = np.abs(gray - np.median(gray, axis=0))
    f = {"gerak_rata": step.mean(), "gerak_maks": step.max(), "gerak_std": step.std(),
         "gerak_q90": np.quantile(step, 0.9), "latar_depan_rata": front.mean(),
         "latar_depan_maks": front.max(axis=0).mean(), "terang_rata": gray.mean(),
         "terang_std": gray.std()}
    for prefix, image in (("gerak_rata_sel", change.mean(axis=0)), ("gerak_maks_sel", change.max(axis=0)),
                          ("latar_depan_sel", front.mean(axis=0))):
        f.update({f"{prefix}_{cell}": value for cell, value in _grid(image).items()})
    return {k: float(v) for k, v in f.items()}


# ---------------------------------------------------------------------- pose

def _angle(a, b, c):
    v1, v2 = a - b, c - b
    cos = (v1 * v2).sum(axis=1) / (np.linalg.norm(v1, axis=1) * np.linalg.norm(v2, axis=1) + 1e-9)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def signals(pose, dt=DT):
    """Time series in body lengths, one value per step, NaN where nobody was detected."""
    xy, vis = pose[:, :, :2], pose[:, :, 3]
    shoulders = (xy[:, L_SH] + xy[:, R_SH]) / 2
    hips = (xy[:, L_HIP] + xy[:, R_HIP]) / 2
    torso = np.linalg.norm(shoulders - hips, axis=1)
    middle = np.nanmedian(torso) if np.isfinite(torso).any() else np.nan
    scale = middle if np.isfinite(middle) and middle > 1e-3 else np.nan
    s = {"hidung_x": (xy[:, NOSE, 0] - shoulders[:, 0]) / scale,
         "hidung_y": (xy[:, NOSE, 1] - shoulders[:, 1]) / scale,
         "telinga_vis_selisih": vis[:, L_EAR] - vis[:, R_EAR],
         "bahu_lebar": np.linalg.norm(xy[:, L_SH] - xy[:, R_SH], axis=1) / scale}
    for side, wrist, elbow, shoulder, hip in (("kiri", L_WR, L_EL, L_SH, L_HIP), ("kanan", R_WR, R_EL, R_SH, R_HIP)):
        s[f"tangan_{side}_y_pinggul"] = (xy[:, wrist, 1] - xy[:, hip, 1]) / scale
        s[f"tangan_{side}_ke_hidung"] = np.linalg.norm(xy[:, wrist] - xy[:, NOSE], axis=1) / scale
        s[f"tangan_{side}_ke_pinggul"] = np.linalg.norm(xy[:, wrist] - xy[:, hip], axis=1) / scale
        s[f"tangan_{side}_vis"] = vis[:, wrist]
        s[f"siku_{side}_sudut"] = _angle(xy[:, shoulder], xy[:, elbow], xy[:, wrist])
    s["tangan_jarak"] = np.linalg.norm(xy[:, L_WR] - xy[:, R_WR], axis=1) / scale
    s["tangan_terendah_y_pinggul"] = np.fmax(s["tangan_kiri_y_pinggul"], s["tangan_kanan_y_pinggul"])
    s["tangan_ke_hidung_min"] = np.fmin(s["tangan_kiri_ke_hidung"], s["tangan_kanan_ke_hidung"])
    s["tangan_vis_min"] = np.fmin(s["tangan_kiri_vis"], s["tangan_kanan_vis"])
    for name, point in (("hidung", NOSE), ("tangan_kiri", L_WR), ("tangan_kanan", R_WR)):
        speed = np.full(len(xy), np.nan)
        speed[1:] = np.linalg.norm(np.diff(xy[:, point], axis=0), axis=1) / scale / dt
        s[f"kecepatan_{name}"] = speed
    s["kecepatan_tangan_maks"] = np.fmax(s["kecepatan_tangan_kiri"], s["kecepatan_tangan_kanan"])
    return s


def events(active, known):
    """(number of events, longest event in steps) on the real time axis.

    ``known`` is False where nobody was detected. A miss of up to MAX_GAP steps
    with the event active on both sides belongs to that event; a longer one
    ends it. Dropping the missing steps instead would join events that are far
    apart in time.
    """
    active = np.asarray(active, bool) & np.asarray(known, bool)
    known = np.asarray(known, bool)
    count = longest = 0
    start = last = None
    for i in np.flatnonzero(active):
        joined = last is not None and i - last - 1 <= MAX_GAP and not known[last + 1:i].any()
        if not joined:
            count += 1
            start = i
        last = i
        longest = max(longest, int(i - start + 1))
    return count, longest


def _event_features(f, name, series, thresholds, above=True, centered=False, dt=DT):
    known = np.isfinite(series)
    if known.sum() < MIN_STEPS:
        return
    values = np.abs(series - np.median(series[known])) if centered else series
    for t in thresholds:
        with np.errstate(invalid="ignore"):
            active = (values > t) if above else (values < t)
        count, longest = events(active, known)
        label = f"{name}{'>' if above else '<'}{t}"
        f[f"{label}_frak"] = float(active[known].mean())
        f[f"{label}_kali"] = count
        f[f"{label}_terlama_dtk"] = longest * dt


def pose_features(array, by_clip=False):
    """Features on the real time axis, or ``by_clip`` on the length of the clip.

    ``by_clip`` keeps CLIP_STEPS steps spread over the clip and measures time
    as a share of it (0 to 1), so that a video and a sequence of pictures
    without a frame rate give comparable values.
    """
    if by_clip:
        existing = np.flatnonzero(array[:, 0, 4] > 0)
        if len(existing) > CLIP_STEPS:
            existing = existing[spread(len(existing), CLIP_STEPS)]
        array = array[existing]
    real = array[:, 0, 4] > 0
    dt = 1.0 / max(1, len(array)) if by_clip else DT
    sig = signals(array[real, :, :4], dt)
    f = {}
    for name, series in sig.items():
        v = series[np.isfinite(series)]
        if len(v) < MIN_STEPS:
            continue
        f[f"{name}_rata"], f[f"{name}_std"] = v.mean(), v.std()
        f[f"{name}_min"], f[f"{name}_maks"] = v.min(), v.max()
        f[f"{name}_q10"], f[f"{name}_q90"] = np.quantile(v, 0.1), np.quantile(v, 0.9)
        steps = np.abs(np.diff(series))
        steps = steps[np.isfinite(steps)]           # neighbours in time only
        if len(steps):
            f[f"{name}_ubah"] = steps.mean()
    _event_features(f, "kepala_menoleh", sig["hidung_x"], (0.1, 0.2, 0.35), centered=True, dt=dt)
    _event_features(f, "kepala_naikturun", sig["hidung_y"], (0.08, 0.15, 0.25), centered=True, dt=dt)
    _event_features(f, "telinga_asimetri", sig["telinga_vis_selisih"], (0.3, 0.6), centered=True, dt=dt)
    _event_features(f, "tangan_rendah", sig["tangan_terendah_y_pinggul"], (-0.4, -0.2, 0.0), dt=dt)
    _event_features(f, "tangan_dekat_wajah", sig["tangan_ke_hidung_min"], (0.3, 0.5, 0.8), above=False, dt=dt)
    _event_features(f, "tangan_hilang", sig["tangan_vis_min"], (0.3, 0.6), above=False, dt=dt)
    for name in ("kecepatan_hidung", "kecepatan_tangan_maks"):
        series = sig[name]
        known = np.isfinite(series)
        if known.sum() >= MIN_STEPS:
            v = series[known]
            middle = np.median(v)
            limit = middle + 2.5 * (np.median(np.abs(v - middle)) + 1e-6)
            with np.errstate(invalid="ignore"):
                count, longest = events(series > limit, known)
            f[f"{name}_lonjakan_kali"] = count
            f[f"{name}_lonjakan_terlama_dtk"] = longest * dt
    f["frame_terdeteksi"] = float(np.isfinite(array[real, 0, 0]).mean()) if real.any() else 0.0
    if not by_clip:
        f["durasi_dtk"] = float(real.sum() * DT)
    return {k: float(v) for k, v in f.items()}


# ---------------------------------------------------------------------- clip

def clip_features(vectors):
    """Mean and spread of the frame embeddings, plus how much they change."""
    vectors = vectors.astype(np.float32)
    change = np.linalg.norm(np.diff(vectors, axis=0), axis=1)
    f = {f"rata_{i}": v for i, v in enumerate(vectors.mean(axis=0))}
    f.update({f"std_{i}": v for i, v in enumerate(vectors.std(axis=0))})
    f.update(ubah_rata=change.mean(), ubah_maks=change.max(), ubah_std=change.std())
    return {k: float(v) for k, v in f.items()}


# --------------------------------------------------------------------- table

def _read_index(path):
    index = pd.read_csv(path, dtype=str, keep_default_na=False)
    index["video"] = index["video"].map(video_key)
    if "jenis" not in index:            # written before sequences were supported
        index["jenis"] = VIDEO
    if index["video"].duplicated().any():
        raise ValueError(f"{path} lists a video twice")
    return index


def load_table(frames_dir=None, pose_dir=None, clip_dir=None, by_clip=False, say=print):
    """Return (videos, features) with one row per video of any index.

    Feature columns are named ``<block>:<feature>``; a video that failed in a
    step has NaN in that block.
    """
    indexes, tables = [], []
    if frames_dir is not None:
        index = _read_index(Path(frames_dir) / frames_step.INDEX)
        indexes.append(index)
        tables.append(_block("motion", index, lambda r: motion_features(np.load(Path(frames_dir) / r.file_npy)), say))
    if pose_dir is not None:
        index = _read_index(Path(pose_dir) / pose_step.INDEX)
        indexes.append(index)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            tables.append(_block("pose", index, lambda r: pose_features(np.load(Path(pose_dir) / r.file_npy), by_clip),
                                 say))
    if clip_dir is not None:
        index = _read_index(Path(clip_dir) / clip_step.INDEX)
        with np.load(Path(clip_dir) / clip_step.EMBEDDINGS, allow_pickle=True) as data:
            vectors = dict(zip(map(video_key, data["video"]), data["frames"]))
        indexes.append(index)
        tables.append(_block("clip", index, lambda r: clip_features(vectors[r.video]), say))
    if not indexes:
        raise ValueError("Give at least one of the frames, pose and clip folders")
    videos = pd.concat([i[META] for i in indexes]).drop_duplicates("video").sort_values("video").reset_index(drop=True)
    features = pd.concat([t.reindex(videos["video"]) for t in tables], axis=1).reset_index(drop=True)
    side = videos["sudut"].map({"side": 1.0, "front": 0.0})
    features["view:side"] = side.astype(float)
    return videos, features


def _block(name, index, compute, say):
    good = index[index["status"] == "ok"]
    if good.empty:
        raise ValueError(f"No usable video in the {name} index")
    say(f"{name} features of {len(good)} videos")
    table = pd.DataFrame([compute(r) for r in good.itertuples()], index=good["video"].to_numpy())
    return table.add_prefix(f"{name}:")
