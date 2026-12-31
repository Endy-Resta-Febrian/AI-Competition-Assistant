"""Run a frozen model over a folder of images, videos or sound files and save one vector per item.

The output folder holds ``items.csv`` (one row per item), ``features.npy`` (same
order) and ``meta.json``. A stopped run continues where it was.
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
from pathlib import Path

import numpy as np

from src.exam_cheating.videos import EXTENSIONS as VIDEO_SUFFIXES
from src.pretrained import audio
from src.pretrained.labels import apply_labels
from src.pretrained.models import MODELS, features, load
from src.vision.fold_finetune import IMAGE_SUFFIXES, _device, list_images

FRAMES = 16
CHUNK = {"images": 1024, "videos": 64, "audio": 256}      # items saved together
COLUMNS = ("item", "label", "group", "status")


def natural(path):
    """Sort key in which frame_10 comes after frame_9."""
    return [(int(p), "") if p.isdigit() else (-1, p.lower()) for p in re.split(r"(\d+)", str(path)) if p]


def list_clips(root):
    """Video files, or else folders that directly contain the frames of one video."""
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"Folder not found: {root}")
    videos, frames = [], set()
    for path in root.rglob("*"):
        if path.suffix.lower() in VIDEO_SUFFIXES:
            videos.append(path)
        elif path.suffix.lower() in IMAGE_SUFFIXES and path.parent != root:
            frames.add(path.parent)
    if videos and frames:
        raise ValueError(f"{root} holds both videos and image folders; separate them first.")
    if not videos and not frames:
        kinds = sorted({p.suffix.lower() or "no extension" for p in root.rglob("*") if p.is_file()})
        raise ValueError(f"No video and no folder of frames in {root}. File types there: {kinds[:10]}")
    return sorted(videos or frames, key=lambda p: natural(p.relative_to(root).as_posix()))


def read_image(path, size):
    from PIL import Image, ImageOps
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    return np.asarray(image.resize((size, size), Image.Resampling.BICUBIC))


def read_clip(path, size, frames):
    """``frames`` pictures spread evenly over a video file or a folder of frames."""
    path = Path(path)
    if path.is_dir():
        files = sorted((p for p in path.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES),
                       key=lambda p: natural(p.name))
        centers = (np.arange(frames) + 0.5) * len(files) / frames
        return np.stack([read_image(files[int(c)], size) for c in centers])
    from src.video.video_frames import decode_clip
    return decode_clip(path, num_frames=frames, sampling="uniform", size=size,
                       resize_mode="stretch").frames


class _Items:
    """Decoded items (picklable for workers); an unreadable item gives its error."""

    def __init__(self, paths, spec, frames):
        self.paths, self.spec, self.size, self.frames = [str(p) for p in paths], spec, spec.size, frames

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        try:
            if self.spec.kind == "audio":
                return audio.read_windows(self.paths[i], self.spec, self.frames), ""
            if self.frames == 0:
                return read_image(self.paths[i], self.size)[None], ""
            return read_clip(self.paths[i], self.size, self.frames), ""
        except Exception as error:  # one bad item must not stop the rest
            return None, f"{type(error).__name__}: {str(error)[:120]}"


def _collate(batch):
    import torch
    good = [a for a, _ in batch if a is not None]
    clips = torch.from_numpy(np.stack(good).copy()) if good else None
    return clips, [error for _, error in batch]


def _collate_audio(batch):
    return [a for a, _ in batch if a is not None] or None, [error for _, error in batch]


def describe(paths, root, labeled, classes=None, group_from_folder=False):
    """Rows of items.csv. A labeled item lies in ``<class>/...``."""
    names = {c.lower(): c for c in classes or ()}
    rows = []
    for path in paths:
        parts = path.relative_to(root).parts
        label = group = ""
        if labeled:
            if len(parts) < 2:
                raise ValueError(f"{parts[0]} is not in a class folder.")
            label = names.get(parts[0].lower(), "") if names else parts[0]
            if not label:
                raise ValueError(f"Folder {parts[0]} is not one of the classes {classes}.")
        if group_from_folder:
            if not labeled or len(parts) < 3:
                raise ValueError(f"--group-from-folder needs <class>/<group>/<item>, got {'/'.join(parts)}")
            group = parts[1]
        rows.append({"item": "/".join(parts), "label": label, "group": group})
    return rows


def run_extract(root, output, model, media, labeled=False, classes=None, group_from_folder=False,
                frames=FRAMES, weights=None, batch_size=None, workers=4, device="auto",
                loader=load, chunk=None, log=print, labels=None):
    """``labels``: {"file": CSV, and optionally "id_column", "label_columns", "group_column"} instead of class folders."""
    from torch.utils.data import DataLoader

    if model not in MODELS:
        raise ValueError(f"Unknown model {model}; choose from {', '.join(MODELS)}")
    if media not in CHUNK:
        raise ValueError(f"media must be one of {', '.join(CHUNK)}")
    if labels and (labeled or group_from_folder):
        raise ValueError("Use either --labels or class folders (--labeled, --group-from-folder), not both.")
    spec = MODELS[model]
    if spec.kind == "video" and media == "images":
        raise ValueError(f"{model} needs videos")
    if (spec.kind == "audio") != (media == "audio"):
        raise ValueError(f"{model} does not fit {media}; the audio models are "
                         + ", ".join(n for n, m in MODELS.items() if m.kind == "audio"))
    if media == "images" and group_from_folder:
        raise ValueError("--group-from-folder is for videos and audio; copies of images are found automatically.")
    if media == "videos" and (frames < 2 or frames % 2):
        raise ValueError("frames must be an even number of at least 2.")
    if media == "audio" and frames < 1:
        raise ValueError("windows must be at least 1.")
    frames = 0 if media == "images" else frames
    chunk = chunk or CHUNK[media]
    root, output, device = Path(root), Path(output), _device(device)
    paths = {"images": list_images, "videos": list_clips, "audio": audio.list_audio}[media](root)
    if labels:
        paths, rows = apply_labels(paths, root, classes=classes, log=log, **labels)
    else:
        rows = describe(paths, root, labeled, classes, group_from_folder)
    names = json.dumps([list(r.values()) for r in rows], ensure_ascii=False)
    settings = {"model": model, "repo": spec.repo, "weights": str(weights or ""), "media": media,
                "frames": frames, "size": spec.size, "root": str(root.resolve()),
                "items_sha256": hashlib.sha256(names.encode()).hexdigest(), "chunk": chunk}
    plan, parts = output / "plan.json", output / "parts"
    if (output / "meta.json").exists():
        raise FileExistsError(f"{output} is already complete; choose a new folder.")
    if plan.exists():
        if json.loads(plan.read_text(encoding="utf-8")) != settings:
            raise ValueError(f"{output} holds a run with other settings or files; use a new folder.")
    elif output.exists() and any(output.iterdir()):
        raise FileExistsError(f"The output folder is not empty: {output}")
    parts.mkdir(parents=True, exist_ok=True)
    plan.write_text(json.dumps(settings, indent=2, ensure_ascii=False), encoding="utf-8")

    log(f"{len(paths)} {media}; loading {weights or spec.repo}")
    network, revision = loader(model, weights)
    network.to(device).eval()
    batch_size = batch_size or {"images": 32, "videos": 2, "audio": 8}[media]
    vectors, errors = [], []
    for start in range(0, len(paths), chunk):
        done = parts / f"{start:07d}.npz"
        if done.exists():
            with np.load(done) as saved:
                if str(saved["revision"]) != revision:
                    raise ValueError("The model changed since this run was started; use a new folder.")
                vectors.append(saved["vectors"])
                errors += saved["errors"].tolist()
            continue
        block, block_errors = [], []
        for clips, failed in DataLoader(_Items(paths[start:start + chunk], spec, frames),
                                        batch_size=batch_size, num_workers=workers,
                                        collate_fn=_collate_audio if media == "audio" else _collate):
            block_errors += failed
            if clips is not None:
                block.append((audio.features if media == "audio" else features)(network, spec, clips))
        found = np.concatenate(block).astype(np.float32) if block else np.zeros((0, 0), np.float32)
        if not np.isfinite(found).all():
            raise ValueError("The model returned numbers that are not finite; try --device cpu.")
        temporary = parts / "unfinished.tmp"
        with temporary.open("wb") as handle:
            np.savez(handle, vectors=found, errors=np.array(block_errors, dtype=str), revision=revision)
        temporary.replace(done)
        vectors.append(found)
        errors += block_errors
        log(f"  {min(start + chunk, len(paths))}/{len(paths)}")
    good = [v for v in vectors if len(v)]
    if not good:
        raise ValueError(f"No {media} could be read, first error: {errors[0]}")
    # Unreadable items get NaN, so that rows and items stay aligned.
    table = np.full((len(paths), good[0].shape[1]), np.nan, np.float32)
    table[[not e for e in errors]] = np.concatenate(good)
    np.save(output / "features.npy", table)
    with (output / "items.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, COLUMNS)
        writer.writeheader()
        writer.writerows({**r, "status": e or "ok"} for r, e in zip(rows, errors))
    meta = {**settings, "revision": revision, "license": spec.license, "items": len(paths),
            "unreadable": sum(map(bool, errors)), "width": table.shape[1]}
    (output / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    log(f"{len(paths) - meta['unreadable']} of {len(paths)} items ready, {table.shape[1]} features: {output}")
    return meta


def load_features(folder):
    """(meta, rows, feature table) of a finished run."""
    folder = Path(folder)
    if not (folder / "meta.json").exists():
        raise FileNotFoundError(f"No finished features in {folder}")
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    with (folder / "items.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    return meta, rows, np.load(folder / "features.npy")
