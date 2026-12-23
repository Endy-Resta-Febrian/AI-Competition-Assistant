"""Phase 8.3 - Clip features from the Phase 8.2 frame cache.

``extract_video_features`` reads a Phase 8.2 output folder and turns every
cached clip (N sampled RGB frames) into one fixed-length feature vector:

* per-frame appearance features (NumPy only): RGB mean/std, luminance
  mean/std, saturation mean/std, colourfulness, luminance and per-channel
  histograms, sharpness (Laplacian variance), gradient magnitude, edge
  density, and a 3x3 grid of luminance means;
* motion features between consecutive sampled frames: mean/std absolute
  difference, fraction of changed pixels, 3x3 grid of differences, and a
  histogram distance (large values suggest a scene cut);
* temporal pooling of the per-frame features (mean, std, min, max, and
  the slope over time) and of the motion features (mean, std, max), plus
  a few clip-level values (scene-cut count, duration, aspect ratio);
* optional embeddings from a LOCAL vision backbone (torchvision
  architecture + a weights file on disk, for example a Stage 5
  checkpoint). PyTorch is imported lazily; nothing is ever downloaded and
  the weights' SHA-256 is recorded so the competition policy on
  pretrained models can be checked.

Outputs (same layout as Phase 7.3, so ``load_feature_table`` from Phase
7.4 reads them): ``features.csv`` (row, segment, split, label,
relative_path, frames_path, sha256 + features), ``feature_names.json``,
``feature_matrix.npz``, ``feature_scaler.json`` (mean/std from TRAIN rows
only, not applied), ``feature_state.json`` (config and stable
``config_id``), ``failures.csv``, ``audit_log.jsonl``, and optionally
``sequences/<row>.npz`` with the per-frame feature matrix for temporal
models (Phase 8.5).

CLI::

    python -m src.video.video_features FRAMES_DIR --output OUT
"""

import argparse
import hashlib
import json
import math
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from src.video.video_preprocessor import (
    VideoPreprocessingAuditLog,
    load_clip_frames,
    load_frame_manifest,
)


PHASE = "8.3"
FRAME_STATS = ("mean", "std", "min", "max", "slope")
MOTION_STATS = ("mean", "std", "max")
EMBEDDING_STATS = ("mean", "std", "max")
BACKBONES = {
    "resnet18": ("resnet18", "fc", 512),
    "resnet34": ("resnet34", "fc", 512),
    "resnet50": ("resnet50", "fc", 2048),
    "mobilenet_v3_small": ("mobilenet_v3_small", "classifier", 576),
    "mobilenet_v3_large": ("mobilenet_v3_large", "classifier", 960),
    "efficientnet_b0": ("efficientnet_b0", "classifier", 1280),
}
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
_LUMA = np.array([0.299, 0.587, 0.114], dtype=np.float32)
_EPS = 1e-8


class VideoFeatureError(ValueError):
    """Invalid input or configuration for clip features."""


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class VideoFeatureConfig:
    hist_bins: int = 8
    channel_hist_bins: int = 4
    grid: int = 3
    edge_threshold: float = 0.1
    change_threshold: float = 0.1
    scene_cut_threshold: float = 0.5
    frame_stats: tuple = FRAME_STATS
    motion_stats: tuple = MOTION_STATS
    backbone: object = None
    backbone_weights: object = None
    embedding_stats: tuple = EMBEDDING_STATS
    embedding_size: int = 224
    embedding_normalize: str = "imagenet"
    device: str = "auto"
    batch_size: int = 64
    save_sequences: bool = True

    def __post_init__(self):
        for name in ("hist_bins", "channel_hist_bins", "grid"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or (
                    value < 1 or value > 64):
                raise VideoFeatureError(f"{name} must be an int in 1..64.")
        for name in ("edge_threshold", "change_threshold",
                     "scene_cut_threshold"):
            value = getattr(self, name)
            if not 0 < float(value) <= 2:
                raise VideoFeatureError(f"{name} must be in (0, 2].")
        self.frame_stats = tuple(self.frame_stats)
        self.motion_stats = tuple(self.motion_stats)
        self.embedding_stats = tuple(self.embedding_stats)
        for name, allowed in (("frame_stats", FRAME_STATS),
                              ("motion_stats", MOTION_STATS),
                              ("embedding_stats", EMBEDDING_STATS)):
            values = getattr(self, name)
            if not values or len(set(values)) != len(values) or any(
                    v not in allowed for v in values):
                raise VideoFeatureError(
                    f"{name} must be a non-empty subset of {allowed}.")
        if self.backbone is not None:
            if self.backbone not in BACKBONES:
                raise VideoFeatureError(
                    f"backbone must be None or one of {sorted(BACKBONES)}.")
            if not self.backbone_weights:
                raise VideoFeatureError(
                    "backbone_weights (a local weights file) is required "
                    "with a backbone; weights are never downloaded.")
            self.backbone_weights = str(self.backbone_weights)
        elif self.backbone_weights:
            raise VideoFeatureError("backbone_weights needs a backbone.")
        if self.embedding_normalize not in ("imagenet", "train"):
            raise VideoFeatureError(
                "embedding_normalize must be 'imagenet' or 'train'.")
        if isinstance(self.embedding_size, bool) or not isinstance(
                self.embedding_size, int) or self.embedding_size < 16:
            raise VideoFeatureError("embedding_size must be an int >= 16.")
        if isinstance(self.batch_size, bool) or not isinstance(
                self.batch_size, int) or self.batch_size < 1:
            raise VideoFeatureError("batch_size must be a positive int.")

    def to_dict(self):
        data = asdict(self)
        for key in ("frame_stats", "motion_stats", "embedding_stats"):
            data[key] = list(data[key])
        return data

    @property
    def config_id(self):
        data = self.to_dict()
        data.pop("device", None)
        data.pop("batch_size", None)
        data.pop("save_sequences", None)
        payload = json.dumps(data, sort_keys=True)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


# ---------------------------------------------------------------------------
# Hand-crafted features (NumPy)
# ---------------------------------------------------------------------------

def _grid_means(image, grid):
    height, width = image.shape[:2]
    rows = np.linspace(0, height, grid + 1).astype(int)
    cols = np.linspace(0, width, grid + 1).astype(int)
    values = []
    for r in range(grid):
        for c in range(grid):
            cell = image[rows[r]:max(rows[r + 1], rows[r] + 1),
                         cols[c]:max(cols[c + 1], cols[c] + 1)]
            values.append(float(cell.mean()))
    return values


def frame_feature_names(config):
    names = [f"rgb_mean_{c}" for c in "rgb"] + [f"rgb_std_{c}" for c in "rgb"]
    names += ["luma_mean", "luma_std", "sat_mean", "sat_std",
              "colorfulness"]
    names += [f"luma_hist_{i}" for i in range(config.hist_bins)]
    names += [f"hist_{c}_{i}" for c in "rgb"
              for i in range(config.channel_hist_bins)]
    names += ["laplacian_var", "gradient_mean", "edge_density"]
    names += [f"grid_luma_{i}" for i in range(config.grid ** 2)]
    return names


def motion_feature_names(config):
    names = ["diff_mean", "diff_std", "changed_fraction", "hist_distance"]
    names += [f"grid_diff_{i}" for i in range(config.grid ** 2)]
    return names


def _luma(frame):
    return frame @ _LUMA


def _luma_hist(luma, bins):
    hist, _ = np.histogram(luma, bins=bins, range=(0.0, 1.0))
    return hist / max(hist.sum(), 1)


def compute_frame_features(frame, config):
    """Appearance features of one RGB uint8 frame (H, W, 3)."""
    rgb = np.asarray(frame, dtype=np.float32) / 255.0
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise VideoFeatureError("frame must have shape (height, width, 3).")
    luma = _luma(rgb)
    high = rgb.max(axis=2)
    low = rgb.min(axis=2)
    saturation = (high - low) / (high + _EPS)
    rg = rgb[:, :, 0] - rgb[:, :, 1]
    yb = 0.5 * (rgb[:, :, 0] + rgb[:, :, 1]) - rgb[:, :, 2]
    colorfulness = math.sqrt(rg.std() ** 2 + yb.std() ** 2) + 0.3 * math.sqrt(
        rg.mean() ** 2 + yb.mean() ** 2)
    values = list(rgb.mean(axis=(0, 1))) + list(rgb.std(axis=(0, 1)))
    values += [luma.mean(), luma.std(), saturation.mean(), saturation.std(),
               colorfulness]
    values += list(_luma_hist(luma, config.hist_bins))
    for channel in range(3):
        hist, _ = np.histogram(rgb[:, :, channel],
                               bins=config.channel_hist_bins,
                               range=(0.0, 1.0))
        values += list(hist / max(hist.sum(), 1))
    if luma.shape[0] >= 3 and luma.shape[1] >= 3:
        lap = (luma[1:-1, :-2] + luma[1:-1, 2:] + luma[:-2, 1:-1]
               + luma[2:, 1:-1] - 4.0 * luma[1:-1, 1:-1])
        # forward differences: central differences miss 1-pixel detail
        gx = luma[:-1, 1:] - luma[:-1, :-1]
        gy = luma[1:, :-1] - luma[:-1, :-1]
        gradient = np.sqrt(gx ** 2 + gy ** 2)
        values += [lap.var(), gradient.mean(),
                   float((gradient > config.edge_threshold).mean())]
    else:
        values += [0.0, 0.0, 0.0]
    values += _grid_means(luma, config.grid)
    return np.asarray(values, dtype=np.float64)


def compute_motion_features(previous, current, config):
    """Motion features between two consecutive sampled frames."""
    a = _luma(np.asarray(previous, dtype=np.float32) / 255.0)
    b = _luma(np.asarray(current, dtype=np.float32) / 255.0)
    if a.shape != b.shape:
        raise VideoFeatureError("frames must have the same size.")
    diff = np.abs(b - a)
    hist_a = _luma_hist(a, config.hist_bins)
    hist_b = _luma_hist(b, config.hist_bins)
    values = [diff.mean(), diff.std(),
              float((diff > config.change_threshold).mean()),
              float(np.abs(hist_a - hist_b).sum())]
    values += _grid_means(diff, config.grid)
    return np.asarray(values, dtype=np.float64)


def _pool(matrix, stats):
    """Pool (T, D) over time -> dict stat -> (D,)."""
    out = {}
    count = matrix.shape[0]
    for stat in stats:
        if stat == "mean":
            out[stat] = matrix.mean(axis=0)
        elif stat == "std":
            out[stat] = matrix.std(axis=0)
        elif stat == "min":
            out[stat] = matrix.min(axis=0)
        elif stat == "max":
            out[stat] = matrix.max(axis=0)
        elif stat == "slope":
            if count < 2:
                out[stat] = np.zeros(matrix.shape[1])
            else:
                t = np.linspace(0.0, 1.0, count)
                t = t - t.mean()
                out[stat] = (t[:, None] * (matrix - matrix.mean(axis=0))
                             ).sum(axis=0) / (t ** 2).sum()
    return out


def clip_feature_names(config, embedding_dim=0):
    names = []
    for base in frame_feature_names(config):
        names += [f"frame_{base}_{stat}" for stat in config.frame_stats]
    for base in motion_feature_names(config):
        names += [f"motion_{base}_{stat}" for stat in config.motion_stats]
    names += ["clip_scene_cuts", "clip_duration_seconds", "clip_aspect_ratio",
              "clip_num_frames"]
    for index in range(embedding_dim):
        names += [f"emb_{index:04d}_{stat}" for stat in config.embedding_stats]
    return names


def compute_clip_features(frames, config, duration_seconds=None,
                          aspect_ratio=None, embeddings=None):
    """Fixed-length vector for one clip; also returns the per-frame matrix.

    ``frames`` is (N, H, W, 3) uint8. Returns ``(vector, sequence)`` where
    ``sequence`` is the (N, D) per-frame appearance matrix with the motion
    to the previous frame appended (zeros for the first frame).
    """
    frames = np.asarray(frames)
    if frames.ndim != 4 or frames.shape[0] == 0 or frames.shape[3] != 3:
        raise VideoFeatureError("frames must have shape (n, height, width, 3).")
    per_frame = np.stack([compute_frame_features(f, config) for f in frames])
    motion_dim = len(motion_feature_names(config))
    if frames.shape[0] > 1:
        motion = np.stack([
            compute_motion_features(frames[i - 1], frames[i], config)
            for i in range(1, frames.shape[0])
        ])
    else:
        motion = np.zeros((1, motion_dim))
    parts = []
    pooled = _pool(per_frame, config.frame_stats)
    parts.append(np.stack([pooled[s] for s in config.frame_stats],
                          axis=1).reshape(-1))
    pooled = _pool(motion, config.motion_stats)
    parts.append(np.stack([pooled[s] for s in config.motion_stats],
                          axis=1).reshape(-1))
    scene_cuts = float((motion[:, 3] > config.scene_cut_threshold).sum()) \
        if frames.shape[0] > 1 else 0.0
    parts.append(np.array([
        scene_cuts,
        float(duration_seconds) if duration_seconds is not None else np.nan,
        float(aspect_ratio) if aspect_ratio is not None else np.nan,
        float(frames.shape[0]),
    ]))
    if embeddings is not None:
        pooled = _pool(np.asarray(embeddings, dtype=np.float64),
                       config.embedding_stats)
        parts.append(np.stack([pooled[s] for s in config.embedding_stats],
                              axis=1).reshape(-1))
    padded_motion = np.vstack([np.zeros((1, motion_dim)), motion]) \
        if frames.shape[0] > 1 else np.zeros((1, motion_dim))
    sequence = np.hstack([per_frame, padded_motion])
    return np.concatenate(parts), sequence


# ---------------------------------------------------------------------------
# Optional local backbone (PyTorch, lazy)
# ---------------------------------------------------------------------------

def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class LocalBackboneEmbedder:
    """Penultimate-layer embeddings from a torchvision model + local weights.

    ``weights_path`` may hold a plain state dict or a dict with
    ``model_state_dict`` (the Stage 5 checkpoint format). It is loaded with
    ``torch.load(weights_only=True)``; the classification head is dropped.
    Only one embedder should be alive at a time (GPU memory).
    """

    def __init__(self, name, weights_path, device="auto", size=224,
                 mean=IMAGENET_MEAN, std=IMAGENET_STD, batch_size=64):
        if name not in BACKBONES:
            raise VideoFeatureError(
                f"backbone must be one of {sorted(BACKBONES)}.")
        weights_path = Path(weights_path)
        if not weights_path.is_file():
            raise VideoFeatureError(
                f"Backbone weights file not found: {weights_path}")
        try:
            import torch
            from torchvision import models
        except ImportError as exc:
            raise VideoFeatureError(
                "PyTorch and torchvision are required for backbone "
                "embeddings. Run without --backbone, or install them."
            ) from exc
        self.torch = torch
        builder, head, dim = BACKBONES[name]
        model = getattr(models, builder)(weights=None)
        setattr(model, head, torch.nn.Identity())
        try:
            data = torch.load(weights_path, map_location="cpu",
                              weights_only=True)
        except Exception as exc:  # noqa: BLE001 - torch raises many types
            raise VideoFeatureError(
                f"Could not load weights safely from {weights_path}: {exc}"
            ) from exc
        state = data.get("model_state_dict", data) if isinstance(
            data, dict) else None
        if not isinstance(state, dict):
            raise VideoFeatureError(
                "Weights file must hold a state dict or a dict with "
                "'model_state_dict'.")
        prefix = head + "."
        filtered = {k[7:] if k.startswith("module.") else k: v
                    for k, v in state.items()}
        filtered = {k: v for k, v in filtered.items()
                    if not k.startswith(prefix)}
        result = model.load_state_dict(filtered, strict=False)
        if result.missing_keys:
            raise VideoFeatureError(
                f"Weights do not match {name}: missing "
                f"{result.missing_keys[:5]}")
        if device is None or str(device) == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.model = model.to(self.device).eval()
        self.name = name
        self.dim = dim
        self.size = int(size)
        self.mean = torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1)
        self.std = torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1)
        self.batch_size = int(batch_size)
        self.weights_sha256 = _sha256(weights_path)
        self.unexpected_keys = list(result.unexpected_keys)

    def embed(self, frames):
        torch = self.torch
        frames = np.asarray(frames, dtype=np.uint8)
        outputs = []
        with torch.no_grad():
            for start in range(0, frames.shape[0], self.batch_size):
                batch = torch.from_numpy(
                    frames[start:start + self.batch_size].copy()).float()
                batch = batch.permute(0, 3, 1, 2) / 255.0
                if batch.shape[-1] != self.size or batch.shape[-2] != self.size:
                    batch = torch.nn.functional.interpolate(
                        batch, size=(self.size, self.size), mode="bilinear",
                        align_corners=False)
                batch = (batch - self.mean) / self.std
                features = self.model(batch.to(self.device))
                outputs.append(features.float().cpu().numpy())
        return np.concatenate(outputs, axis=0)

    def close(self):
        self.model = None
        if self.device.type == "cuda":
            self.torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# Dataset helper
# ---------------------------------------------------------------------------

def fit_feature_scaler(table, feature_names, split_column="split",
                       train_value="train"):
    """Mean/std per feature computed on TRAIN rows only (not applied)."""
    train = table[table[split_column].astype(str) == train_value]
    if train.empty:
        return None
    values = train[list(feature_names)].to_numpy(dtype=np.float64)
    mean = np.nanmean(values, axis=0)
    std = np.nanstd(values, axis=0)
    safe = np.where(std > 0, std, 1.0)
    return {
        "fitted_on": train_value,
        "n_rows": int(values.shape[0]),
        "feature_names": list(feature_names),
        "mean": np.nan_to_num(mean).tolist(),
        "std": np.nan_to_num(std).tolist(),
        "scale": np.nan_to_num(safe, nan=1.0).tolist(),
    }


@dataclass
class VideoFeatureResult:
    output_dir: str
    features: pd.DataFrame
    feature_names: list
    failures: pd.DataFrame
    scaler: object
    state: dict
    audit_log: VideoPreprocessingAuditLog
    paths: dict = field(default_factory=dict)


ID_COLUMNS = ("row", "segment", "split", "label", "relative_path",
              "frames_path", "sha256")


def _text(value):
    if value is None:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    return str(value)


def extract_video_features(frames_dir, output_dir, config=None):
    """Compute clip features for every clip of a Phase 8.2 output folder.

    ``output_dir`` must be new or empty. The Phase 8.2 cache is only read.
    The scaler statistics use TRAIN rows only; valid/test rows never
    influence any fitted value. With ``embedding_normalize="train"`` the
    backbone input normalisation is the Phase 8.2 train-only channel
    statistics.
    """
    if config is None:
        config = VideoFeatureConfig()
    if not isinstance(config, VideoFeatureConfig):
        raise TypeError("config must be a VideoFeatureConfig.")
    frames_dir = Path(frames_dir).resolve()
    manifest, frames_state = load_frame_manifest(frames_dir)
    output = Path(output_dir).resolve()
    if output == frames_dir:
        raise VideoFeatureError("output_dir must differ from frames_dir.")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(
            f"output_dir is not empty: {output}. Choose a new folder.")
    if manifest.empty:
        raise VideoFeatureError("The Phase 8.2 manifest has no clips.")

    audit = VideoPreprocessingAuditLog()
    audit.record("input", "frames_cache_read", details={
        "frames_dir": str(frames_dir), "clips": int(len(manifest)),
        "phase": frames_state.get("phase"),
        "num_frames": frames_state.get("num_frames"),
    })

    embedder = None
    backbone_info = None
    if config.backbone is not None:
        if config.embedding_normalize == "train":
            stats = frames_state.get("train_channel_stats") or {}
            if not stats.get("mean_rgb"):
                raise VideoFeatureError(
                    "embedding_normalize='train' needs Phase 8.2 "
                    "train_channel_stats.")
            mean, std = stats["mean_rgb"], [max(s, 1e-3)
                                            for s in stats["std_rgb"]]
        else:
            mean, std = IMAGENET_MEAN, IMAGENET_STD
        embedder = LocalBackboneEmbedder(
            config.backbone, config.backbone_weights, device=config.device,
            size=config.embedding_size, mean=mean, std=std,
            batch_size=config.batch_size)
        backbone_info = {
            "name": config.backbone,
            "weights_path": config.backbone_weights,
            "weights_sha256": embedder.weights_sha256,
            "embedding_dim": embedder.dim,
            "device": str(embedder.device),
            "normalize": config.embedding_normalize,
            "unexpected_keys_ignored": len(embedder.unexpected_keys),
            "policy_note": (
                "External/pretrained weights may be restricted by the "
                "competition rules; verify before use."),
        }
        audit.record("backbone", "backbone_loaded", details=backbone_info)

    names = clip_feature_names(config, embedder.dim if embedder else 0)
    output.mkdir(parents=True, exist_ok=True)
    sequences_dir = output / "sequences"
    # the column is written only for grouped data (see Phase 8.2)
    has_groups = "group" in manifest and manifest["group"].notna().any()
    rows = []
    failures = []
    vectors = []
    try:
        for record in manifest.to_dict(orient="records"):
            try:
                clip = load_clip_frames(frames_dir, record["frames_path"])
                frames = clip["frames"]
                height = record.get("original_height")
                width = record.get("original_width")
                aspect = None
                if height and width and not (
                        isinstance(height, float) and math.isnan(height)):
                    aspect = float(width) / float(height)
                    if int(record.get("rotation") or 0) in (90, 270):
                        aspect = 1.0 / aspect
                embeddings = embedder.embed(frames) if embedder else None
                vector, sequence = compute_clip_features(
                    frames, config,
                    duration_seconds=record.get("duration_seconds"),
                    aspect_ratio=aspect, embeddings=embeddings)
            except (OSError, ValueError, KeyError) as exc:
                failures.append({"row": record.get("row"),
                                 "frames_path": record.get("frames_path"),
                                 "split": record.get("split"),
                                 "error": f"{type(exc).__name__}: {exc}"})
                audit.record("extract", "clip_failed",
                             split=_text(record.get("split")),
                             row=record.get("row"), reason=str(exc)[:300])
                continue
            if vector.shape[0] != len(names):
                raise VideoFeatureError("Feature length mismatch.")
            sequence_path = ""
            if config.save_sequences:
                sequences_dir.mkdir(parents=True, exist_ok=True)
                target = sequences_dir / f"{int(record['row']):06d}.npz"
                np.savez_compressed(
                    target, sequence=sequence.astype(np.float32),
                    embeddings=(embeddings.astype(np.float32)
                                if embeddings is not None
                                else np.zeros((0,), np.float32)))
                sequence_path = target.relative_to(output).as_posix()
            split = _text(record.get("split"))
            row = {
                "row": int(record["row"]),
                "segment": 0,
                "split": split,
                "label": "" if split == "test" else _text(record.get("label")),
                "relative_path": _text(record.get("relative_path")),
                "frames_path": _text(record.get("frames_path")),
                "sha256": _text(record.get("sha256")),
                "sequence_path": sequence_path,
            }
            if has_groups:
                row["group"] = _text(record.get("group"))
            rows.append(row)
            vectors.append(vector)
    finally:
        if embedder is not None:
            embedder.close()

    if not rows:
        raise VideoFeatureError("No clip could be processed; see failures.")
    matrix = np.vstack(vectors)
    table = pd.DataFrame(rows)
    features = pd.DataFrame(matrix, columns=names)
    table = pd.concat([table.reset_index(drop=True), features], axis=1)
    scaler = fit_feature_scaler(table, names)
    audit.record("fit", "scaler_statistics", split="train", details={
        "fitted": scaler is not None,
        "n_rows": scaler["n_rows"] if scaler else 0,
    })

    paths = {}
    features_csv = output / "features.csv"
    table.to_csv(features_csv, index=False, float_format="%.8g")
    paths["features_csv"] = str(features_csv)
    (output / "feature_names.json").write_text(json.dumps(names, indent=2),
                                               encoding="utf-8")
    paths["feature_names_json"] = str(output / "feature_names.json")
    matrix_path = output / "feature_matrix.npz"
    np.savez(matrix_path, X=matrix, feature_names=np.array(names),
             row=table["row"].to_numpy(), split=table["split"].to_numpy())
    paths["matrix_npz"] = str(matrix_path)
    scaler_path = output / "feature_scaler.json"
    scaler_path.write_text(json.dumps(scaler, indent=2), encoding="utf-8")
    paths["scaler_json"] = str(scaler_path)
    failures_frame = pd.DataFrame(
        failures, columns=["row", "frames_path", "split", "error"])
    failures_frame.to_csv(output / "failures.csv", index=False)
    paths["failures_csv"] = str(output / "failures.csv")
    counts = table["split"].value_counts().to_dict()
    state = {
        "phase": PHASE,
        "frames_dir": str(frames_dir),
        "frames_state": {
            "phase": frames_state.get("phase"),
            "num_frames": frames_state.get("num_frames"),
            "frame_shape": frames_state.get("frame_shape"),
            "seed": frames_state.get("seed"),
        },
        "config": config.to_dict(),
        "config_id": config.config_id,
        "feature_count": len(names),
        "feature_groups": {
            "frame": sum(1 for n in names if n.startswith("frame_")),
            "motion": sum(1 for n in names if n.startswith("motion_")),
            "clip": sum(1 for n in names if n.startswith("clip_")),
            "embedding": sum(1 for n in names if n.startswith("emb_")),
        },
        "sequence_feature_names": frame_feature_names(config)
        + ["motion_" + n for n in motion_feature_names(config)],
        "backbone": backbone_info,
        "scaler_fitted_on": "train" if scaler else None,
        "counts": {"clips": int(len(table)), "failures": len(failures),
                   "by_split": {str(k): int(v) for k, v in counts.items()}},
    }
    state_path = output / "feature_state.json"
    state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")
    paths["state_json"] = str(state_path)
    audit.record("output", "artifacts_written", details=paths)
    paths["audit_log"] = str(audit.write_jsonl(output / "audit_log.jsonl"))
    return VideoFeatureResult(
        output_dir=str(output), features=table, feature_names=names,
        failures=failures_frame, scaler=scaler, state=state,
        audit_log=audit, paths=paths)


def load_sequence(features_dir, sequence_path):
    """Load the per-frame feature matrix (and embeddings) of one clip."""
    output = Path(features_dir).resolve()
    target = (output / sequence_path).resolve()
    try:
        target.relative_to(output)
    except ValueError as exc:
        raise VideoFeatureError(
            "sequence_path must stay inside features_dir.") from exc
    with np.load(target, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def format_features_summary(result):
    state = result.state
    groups = state["feature_groups"]
    lines = [
        "Video clip features (Phase 8.3)",
        f"  output        : {result.output_dir}",
        f"  clips         : {state['counts']['clips']} "
        f"{state['counts']['by_split']}, failures "
        f"{state['counts']['failures']}",
        f"  features      : {state['feature_count']} (frame {groups['frame']}"
        f", motion {groups['motion']}, clip {groups['clip']}, embedding "
        f"{groups['embedding']})",
        f"  config_id     : {state['config_id']}",
        f"  backbone      : "
        f"{state['backbone']['name'] if state['backbone'] else 'none'}",
        f"  scaler        : fitted on {state['scaler_fitted_on']}",
    ]
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Clip features from a Phase 8.2 frame cache (Phase 8.3)."
    )
    parser.add_argument("frames_dir", help="Phase 8.2 output folder.")
    parser.add_argument("--output", required=True,
                        help="New or empty output folder.")
    parser.add_argument("--grid", type=int, default=3)
    parser.add_argument("--hist-bins", type=int, default=8)
    parser.add_argument("--backbone", choices=sorted(BACKBONES),
                        default=None)
    parser.add_argument("--backbone-weights", default=None,
                        help="Local weights file (state dict or Stage 5 "
                             "checkpoint). Never downloaded.")
    parser.add_argument("--embedding-normalize",
                        choices=("imagenet", "train"), default="imagenet")
    parser.add_argument("--embedding-size", type=int, default=224)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--no-sequences", action="store_true")
    args = parser.parse_args(argv)
    config = VideoFeatureConfig(
        grid=args.grid, hist_bins=args.hist_bins, backbone=args.backbone,
        backbone_weights=args.backbone_weights,
        embedding_normalize=args.embedding_normalize,
        embedding_size=args.embedding_size, device=args.device,
        batch_size=args.batch_size, save_sequences=not args.no_sequences)
    result = extract_video_features(args.frames_dir, args.output, config)
    print(format_features_summary(result))
    print(f"Saved: {result.paths['features_csv']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
