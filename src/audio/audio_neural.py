"""Phase 7.5 - Local neural audio classifier (small CNN on log-mel).

Input is the Phase 7.3 output folder (``features.csv`` +
``feature_state.json``). The neural model does not use the summary
features; it reads the log-mel spectrogram of every row:

1. ``frames/row<row>_seg<segment>.npz`` when Phase 7.3 ran with
   ``save_frames=True``;
2. the Phase 7.3 ``.npz`` cache (``<sha256>_<config_id>.npz``) when it
   exists;
3. otherwise the log-mel is recomputed from ``source_path`` with the
   exact Phase 7.3 configuration (NumPy/SciPy only). The SHA-256 of the
   file is checked against ``features.csv``.

So the train/valid/test rows are exactly the rows the Phase 7.4 baseline
used, which makes the comparison fair.

* ``AudioNeuralConfig``: validated, JSON-serializable options (seed,
  device, epochs, batch size, learning rate, CNN channels, dropout,
  early stopping, augmentation, local initial weights).
* ``AudioNeuralClassifier``: small 2-D CNN trained FROM SCRATCH (Conv ->
  BatchNorm -> ReLU -> MaxPool blocks, global average pooling, linear
  head). Normalisation statistics (per mel band) come from the training
  part only. Early stopping uses an internal holdout taken from the
  TRAIN split (grouped by file), never from valid. Optional augmentation
  (random time shift, Gaussian noise) is applied to training batches
  only.
* ``run_audio_neural``: fit on train, evaluate on valid with the same
  metrics as Phase 7.4 (``evaluate_audio_predictions``, per-file score
  averaging), predict test with test labels blanked, JSON report with
  seed, configuration, training history, and resource estimates.
* ``compare_with_audio_baseline``: metric differences against a Phase 7.4
  ``baseline_report.json`` on the same validation split, with
  comparability checks.
* ``save_audio_neural_artifacts`` and the CLI
  ``python -m src.audio.audio_neural FEATURES_DIR --output OUT_DIR``.

PyTorch is OPTIONAL and imported lazily. Without it everything that does
not train or predict (config, input loading, estimates, comparison)
still works and training raises ``AudioNeuralDependencyError`` with a
clear message. Nothing is downloaded and no cloud service is used;
initial weights can only come from a local file.

Only one neural model is kept in memory at a time: building a new model
releases the previous one, and ``run_audio_neural`` releases its model
after prediction unless ``keep_model=True``.

A CNN trained from scratch on a small dataset usually does NOT beat the
classical baseline. Metrics are validation-split metrics on the data
provided, not a claim about real-world or leaderboard performance.
"""

import argparse
import contextlib
import gc
import hashlib
import json
import math
import random
import re
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .audio_baseline import (
    DEFAULT_METRICS,
    LEVELS,
    PREDICTION_COLUMN,
    SUPPORTED_METRICS,
    _distribution,
    _file_keys,
    _json_safe,
    _predict_frame,
    _resolve_metrics,
    _split_frames,
    _text,
    aggregate_segment_scores,
    evaluate_audio_predictions,
    load_feature_table,
)
from .audio_features import AudioFeatureConfig, AudioFeatureExtractor, log_mel_spectrogram


__all__ = [
    "DISCLAIMER",
    "MODEL_NAME",
    "MONITORS",
    "AudioLogMelData",
    "AudioNeuralClassifier",
    "AudioNeuralConfig",
    "AudioNeuralDependencyError",
    "AudioNeuralResult",
    "check_audio_neural_dependencies",
    "compare_with_audio_baseline",
    "estimate_cnn_memory_mb",
    "estimate_cnn_parameters",
    "load_audio_baseline_report",
    "load_audio_neural_classifier",
    "load_log_mel_inputs",
    "run_audio_neural",
    "save_audio_neural_artifacts",
    "torch_available",
    "build_parser",
    "main",
]

PHASE = "7.5"
MODEL_NAME = "small_cnn"
MONITORS = ("loss", "accuracy", "macro_f1")
SUPPORTED_DEVICES_HINT = "'auto', 'cpu', 'cuda' or 'cuda:<index>'"
FRAME_SOURCES = ("auto", "frames", "cache", "recompute")
WEIGHTS_FILE = "model_state.pt"
METADATA_FILE = "model_metadata.json"
MIN_TRAIN_FILES_PER_CLASS_WARNING = 5
_BYTES = 4
_TRAINING_TENSORS_PER_PARAMETER = 4  # weights, gradients, two Adam moments
DISCLAIMER = (
    "Metrics are computed on the validation split of the provided data "
    "only. They are not a claim about real-world or leaderboard "
    "performance. A small CNN trained from scratch without pretraining "
    "usually does not beat the classical baseline on small datasets."
)


class AudioNeuralDependencyError(RuntimeError):
    """Raised when PyTorch is needed but not installed."""


# ---------------------------------------------------------------------------
# Optional dependency
# ---------------------------------------------------------------------------


def _import_torch():
    try:
        import torch
    except ImportError as error:
        raise AudioNeuralDependencyError(
            "PyTorch is required to train or run the Phase 7.5 neural audio "
            "model but is not installed in this environment. Install it "
            "inside the project .venv only (for example with "
            "requirements-vision-cu130.txt), or use the Phase 7.4 classical "
            "baseline. Nothing is installed or downloaded automatically."
        ) from error
    return torch


def torch_available():
    """True when ``torch`` can be imported (nothing is installed)."""
    try:
        _import_torch()
    except AudioNeuralDependencyError:
        return False
    except Exception:  # a broken install counts as unavailable
        return False
    return True


def check_audio_neural_dependencies():
    """Report optional dependency status without raising."""
    status = {"torch": False, "torch_version": None, "cuda_available": False,
              "cuda_device_count": 0, "cuda_device_name": None, "message": ""}
    try:
        torch = _import_torch()
    except Exception as error:
        status["message"] = str(error)
        return status
    status["torch"] = True
    status["torch_version"] = str(torch.__version__)
    try:
        status["cuda_available"] = bool(torch.cuda.is_available())
        if status["cuda_available"]:
            status["cuda_device_count"] = int(torch.cuda.device_count())
            status["cuda_device_name"] = str(torch.cuda.get_device_name(0))
    except Exception as error:  # driver problems must not crash the check
        status["message"] = f"CUDA check failed: {error}"
    if not status["message"]:
        status["message"] = ("PyTorch available; CUDA available."
                             if status["cuda_available"]
                             else "PyTorch available; CPU only.")
    return status


def _versions(torch=None):
    versions = {"python": sys.version.split()[0], "numpy": np.__version__,
                "pandas": pd.__version__, "torch": None, "cuda": None}
    if torch is not None:
        versions["torch"] = str(torch.__version__)
        versions["cuda"] = getattr(torch.version, "cuda", None)
    return versions


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


def _is_int(value):
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool)


def _is_number(value):
    return (isinstance(value, (int, float, np.integer, np.floating))
            and not isinstance(value, bool) and math.isfinite(float(value)))


def _validate_device_string(device):
    if not isinstance(device, str) or not device.strip():
        raise ValueError(f"device must be {SUPPORTED_DEVICES_HINT}.")
    value = device.strip().lower()
    if value in ("auto", "cpu", "cuda") or re.fullmatch(r"cuda:\d+", value):
        return value
    raise ValueError(f"device must be {SUPPORTED_DEVICES_HINT}.")


def _check_local_path(name, value):
    if value is None:
        return
    text = str(value)
    if re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", text):
        raise ValueError(f"{name} must be a local file path; URLs are not allowed "
                         "(nothing is downloaded).")
    if not text.strip():
        raise ValueError(f"{name} must not be empty.")


@dataclass(frozen=True)
class AudioNeuralConfig:
    """Training options. Every option is recorded in the JSON report."""

    seed: int = 42
    device: str = "auto"
    epochs: int = 30
    batch_size: int = 32
    eval_batch_size: int | None = None
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    channels: tuple = (16, 32, 64)
    dropout: float = 0.3
    max_frames: int | None = None
    max_frames_cap: int = 1000
    holdout_fraction: float = 0.15
    early_stopping_patience: int = 5
    min_delta: float = 1e-4
    monitor: str = "loss"
    class_weight: str | None = None
    augment_time_shift: float = 0.0
    augment_noise_std: float = 0.0
    use_amp: bool = False
    deterministic: bool = True
    num_threads: int | None = None
    max_memory_fraction: float = 0.8
    init_weights_path: str | None = None

    def __post_init__(self):
        if not _is_int(self.seed) or self.seed < 0:
            raise ValueError("seed must be an int >= 0.")
        object.__setattr__(self, "device", _validate_device_string(self.device))
        for name in ("epochs", "batch_size", "max_frames_cap"):
            value = getattr(self, name)
            if not _is_int(value) or value < 1:
                raise ValueError(f"{name} must be an int >= 1.")
        for name in ("eval_batch_size", "max_frames", "num_threads"):
            value = getattr(self, name)
            if value is not None and (not _is_int(value) or value < 1):
                raise ValueError(f"{name} must be an int >= 1 or None.")
        if not _is_int(self.early_stopping_patience) or self.early_stopping_patience < 1:
            raise ValueError("early_stopping_patience must be an int >= 1.")
        if not _is_number(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning_rate must be a positive finite number.")
        if not _is_number(self.weight_decay) or self.weight_decay < 0:
            raise ValueError("weight_decay must be a finite number >= 0.")
        if not _is_number(self.min_delta) or self.min_delta < 0:
            raise ValueError("min_delta must be a finite number >= 0.")
        channels = tuple(self.channels) if isinstance(self.channels, (list, tuple)) else None
        if not channels or len(channels) > 6 or not all(_is_int(c) and 1 <= c <= 512 for c in channels):
            raise ValueError("channels must be 1 to 6 ints between 1 and 512.")
        object.__setattr__(self, "channels", tuple(int(c) for c in channels))
        if not _is_number(self.dropout) or not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1).")
        if not _is_number(self.holdout_fraction) or not 0.0 <= self.holdout_fraction < 0.5:
            raise ValueError("holdout_fraction must be in [0, 0.5); 0 disables early stopping.")
        if self.monitor not in MONITORS:
            raise ValueError(f"monitor must be one of {MONITORS}.")
        if self.class_weight not in (None, "balanced"):
            raise ValueError("class_weight must be None or 'balanced'.")
        if not _is_number(self.augment_time_shift) or not 0.0 <= self.augment_time_shift <= 0.5:
            raise ValueError("augment_time_shift must be in [0, 0.5] (fraction of frames).")
        if not _is_number(self.augment_noise_std) or self.augment_noise_std < 0:
            raise ValueError("augment_noise_std must be a finite number >= 0.")
        if not _is_number(self.max_memory_fraction) or not 0.0 < self.max_memory_fraction <= 1.0:
            raise ValueError("max_memory_fraction must be in (0, 1].")
        for name in ("use_amp", "deterministic"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} must be a bool.")
        _check_local_path("init_weights_path", self.init_weights_path)

    @property
    def resolved_eval_batch_size(self):
        return self.eval_batch_size or self.batch_size

    @property
    def augmentation_enabled(self):
        return self.augment_time_shift > 0 or self.augment_noise_std > 0

    def to_dict(self):
        data = asdict(self)
        data["channels"] = list(self.channels)
        data["model"] = MODEL_NAME
        return data

    @classmethod
    def from_dict(cls, data):
        data = dict(data)
        data.pop("model", None)
        if "channels" in data:
            data["channels"] = tuple(data["channels"])
        return cls(**data)


# ---------------------------------------------------------------------------
# Log-mel inputs (NumPy only)
# ---------------------------------------------------------------------------


@dataclass
class AudioLogMelData:
    """Rows of ``features.csv`` (id columns) and their log-mel arrays."""

    table: pd.DataFrame
    spectrograms: list
    n_mels: int
    feature_state: dict = field(default_factory=dict)
    sources: dict = field(default_factory=dict)
    warnings: list = field(default_factory=list)

    def __len__(self):
        return len(self.spectrograms)


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_npz_log_mel(path):
    with np.load(path, allow_pickle=False) as data:
        if "log_mel" not in data.files:
            return None
        return np.array(data["log_mel"], dtype=np.float32)


def _recompute_log_mel(path, config):
    extractor = AudioFeatureExtractor(config)
    signal, rate = extractor.load_signal(path)
    fmax = config.fmax if config.fmax is not None else rate / 2.0
    spec = log_mel_spectrogram(
        signal, rate, n_fft=config.n_fft, hop_length=config.hop_length,
        win_length=config.win_length, window=config.window, center=config.center,
        pad_mode=config.pad_mode, n_mels=config.n_mels, fmin=config.fmin, fmax=fmax,
        mel_scale=config.mel_scale, mel_norm=config.mel_norm, amin=config.amin,
        top_db=config.top_db)
    return np.asarray(spec, dtype=np.float32)


def load_log_mel_inputs(features_dir, frame_source="auto", cache_dir=None):
    """Log-mel spectrogram for every row of a Phase 7.3 output folder.

    ``frame_source``: ``auto`` (saved frames, then cache, then recompute),
    ``frames``, ``cache`` or ``recompute``. Input audio files are only
    read. Returns an :class:`AudioLogMelData` aligned with ``features.csv``.
    """
    if frame_source not in FRAME_SOURCES:
        raise ValueError(f"frame_source must be one of {FRAME_SOURCES}.")
    folder = Path(features_dir)
    table, feature_names, state = load_feature_table(folder)
    if not state or "config" not in state:
        raise ValueError("feature_state.json with the Phase 7.3 config is required "
                         "to rebuild log-mel inputs.")
    config = AudioFeatureConfig.from_dict(state["config"])
    config_id = state.get("config_id") or config.config_id
    if cache_dir is None:
        cache_dir = (state.get("cache") or {}).get("dir")
    cache_root = Path(cache_dir) if cache_dir else folder / "cache"
    frames_root = folder / "frames"
    id_columns = [c for c in table.columns if c not in feature_names]
    ids = table[id_columns].reset_index(drop=True)
    spectrograms = []
    sources = {"frames": 0, "cache": 0, "recompute": 0}
    hash_mismatch = 0
    for index in range(len(ids)):
        row = ids.iloc[index]
        spec = None
        used = None
        if frame_source in ("auto", "frames"):
            path = frames_root / f"row{_text(row.get('row'))}_seg{_text(row.get('segment'))}.npz"
            if path.is_file():
                spec, used = _read_npz_log_mel(path), "frames"
        sha = _text(row.get("sha256"))
        if spec is None and frame_source in ("auto", "cache") and sha:
            path = cache_root / f"{sha}_{config_id}.npz"
            if path.is_file():
                spec, used = _read_npz_log_mel(path), "cache"
        if spec is None and frame_source in ("auto", "recompute"):
            source = _text(row.get("source_path"))
            if not source or not Path(source).is_file():
                raise FileNotFoundError(
                    f"Row {_text(row.get('row'))}: no saved frames or cache and the "
                    f"source audio is missing: {source!r}")
            if sha and _sha256(source) != sha:
                hash_mismatch += 1
            spec, used = _recompute_log_mel(source, config), "recompute"
        if spec is None:
            raise FileNotFoundError(
                f"Row {_text(row.get('row'))}: no log-mel found with frame_source="
                f"{frame_source!r}.")
        if spec.ndim != 2 or spec.shape[0] != int(config.n_mels) or spec.shape[1] < 1:
            raise ValueError(f"Row {_text(row.get('row'))}: log-mel has shape "
                             f"{spec.shape}, expected ({config.n_mels}, frames).")
        if not np.all(np.isfinite(spec)):
            raise ValueError(f"Row {_text(row.get('row'))}: log-mel has non-finite values.")
        spectrograms.append(spec)
        sources[used] += 1
    data_warnings = []
    if hash_mismatch:
        data_warnings.append(
            f"{hash_mismatch} source file(s) changed since Phase 7.3 (sha256 differs); "
            "their log-mel was recomputed from the current file.")
    return AudioLogMelData(table=ids, spectrograms=spectrograms,
                           n_mels=int(config.n_mels), feature_state=state,
                           sources=sources, warnings=data_warnings)


def _fix_frames(spec, max_frames):
    """Crop (from the start) or pad with zeros to ``max_frames`` columns."""
    n = spec.shape[1]
    if n >= max_frames:
        return spec[:, :max_frames]
    out = np.zeros((spec.shape[0], max_frames), dtype=np.float32)
    out[:, :n] = spec
    return out


# ---------------------------------------------------------------------------
# Estimates (no torch needed)
# ---------------------------------------------------------------------------


def _pooled(size, blocks):
    for _ in range(blocks):
        size = (size + 1) // 2  # MaxPool2d(2, ceil_mode=True)
    return size


def estimate_cnn_parameters(config, num_classes):
    """Exact trainable parameter count of the small CNN."""
    if num_classes < 2:
        raise ValueError("num_classes must be >= 2.")
    total = 0
    in_channels = 1
    for out_channels in config.channels:
        total += in_channels * out_channels * 9 + out_channels  # conv 3x3 + bias
        total += 2 * out_channels  # BatchNorm weight + bias
        in_channels = out_channels
    total += in_channels * num_classes + num_classes
    return int(total)


def estimate_cnn_memory_mb(config, num_classes, n_mels, max_frames, n_rows=0):
    """Rough memory estimate (MB) for a go/no-go check, not a measurement.

    ``training_mb``: weights + gradients + Adam moments + activations of
    one training batch. ``inference_mb``: weights + activations of one
    evaluation batch. ``dataset_ram_mb``: float32 inputs of ``n_rows``.
    """
    parameters = estimate_cnn_parameters(config, num_classes)
    activation_values = n_mels * max_frames  # input
    height, width = n_mels, max_frames
    for index, channels in enumerate(config.channels):
        # conv, batch-norm, relu outputs before pooling, pooled output
        activation_values += 3 * channels * height * width
        height, width = _pooled(height, 1), _pooled(width, 1)
        activation_values += channels * height * width
    factor = 0.5 if config.use_amp else 1.0
    train_activations = activation_values * config.batch_size * _BYTES * 2 * factor
    eval_activations = activation_values * config.resolved_eval_batch_size * _BYTES * factor
    weights = parameters * _BYTES
    return {
        "parameters": parameters,
        "training_mb": round((weights * _TRAINING_TENSORS_PER_PARAMETER + train_activations) / 1024 ** 2, 2),
        "inference_mb": round((weights + eval_activations) / 1024 ** 2, 2),
        "dataset_ram_mb": round(n_rows * n_mels * max_frames * _BYTES / 1024 ** 2, 2),
        "note": "Approximation for a go/no-go check, not a measurement.",
    }


# ---------------------------------------------------------------------------
# Model (torch imported lazily)
# ---------------------------------------------------------------------------


def _build_model(torch, config, num_classes):
    nn = torch.nn

    class SmallAudioCNN(nn.Module):
        def __init__(self):
            super().__init__()
            layers = []
            in_channels = 1
            for out_channels in config.channels:
                layers += [
                    nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
                    nn.BatchNorm2d(out_channels),
                    nn.ReLU(inplace=True),
                    nn.MaxPool2d(2, ceil_mode=True),
                ]
                in_channels = out_channels
            self.features = nn.Sequential(*layers)
            self.pool = nn.AdaptiveAvgPool2d(1)
            self.dropout = nn.Dropout(float(config.dropout))
            self.classifier = nn.Linear(in_channels, num_classes)

        def forward(self, inputs):
            hidden = self.features(inputs.unsqueeze(1))
            hidden = self.pool(hidden).flatten(1)
            return self.classifier(self.dropout(hidden))

    return SmallAudioCNN()


def _resolve_device(torch, requested):
    value = _validate_device_string(requested)
    if value == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    device = torch.device(value)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available; use device='cpu' or 'auto'.")
        index = 0 if device.index is None else device.index
        if index >= torch.cuda.device_count():
            raise ValueError(f"CUDA device is unavailable: {value}")
    return device


def _set_seed(torch, seed, deterministic):
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def _holdout_split(file_keys, file_labels, fraction, seed):
    """Split unique TRAIN file keys into fit / holdout (grouped by file)."""
    from sklearn.model_selection import train_test_split

    keys = np.asarray(file_keys, dtype=object)
    labels = np.asarray(file_labels, dtype=object)
    n_holdout = max(1, int(round(len(keys) * fraction)))
    counts = pd.Series(labels).value_counts()
    stratify = labels if (counts.min() >= 2 and n_holdout >= len(counts)
                          and len(keys) - n_holdout >= len(counts)) else None
    fit_keys, holdout_keys = train_test_split(
        keys, test_size=n_holdout, random_state=seed, stratify=stratify)
    return set(fit_keys.tolist()), set(holdout_keys.tolist()), stratify is not None


_ACTIVE = {"classifier": None}


class AudioNeuralClassifier:
    """Small CNN on log-mel spectrograms, trained on TRAIN rows only."""

    def __init__(self, config=None):
        if config is None:
            config = AudioNeuralConfig()
        if not isinstance(config, AudioNeuralConfig):
            raise TypeError("config must be an AudioNeuralConfig.")
        self.config = config
        self.model_ = None
        self.device_ = None
        self.classes_ = None
        self.n_mels_ = None
        self.max_frames_ = None
        self.band_mean_ = None
        self.band_std_ = None
        self.history_ = []
        self.training_ = {}
        self.resources_ = {}
        self.init_weights_ = None
        self.fit_warnings_ = []
        self.is_fitted = False
        self.released = False

    # -- helpers ----------------------------------------------------------

    def _claim_memory_slot(self):
        previous = _ACTIVE["classifier"]
        if previous is not None and previous is not self and not previous.released:
            previous.release()
            self.fit_warnings_.append(
                "Another neural audio model was still in memory; it was released "
                "(one model in memory at a time).")
        _ACTIVE["classifier"] = self

    def _prepare(self, spectrograms):
        if self.max_frames_ is None:
            raise RuntimeError("The classifier is not fitted.")
        batch = np.stack([_fix_frames(np.asarray(s, dtype=np.float32), self.max_frames_)
                          for s in spectrograms])
        lengths = np.array([min(np.asarray(s).shape[1], self.max_frames_) for s in spectrograms])
        batch = (batch - self.band_mean_[None, :, None]) / self.band_std_[None, :, None]
        for index, length in enumerate(lengths):
            batch[index, :, length:] = 0.0
        return batch.astype(np.float32)

    def _check_inputs(self, spectrograms):
        spectrograms = list(spectrograms)
        if not spectrograms:
            raise ValueError("No spectrograms given.")
        for spec in spectrograms:
            spec = np.asarray(spec)
            if spec.ndim != 2 or spec.shape[1] < 1:
                raise ValueError("Each spectrogram must be 2-D (n_mels, frames).")
            if self.n_mels_ is not None and spec.shape[0] != self.n_mels_:
                raise ValueError(f"Expected {self.n_mels_} mel bands, got {spec.shape[0]}.")
        return spectrograms

    def _check_memory(self, torch, num_classes, n_rows):
        estimate = estimate_cnn_memory_mb(self.config, num_classes, self.n_mels_,
                                          self.max_frames_, n_rows)
        device = _resolve_device(torch, self.config.device)
        resources = dict(estimate)
        resources.update({"device": str(device), "free_cuda_memory_mb": None,
                          "total_cuda_memory_mb": None, "cuda_device_name": None,
                          "models_in_memory": 1})
        if device.type == "cuda":
            free, total = torch.cuda.mem_get_info(device)
            resources["free_cuda_memory_mb"] = round(free / 1024 ** 2, 1)
            resources["total_cuda_memory_mb"] = round(total / 1024 ** 2, 1)
            resources["cuda_device_name"] = str(torch.cuda.get_device_name(device))
            limit = free / 1024 ** 2 * float(self.config.max_memory_fraction)
            if estimate["training_mb"] > limit:
                raise MemoryError(
                    f"Estimated training memory {estimate['training_mb']} MB exceeds "
                    f"{self.config.max_memory_fraction:.0%} of free CUDA memory "
                    f"({resources['free_cuda_memory_mb']} MB). Lower batch_size, "
                    "channels or max_frames, or release other models first.")
        self.device_ = device
        self.resources_ = resources

    def _load_init_weights(self, torch):
        path = Path(self.config.init_weights_path)
        if path.is_dir():
            path = path / WEIGHTS_FILE
        if not path.is_file():
            raise FileNotFoundError(f"init_weights_path not found (local file expected): {path}")
        state = torch.load(str(path), map_location="cpu", weights_only=True)
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        own = self.model_.state_dict()
        loaded, skipped = [], []
        compatible = {}
        for key, value in state.items():
            if key in own and tuple(own[key].shape) == tuple(value.shape):
                compatible[key] = value
                loaded.append(key)
            else:
                skipped.append(key)
        if not loaded:
            raise ValueError(f"No tensor in {path} matches the CNN architecture.")
        self.model_.load_state_dict(compatible, strict=False)
        self.init_weights_ = {"path": str(path), "loaded_tensors": len(loaded),
                              "skipped_tensors": skipped}

    def _autocast(self, torch):
        if self.config.use_amp and self.device_.type == "cuda":
            return torch.autocast(device_type="cuda", dtype=torch.float16)
        return contextlib.nullcontext()

    def _augment(self, batch, rng):
        config = self.config
        if config.augment_time_shift > 0:
            limit = int(round(config.augment_time_shift * batch.shape[2]))
            if limit > 0:
                for index in range(batch.shape[0]):
                    shift = int(rng.integers(-limit, limit + 1))
                    if shift:
                        batch[index] = np.roll(batch[index], shift, axis=1)
        if config.augment_noise_std > 0:
            batch = batch + rng.normal(0.0, config.augment_noise_std, batch.shape).astype(np.float32)
        return batch

    def _probabilities(self, torch, batch):
        model = self.model_
        model.eval()
        outputs = []
        size = self.config.resolved_eval_batch_size
        with torch.no_grad():
            for start in range(0, len(batch), size):
                inputs = torch.from_numpy(batch[start:start + size]).to(self.device_)
                with self._autocast(torch):
                    logits = model(inputs)
                outputs.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
        return np.concatenate(outputs, axis=0).astype(np.float64)

    # -- fit --------------------------------------------------------------

    def fit(self, spectrograms, labels, file_keys=None):
        """Train on TRAIN spectrograms only.

        ``file_keys`` groups segments of the same file so the early-stopping
        holdout never splits a file. Validation data is never passed here.
        """
        if self.released:
            raise RuntimeError("This classifier was released; create a new one.")
        torch = _import_torch()
        config = self.config
        spectrograms = self._check_inputs(spectrograms)
        labels = [_text(label) for label in labels]
        if len(labels) != len(spectrograms):
            raise ValueError("labels and spectrograms must have the same length.")
        if any(label.strip() == "" for label in labels):
            raise ValueError("Training labels contain missing values.")
        classes = sorted(set(labels))
        if len(classes) < 2:
            raise ValueError("At least two classes are required in train.")
        n_mels = {np.asarray(s).shape[0] for s in spectrograms}
        if len(n_mels) != 1:
            raise ValueError("All spectrograms must have the same number of mel bands.")
        keys = ([str(k) for k in file_keys] if file_keys is not None
                else [str(i) for i in range(len(labels))])
        if len(keys) != len(labels):
            raise ValueError("file_keys must have the same length as labels.")

        self.fit_warnings_ = []
        self._claim_memory_slot()
        _set_seed(torch, config.seed, config.deterministic)
        if config.num_threads:
            torch.set_num_threads(int(config.num_threads))
        self.classes_ = classes
        self.n_mels_ = n_mels.pop()
        frames = [np.asarray(s).shape[1] for s in spectrograms]
        if config.max_frames is not None:
            self.max_frames_ = int(config.max_frames)
        else:
            self.max_frames_ = int(min(max(frames), config.max_frames_cap))
        cropped = sum(1 for f in frames if f > self.max_frames_)
        if cropped:
            self.fit_warnings_.append(
                f"{cropped} training segment(s) longer than max_frames={self.max_frames_} "
                "were cropped (start kept).")

        # Early-stopping holdout from TRAIN, grouped by file.
        file_label = {}
        for key, label in zip(keys, labels):
            file_label.setdefault(key, set()).add(label)
        conflicting = [k for k, v in file_label.items() if len(v) > 1]
        if conflicting:
            raise ValueError(f"Segments of the same file have different labels: {conflicting[:5]}")
        unique_keys = list(file_label)
        unique_labels = [next(iter(file_label[k])) for k in unique_keys]
        holdout_keys = set()
        stratified = False
        if config.holdout_fraction > 0:
            if len(unique_keys) < 4:
                self.fit_warnings_.append(
                    "Fewer than 4 training files: early-stopping holdout disabled, "
                    "all epochs are run.")
            else:
                _fit, holdout_keys, stratified = _holdout_split(
                    unique_keys, unique_labels, config.holdout_fraction, config.seed)
        fit_index = [i for i, k in enumerate(keys) if k not in holdout_keys]
        hold_index = [i for i, k in enumerate(keys) if k in holdout_keys]
        fit_labels = [labels[i] for i in fit_index]
        missing = sorted(set(classes) - set(fit_labels))
        if missing:
            self.fit_warnings_.append(f"Classes only in the holdout part: {missing}")
        small = sorted(c for c in classes
                       if sum(1 for k in unique_keys if file_label[k] == {c})
                       < MIN_TRAIN_FILES_PER_CLASS_WARNING)
        if small:
            self.fit_warnings_.append(
                f"Classes with fewer than {MIN_TRAIN_FILES_PER_CLASS_WARNING} training files: {small}")

        # Per-mel-band normalisation from the FIT part only (real frames, no padding).
        fit_frames = np.concatenate(
            [np.asarray(spectrograms[i], dtype=np.float64)[:, :self.max_frames_] for i in fit_index], axis=1)
        self.band_mean_ = fit_frames.mean(axis=1).astype(np.float32)
        std = fit_frames.std(axis=1)
        self.band_std_ = np.where(std > 1e-6, std, 1.0).astype(np.float32)
        del fit_frames

        self._check_memory(torch, len(classes), len(spectrograms))
        self.model_ = _build_model(torch, config, len(classes)).to(self.device_)
        if config.init_weights_path:
            self._load_init_weights(torch)
            self.model_.to(self.device_)

        class_index = {c: i for i, c in enumerate(classes)}
        x_fit = self._prepare([spectrograms[i] for i in fit_index])
        y_fit = np.array([class_index[labels[i]] for i in fit_index], dtype=np.int64)
        x_hold = self._prepare([spectrograms[i] for i in hold_index]) if hold_index else None
        hold_labels = [labels[i] for i in hold_index]
        hold_keys = [keys[i] for i in hold_index]
        y_hold = np.array([class_index[l] for l in hold_labels], dtype=np.int64)

        weight = None
        if config.class_weight == "balanced":
            counts = np.bincount(y_fit, minlength=len(classes)).astype(np.float64)
            balanced = np.where(counts > 0, len(y_fit) / (len(classes) * np.maximum(counts, 1)), 0.0)
            weight = torch.tensor(balanced, dtype=torch.float32, device=self.device_)
        criterion = torch.nn.CrossEntropyLoss(weight=weight)
        optimizer = torch.optim.AdamW(self.model_.parameters(), lr=float(config.learning_rate),
                                      weight_decay=float(config.weight_decay))
        scaler = None
        if config.use_amp and self.device_.type == "cuda":
            scaler = torch.amp.GradScaler("cuda")
        rng = np.random.default_rng(config.seed)

        higher_is_better = config.monitor != "loss"
        best_value = None
        best_state = None
        best_epoch = 0
        stale = 0
        stopped_early = False
        self.history_ = []
        started = time.perf_counter()
        for epoch in range(1, config.epochs + 1):
            epoch_start = time.perf_counter()
            self.model_.train()
            order = rng.permutation(len(x_fit))
            total_loss = 0.0
            for start in range(0, len(order), config.batch_size):
                index = order[start:start + config.batch_size]
                if len(index) < 2 and len(order) > 1:
                    continue  # BatchNorm needs more than one sample
                batch = x_fit[index].copy()
                if config.augmentation_enabled:
                    batch = self._augment(batch, rng)
                inputs = torch.from_numpy(batch).to(self.device_)
                targets = torch.from_numpy(y_fit[index]).to(self.device_)
                optimizer.zero_grad(set_to_none=True)
                with self._autocast(torch):
                    loss = criterion(self.model_(inputs), targets)
                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()
                total_loss += float(loss.detach().cpu()) * len(index)
            entry = {"epoch": epoch, "train_loss": total_loss / max(len(order), 1)}
            if x_hold is not None:
                proba = self._probabilities(torch, x_hold)
                eps = 1e-12
                hold_loss = float(-np.mean(np.log(proba[np.arange(len(y_hold)), y_hold] + eps)))
                file_order, file_scores, _counts = aggregate_segment_scores(hold_keys, proba, classes)
                truth = {k: l for k, l in zip(hold_keys, hold_labels)}
                predicted = [classes[i] for i in np.argmax(file_scores, axis=1)]
                evaluation = evaluate_audio_predictions(
                    [truth[k] for k in file_order], predicted,
                    metrics=("accuracy", "macro_f1"), labels=classes)
                entry["holdout_loss"] = hold_loss
                entry["holdout_accuracy"] = evaluation["metrics"]["accuracy"]
                entry["holdout_macro_f1"] = evaluation["metrics"]["macro_f1"]
                value = hold_loss if config.monitor == "loss" else entry[f"holdout_{config.monitor}"]
                improved = (best_value is None
                            or (value > best_value + config.min_delta if higher_is_better
                                else value < best_value - config.min_delta))
                if improved:
                    best_value, best_epoch, stale = value, epoch, 0
                    best_state = {k: v.detach().cpu().clone() for k, v in self.model_.state_dict().items()}
                else:
                    stale += 1
            entry["seconds"] = round(time.perf_counter() - epoch_start, 3)
            self.history_.append(entry)
            if x_hold is not None and stale >= config.early_stopping_patience:
                stopped_early = True
                break
        if best_state is not None:
            self.model_.load_state_dict(best_state)
        else:
            best_epoch = len(self.history_)
        if self.device_.type == "cuda":
            self.resources_["peak_cuda_memory_mb"] = round(
                torch.cuda.max_memory_allocated(self.device_) / 1024 ** 2, 1)
        self.training_ = {
            "epochs_run": len(self.history_),
            "best_epoch": best_epoch,
            "best_monitor_value": best_value,
            "monitor": config.monitor if x_hold is not None else None,
            "stopped_early": stopped_early,
            "early_stopping": x_hold is not None,
            "early_stopping_source": "holdout from train split (grouped by file)"
            if x_hold is not None else None,
            "fit_segments": len(fit_index),
            "holdout_segments": len(hold_index),
            "holdout_files": len(holdout_keys),
            "holdout_stratified": stratified,
            "augmentation": {"enabled": config.augmentation_enabled,
                             "time_shift": config.augment_time_shift,
                             "noise_std": config.augment_noise_std,
                             "applied_to": "training batches only"},
            "seconds": round(time.perf_counter() - started, 3),
        }
        self.is_fitted = True
        return self

    # -- inference --------------------------------------------------------

    def _check_fitted(self):
        if self.released:
            raise RuntimeError("This classifier was released; its model is no longer loaded.")
        if not self.is_fitted or self.model_ is None:
            raise RuntimeError("The classifier is not fitted.")

    def predict_proba(self, spectrograms):
        self._check_fitted()
        torch = _import_torch()
        spectrograms = self._check_inputs(spectrograms)
        return self._probabilities(torch, self._prepare(spectrograms))

    def predict(self, spectrograms):
        proba = self.predict_proba(spectrograms)
        return np.array(self.classes_, dtype=object)[np.argmax(proba, axis=1)]

    def release(self):
        """Free the model from GPU/CPU memory. The classifier cannot predict after this."""
        if self.model_ is not None:
            torch = None
            try:
                torch = _import_torch()
                self.model_.to("cpu")
            except Exception:
                pass
            self.model_ = None
            gc.collect()
            if torch is not None and torch.cuda.is_available():
                torch.cuda.empty_cache()
        if _ACTIVE["classifier"] is self:
            _ACTIVE["classifier"] = None
        self.released = True

    def get_state(self):
        return _json_safe({
            "model": MODEL_NAME,
            "classes": self.classes_,
            "n_mels": self.n_mels_,
            "max_frames": self.max_frames_,
            "normalization": "per-mel-band mean/std from the train fit part",
            "training": self.training_,
            "resources": self.resources_,
            "init_weights": self.init_weights_,
            "released": self.released,
        })

    def save(self, output_dir):
        """Write ``model_state.pt`` + ``model_metadata.json`` to a new/empty folder."""
        self._check_fitted()
        torch = _import_torch()
        output = Path(output_dir)
        if output.exists() and any(output.iterdir()):
            raise FileExistsError(f"Output folder is not empty: {output}")
        output.mkdir(parents=True, exist_ok=True)
        state = {k: v.detach().cpu() for k, v in self.model_.state_dict().items()}
        torch.save(state, str(output / WEIGHTS_FILE))
        metadata = {
            "phase": PHASE, "model": MODEL_NAME, "config": self.config.to_dict(),
            "classes": self.classes_, "n_mels": self.n_mels_, "max_frames": self.max_frames_,
            "band_mean": self.band_mean_.tolist(), "band_std": self.band_std_.tolist(),
        }
        (output / METADATA_FILE).write_text(json.dumps(_json_safe(metadata), indent=2),
                                            encoding="utf-8")
        return {"weights": str(output / WEIGHTS_FILE), "metadata": str(output / METADATA_FILE)}


def load_audio_neural_classifier(model_dir, device="cpu"):
    """Load a classifier saved with :meth:`AudioNeuralClassifier.save` (local only)."""
    _check_local_path("model_dir", model_dir)
    folder = Path(model_dir)
    weights = folder / WEIGHTS_FILE
    meta_path = folder / METADATA_FILE
    if not weights.is_file() or not meta_path.is_file():
        raise FileNotFoundError(f"{WEIGHTS_FILE} and {METADATA_FILE} are required in {folder}.")
    torch = _import_torch()
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    config_data = dict(metadata["config"])
    config_data["device"] = device
    config_data["init_weights_path"] = None
    classifier = AudioNeuralClassifier(AudioNeuralConfig.from_dict(config_data))
    classifier._claim_memory_slot()
    classifier.classes_ = list(metadata["classes"])
    classifier.n_mels_ = int(metadata["n_mels"])
    classifier.max_frames_ = int(metadata["max_frames"])
    classifier.band_mean_ = np.asarray(metadata["band_mean"], dtype=np.float32)
    classifier.band_std_ = np.asarray(metadata["band_std"], dtype=np.float32)
    classifier.device_ = _resolve_device(torch, device)
    model = _build_model(torch, classifier.config, len(classifier.classes_))
    model.load_state_dict(torch.load(str(weights), map_location="cpu", weights_only=True))
    classifier.model_ = model.to(classifier.device_)
    classifier.is_fitted = True
    return classifier


# ---------------------------------------------------------------------------
# End-to-end run
# ---------------------------------------------------------------------------


@dataclass
class AudioNeuralResult:
    classifier: AudioNeuralClassifier
    valid_predictions: pd.DataFrame
    test_predictions: pd.DataFrame | None
    history: list = field(default_factory=list)
    report: dict = field(default_factory=dict)


class _PrecomputedScores:
    """Adapter so the Phase 7.4 prediction-table code can be reused."""

    score_type = "probability"

    def __init__(self, classes, scores):
        self.classes_ = list(classes)
        self._scores = scores

    def scores(self, frame):
        if len(frame) != len(self._scores):
            raise ValueError("Score rows do not match the frame.")
        return self._scores


def run_audio_neural(data, config=None, metrics=DEFAULT_METRICS, level="file",
                     target_column="label", split_column="split", key_column="row",
                     keep_model=False, frame_source="auto"):
    """Fit on train, evaluate on valid, predict test without labels.

    ``data`` is an :class:`AudioLogMelData` or a Phase 7.3 output folder.
    Valid rows are used for evaluation only; early stopping uses a holdout
    from train. The model is released after prediction unless
    ``keep_model`` is true.
    """
    if config is None:
        config = AudioNeuralConfig()
    if not isinstance(config, AudioNeuralConfig):
        raise TypeError("config must be an AudioNeuralConfig.")
    metrics = _resolve_metrics(metrics)
    if level not in LEVELS:
        raise ValueError(f"level must be one of {LEVELS}.")
    if not isinstance(data, AudioLogMelData):
        data = load_log_mel_inputs(data, frame_source=frame_source)
    torch = _import_torch()
    table = data.table.reset_index(drop=True)
    for column in (target_column, split_column):
        if column not in table.columns:
            raise ValueError(f"Column '{column}' does not exist in the feature table.")
    if key_column is not None and key_column not in table.columns:
        key_column = None
    train, valid, test = _split_frames(table, split_column)
    if train.empty:
        raise ValueError("No training rows (split == 'train').")
    if valid.empty:
        raise ValueError("No validation rows (split == 'valid'); run Phase 7.2 with a valid split.")
    if (valid[target_column].map(_text).str.strip() == "").any():
        raise ValueError("Validation labels contain missing values.")
    specs = data.spectrograms

    def pick(frame):
        return [specs[i] for i in frame.index]

    classifier = AudioNeuralClassifier(config)
    classifier.fit(pick(train), train[target_column].map(_text).tolist(),
                   _file_keys(train, key_column))
    classes = list(classifier.classes_)
    report_warnings = list(data.warnings) + list(classifier.fit_warnings_)
    unseen = sorted(set(valid[target_column].map(_text)) - set(classes))
    if unseen:
        report_warnings.append(f"Validation labels not present in train (never predicted): {unseen}")
    if key_column is not None:
        overlap = set(_file_keys(train, key_column)) & set(_file_keys(valid, key_column))
        if overlap:
            report_warnings.append(f"{len(overlap)} file key(s) appear in both train and valid.")
    if "sha256" in table.columns:
        shared = (set(train["sha256"].map(_text)) - {""}) & set(valid["sha256"].map(_text))
        if shared:
            report_warnings.append(
                f"{len(shared)} identical audio segment(s) (sha256) in both train and valid.")

    adapter = _PrecomputedScores(classes, classifier.predict_proba(pick(valid)))
    valid_predictions = _predict_frame(adapter, valid, level, key_column, target_column)
    evaluation = evaluate_audio_predictions(
        valid_predictions[target_column], valid_predictions[PREDICTION_COLUMN],
        metrics=metrics, labels=classes + unseen)
    valid_predictions["correct"] = (
        valid_predictions[target_column] == valid_predictions[PREDICTION_COLUMN])

    test_predictions = None
    test_report = None
    if not test.empty:
        test_input = test.copy()
        labels_present = int((test_input[target_column].map(_text).str.strip() != "").sum())
        test_input[target_column] = ""
        if labels_present:
            report_warnings.append(
                f"Test rows had {labels_present} non-empty label(s); they were blanked and not used.")
        adapter = _PrecomputedScores(classes, classifier.predict_proba(pick(test_input)))
        test_predictions = _predict_frame(adapter, test_input, level, key_column)
        test_report = {
            "segments": int(len(test_input)), "rows": int(len(test_predictions)),
            "labels_used": False, "labels_blanked": labels_present,
            "prediction_distribution": _distribution(test_predictions[PREDICTION_COLUMN]),
        }
    if not keep_model:
        classifier.release()

    state = data.feature_state or {}
    primary = metrics[0]
    report = {
        "phase": PHASE,
        "task": "audio_classification_neural",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seed": int(config.seed),
        "model": MODEL_NAME,
        "config": config.to_dict(),
        "evaluation_level": level,
        "key_column": key_column,
        "score_aggregation": "mean of segment probability" if level == "file" else None,
        "target_column": target_column,
        "classes": classes,
        "input": {
            "representation": "log-mel spectrogram (Phase 7.3 config)",
            "n_mels": classifier.n_mels_,
            "max_frames": classifier.max_frames_,
            "frame_sources": data.sources,
            "normalization": "per-mel-band mean/std from the train fit part",
            "padding": "zeros after normalisation; longer inputs cropped from the start",
        },
        "segments": {"train": int(len(train)), "valid": int(len(valid)), "test": int(len(test))},
        "rows": {"valid": int(len(valid_predictions)),
                 "test": None if test_predictions is None else int(len(test_predictions))},
        "label_distribution": {
            "train": _distribution(train[target_column]),
            "valid": _distribution(valid_predictions[target_column]),
        },
        "training": classifier.training_,
        "history": classifier.history_,
        "resources": classifier.resources_,
        "model_state": classifier.get_state(),
        "validation": evaluation,
        "primary_metric": {"name": primary, "value": evaluation["metrics"][primary]},
        "test": test_report,
        "leakage_guards": {
            "fit_on": "train",
            "normalization_fit_on": "train (fit part)",
            "early_stopping_on": ("holdout from train" if classifier.training_.get("early_stopping")
                                  else None),
            "augmentation_on": "train batches only" if config.augmentation_enabled else None,
            "valid_used_for": "evaluation only",
            "test_labels_used": False,
        },
        "features": {
            "phase": state.get("phase"),
            "config_id": state.get("config_id"),
            "config": state.get("config"),
            "source": state.get("source"),
        } if state else None,
        "versions": _versions(torch),
        "downloads": False,
        "warnings": report_warnings,
        "limitations": [
            "Trained from scratch (no pretraining); on small datasets it usually "
            "does not beat the Phase 7.4 classical baseline.",
            "One validation split; small differences between models can be noise.",
        ],
        "disclaimer": DISCLAIMER,
    }
    return AudioNeuralResult(classifier=classifier, valid_predictions=valid_predictions,
                             test_predictions=test_predictions,
                             history=list(classifier.history_), report=_json_safe(report))


# ---------------------------------------------------------------------------
# Comparison with Phase 7.4
# ---------------------------------------------------------------------------


def load_audio_baseline_report(path, model=None):
    """Read a Phase 7.4 ``baseline_report.json`` or pick one from an output folder.

    For a folder, ``model`` selects the sub-folder; by default the
    recommended model of ``comparison.json`` is used, else the best ranked
    model that is not the majority reference.
    """
    path = Path(path)
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    if not path.is_dir():
        raise FileNotFoundError(f"Phase 7.4 report or folder not found: {path}")
    if model is None:
        comparison_path = path / "comparison.json"
        if not comparison_path.is_file():
            raise FileNotFoundError(f"comparison.json not found in {path}; pass model=.")
        comparison = json.loads(comparison_path.read_text(encoding="utf-8"))
        model = (comparison.get("recommendation") or {}).get("model")
        if not model:
            ranked = [e for e in comparison.get("ranking", []) if not e.get("is_reference")]
            if not ranked:
                raise ValueError("comparison.json lists no non-reference model.")
            model = ranked[0]["model"]
    report_path = path / str(model) / "baseline_report.json"
    if not report_path.is_file():
        raise FileNotFoundError(f"baseline_report.json not found for model {model!r} in {path}")
    return json.loads(report_path.read_text(encoding="utf-8"))


def compare_with_audio_baseline(baseline_report, neural_report, metrics=None):
    """Compare a Phase 7.4 baseline report with a Phase 7.5 neural report.

    Both must come from the same validation split. Different row counts,
    evaluation level, target, valid label distribution, or Phase 7.3
    ``config_id`` are listed as warnings and ``comparable`` is false.
    """
    for name, report in (("baseline_report", baseline_report), ("neural_report", neural_report)):
        if not isinstance(report, dict) or "validation" not in report:
            raise ValueError(f"{name} must be a report dict with a 'validation' section.")
    base_metrics = baseline_report["validation"]["metrics"]
    neural_metrics = neural_report["validation"]["metrics"]
    if metrics is None:
        metrics = [name for name in base_metrics if name in neural_metrics]
    elif isinstance(metrics, str):
        metrics = [metrics]
    metrics = list(metrics)
    if not metrics:
        raise ValueError("The reports share no metric.")
    missing = [m for m in metrics if m not in base_metrics or m not in neural_metrics]
    if missing:
        raise ValueError(f"Metrics missing from a report: {missing}")
    warnings_list = []
    checks = (
        ("valid rows", (baseline_report.get("rows") or {}).get("valid"),
         (neural_report.get("rows") or {}).get("valid")),
        ("valid segments", (baseline_report.get("segments") or {}).get("valid"),
         (neural_report.get("segments") or {}).get("valid")),
        ("evaluation level", baseline_report.get("evaluation_level"),
         neural_report.get("evaluation_level")),
        ("target column", baseline_report.get("target_column"), neural_report.get("target_column")),
        ("valid label distribution",
         (baseline_report.get("label_distribution") or {}).get("valid"),
         (neural_report.get("label_distribution") or {}).get("valid")),
        ("Phase 7.3 config_id", (baseline_report.get("features") or {}).get("config_id"),
         (neural_report.get("features") or {}).get("config_id")),
    )
    for label, left, right in checks:
        if left != right:
            warnings_list.append(f"Different {label}: baseline={left!r}, neural={right!r}")
    rows = []
    for name in metrics:
        base_value = float(base_metrics[name])
        neural_value = float(neural_metrics[name])
        rows.append({
            "metric": name, "baseline": base_value, "neural": neural_value,
            "difference": neural_value - base_value,
            "better": ("neural" if neural_value > base_value
                       else "baseline" if base_value > neural_value else "tie"),
        })
    return _json_safe({
        "phase": PHASE,
        "baseline_phase": baseline_report.get("phase"),
        "neural_phase": neural_report.get("phase"),
        "baseline_model": baseline_report.get("model"),
        "neural_model": neural_report.get("model"),
        "split": "valid",
        "comparable": not warnings_list,
        "metrics": rows,
        "warnings": warnings_list,
        "note": "A single validation split; small differences can be noise. " + DISCLAIMER,
    })


# ---------------------------------------------------------------------------
# Artifacts
# ---------------------------------------------------------------------------


def save_audio_neural_artifacts(result, output_dir, comparison=None, save_model=False):
    """Write the report, history and predictions to a new/empty folder.

    ``save_model=True`` also writes ``model/`` (needs ``keep_model=True``
    in ``run_audio_neural``). Nothing is overwritten.
    """
    if not isinstance(result, AudioNeuralResult):
        raise TypeError("result must be an AudioNeuralResult.")
    if save_model and (result.classifier.released or result.classifier.model_ is None):
        raise RuntimeError("The model was released; run with keep_model=True to save it.")
    output = Path(output_dir)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output folder is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    paths = {}
    report_path = output / "neural_report.json"
    report_path.write_text(json.dumps(result.report, indent=2, ensure_ascii=False), encoding="utf-8")
    paths["report"] = str(report_path)
    history_path = output / "training_history.csv"
    pd.DataFrame(result.history).to_csv(history_path, index=False, lineterminator="\n")
    paths["history"] = str(history_path)
    valid_path = output / "valid_predictions.csv"
    result.valid_predictions.to_csv(valid_path, index=False, lineterminator="\n")
    paths["valid_predictions"] = str(valid_path)
    if result.test_predictions is not None:
        test_path = output / "test_predictions.csv"
        result.test_predictions.to_csv(test_path, index=False, lineterminator="\n")
        paths["test_predictions"] = str(test_path)
    if comparison is not None:
        comparison_path = output / "comparison_with_baseline.json"
        comparison_path.write_text(json.dumps(comparison, indent=2, ensure_ascii=False),
                                   encoding="utf-8")
        paths["comparison"] = str(comparison_path)
    if save_model:
        paths["model"] = result.classifier.save(output / "model")
    return paths


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _csv_list(value):
    return [item.strip() for item in str(value).split(",") if item.strip()]


def build_parser():
    parser = argparse.ArgumentParser(
        prog="python -m src.audio.audio_neural",
        description="Phase 7.5 small CNN on log-mel spectrograms of a Phase 7.3 "
                    "output folder (optional PyTorch, trained from scratch, no "
                    "downloads). Validation metrics only.")
    parser.add_argument("features_dir", help="Phase 7.3 output folder (features.csv).")
    parser.add_argument("--output", required=True, help="New or empty output folder.")
    parser.add_argument("--baseline", default=None,
                        help="Phase 7.4 output folder or baseline_report.json to compare with.")
    parser.add_argument("--baseline-model", default=None,
                        help="Model sub-folder of --baseline (default: recommended model).")
    parser.add_argument("--metrics", default=",".join(DEFAULT_METRICS),
                        help=f"Comma list from {','.join(SUPPORTED_METRICS)}.")
    parser.add_argument("--level", choices=LEVELS, default="file")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto", help=SUPPORTED_DEVICES_HINT)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--channels", default="16,32,64")
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--holdout-fraction", type=float, default=0.15)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--monitor", choices=MONITORS, default="loss")
    parser.add_argument("--class-weight", choices=("none", "balanced"), default="none")
    parser.add_argument("--time-shift", type=float, default=0.0,
                        help="Max random time shift (fraction of frames), train only.")
    parser.add_argument("--noise-std", type=float, default=0.0,
                        help="Gaussian noise std on normalised log-mel, train only.")
    parser.add_argument("--amp", action="store_true", help="Mixed precision on CUDA.")
    parser.add_argument("--init-weights", default=None,
                        help="Local model_state.pt (or folder) to start from.")
    parser.add_argument("--frame-source", choices=FRAME_SOURCES, default="auto")
    parser.add_argument("--save-model", action="store_true")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        output = Path(args.output)
        if output.exists() and any(output.iterdir()):
            raise FileExistsError(f"Output folder is not empty: {output}")
        config = AudioNeuralConfig(
            seed=args.seed, device=args.device, epochs=args.epochs,
            batch_size=args.batch_size, learning_rate=args.learning_rate,
            weight_decay=args.weight_decay,
            channels=tuple(int(c) for c in _csv_list(args.channels)),
            dropout=args.dropout, max_frames=args.max_frames,
            holdout_fraction=args.holdout_fraction,
            early_stopping_patience=args.patience, monitor=args.monitor,
            class_weight=None if args.class_weight == "none" else args.class_weight,
            augment_time_shift=args.time_shift, augment_noise_std=args.noise_std,
            use_amp=args.amp, init_weights_path=args.init_weights)
        baseline = (load_audio_baseline_report(args.baseline, args.baseline_model)
                    if args.baseline else None)
        _import_torch()
        data = load_log_mel_inputs(args.features_dir, frame_source=args.frame_source)
        result = run_audio_neural(data, config=config, metrics=_csv_list(args.metrics),
                                  level=args.level, keep_model=args.save_model)
        comparison = (compare_with_audio_baseline(baseline, result.report)
                      if baseline is not None else None)
        try:
            save_audio_neural_artifacts(result, output, comparison=comparison,
                                        save_model=args.save_model)
        finally:
            result.classifier.release()
    except (ValueError, TypeError, RuntimeError, MemoryError, FileExistsError,
            FileNotFoundError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    report = result.report
    training = report["training"]
    print(f"Device: {report['resources'].get('device')}, parameters: "
          f"{report['resources'].get('parameters')}, epochs run: {training['epochs_run']} "
          f"(best epoch {training['best_epoch']})")
    print(f"Validation metrics (level={args.level}):")
    for name, value in report["validation"]["metrics"].items():
        print(f"  {name}: {value:.4f}")
    if comparison is not None:
        print(f"Compared with Phase 7.4 {comparison['baseline_model']} "
              f"(comparable={comparison['comparable']}):")
        for row in comparison["metrics"]:
            print(f"  {row['metric']}: baseline {row['baseline']:.4f}, neural "
                  f"{row['neural']:.4f}, difference {row['difference']:+.4f}")
    print(f"Output: {output}")
    print(DISCLAIMER)
    return 0


if __name__ == "__main__":
    sys.exit(main())
