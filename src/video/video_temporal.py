"""Phase 8.5 - Optional local temporal model on Phase 8.3 sequences.

Input is a Phase 8.3 output folder. Every clip has a per-frame matrix in
``sequences/<row>.npz`` (frame appearance features + motion to the
previous frame, optionally the backbone embeddings). A small temporal
network is trained FROM SCRATCH on these sequences:

* ``gru``: linear projection -> GRU -> masked mean over time -> linear;
* ``tcn``: linear projection -> dilated 1-D convolutions (residual) ->
  masked mean over time -> linear.

The train/valid/test rows are exactly the rows of ``features.csv``, i.e.
the rows the Phase 8.4 baseline used, so the comparison is fair.

Leakage safety: per-feature normalisation statistics come from the TRAIN
fit part only; early stopping uses a holdout taken from the TRAIN split
(grouped by clip), never valid; augmentation (Gaussian noise, random
frame dropout) is applied to training batches only; test labels are
blanked before prediction and never read.

PyTorch is OPTIONAL and imported lazily. Without it the configuration,
input loading and comparison still work, and training raises
``VideoTemporalDependencyError``. Nothing is downloaded; initial weights
can only come from a local file. Only one temporal model is kept in
memory at a time.

A model trained from scratch on a small dataset usually does NOT beat the
classical baseline. Metrics are validation-split metrics on the data
provided, not a claim about real-world or leaderboard performance.
"""

import argparse
import contextlib
import gc
import json
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src.audio.audio_baseline import (
    DEFAULT_METRICS,
    PREDICTION_COLUMN,
    SUPPORTED_METRICS,
    _distribution,
    _file_keys,
    _json_safe,
    _predict_frame,
    _resolve_metrics,
    _split_frames,
    _text,
    evaluate_audio_predictions,
)
from src.audio.audio_neural import (
    SUPPORTED_DEVICES_HINT,
    _check_local_path,
    _holdout_split,
    _is_int,
    _is_number,
    _PrecomputedScores,
    _resolve_device,
    _set_seed,
    _validate_device_string,
    _versions,
    compare_with_audio_baseline,
    load_audio_baseline_report,
)
from src.audio.audio_preprocessor import split_audio_train_valid
from src.video.video_features import load_sequence

PHASE = "8.5"
MODELS = ("gru", "tcn")
MONITORS = ("loss", "accuracy", "macro_f1")
EMBEDDING_MODES = ("auto", "yes", "no")
WEIGHTS_FILE = "model_state.pt"
METADATA_FILE = "model_metadata.json"
MIN_TRAIN_CLIPS_PER_CLASS_WARNING = 5
DISCLAIMER = (
    "Metrics are computed on the validation split of the provided data "
    "only. They are not a claim about real-world or leaderboard "
    "performance. A small temporal model trained from scratch usually "
    "does not beat the classical baseline on small datasets."
)


class VideoTemporalDependencyError(RuntimeError):
    """Raised when PyTorch is needed but not installed."""


def _import_torch():
    try:
        import torch
    except ImportError as error:
        raise VideoTemporalDependencyError(
            "PyTorch is required to train or run the Phase 8.5 temporal "
            "video model but is not installed in this environment. Install "
            "it inside the project .venv only, or use the Phase 8.4 "
            "classical baseline. Nothing is installed or downloaded "
            "automatically."
        ) from error
    return torch


def torch_available():
    try:
        _import_torch()
    except Exception:
        return False
    return True


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class VideoTemporalConfig:
    """Training options. Every option is recorded in the JSON report."""

    model: str = "gru"
    seed: int = 42
    device: str = "auto"
    epochs: int = 40
    batch_size: int = 16
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    hidden_size: int = 64
    num_layers: int = 1
    kernel_size: int = 3
    dropout: float = 0.2
    holdout_fraction: float = 0.15
    early_stopping_patience: int = 8
    min_delta: float = 1e-4
    monitor: str = "loss"
    class_weight: str | None = None
    augment_noise_std: float = 0.0
    augment_frame_dropout: float = 0.0
    use_embeddings: str = "auto"
    use_amp: bool = False
    deterministic: bool = True
    num_threads: int | None = None
    init_weights_path: str | None = None

    def __post_init__(self):
        if self.model not in MODELS:
            raise ValueError(f"model must be one of {MODELS}.")
        if not _is_int(self.seed) or self.seed < 0:
            raise ValueError("seed must be an int >= 0.")
        object.__setattr__(self, "device",
                           _validate_device_string(self.device))
        for name in ("epochs", "batch_size", "early_stopping_patience"):
            value = getattr(self, name)
            if not _is_int(value) or value < 1:
                raise ValueError(f"{name} must be an int >= 1.")
        if not _is_int(self.hidden_size) or not 4 <= self.hidden_size <= 1024:
            raise ValueError("hidden_size must be an int in 4..1024.")
        if not _is_int(self.num_layers) or not 1 <= self.num_layers <= 4:
            raise ValueError("num_layers must be an int in 1..4.")
        if (not _is_int(self.kernel_size) or self.kernel_size < 1
                or self.kernel_size % 2 == 0 or self.kernel_size > 9):
            raise ValueError("kernel_size must be an odd int in 1..9.")
        if self.num_threads is not None and (
                not _is_int(self.num_threads) or self.num_threads < 1):
            raise ValueError("num_threads must be an int >= 1 or None.")
        if not _is_number(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning_rate must be a positive number.")
        for name in ("weight_decay", "min_delta", "augment_noise_std"):
            if not _is_number(getattr(self, name)) or getattr(self, name) < 0:
                raise ValueError(f"{name} must be a finite number >= 0.")
        if not _is_number(self.dropout) or not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1).")
        if (not _is_number(self.augment_frame_dropout)
                or not 0.0 <= self.augment_frame_dropout <= 0.5):
            raise ValueError("augment_frame_dropout must be in [0, 0.5].")
        if (not _is_number(self.holdout_fraction)
                or not 0.0 <= self.holdout_fraction < 0.5):
            raise ValueError("holdout_fraction must be in [0, 0.5); 0 "
                             "disables early stopping.")
        if self.monitor not in MONITORS:
            raise ValueError(f"monitor must be one of {MONITORS}.")
        if self.class_weight not in (None, "balanced"):
            raise ValueError("class_weight must be None or 'balanced'.")
        if self.use_embeddings not in EMBEDDING_MODES:
            raise ValueError(f"use_embeddings must be one of {EMBEDDING_MODES}.")
        for name in ("use_amp", "deterministic"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} must be a bool.")
        _check_local_path("init_weights_path", self.init_weights_path)

    @property
    def augmentation_enabled(self):
        return self.augment_noise_std > 0 or self.augment_frame_dropout > 0

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, data):
        return cls(**dict(data))


# ---------------------------------------------------------------------------
# Inputs (NumPy only)
# ---------------------------------------------------------------------------

@dataclass
class VideoSequenceData:
    table: pd.DataFrame
    sequences: list
    input_names: list
    feature_state: dict
    uses_embeddings: bool
    warnings: list = field(default_factory=list)

    def __len__(self):
        return len(self.sequences)

    @property
    def input_dim(self):
        return int(self.sequences[0].shape[1]) if self.sequences else 0


def load_sequence_inputs(features_dir, use_embeddings="auto"):
    """Read the per-clip sequences of a Phase 8.3 folder.

    ``use_embeddings``: ``auto`` appends backbone embeddings when every
    clip has them, ``yes`` requires them, ``no`` ignores them.
    """
    if use_embeddings not in EMBEDDING_MODES:
        raise ValueError(f"use_embeddings must be one of {EMBEDDING_MODES}.")
    folder = Path(features_dir)
    features_csv = folder / "features.csv"
    if not features_csv.is_file():
        raise FileNotFoundError(
            f"features.csv not found in {folder} (Phase 8.3 output expected).")
    state_path = folder / "feature_state.json"
    state = (json.loads(state_path.read_text(encoding="utf-8"))
             if state_path.is_file() else {})
    if state and state.get("phase") != "8.3":
        raise ValueError(f"Expected Phase 8.3 features, found phase "
                         f"{state.get('phase')!r}.")
    header = pd.read_csv(features_csv, nrows=0).columns
    id_columns = [c for c in ("row", "segment", "split", "label",
                              "relative_path", "frames_path", "sha256",
                              "sequence_path", "group") if c in header]
    if "sequence_path" not in id_columns:
        raise ValueError("features.csv has no sequence_path column.")
    table = pd.read_csv(features_csv, usecols=id_columns,
                        dtype={c: str for c in id_columns},
                        keep_default_na=False)
    if (table["sequence_path"].str.strip() == "").any():
        raise ValueError("Some clips have no sequence file; re-run Phase "
                         "8.3 without --no-sequences.")
    sequences, embeddings = [], []
    for path in table["sequence_path"]:
        data = load_sequence(folder, path)
        sequences.append(np.asarray(data["sequence"], dtype=np.float32))
        emb = data.get("embeddings")
        embeddings.append(None if emb is None or emb.size == 0
                          else np.asarray(emb, dtype=np.float32))
    dims = {s.shape[1] for s in sequences}
    if len(dims) != 1 or any(s.ndim != 2 or s.shape[0] < 1 for s in sequences):
        raise ValueError("Sequences must be 2-D with the same feature size.")
    have = [e is not None for e in embeddings]
    if use_embeddings == "yes" and not all(have):
        raise ValueError("use_embeddings='yes' but some clips have no "
                         "backbone embeddings (Phase 8.3 without --backbone).")
    uses = all(have) and use_embeddings != "no"
    names = list(state.get("sequence_feature_names") or
                 [f"f{i}" for i in range(dims.pop())])
    if uses:
        emb_dim = embeddings[0].shape[1]
        sequences = [np.hstack([s, e]) for s, e in zip(sequences, embeddings)]
        names = names + [f"emb_{i:04d}" for i in range(emb_dim)]
    warnings_list = []
    bad = sum(1 for s in sequences if not np.all(np.isfinite(s)))
    if bad:
        warnings_list.append(f"{bad} sequence(s) had non-finite values; "
                             "they were replaced by 0 after normalisation.")
    return VideoSequenceData(table=table, sequences=sequences,
                             input_names=names, feature_state=state,
                             uses_embeddings=uses, warnings=warnings_list)


def _clip_groups(frame):
    """Group per clip, or None when the Phase 8.3 table has no groups."""
    if "group" not in frame.columns:
        return None
    groups = frame["group"].map(_text).str.strip().tolist()
    return groups if all(groups) else None


def _group_holdout(keys, labels, groups, fraction, seed):
    """Early-stopping holdout made of whole groups: (keys, stratified)."""
    records = [{"row": i, "label": label, "group": group}
               for i, (label, group) in enumerate(zip(labels, groups))]
    split = split_audio_train_valid(records, valid_size=fraction, seed=seed,
                                    group_key="group")
    return {keys[i] for i in split.valid_rows}, split.stratified


def fit_sequence_normalizer(sequences):
    """Per-feature mean/std over all frames of the given (TRAIN) clips."""
    stacked = np.concatenate([np.asarray(s, np.float64) for s in sequences])
    mean = np.nanmean(np.where(np.isfinite(stacked), stacked, np.nan), axis=0)
    std = np.nanstd(np.where(np.isfinite(stacked), stacked, np.nan), axis=0)
    mean = np.nan_to_num(mean).astype(np.float32)
    std = np.where(np.nan_to_num(std) > 1e-6, np.nan_to_num(std), 1.0)
    return mean, std.astype(np.float32)


def pad_sequences(sequences, max_len, mean, std):
    """Normalise, crop (start kept) and zero-pad to ``(n, max_len, d)``.

    Returns ``(array, mask)`` where ``mask`` is 1 for real frames.
    """
    n = len(sequences)
    dim = len(mean)
    out = np.zeros((n, max_len, dim), dtype=np.float32)
    mask = np.zeros((n, max_len), dtype=np.float32)
    for i, seq in enumerate(sequences):
        seq = np.asarray(seq, dtype=np.float32)[:max_len]
        seq = (seq - mean) / std
        seq = np.nan_to_num(seq, nan=0.0, posinf=0.0, neginf=0.0)
        out[i, :len(seq)] = seq
        mask[i, :len(seq)] = 1.0
    return out, mask


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

def _build_model(torch, config, input_dim, num_classes):
    nn = torch.nn
    hidden = config.hidden_size

    def masked_mean(x, mask):
        weights = mask.unsqueeze(-1)
        return (x * weights).sum(1) / weights.sum(1).clamp(min=1.0)

    if config.model == "gru":
        class GRUClassifier(nn.Module):
            def __init__(self):
                super().__init__()
                self.proj = nn.Linear(input_dim, hidden)
                self.gru = nn.GRU(hidden, hidden, num_layers=config.num_layers,
                                  batch_first=True,
                                  dropout=(config.dropout
                                           if config.num_layers > 1 else 0.0))
                self.drop = nn.Dropout(config.dropout)
                self.head = nn.Linear(hidden, num_classes)

            def forward(self, x, mask):
                h = torch.relu(self.proj(x))
                h, _ = self.gru(h)
                return self.head(self.drop(masked_mean(h, mask)))

        return GRUClassifier()

    class TCNClassifier(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(input_dim, hidden)
            self.convs = nn.ModuleList()
            for layer in range(config.num_layers + 1):
                dilation = 2 ** layer
                self.convs.append(nn.Conv1d(
                    hidden, hidden, config.kernel_size, dilation=dilation,
                    padding=dilation * (config.kernel_size - 1) // 2))
            self.drop = nn.Dropout(config.dropout)
            self.head = nn.Linear(hidden, num_classes)

        def forward(self, x, mask):
            h = torch.relu(self.proj(x)).transpose(1, 2)
            m = mask.unsqueeze(1)
            for conv in self.convs:
                h = h + self.drop(torch.relu(conv(h * m)))
            return self.head(self.drop(masked_mean(h.transpose(1, 2), mask)))

    return TCNClassifier()


_ACTIVE = {"classifier": None}


class VideoTemporalClassifier:
    """Temporal network on per-frame clip sequences (train only)."""

    def __init__(self, config=None):
        if config is None:
            config = VideoTemporalConfig()
        if not isinstance(config, VideoTemporalConfig):
            raise TypeError("config must be a VideoTemporalConfig.")
        self.config = config
        self.model_ = None
        self.classes_ = None
        self.is_fitted = False
        self.released = False
        self.history_ = []
        self.training_ = {}
        self.resources_ = {}
        self.fit_warnings_ = []
        self.init_weights_ = None

    def _claim_memory_slot(self):
        previous = _ACTIVE["classifier"]
        if previous is not None and previous is not self:
            previous.release()
        _ACTIVE["classifier"] = self

    @contextlib.contextmanager
    def _autocast(self, torch):
        if self.config.use_amp and self.device_.type == "cuda":
            with torch.autocast("cuda", dtype=torch.float16):
                yield
        else:
            yield

    def _probabilities(self, torch, x, mask):
        self.model_.eval()
        out = []
        with torch.no_grad():
            step = max(self.config.batch_size, 64)
            for start in range(0, len(x), step):
                xb = torch.from_numpy(x[start:start + step]).to(self.device_)
                mb = torch.from_numpy(mask[start:start + step]).to(self.device_)
                with self._autocast(torch):
                    logits = self.model_(xb, mb)
                out.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
        if not out:
            return np.zeros((0, len(self.classes_)), dtype=np.float64)
        return np.concatenate(out).astype(np.float64)

    def _augment(self, batch, mask, rng):
        batch = batch.copy()
        mask = mask.copy()
        if self.config.augment_noise_std > 0:
            batch += rng.normal(0.0, self.config.augment_noise_std,
                                batch.shape).astype(np.float32) * mask[..., None]
        if self.config.augment_frame_dropout > 0:
            drop = (rng.random(mask.shape) < self.config.augment_frame_dropout)
            drop &= mask > 0
            keep_one = mask.sum(1) - drop.sum(1) < 1
            drop[keep_one] = False
            mask[drop] = 0.0
            batch[drop] = 0.0
        return batch, mask

    def _load_init_weights(self, torch):
        path = Path(self.config.init_weights_path)
        if path.is_dir():
            path = path / WEIGHTS_FILE
        if not path.is_file():
            raise FileNotFoundError(f"init_weights_path not found: {path}")
        state = torch.load(str(path), map_location="cpu", weights_only=True)
        own = self.model_.state_dict()
        compatible = {k: v for k, v in state.items()
                      if k in own and own[k].shape == v.shape}
        self.model_.load_state_dict(compatible, strict=False)
        self.init_weights_ = {"path": str(path), "loaded_tensors": len(compatible),
                              "skipped_tensors": len(state) - len(compatible)}

    def fit(self, sequences, labels, keys=None, groups=None):
        """Train on TRAIN sequences only (valid is never passed here).

        ``groups`` (one value per sequence, for example the person) keeps
        every group on one side of the early-stopping holdout."""
        if self.released:
            raise RuntimeError("This classifier was released; create a new one.")
        torch = _import_torch()
        config = self.config
        labels = [_text(label) for label in labels]
        if len(labels) != len(sequences) or not sequences:
            raise ValueError("labels and sequences must be non-empty and "
                             "have the same length.")
        if any(label.strip() == "" for label in labels):
            raise ValueError("Training labels contain missing values.")
        classes = sorted(set(labels))
        if len(classes) < 2:
            raise ValueError("At least two classes are required in train.")
        dims = {np.asarray(s).shape[1] for s in sequences}
        if len(dims) != 1:
            raise ValueError("All sequences must have the same feature size.")
        keys = ([str(k) for k in keys] if keys is not None
                else [str(i) for i in range(len(labels))])
        if groups is not None and len(groups) != len(labels):
            raise ValueError("groups and labels must have the same length.")
        self.fit_warnings_ = []
        self._claim_memory_slot()
        _set_seed(torch, config.seed, config.deterministic)
        if config.num_threads:
            torch.set_num_threads(int(config.num_threads))
        self.device_ = _resolve_device(torch, config.device)
        self.classes_ = classes
        self.input_dim_ = dims.pop()
        self.max_len_ = int(max(np.asarray(s).shape[0] for s in sequences))

        holdout = set()
        stratified = False
        if groups is not None and len(set(groups)) < 2:
            self.fit_warnings_.append(
                "Only one group in the training clips: the early-stopping "
                "holdout is grouped by clip.")
            groups = None
        if config.holdout_fraction > 0:
            if len(set(keys)) < 4:
                self.fit_warnings_.append(
                    "Fewer than 4 training clips: early-stopping holdout "
                    "disabled, all epochs are run.")
            elif groups is not None:
                holdout, stratified = _group_holdout(
                    keys, labels, groups, config.holdout_fraction,
                    config.seed)
            else:
                key_label = dict(zip(keys, labels))
                unique = list(key_label)
                _fit, holdout, stratified = _holdout_split(
                    unique, [key_label[k] for k in unique],
                    config.holdout_fraction, config.seed)
        fit_idx = [i for i, k in enumerate(keys) if k not in holdout]
        hold_idx = [i for i, k in enumerate(keys) if k in holdout]
        missing = sorted(set(classes) - {labels[i] for i in fit_idx})
        if missing:
            self.fit_warnings_.append(f"Classes only in the holdout part: {missing}")
        small = sorted(c for c in classes if labels.count(c)
                       < MIN_TRAIN_CLIPS_PER_CLASS_WARNING)
        if small:
            self.fit_warnings_.append(
                f"Classes with fewer than {MIN_TRAIN_CLIPS_PER_CLASS_WARNING} "
                f"training clips: {small}")

        self.mean_, self.std_ = fit_sequence_normalizer(
            [sequences[i] for i in fit_idx])
        class_index = {c: i for i, c in enumerate(classes)}
        x_fit, m_fit = pad_sequences([sequences[i] for i in fit_idx],
                                     self.max_len_, self.mean_, self.std_)
        y_fit = np.array([class_index[labels[i]] for i in fit_idx], np.int64)
        x_hold = m_hold = None
        if hold_idx:
            x_hold, m_hold = pad_sequences([sequences[i] for i in hold_idx],
                                           self.max_len_, self.mean_,
                                           self.std_)
        y_hold = np.array([class_index[labels[i]] for i in hold_idx], np.int64)

        self.model_ = _build_model(torch, config, self.input_dim_,
                                   len(classes))
        if config.init_weights_path:
            self._load_init_weights(torch)
        self.model_.to(self.device_)
        parameters = int(sum(p.numel() for p in self.model_.parameters()))
        self.resources_ = {"device": str(self.device_), "parameters": parameters,
                           "input_dim": self.input_dim_,
                           "max_len": self.max_len_}

        weight = None
        if config.class_weight == "balanced":
            counts = np.bincount(y_fit, minlength=len(classes)).astype(float)
            balanced = np.where(counts > 0, len(y_fit) / (
                len(classes) * np.maximum(counts, 1)), 0.0)
            weight = torch.tensor(balanced, dtype=torch.float32,
                                  device=self.device_)
        criterion = torch.nn.CrossEntropyLoss(weight=weight)
        optimizer = torch.optim.AdamW(self.model_.parameters(),
                                      lr=float(config.learning_rate),
                                      weight_decay=float(config.weight_decay))
        scaler = (torch.amp.GradScaler("cuda")
                  if config.use_amp and self.device_.type == "cuda" else None)
        rng = np.random.default_rng(config.seed)
        higher = config.monitor != "loss"
        best_value = best_state = None
        best_epoch = stale = 0
        stopped = False
        self.history_ = []
        started = time.perf_counter()
        for epoch in range(1, config.epochs + 1):
            t0 = time.perf_counter()
            self.model_.train()
            order = rng.permutation(len(x_fit))
            total = 0.0
            for start in range(0, len(order), config.batch_size):
                index = order[start:start + config.batch_size]
                xb, mb = x_fit[index], m_fit[index]
                if config.augmentation_enabled:
                    xb, mb = self._augment(xb, mb, rng)
                inputs = torch.from_numpy(xb).to(self.device_)
                masks = torch.from_numpy(mb).to(self.device_)
                targets = torch.from_numpy(y_fit[index]).to(self.device_)
                optimizer.zero_grad(set_to_none=True)
                with self._autocast(torch):
                    loss = criterion(self.model_(inputs, masks), targets)
                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()
                total += float(loss.detach().cpu()) * len(index)
            entry = {"epoch": epoch, "train_loss": total / max(len(order), 1)}
            if x_hold is not None:
                proba = self._probabilities(torch, x_hold, m_hold)
                hold_loss = float(-np.mean(np.log(
                    proba[np.arange(len(y_hold)), y_hold] + 1e-12)))
                predicted = [classes[i] for i in np.argmax(proba, axis=1)]
                evaluation = evaluate_audio_predictions(
                    [classes[i] for i in y_hold], predicted,
                    metrics=("accuracy", "macro_f1"), labels=classes)
                entry["holdout_loss"] = hold_loss
                entry["holdout_accuracy"] = evaluation["metrics"]["accuracy"]
                entry["holdout_macro_f1"] = evaluation["metrics"]["macro_f1"]
                value = (hold_loss if config.monitor == "loss"
                         else entry[f"holdout_{config.monitor}"])
                improved = best_value is None or (
                    value > best_value + config.min_delta if higher
                    else value < best_value - config.min_delta)
                if improved:
                    best_value, best_epoch, stale = value, epoch, 0
                    best_state = {k: v.detach().cpu().clone()
                                  for k, v in self.model_.state_dict().items()}
                else:
                    stale += 1
            entry["seconds"] = round(time.perf_counter() - t0, 3)
            self.history_.append(entry)
            if x_hold is not None and stale >= config.early_stopping_patience:
                stopped = True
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
            "stopped_early": stopped,
            "early_stopping": x_hold is not None,
            "early_stopping_source": (None if x_hold is None else
                                      "holdout from train split (grouped by "
                                      + ("clip)" if groups is None
                                         else "group)")),
            "fit_clips": len(fit_idx),
            "holdout_clips": len(hold_idx),
            "holdout_stratified": stratified,
            "augmentation": {"enabled": config.augmentation_enabled,
                             "noise_std": config.augment_noise_std,
                             "frame_dropout": config.augment_frame_dropout,
                             "applied_to": "training batches only"},
            "seconds": round(time.perf_counter() - started, 3),
        }
        self.is_fitted = True
        return self

    def _check_fitted(self):
        if self.released:
            raise RuntimeError("This classifier was released; its model is "
                               "no longer loaded.")
        if not self.is_fitted or self.model_ is None:
            raise RuntimeError("The classifier is not fitted.")

    def predict_proba(self, sequences):
        self._check_fitted()
        torch = _import_torch()
        if any(np.asarray(s).shape[1] != self.input_dim_ for s in sequences):
            raise ValueError("Sequence feature size differs from training.")
        x, mask = pad_sequences(sequences, self.max_len_, self.mean_,
                                self.std_)
        return self._probabilities(torch, x, mask)

    def predict(self, sequences):
        proba = self.predict_proba(sequences)
        return np.array(self.classes_, dtype=object)[np.argmax(proba, axis=1)]

    def release(self):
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
            "model": self.config.model,
            "classes": self.classes_,
            "input_dim": getattr(self, "input_dim_", None),
            "max_len": getattr(self, "max_len_", None),
            "normalization": "per-feature mean/std from the train fit part",
            "training": self.training_,
            "resources": self.resources_,
            "init_weights": self.init_weights_,
            "released": self.released,
        })

    def save(self, output_dir):
        self._check_fitted()
        torch = _import_torch()
        output = Path(output_dir)
        if output.exists() and any(output.iterdir()):
            raise FileExistsError(f"Output folder is not empty: {output}")
        output.mkdir(parents=True, exist_ok=True)
        state = {k: v.detach().cpu() for k, v in self.model_.state_dict().items()}
        torch.save(state, str(output / WEIGHTS_FILE))
        metadata = {
            "phase": PHASE, "config": self.config.to_dict(),
            "classes": self.classes_, "input_dim": self.input_dim_,
            "max_len": self.max_len_, "mean": self.mean_.tolist(),
            "std": self.std_.tolist(),
        }
        (output / METADATA_FILE).write_text(
            json.dumps(_json_safe(metadata), indent=2), encoding="utf-8")
        return {"weights": str(output / WEIGHTS_FILE),
                "metadata": str(output / METADATA_FILE)}


def load_video_temporal_classifier(model_dir, device="cpu"):
    """Load a classifier saved with ``VideoTemporalClassifier.save``."""
    _check_local_path("model_dir", model_dir)
    folder = Path(model_dir)
    weights = folder / WEIGHTS_FILE
    meta_path = folder / METADATA_FILE
    if not weights.is_file() or not meta_path.is_file():
        raise FileNotFoundError(
            f"{WEIGHTS_FILE} and {METADATA_FILE} are required in {folder}.")
    torch = _import_torch()
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    config_data = dict(metadata["config"])
    config_data["device"] = device
    config_data["init_weights_path"] = None
    classifier = VideoTemporalClassifier(
        VideoTemporalConfig.from_dict(config_data))
    classifier._claim_memory_slot()
    classifier.classes_ = list(metadata["classes"])
    classifier.input_dim_ = int(metadata["input_dim"])
    classifier.max_len_ = int(metadata["max_len"])
    classifier.mean_ = np.asarray(metadata["mean"], dtype=np.float32)
    classifier.std_ = np.asarray(metadata["std"], dtype=np.float32)
    classifier.device_ = _resolve_device(torch, device)
    model = _build_model(torch, classifier.config, classifier.input_dim_,
                         len(classifier.classes_))
    model.load_state_dict(torch.load(str(weights), map_location="cpu",
                                     weights_only=True))
    classifier.model_ = model.to(classifier.device_)
    classifier.is_fitted = True
    return classifier


# ---------------------------------------------------------------------------
# End-to-end run
# ---------------------------------------------------------------------------

@dataclass
class VideoTemporalResult:
    classifier: VideoTemporalClassifier
    valid_predictions: pd.DataFrame
    test_predictions: pd.DataFrame | None
    history: list = field(default_factory=list)
    report: dict = field(default_factory=dict)


def run_video_temporal(data, config=None, metrics=DEFAULT_METRICS,
                       keep_model=False):
    """Fit on train, evaluate on valid, predict test without labels.

    ``data`` is a ``VideoSequenceData`` or a Phase 8.3 output folder.
    """
    if config is None:
        config = VideoTemporalConfig()
    if not isinstance(config, VideoTemporalConfig):
        raise TypeError("config must be a VideoTemporalConfig.")
    metrics = _resolve_metrics(metrics)
    if not isinstance(data, VideoSequenceData):
        data = load_sequence_inputs(data, use_embeddings=config.use_embeddings)
    torch = _import_torch()
    table = data.table.reset_index(drop=True)
    train, valid, test = _split_frames(table, "split")
    if train.empty:
        raise ValueError("No training rows (split == 'train').")
    if valid.empty:
        raise ValueError("No validation rows (split == 'valid').")
    if (valid["label"].map(_text).str.strip() == "").any():
        raise ValueError("Validation labels contain missing values.")
    seqs = data.sequences

    def pick(frame):
        return [seqs[i] for i in frame.index]

    classifier = VideoTemporalClassifier(config)
    classifier.fit(pick(train), train["label"].map(_text).tolist(),
                   _file_keys(train, "row"), groups=_clip_groups(train))
    classes = list(classifier.classes_)
    report_warnings = list(data.warnings) + list(classifier.fit_warnings_)
    unseen = sorted(set(valid["label"].map(_text)) - set(classes))
    if unseen:
        report_warnings.append(
            f"Validation labels not present in train (never predicted): {unseen}")
    if "sha256" in table.columns:
        shared = ((set(train["sha256"].map(_text)) - {""})
                  & set(valid["sha256"].map(_text)))
        if shared:
            report_warnings.append(
                f"{len(shared)} identical clip(s) (sha256) in both train and valid.")

    adapter = _PrecomputedScores(classes, classifier.predict_proba(pick(valid)))
    valid_predictions = _predict_frame(adapter, valid, "file", "row", "label")
    evaluation = evaluate_audio_predictions(
        valid_predictions["label"], valid_predictions[PREDICTION_COLUMN],
        metrics=metrics, labels=classes + unseen)
    valid_predictions["correct"] = (
        valid_predictions["label"] == valid_predictions[PREDICTION_COLUMN])

    test_predictions = None
    test_report = None
    if not test.empty:
        test_input = test.copy()
        present = int((test_input["label"].map(_text).str.strip() != "").sum())
        test_input["label"] = ""
        if present:
            report_warnings.append(
                f"Test rows had {present} non-empty label(s); they were "
                "blanked and not used.")
        adapter = _PrecomputedScores(classes,
                                     classifier.predict_proba(pick(test_input)))
        test_predictions = _predict_frame(adapter, test_input, "file", "row")
        test_report = {
            "rows": int(len(test_predictions)), "labels_used": False,
            "labels_blanked": present,
            "prediction_distribution": _distribution(
                test_predictions[PREDICTION_COLUMN]),
        }
    if not keep_model:
        classifier.release()

    state = data.feature_state or {}
    primary = metrics[0]
    report = {
        "phase": PHASE,
        "task": "video_classification_temporal",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seed": int(config.seed),
        "model": f"temporal_{config.model}",
        "config": config.to_dict(),
        "evaluation_level": "file",
        "key_column": "row",
        "target_column": "label",
        "classes": classes,
        "input": {
            "representation": "Phase 8.3 per-frame sequences"
                              + (" + backbone embeddings"
                                 if data.uses_embeddings else ""),
            "input_dim": data.input_dim,
            "max_len": classifier.max_len_,
            "normalization": "per-feature mean/std from the train fit part",
            "padding": "zeros after normalisation with a frame mask",
        },
        "segments": {"train": int(len(train)), "valid": int(len(valid)),
                     "test": int(len(test))},
        "rows": {"valid": int(len(valid_predictions)),
                 "test": None if test_predictions is None
                 else int(len(test_predictions))},
        "label_distribution": {
            "train": _distribution(train["label"]),
            "valid": _distribution(valid_predictions["label"]),
        },
        "training": classifier.training_,
        "history": classifier.history_,
        "resources": classifier.resources_,
        "model_state": classifier.get_state(),
        "validation": evaluation,
        "primary_metric": {"name": primary,
                           "value": evaluation["metrics"][primary]},
        "test": test_report,
        "leakage_guards": {
            "fit_on": "train",
            "normalization_fit_on": "train (fit part)",
            "early_stopping_on": ("holdout from train"
                                  if classifier.training_.get("early_stopping")
                                  else None),
            "augmentation_on": ("train batches only"
                                if config.augmentation_enabled else None),
            "valid_used_for": "evaluation only",
            "test_labels_used": False,
        },
        "features": {
            "phase": state.get("phase"),
            "config_id": state.get("config_id"),
            "config": state.get("config"),
        } if state else None,
        "versions": _versions(torch),
        "downloads": False,
        "warnings": report_warnings,
        "limitations": [
            "Trained from scratch; on small datasets it usually does not "
            "beat the Phase 8.4 classical baseline.",
            "One validation split; small differences can be noise.",
        ],
        "disclaimer": DISCLAIMER,
    }
    return VideoTemporalResult(
        classifier=classifier, valid_predictions=valid_predictions,
        test_predictions=test_predictions, history=list(classifier.history_),
        report=_json_safe(report))


def load_video_baseline_report(path, model=None):
    """Phase 8.4 ``baseline_report.json`` (or pick one from its folder)."""
    return load_audio_baseline_report(path, model)


def compare_with_video_baseline(baseline_report, temporal_report, metrics=None):
    """Metric differences against a Phase 8.4 report on the same split."""
    comparison = compare_with_audio_baseline(baseline_report, temporal_report,
                                             metrics)
    comparison = dict(comparison)
    comparison["phase"] = PHASE
    comparison["warnings"] = [w.replace("Phase 7.3 config_id",
                                        "Phase 8.3 config_id")
                              for w in comparison["warnings"]]
    comparison["note"] = ("A single validation split; small differences can "
                          "be noise. " + DISCLAIMER)
    return comparison


def save_video_temporal_artifacts(result, output_dir, comparison=None,
                                  save_model=False):
    if not isinstance(result, VideoTemporalResult):
        raise TypeError("result must be a VideoTemporalResult.")
    if save_model and (result.classifier.released
                       or result.classifier.model_ is None):
        raise RuntimeError("The model was released; run with keep_model=True "
                           "to save it.")
    output = Path(output_dir)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output folder is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    paths = {}
    path = output / "temporal_report.json"
    path.write_text(json.dumps(result.report, indent=2, ensure_ascii=False),
                    encoding="utf-8")
    paths["report"] = str(path)
    path = output / "training_history.csv"
    pd.DataFrame(result.history).to_csv(path, index=False, lineterminator="\n")
    paths["history"] = str(path)
    path = output / "valid_predictions.csv"
    result.valid_predictions.to_csv(path, index=False, lineterminator="\n")
    paths["valid_predictions"] = str(path)
    if result.test_predictions is not None:
        path = output / "test_predictions.csv"
        result.test_predictions.to_csv(path, index=False, lineterminator="\n")
        paths["test_predictions"] = str(path)
    if comparison is not None:
        path = output / "comparison_with_baseline.json"
        path.write_text(json.dumps(comparison, indent=2, ensure_ascii=False),
                        encoding="utf-8")
        paths["comparison"] = str(path)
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
        prog="python -m src.video.video_temporal",
        description="Phase 8.5 temporal model (GRU or TCN, trained from "
                    "scratch, optional PyTorch, no downloads) on Phase 8.3 "
                    "sequences. Validation metrics only.")
    parser.add_argument("features_dir", help="Phase 8.3 output folder.")
    parser.add_argument("--output", required=True,
                        help="New or empty output folder.")
    parser.add_argument("--baseline", default=None,
                        help="Phase 8.4 output folder or baseline_report.json.")
    parser.add_argument("--baseline-model", default=None)
    parser.add_argument("--model", choices=MODELS, default="gru")
    parser.add_argument("--metrics", default=",".join(DEFAULT_METRICS),
                        help=f"Comma list from {','.join(SUPPORTED_METRICS)}.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto", help=SUPPORTED_DEVICES_HINT)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--hidden-size", type=int, default=64)
    parser.add_argument("--num-layers", type=int, default=1)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--holdout-fraction", type=float, default=0.15)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--monitor", choices=MONITORS, default="loss")
    parser.add_argument("--class-weight", choices=("none", "balanced"),
                        default="none")
    parser.add_argument("--noise-std", type=float, default=0.0)
    parser.add_argument("--frame-dropout", type=float, default=0.0)
    parser.add_argument("--embeddings", choices=EMBEDDING_MODES, default="auto")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--init-weights", default=None)
    parser.add_argument("--save-model", action="store_true")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        output = Path(args.output)
        if output.exists() and any(output.iterdir()):
            raise FileExistsError(f"Output folder is not empty: {output}")
        config = VideoTemporalConfig(
            model=args.model, seed=args.seed, device=args.device,
            epochs=args.epochs, batch_size=args.batch_size,
            learning_rate=args.learning_rate, weight_decay=args.weight_decay,
            hidden_size=args.hidden_size, num_layers=args.num_layers,
            dropout=args.dropout, holdout_fraction=args.holdout_fraction,
            early_stopping_patience=args.patience, monitor=args.monitor,
            class_weight=(None if args.class_weight == "none"
                          else args.class_weight),
            augment_noise_std=args.noise_std,
            augment_frame_dropout=args.frame_dropout,
            use_embeddings=args.embeddings, use_amp=args.amp,
            init_weights_path=args.init_weights)
        baseline = (load_video_baseline_report(args.baseline,
                                               args.baseline_model)
                    if args.baseline else None)
        _import_torch()
        data = load_sequence_inputs(args.features_dir,
                                    use_embeddings=config.use_embeddings)
        result = run_video_temporal(data, config=config,
                                    metrics=_csv_list(args.metrics),
                                    keep_model=args.save_model)
        comparison = (compare_with_video_baseline(baseline, result.report)
                      if baseline is not None else None)
        try:
            save_video_temporal_artifacts(result, output, comparison=comparison,
                                          save_model=args.save_model)
        finally:
            result.classifier.release()
    except (ValueError, TypeError, RuntimeError, MemoryError, FileExistsError,
            FileNotFoundError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    report = result.report
    training = report["training"]
    print(f"Model: {report['model']}, device: {report['resources'].get('device')}, "
          f"parameters: {report['resources'].get('parameters')}, epochs run: "
          f"{training['epochs_run']} (best epoch {training['best_epoch']})")
    print("Validation metrics:")
    for name, value in report["validation"]["metrics"].items():
        print(f"  {name}: {value:.4f}")
    if comparison is not None:
        print(f"Compared with Phase 8.4 {comparison['baseline_model']} "
              f"(comparable={comparison['comparable']}):")
        for row in comparison["metrics"]:
            print(f"  {row['metric']}: baseline {row['baseline']:.4f}, temporal "
                  f"{row['neural']:.4f}, difference {row['difference']:+.4f}")
    print(f"Output: {output}")
    print(DISCLAIMER)
    return 0


if __name__ == "__main__":
    sys.exit(main())
