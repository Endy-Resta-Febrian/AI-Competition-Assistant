"""Neural multimodal fusion (Stage 9, Phase 9.5).

Input is a Phase 9.3 feature folder. Each modality group of the feature
table (text, image, audio, video, tabular, av) gets its own MLP encoder;
the modality embeddings are fused by

* ``concat``    - present embeddings (a learned "missing" embedding for an
  absent modality) concatenated with the presence flags;
* ``gated``     - a learned scalar gate per modality, softmax-normalised
  over the PRESENT modalities only, weighted sum of embeddings;
* ``attention`` - one light self-attention layer over modality tokens
  (missing modalities are masked out as keys), masked mean pooling.

Missing modalities come from the Phase 9.3 ``mask__`` columns. During
training, *modality dropout* hides present modalities at random (at
least one modality per row is always kept), so the model learns to
predict from incomplete inputs.

Rules (as in Stage 7/8 neural phases): PyTorch is imported lazily and is
never installed or downloaded; models are fitted on TRAIN only with early
stopping on a grouped holdout carved from TRAIN; VALID is used only to
compare the fusion variants with each other and with the Phase 9.4
classical baselines; TEST rows are only predicted. Runs on CPU or a
local CUDA GPU (``device="auto"``).

Everything before model construction (configuration, inputs, train-only
normalisation, presence masks, modality dropout, masked softmax,
baseline comparison) is NumPy-only and testable without PyTorch.
"""

import argparse
import contextlib
import json
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src.audio.audio_baseline import evaluate_audio_predictions
from src.audio.audio_neural import (
    _resolve_device,
    _set_seed,
    _validate_device_string,
    _versions,
)
from src.multimodal.multimodal_features import load_multimodal_features
from src.multimodal.multimodal_fusion import (
    modality_feature_groups,
    modality_presence,
)

PHASE = "9.5"
FUSIONS = ("concat", "gated", "attention")
MONITORS = ("loss", "macro_f1")
WEIGHTS_FILE = "neural_fusion_weights.pt"
DISCLAIMER = (
    "Metrics are computed on the validation split of the provided data "
    "only; the best variant is chosen on that split, so its score is "
    "optimistic. A neural fusion model often does not beat the classical "
    "Phase 9.4 baselines on small datasets."
)


class MultimodalNeuralError(ValueError):
    """Raised when neural fusion inputs or options are invalid."""


class MultimodalNeuralDependencyError(RuntimeError):
    """Raised when PyTorch is needed but not installed."""


def _import_torch():
    try:
        import torch
    except ImportError as error:
        raise MultimodalNeuralDependencyError(
            "PyTorch is required to train or run the Phase 9.5 neural "
            "fusion model but is not installed in this environment. Install "
            "it inside the project .venv only, or use the Phase 9.4 "
            "classical fusion baselines. Nothing is installed or downloaded "
            "automatically."
        ) from error
    return torch


def torch_available():
    try:
        _import_torch()
    except Exception:
        return False
    return True


def _json_safe(value):
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def _is_inside(child, parent):
    try:
        Path(child).resolve().relative_to(Path(parent).resolve())
        return True
    except ValueError:
        return False


def _int(value):
    return not isinstance(value, bool) and isinstance(value, (int, np.integer))


def _num(value):
    return (not isinstance(value, bool) and isinstance(value, (int, float))
            and np.isfinite(value))


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class NeuralFusionConfig:
    """Training options. Every option is recorded in the JSON report."""

    fusions: tuple = FUSIONS
    hidden_dim: int = 64
    embed_dim: int = 32
    encoder_layers: int = 1
    attention_heads: int = 2
    dropout: float = 0.2
    modality_dropout: float = 0.2
    epochs: int = 60
    batch_size: int = 32
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    holdout_fraction: float = 0.15
    early_stopping_patience: int = 10
    min_delta: float = 1e-4
    monitor: str = "loss"
    class_weight: str | None = None
    include_masks: bool = True
    seed: int = 42
    device: str = "auto"
    use_amp: bool = False
    deterministic: bool = True
    num_threads: int | None = None
    missing_robustness: bool = True

    def __post_init__(self):
        fusions = tuple(self.fusions)
        if not fusions or any(f not in FUSIONS for f in fusions) or len(
                set(fusions)) != len(fusions):
            raise MultimodalNeuralError(
                f"fusions must be a non-empty subset of {FUSIONS}.")
        object.__setattr__(self, "fusions", fusions)
        try:
            object.__setattr__(self, "device",
                               _validate_device_string(self.device))
        except ValueError as exc:
            raise MultimodalNeuralError(str(exc)) from exc
        for name, low, high in (("hidden_dim", 4, 2048),
                                ("embed_dim", 4, 1024),
                                ("encoder_layers", 1, 4),
                                ("attention_heads", 1, 16),
                                ("epochs", 1, 10000),
                                ("batch_size", 1, 65536),
                                ("early_stopping_patience", 1, 10000)):
            value = getattr(self, name)
            if not _int(value) or not low <= value <= high:
                raise MultimodalNeuralError(
                    f"{name} must be an int in {low}..{high}.")
        if self.embed_dim % self.attention_heads:
            raise MultimodalNeuralError(
                "embed_dim must be divisible by attention_heads.")
        if not _num(self.dropout) or not 0.0 <= self.dropout < 1.0:
            raise MultimodalNeuralError("dropout must be in [0, 1).")
        if not _num(self.modality_dropout) or not (
                0.0 <= self.modality_dropout <= 0.9):
            raise MultimodalNeuralError("modality_dropout must be in [0, 0.9].")
        if not _num(self.learning_rate) or self.learning_rate <= 0:
            raise MultimodalNeuralError("learning_rate must be positive.")
        for name in ("weight_decay", "min_delta"):
            if not _num(getattr(self, name)) or getattr(self, name) < 0:
                raise MultimodalNeuralError(f"{name} must be >= 0.")
        if not _num(self.holdout_fraction) or not (
                0.0 <= self.holdout_fraction < 0.5):
            raise MultimodalNeuralError(
                "holdout_fraction must be in [0, 0.5); 0 disables early "
                "stopping.")
        if self.monitor not in MONITORS:
            raise MultimodalNeuralError(f"monitor must be one of {MONITORS}.")
        if self.class_weight not in (None, "balanced"):
            raise MultimodalNeuralError(
                "class_weight must be None or 'balanced'.")
        for name in ("include_masks", "use_amp", "deterministic",
                     "missing_robustness"):
            if not isinstance(getattr(self, name), bool):
                raise MultimodalNeuralError(f"{name} must be a bool.")
        if not _int(self.seed) or self.seed < 0:
            raise MultimodalNeuralError("seed must be an int >= 0.")
        if self.num_threads is not None and (
                not _int(self.num_threads) or self.num_threads < 1):
            raise MultimodalNeuralError("num_threads must be None or >= 1.")

    def to_dict(self):
        data = asdict(self)
        data["fusions"] = list(self.fusions)
        return data

    @classmethod
    def from_dict(cls, data):
        data = dict(data)
        data["fusions"] = tuple(data.get("fusions", FUSIONS))
        return cls(**data)


# ---------------------------------------------------------------------------
# Inputs (NumPy only)
# ---------------------------------------------------------------------------

@dataclass
class ModalityInputs:
    """Per-modality float32 blocks, presence (N, M), and TRAIN stats."""

    modalities: list
    columns: dict
    blocks: dict
    presence: np.ndarray
    normalizer: dict

    @property
    def input_dims(self):
        return [self.blocks[m].shape[1] for m in self.modalities]

    def subset(self, rows):
        rows = np.asarray(rows)
        return ModalityInputs(
            modalities=list(self.modalities), columns=self.columns,
            blocks={m: b[rows] for m, b in self.blocks.items()},
            presence=self.presence[rows], normalizer=self.normalizer)

    def with_missing(self, modality):
        """Copy where ``modality`` is marked missing in every row."""
        presence = self.presence.copy()
        presence[:, self.modalities.index(modality)] = 0.0
        blocks = dict(self.blocks)
        blocks[modality] = np.zeros_like(self.blocks[modality])
        return ModalityInputs(list(self.modalities), self.columns, blocks,
                              presence, self.normalizer)


def build_modality_inputs(table, manifest, train_mask, include_masks=True,
                          normalizer=None):
    """Standardise each modality block with TRAIN statistics.

    Statistics come from TRAIN rows where the modality is present; missing
    rows and non-finite values become 0 after standardisation (the model
    also receives the presence flags). Pass ``normalizer`` (from an earlier
    call) to reuse fitted statistics.
    """
    groups, masks = modality_feature_groups(manifest, include_masks)
    if not groups:
        raise MultimodalNeuralError("The feature table has no modality.")
    presence_map = modality_presence(table, manifest)
    modalities = list(groups)
    train_mask = np.asarray(train_mask, dtype=bool)
    fitted = normalizer is None
    if fitted:
        normalizer = {"fitted_on": "train", "modalities": {}}
    blocks, columns = {}, {}
    presence = np.stack([presence_map[m] for m in modalities],
                        axis=1).astype(np.float32)
    for index, modality in enumerate(modalities):
        names = groups[modality] + [m for m in masks.get(modality, [])
                                    if m in table.columns]
        missing = [n for n in names if n not in table.columns]
        if missing:
            raise MultimodalNeuralError(
                f"Feature columns missing from the table: {missing[:5]}")
        values = table[names].to_numpy(dtype=np.float64, copy=True)
        values[~np.isfinite(values)] = np.nan
        present = presence[:, index] > 0.5
        if fitted:
            rows = values[train_mask & present]
            if rows.shape[0] == 0:
                mean = np.zeros(len(names))
                std = np.ones(len(names))
            else:
                with np.errstate(all="ignore"):
                    mean = np.nan_to_num(np.nanmean(rows, axis=0))
                    std = np.nan_to_num(np.nanstd(rows, axis=0), nan=1.0)
                std = np.where(std > 1e-8, std, 1.0)
            normalizer["modalities"][modality] = {
                "columns": names, "mean": mean.tolist(), "std": std.tolist(),
                "train_rows_present": int((train_mask & present).sum())}
        else:
            info = normalizer["modalities"].get(modality)
            if info is None or info["columns"] != names:
                raise MultimodalNeuralError(
                    f"Columns of modality '{modality}' differ from training.")
            mean, std = np.asarray(info["mean"]), np.asarray(info["std"])
        scaled = (values - mean) / std
        scaled = np.nan_to_num(scaled, nan=0.0, posinf=0.0, neginf=0.0)
        scaled[~present] = 0.0
        blocks[modality] = scaled.astype(np.float32)
        columns[modality] = names
    return ModalityInputs(modalities, columns, blocks, presence, normalizer)


def apply_modality_dropout(presence, rate, rng):
    """Hide present modalities with probability ``rate``.

    At least one originally present modality stays in every row that had
    one. Rows without any modality are left unchanged.
    """
    presence = np.asarray(presence, dtype=np.float32)
    if rate <= 0:
        return presence.copy()
    present = presence > 0.5
    drop = (rng.random(presence.shape) < rate) & present
    kept = present & ~drop
    empty = ~kept.any(axis=1) & present.any(axis=1)
    for row in np.flatnonzero(empty):
        choices = np.flatnonzero(present[row])
        kept[row, rng.choice(choices)] = True
    return kept.astype(np.float32)


def masked_softmax(scores, mask):
    """Softmax over the last axis restricted to ``mask`` (NumPy reference).

    Rows without any allowed entry get uniform weights over all entries
    (they are fed only learned "missing" embeddings).
    """
    scores = np.asarray(scores, dtype=np.float64)
    mask = np.asarray(mask) > 0.5
    none = ~mask.any(axis=-1, keepdims=True)
    allowed = mask | none
    shifted = np.where(allowed, scores, -np.inf)
    shifted = shifted - shifted.max(axis=-1, keepdims=True)
    weights = np.where(allowed, np.exp(shifted), 0.0)
    return weights / weights.sum(axis=-1, keepdims=True)


def grouped_holdout(labels, groups, fraction, seed):
    """Stratified (when possible) holdout of TRAIN rows, grouped by id."""
    from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold

    labels = np.asarray(labels)
    n = len(labels)
    if fraction <= 0 or n < 4:
        return np.arange(n), np.array([], dtype=int), False
    groups = np.asarray(groups if groups is not None else np.arange(n))
    counts = pd.Series(labels).value_counts()
    folds = int(round(1.0 / fraction))
    if counts.min() >= folds and len(set(groups)) >= folds >= 2:
        splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True,
                                        random_state=seed)
        fit, hold = next(splitter.split(np.zeros(n), labels, groups))
        return np.sort(fit), np.sort(hold), True
    splitter = GroupShuffleSplit(n_splits=1, test_size=fraction,
                                 random_state=seed)
    fit, hold = next(splitter.split(np.zeros(n), labels, groups))
    if len(set(labels[fit])) < len(set(labels)):
        return np.arange(n), np.array([], dtype=int), False
    return np.sort(fit), np.sort(hold), False


def load_fusion_baseline(baseline_dir):
    """Read the Phase 9.4 ``fusion_report.json`` and results table."""
    folder = Path(baseline_dir)
    report_path = folder / "fusion_report.json"
    results_path = folder / "fusion_results.csv"
    if not report_path.is_file() or not results_path.is_file():
        raise FileNotFoundError(
            f"Phase 9.4 outputs not found in {folder} (fusion_report.json "
            "and fusion_results.csv).")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    results = pd.read_csv(results_path)
    return report, results


def compare_with_fusion_baseline(neural_results, baseline_report,
                                 baseline_results, metric):
    """Side-by-side VALID scores of 9.5 variants and the 9.4 experiments."""
    if metric not in neural_results.columns:
        raise MultimodalNeuralError(f"Metric '{metric}' not in 9.5 results.")
    rows = []
    for _, row in neural_results.iterrows():
        rows.append({"phase": "9.5", "experiment": row["experiment"],
                     metric: float(row[metric])})
    comparable = metric in baseline_results.columns
    if comparable:
        keep = baseline_results[baseline_results["kind"].isin(
            ["reference", "early", "late"])]
        for _, row in keep.iterrows():
            rows.append({"phase": "9.4", "experiment": row["experiment"],
                         metric: float(row[metric])})
    table = pd.DataFrame(rows).sort_values(metric, ascending=False,
                                           kind="stable")
    best_95 = neural_results[metric].max()
    best_94 = (float(baseline_results[baseline_results["kind"] != (
        "missing_robustness")][metric].max()) if comparable else None)
    return table.reset_index(drop=True), {
        "metric": metric,
        "best_neural": float(best_95),
        "best_classical": best_94,
        "neural_minus_classical": (None if best_94 is None
                                   else float(best_95 - best_94)),
        "same_rows_note": "Both are scored on the same VALID rows only if "
                          "both phases read the same Phase 9.3 folder.",
        "baseline_source": baseline_report.get("source"),
    }


# ---------------------------------------------------------------------------
# Model (PyTorch, lazy)
# ---------------------------------------------------------------------------

def _build_model(torch, fusion, input_dims, num_classes, config):
    nn = torch.nn
    embed = config.embed_dim
    count = len(input_dims)

    def encoder(dim):
        layers, width = [], dim
        for _ in range(config.encoder_layers):
            layers += [nn.Linear(width, config.hidden_dim),
                       nn.LayerNorm(config.hidden_dim), nn.ReLU(),
                       nn.Dropout(config.dropout)]
            width = config.hidden_dim
        layers.append(nn.Linear(width, embed))
        return nn.Sequential(*layers)

    class FusionNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.fusion = fusion
            self.encoders = nn.ModuleList([encoder(d) for d in input_dims])
            self.missing = nn.Parameter(torch.zeros(count, embed))
            self.modality_embedding = nn.Parameter(
                torch.randn(count, embed) * 0.02)
            if fusion == "concat":
                head_in = count * embed + count
            else:
                head_in = embed + count
            if fusion == "gated":
                self.gate = nn.Linear(embed, 1)
            if fusion == "attention":
                self.attention = nn.MultiheadAttention(
                    embed, config.attention_heads, dropout=config.dropout,
                    batch_first=True)
                self.norm = nn.LayerNorm(embed)
            self.head = nn.Sequential(
                nn.Linear(head_in, config.hidden_dim), nn.ReLU(),
                nn.Dropout(config.dropout),
                nn.Linear(config.hidden_dim, num_classes))

        def forward(self, inputs, presence):
            # inputs: list of (B, d_m); presence: (B, M) float 0/1
            tokens = torch.stack(
                [enc(x) for enc, x in zip(self.encoders, inputs)], dim=1)
            p = presence.unsqueeze(-1)
            tokens = tokens * p + self.missing.unsqueeze(0) * (1.0 - p)
            none = presence.sum(dim=1, keepdim=True) < 0.5    # (B, 1)
            allowed = (presence > 0.5) | none                  # (B, M)
            if self.fusion == "concat":
                fused = tokens.flatten(1)
            elif self.fusion == "gated":
                scores = self.gate(tokens).squeeze(-1)          # (B, M)
                scores = scores.masked_fill(~allowed, float("-inf"))
                weights = torch.softmax(scores, dim=1).unsqueeze(-1)
                fused = (weights * tokens).sum(dim=1)
            else:
                h = tokens + self.modality_embedding.unsqueeze(0)
                attended, _ = self.attention(h, h, h,
                                             key_padding_mask=~allowed,
                                             need_weights=False)
                h = self.norm(h + attended)
                w = allowed.float().unsqueeze(-1)
                fused = (h * w).sum(dim=1) / w.sum(dim=1).clamp(min=1.0)
            return self.head(torch.cat([fused, presence], dim=1))

    return FusionNet()


class NeuralFusionClassifier:
    """One fusion variant, trained on TRAIN rows only."""

    def __init__(self, fusion="concat", config=None):
        if config is None:
            config = NeuralFusionConfig()
        if not isinstance(config, NeuralFusionConfig):
            raise TypeError("config must be a NeuralFusionConfig.")
        if fusion not in FUSIONS:
            raise MultimodalNeuralError(f"fusion must be one of {FUSIONS}.")
        self.fusion = fusion
        self.config = config
        self.model_ = None
        self.classes_ = None
        self.input_dims_ = None
        self.modalities_ = None
        self.history_ = []
        self.training_ = {}
        self.resources_ = {}
        self.is_fitted = False

    @contextlib.contextmanager
    def _autocast(self, torch):
        if self.config.use_amp and self.device_.type == "cuda":
            with torch.autocast("cuda", dtype=torch.float16):
                yield
        else:
            yield

    def _tensors(self, torch, inputs, presence, rows):
        xs = [torch.from_numpy(np.ascontiguousarray(
            inputs.blocks[m][rows])).to(self.device_)
              for m in self.modalities_]
        pr = torch.from_numpy(np.ascontiguousarray(
            presence[rows])).to(self.device_)
        return xs, pr

    def _probabilities(self, torch, inputs):
        self.model_.eval()
        n = inputs.presence.shape[0]
        out = []
        step = max(self.config.batch_size, 256)
        with torch.no_grad():
            for start in range(0, n, step):
                rows = np.arange(start, min(n, start + step))
                xs, pr = self._tensors(torch, inputs, inputs.presence, rows)
                with self._autocast(torch):
                    logits = self.model_(xs, pr)
                out.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
        if not out:
            return np.zeros((0, len(self.classes_)), dtype=np.float64)
        return np.concatenate(out).astype(np.float64)

    def fit(self, inputs, labels, groups=None):
        """Train on TRAIN rows (``inputs`` must hold TRAIN rows only)."""
        torch = _import_torch()
        config = self.config
        labels = [str(v) for v in labels]
        n = inputs.presence.shape[0]
        if n != len(labels) or n == 0:
            raise MultimodalNeuralError(
                "inputs and labels must be non-empty and the same length.")
        classes = sorted(set(labels))
        if len(classes) < 2:
            raise MultimodalNeuralError("At least two classes are needed.")
        y = np.array([classes.index(v) for v in labels], dtype=np.int64)
        fit_idx, hold_idx, stratified = grouped_holdout(
            np.array(labels), groups, config.holdout_fraction, config.seed)
        _set_seed(torch, config.seed, config.deterministic)
        if config.num_threads:
            torch.set_num_threads(int(config.num_threads))
        self.device_ = _resolve_device(torch, config.device)
        self.classes_ = classes
        self.modalities_ = list(inputs.modalities)
        self.input_dims_ = inputs.input_dims
        self.model_ = _build_model(torch, self.fusion, self.input_dims_,
                                   len(classes), config).to(self.device_)
        self.resources_ = {
            "device": str(self.device_),
            "parameters": int(sum(p.numel()
                                  for p in self.model_.parameters())),
            "input_dims": dict(zip(self.modalities_, self.input_dims_)),
        }
        weight = None
        if config.class_weight == "balanced":
            counts = np.bincount(y[fit_idx], minlength=len(classes))
            balanced = np.where(counts > 0, len(fit_idx) / (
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
        hold = inputs.subset(hold_idx) if len(hold_idx) else None
        y_hold = y[hold_idx]
        best_value = best_state = None
        best_epoch = stale = 0
        stopped = False
        higher = config.monitor != "loss"
        self.history_ = []
        started = time.perf_counter()
        for epoch in range(1, config.epochs + 1):
            self.model_.train()
            order = fit_idx[rng.permutation(len(fit_idx))]
            total = 0.0
            for start in range(0, len(order), config.batch_size):
                rows = order[start:start + config.batch_size]
                presence = apply_modality_dropout(
                    inputs.presence[rows], config.modality_dropout, rng)
                xs = [torch.from_numpy(np.ascontiguousarray(
                    inputs.blocks[m][rows] * presence[:, [i]])).to(
                        self.device_)
                      for i, m in enumerate(self.modalities_)]
                pr = torch.from_numpy(presence).to(self.device_)
                targets = torch.from_numpy(y[rows]).to(self.device_)
                optimizer.zero_grad(set_to_none=True)
                with self._autocast(torch):
                    loss = criterion(self.model_(xs, pr), targets)
                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()
                total += float(loss.detach().cpu()) * len(rows)
            entry = {"epoch": epoch,
                     "train_loss": total / max(len(order), 1)}
            if hold is not None:
                proba = self._probabilities(torch, hold)
                hold_loss = float(-np.mean(np.log(
                    proba[np.arange(len(y_hold)), y_hold] + 1e-12)))
                evaluation = evaluate_audio_predictions(
                    [classes[i] for i in y_hold],
                    [classes[i] for i in proba.argmax(axis=1)],
                    metrics=("accuracy", "macro_f1"), labels=classes)
                entry["holdout_loss"] = hold_loss
                entry["holdout_macro_f1"] = evaluation["metrics"]["macro_f1"]
                value = (hold_loss if config.monitor == "loss"
                         else entry["holdout_macro_f1"])
                improved = best_value is None or (
                    value > best_value + config.min_delta if higher
                    else value < best_value - config.min_delta)
                if improved:
                    best_value, best_epoch, stale = value, epoch, 0
                    best_state = {k: v.detach().cpu().clone() for k, v in
                                  self.model_.state_dict().items()}
                else:
                    stale += 1
            self.history_.append(entry)
            if hold is not None and stale >= config.early_stopping_patience:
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
            "monitor": config.monitor if hold is not None else None,
            "stopped_early": stopped,
            "early_stopping_source": ("holdout from train split (grouped)"
                                      if hold is not None else None),
            "fit_rows": int(len(fit_idx)),
            "holdout_rows": int(len(hold_idx)),
            "holdout_stratified": stratified,
            "modality_dropout": config.modality_dropout,
            "seconds": round(time.perf_counter() - started, 3),
        }
        self.is_fitted = True
        return self

    def predict_proba(self, inputs):
        if not self.is_fitted:
            raise RuntimeError("The classifier is not fitted.")
        if list(inputs.modalities) != self.modalities_ or (
                inputs.input_dims != self.input_dims_):
            raise MultimodalNeuralError("Inputs differ from training inputs.")
        return self._probabilities(_import_torch(), inputs)

    def save(self, output_dir, normalizer=None):
        if not self.is_fitted:
            raise RuntimeError("The classifier is not fitted.")
        torch = _import_torch()
        output = Path(output_dir)
        output.mkdir(parents=True, exist_ok=True)
        torch.save({k: v.detach().cpu() for k, v in
                    self.model_.state_dict().items()},
                   str(output / WEIGHTS_FILE))
        meta = {"phase": PHASE, "fusion": self.fusion,
                "config": self.config.to_dict(), "classes": self.classes_,
                "modalities": self.modalities_,
                "input_dims": self.input_dims_, "normalizer": normalizer}
        (output / "neural_fusion_model.json").write_text(
            json.dumps(_json_safe(meta), indent=2), encoding="utf-8")
        return output

    def release(self):
        torch = None
        with contextlib.suppress(Exception):
            torch = _import_torch()
        self.model_ = None
        self.is_fitted = False
        if torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()


def load_neural_fusion_classifier(model_dir, device="cpu"):
    """Reload a saved variant; returns ``(classifier, normalizer)``."""
    torch = _import_torch()
    folder = Path(model_dir)
    meta = json.loads((folder / "neural_fusion_model.json")
                      .read_text(encoding="utf-8"))
    config = NeuralFusionConfig.from_dict({**meta["config"],
                                           "device": device})
    classifier = NeuralFusionClassifier(meta["fusion"], config)
    classifier.classes_ = list(meta["classes"])
    classifier.modalities_ = list(meta["modalities"])
    classifier.input_dims_ = list(meta["input_dims"])
    classifier.device_ = _resolve_device(torch, device)
    model = _build_model(torch, classifier.fusion, classifier.input_dims_,
                         len(classifier.classes_), config)
    model.load_state_dict(torch.load(str(folder / WEIGHTS_FILE),
                                     map_location="cpu", weights_only=True))
    classifier.model_ = model.to(classifier.device_)
    classifier.is_fitted = True
    return classifier, meta.get("normalizer")


# ---------------------------------------------------------------------------
# End-to-end run
# ---------------------------------------------------------------------------

@dataclass
class NeuralFusionResult:
    output_dir: str
    results: pd.DataFrame
    report: dict
    valid_predictions: pd.DataFrame
    test_predictions: pd.DataFrame
    comparison: pd.DataFrame | None = None
    paths: dict = field(default_factory=dict)
    warnings: list = field(default_factory=list)


def _split_values(series):
    split = series.fillna("").astype(str).str.strip().str.lower()
    return split.replace({"val": "valid", "validation": "valid",
                          "dev": "valid"}).to_numpy()


def run_neural_fusion(features_dir, output_dir, config=None,
                      baseline_dir=None, metrics=("accuracy", "macro_f1",
                                                  "weighted_f1"),
                      primary_metric="macro_f1"):
    """Train every fusion variant on TRAIN, compare on VALID, predict TEST.

    Inputs and options are checked, and PyTorch is looked up, before the
    output folder is created.
    """
    if config is None:
        config = NeuralFusionConfig()
    if not isinstance(config, NeuralFusionConfig):
        raise TypeError("config must be a NeuralFusionConfig.")
    metrics = tuple(metrics)
    if primary_metric not in metrics:
        raise MultimodalNeuralError("primary_metric must be in metrics.")
    features_dir = Path(features_dir).resolve()
    output = Path(output_dir).resolve()
    if output == features_dir or _is_inside(output, features_dir):
        raise MultimodalNeuralError(
            "output_dir must be outside the Phase 9.3 folder (read-only).")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"output_dir is not empty: {output}")
    try:
        table, manifest, _state = load_multimodal_features(features_dir)
    except FileNotFoundError as exc:
        raise MultimodalNeuralError(
            f"Not a Phase 9.3 feature folder: {features_dir}") from exc
    baseline = None
    if baseline_dir is not None:
        baseline = load_fusion_baseline(baseline_dir)

    split = _split_values(table["split"])
    train_mask, valid_mask, test_mask = (split == "train", split == "valid",
                                         split == "test")
    labels = table["label"].fillna("").astype(str).str.strip()
    if not train_mask.any() or not valid_mask.any():
        raise MultimodalNeuralError("Both TRAIN and VALID rows are needed.")
    if (labels[train_mask] == "").any() or (labels[valid_mask] == "").any():
        raise MultimodalNeuralError("TRAIN and VALID rows need labels.")
    classes = sorted(labels[train_mask].unique().tolist())
    if len(classes) < 2:
        raise MultimodalNeuralError("At least two classes are needed in TRAIN.")
    inputs = build_modality_inputs(table, manifest, train_mask,
                                   config.include_masks)
    torch = _import_torch()          # fails here, before any output

    run_warnings = []
    unseen = sorted(set(labels[valid_mask]) - set(classes))
    if unseen:
        run_warnings.append(f"valid_labels_not_in_train:{unseen}")
    train_rows = np.flatnonzero(train_mask)
    valid_rows = np.flatnonzero(valid_mask)
    test_rows = np.flatnonzero(test_mask)
    train_inputs = inputs.subset(train_rows)
    valid_inputs = inputs.subset(valid_rows)
    test_inputs = inputs.subset(test_rows)
    groups = (table["group_id"].astype(str).to_numpy()[train_rows]
              if "group_id" in table.columns else None)
    y_valid = labels[valid_mask].tolist()

    results, store, details = [], {}, {}
    prior = np.array([(labels[train_mask] == c).mean() for c in classes])

    def score(name, kind, fusion, probs, extra=None):
        predicted = [classes[i] for i in probs.argmax(axis=1)]
        evaluation = evaluate_audio_predictions(y_valid, predicted, metrics,
                                                labels=classes)
        row = {"experiment": name, "kind": kind, "fusion": fusion,
               **evaluation["metrics"], "valid_rows": len(y_valid)}
        row.update(extra or {})
        results.append(row)
        return evaluation

    score("majority", "reference", None, np.tile(prior, (len(valid_rows), 1)))
    output.mkdir(parents=True, exist_ok=True)
    for fusion in config.fusions:
        classifier = NeuralFusionClassifier(fusion, config)
        classifier.fit(train_inputs, labels[train_mask].tolist(), groups)
        valid_probs = classifier.predict_proba(valid_inputs)
        test_probs = classifier.predict_proba(test_inputs)
        evaluation = score(f"neural:{fusion}", "neural", fusion, valid_probs,
                           {"epochs_run": classifier.training_["epochs_run"],
                            "best_epoch": classifier.training_["best_epoch"],
                            "parameters": classifier.resources_["parameters"]})
        robustness = {}
        if config.missing_robustness and len(inputs.modalities) > 1:
            for modality in inputs.modalities:
                probs = classifier.predict_proba(
                    valid_inputs.with_missing(modality))
                ev = score(f"missing:{modality}:{fusion}",
                           "missing_robustness", fusion, probs)
                robustness[modality] = ev["metrics"][primary_metric]
        classifier.save(output / "models" / fusion, inputs.normalizer)
        store[fusion] = (valid_probs, test_probs, evaluation)
        details[fusion] = {"training": classifier.training_,
                           "history": classifier.history_,
                           "resources": classifier.resources_,
                           "missing_robustness": robustness}
        classifier.release()

    frame = pd.DataFrame(results)
    neural = frame[frame["kind"] == "neural"].sort_values(
        primary_metric, ascending=False, kind="stable")
    best_fusion = neural.iloc[0]["fusion"]
    valid_probs, test_probs, best_eval = store[best_fusion]
    valid_frame = pd.DataFrame({
        "sample_id": table["sample_id"].to_numpy()[valid_rows],
        "label": y_valid,
        "prediction": [classes[i] for i in valid_probs.argmax(axis=1)]})
    test_frame = pd.DataFrame({
        "sample_id": table["sample_id"].to_numpy()[test_rows],
        "prediction": [classes[i] for i in test_probs.argmax(axis=1)]})
    for index, label in enumerate(classes):
        valid_frame[f"prob_{label}"] = valid_probs[:, index]
        test_frame[f"prob_{label}"] = test_probs[:, index]

    comparison, comparison_summary = None, None
    if baseline is not None:
        comparison, comparison_summary = compare_with_fusion_baseline(
            frame[frame["kind"].isin(["neural"])], baseline[0], baseline[1],
            primary_metric)
    report = _json_safe({
        "phase": PHASE,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source": str(features_dir),
        "config": config.to_dict(),
        "classes": classes,
        "modalities": dict(zip(inputs.modalities, inputs.input_dims)),
        "rows": {"train": int(train_mask.sum()),
                 "valid": int(valid_mask.sum()),
                 "test": int(test_mask.sum())},
        "fitted_on": "train",
        "early_stopping_on": "holdout carved from train",
        "selected_on": "valid",
        "best_fusion": best_fusion,
        "best_is_optimistic": True,
        "best_evaluation": best_eval,
        "variants": details,
        "normalizer_fitted_on": "train",
        "baseline_comparison": comparison_summary,
        "versions": _versions(torch),
        "warnings": sorted(set(run_warnings)),
        "disclaimer": DISCLAIMER,
    })
    paths = {
        "results_csv": str(output / "neural_fusion_results.csv"),
        "report_json": str(output / "neural_fusion_report.json"),
        "valid_predictions": str(output / "valid_predictions.csv"),
        "test_predictions": str(output / "test_predictions.csv"),
        "models_dir": str(output / "models"),
    }
    frame.to_csv(paths["results_csv"], index=False, encoding="utf-8")
    Path(paths["report_json"]).write_text(
        json.dumps(report, indent=2, default=str), encoding="utf-8")
    valid_frame.to_csv(paths["valid_predictions"], index=False,
                       encoding="utf-8")
    test_frame.to_csv(paths["test_predictions"], index=False,
                      encoding="utf-8")
    if comparison is not None:
        paths["comparison_csv"] = str(output / "comparison_with_9_4.csv")
        comparison.to_csv(paths["comparison_csv"], index=False,
                          encoding="utf-8")
    return NeuralFusionResult(
        output_dir=str(output), results=frame, report=report,
        valid_predictions=valid_frame, test_predictions=test_frame,
        comparison=comparison, paths=paths, warnings=report["warnings"])


def format_neural_summary(result, metric="macro_f1"):
    report = result.report
    lines = [
        "Multimodal neural fusion (Phase 9.5)",
        f"  output  : {result.output_dir}",
        f"  rows    : {report['rows']}",
        f"  best    : neural:{report['best_fusion']} (chosen on valid, "
        "optimistic)",
        "",
        f"  {'experiment':<30} {metric:>10}",
    ]
    for _, row in result.results.iterrows():
        lines.append(f"  {row['experiment']:<30} {row[metric]:>10.4f}")
    comparison = report.get("baseline_comparison")
    if comparison:
        lines.append(f"  best classical (9.4): {comparison['best_classical']}"
                     f"  neural - classical: "
                     f"{comparison['neural_minus_classical']}")
    for warning in result.warnings:
        lines.append(f"    warning: {warning}")
    lines.append(f"  {DISCLAIMER}")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Neural multimodal fusion (Phase 9.5) on a Phase 9.3 "
                    "feature folder. Needs PyTorch in the project .venv.")
    parser.add_argument("features_dir")
    parser.add_argument("--output", required=True)
    parser.add_argument("--baseline-dir", default=None,
                        help="Phase 9.4 output folder to compare with.")
    parser.add_argument("--fusions", default=",".join(FUSIONS))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--embed-dim", type=int, default=32)
    parser.add_argument("--modality-dropout", type=float, default=0.2)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--class-weight", default=None, choices=["balanced"])
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    config = NeuralFusionConfig(
        fusions=tuple(f.strip() for f in args.fusions.split(",")
                      if f.strip()),
        device=args.device, epochs=args.epochs, batch_size=args.batch_size,
        hidden_dim=args.hidden_dim, embed_dim=args.embed_dim,
        modality_dropout=args.modality_dropout, dropout=args.dropout,
        learning_rate=args.learning_rate, class_weight=args.class_weight,
        use_amp=args.amp, seed=args.seed)
    try:
        result = run_neural_fusion(args.features_dir, args.output, config,
                                   baseline_dir=args.baseline_dir)
    except MultimodalNeuralDependencyError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    print(format_neural_summary(result))
    print(f"Saved: {result.paths['report_json']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
