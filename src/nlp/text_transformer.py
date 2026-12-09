"""Phase 6.6 - Local transformer text classification.

This module trains and evaluates a transformer text classifier on top of
the Phase 6.4 output (``PreparedTextData``) or plain train/valid/test
DataFrames. It uses the same inputs, metrics, prediction frames and
report layout as the Phase 6.5 TF-IDF baseline, so both reports can be
compared on the same validation split.

Local-first rules:

* No model is ever downloaded. ``scratch_tiny`` is a small transformer
  encoder built from random weights with a word vocabulary learned from
  the training split only. ``local_pretrained`` loads a Hugging Face
  model that already exists in a local directory, with
  ``local_files_only=True`` and ``trust_remote_code=False``. A hub model
  name (for example ``indobenchmark/indobert-base-p1``) is rejected.
* No dependency is installed. ``torch`` (and ``transformers`` for
  ``local_pretrained``) are optional and imported lazily; a clear
  ``TransformerDependencyError`` is raised when they are missing.
* One model at a time. ``run_text_transformers`` trains configurations
  sequentially and releases each model (CPU move, ``gc``,
  ``torch.cuda.empty_cache``) before the next one is built.
* Before training, the parameter count and an approximate training
  memory estimate are computed and compared with free CUDA memory when
  CUDA is used.

Pieces:

* ``TextTransformerSpec`` / ``TextTransformerRegistry``: metadata for the
  supported model sources.
* ``TextTransformerConfig``: model source, sequence length, batch size,
  epochs, optimizer options, device, seed, early stopping.
* ``WordTokenizer``: pure-Python word tokenizer for ``scratch_tiny``.
* ``TextTransformerClassifier``: ``fit`` (train split only, optional
  internal holdout from train for early stopping), ``predict``,
  ``predict_proba``, ``release``, ``save``.
* ``run_text_transformer`` / ``run_text_transformers``: fit on train,
  evaluate on valid with the Phase 6.5 metrics, predict test without
  test labels, JSON-safe report.
* ``compare_with_baseline``: side-by-side metrics against a Phase 6.5
  report on the same validation split.
* ``save_text_transformer_artifacts``: report, prediction CSVs and an
  optional model directory; existing files are never overwritten.

Metrics are validation-split metrics on the data provided. They are not
a claim about real-world or leaderboard performance.
"""

import copy
import gc
import json
import math
import os
import random
import re
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src.nlp.text_baseline import (
    DEFAULT_METRICS,
    DISCLAIMER,
    MIN_ROWS_PER_CLASS_WARNING,
    PREDICTION_COLUMN,
    SUPPORTED_METRICS,
    _distribution,
    _json_safe,
    _label_key,
    _normalize_columns,
    _ordered_labels,
    _prediction_frame,
    _resolve_inputs,
    _to_native,
    combine_text_columns,
    evaluate_text_predictions,
)


PHASE = "6.6"
SCRATCH_MODEL_ID = "scratch_tiny"
LOCAL_PRETRAINED_MODEL_ID = "local_pretrained"
SUPPORTED_DEVICES_HINT = "'auto', 'cpu', 'cuda' or 'cuda:<index>'"
PAD_TOKEN = "[PAD]"
UNK_TOKEN = "[UNK]"
CLS_TOKEN = "[CLS]"
SPECIAL_TOKENS = (PAD_TOKEN, UNK_TOKEN, CLS_TOKEN)
TOKEN_PATTERN = re.compile(r"\[URL\]|\w+", re.UNICODE)
# Adam keeps two extra tensors per parameter; gradients add one more.
_TRAINING_TENSORS_PER_PARAMETER = 4
_DEFAULT_MEMORY_SAFETY_FRACTION = 0.8


class TransformerDependencyError(RuntimeError):
    """Raised when torch or transformers is not installed."""


# ---------------------------------------------------------------------------
# Optional dependencies
# ---------------------------------------------------------------------------


def _import_torch():
    try:
        import torch
    except ImportError as error:
        raise TransformerDependencyError(
            "PyTorch is required for Phase 6.6 transformer models but is not "
            "installed in this environment. Install it inside the project "
            ".venv only (for example with requirements-vision-cu130.txt); "
            "nothing is installed automatically."
        ) from error
    return torch


def _import_transformers():
    try:
        import transformers
    except ImportError as error:
        raise TransformerDependencyError(
            "The 'transformers' package is required for the "
            f"'{LOCAL_PRETRAINED_MODEL_ID}' model source but is not installed. "
            "Install it inside the project .venv only, or use "
            f"'{SCRATCH_MODEL_ID}', which needs only PyTorch. Nothing is "
            "installed automatically."
        ) from error
    return transformers


def check_transformer_dependencies():
    """Report optional dependency availability without raising."""
    status = {
        "torch": None,
        "transformers": None,
        "cuda_available": False,
        "cuda_device_count": 0,
        "cuda_devices": [],
    }
    try:
        import torch
    except ImportError:
        torch = None
    if torch is not None:
        status["torch"] = str(torch.__version__)
        try:
            available = bool(torch.cuda.is_available())
        except Exception:
            available = False
        status["cuda_available"] = available
        if available:
            count = int(torch.cuda.device_count())
            status["cuda_device_count"] = count
            for index in range(count):
                try:
                    props = torch.cuda.get_device_properties(index)
                    status["cuda_devices"].append(
                        {
                            "index": index,
                            "name": str(props.name),
                            "total_memory_mb": round(props.total_memory / 1024**2, 1),
                        }
                    )
                except Exception:
                    status["cuda_devices"].append({"index": index})
    try:
        import transformers
    except ImportError:
        transformers = None
    if transformers is not None:
        status["transformers"] = str(transformers.__version__)
    return status


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TextTransformerSpec:
    model_id: str
    display_name: str
    source: str
    requires: tuple
    downloads_weights: bool = False
    description: str = ""


DEFAULT_TRANSFORMER_SPECS = (
    TextTransformerSpec(
        model_id=SCRATCH_MODEL_ID,
        display_name="Tiny Transformer Encoder (scratch)",
        source="scratch",
        requires=("torch",),
        description=(
            "Small transformer encoder with random initialization and a word "
            "vocabulary learned from the training split. Needs no download. "
            "Intended as a reproducible, testable transformer baseline, not "
            "as a substitute for a pretrained language model."
        ),
    ),
    TextTransformerSpec(
        model_id=LOCAL_PRETRAINED_MODEL_ID,
        display_name="Local pretrained Hugging Face model",
        source="local_directory",
        requires=("torch", "transformers"),
        description=(
            "Fine-tunes a sequence-classification model that already exists "
            "in a local directory (config.json, weights and tokenizer files). "
            "Loaded with local_files_only=True and trust_remote_code=False; "
            "hub names are rejected and nothing is downloaded. Check the "
            "competition rules on pretrained models before using one."
        ),
    ),
)


class TextTransformerRegistry:
    """Metadata registry for supported transformer model sources."""

    def __init__(self, specs=None):
        self._specs = {}
        for spec in DEFAULT_TRANSFORMER_SPECS if specs is None else specs:
            self.register(spec)

    def register(self, spec):
        if not isinstance(spec, TextTransformerSpec):
            raise TypeError("spec must be a TextTransformerSpec.")
        model_id = spec.model_id.strip().lower()
        if not model_id or model_id != spec.model_id:
            raise ValueError("model_id must be a non-empty lowercase identifier.")
        if model_id in self._specs:
            raise ValueError(f"Model already registered: {model_id}")
        if spec.downloads_weights:
            raise ValueError("Model specs that download weights are not allowed.")
        self._specs[model_id] = spec

    def get(self, model_id):
        key = str(model_id).strip().lower()
        if key not in self._specs:
            raise ValueError(
                f"Unknown transformer model_id '{model_id}'. "
                f"Available: {self.list_ids()}"
            )
        return self._specs[key]

    def list_ids(self):
        return sorted(self._specs)

    def list_specs(self):
        return [self._specs[key] for key in self.list_ids()]

    def to_dict(self):
        return [_json_safe(asdict(spec)) for spec in self.list_specs()]


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


def _is_int(value):
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool)


def _is_number(value):
    return (
        isinstance(value, (int, float, np.integer, np.floating))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _check_positive_int(name, value, minimum=1):
    if not _is_int(value) or value < minimum:
        raise ValueError(f"{name} must be an int >= {minimum}.")


def _validate_device_string(device):
    if not isinstance(device, str) or not device.strip():
        raise ValueError(f"device must be {SUPPORTED_DEVICES_HINT}.")
    value = device.strip().lower()
    if value in ("auto", "cpu", "cuda") or re.fullmatch(r"cuda:\d+", value):
        return value
    raise ValueError(f"device must be {SUPPORTED_DEVICES_HINT}.")


@dataclass(frozen=True)
class TextTransformerConfig:
    """Transformer training options. Every option is recorded in reports."""

    model_id: str = SCRATCH_MODEL_ID
    model_path: str | None = None
    max_length: int = 128
    batch_size: int = 16
    eval_batch_size: int | None = None
    epochs: int = 3
    learning_rate: float = 5e-4
    weight_decay: float = 0.01
    gradient_clip_norm: float | None = 1.0
    device: str = "auto"
    use_amp: bool = False
    seed: int = 42
    class_weight: str | None = None
    early_stopping_patience: int | None = None
    early_stopping_metric: str = "macro_f1"
    early_stopping_fraction: float = 0.1
    # scratch_tiny architecture and vocabulary
    lowercase: bool = True
    min_token_frequency: int = 1
    max_vocab_size: int | None = 20000
    embedding_dim: int = 64
    num_layers: int = 2
    num_heads: int = 4
    feedforward_dim: int = 128
    dropout: float = 0.1
    # resource guard
    max_memory_fraction: float = _DEFAULT_MEMORY_SAFETY_FRACTION

    def __post_init__(self):
        registry = TextTransformerRegistry()
        registry.get(self.model_id)
        if self.model_id == LOCAL_PRETRAINED_MODEL_ID:
            if not isinstance(self.model_path, str) or not self.model_path.strip():
                raise ValueError(
                    f"model_path (a local directory) is required for "
                    f"'{LOCAL_PRETRAINED_MODEL_ID}'."
                )
        elif self.model_path is not None:
            raise ValueError(f"model_path is only used by '{LOCAL_PRETRAINED_MODEL_ID}'.")
        _check_positive_int("max_length", self.max_length, minimum=2)
        _check_positive_int("batch_size", self.batch_size)
        if self.eval_batch_size is not None:
            _check_positive_int("eval_batch_size", self.eval_batch_size)
        _check_positive_int("epochs", self.epochs)
        if not _is_number(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning_rate must be a positive finite number.")
        if not _is_number(self.weight_decay) or self.weight_decay < 0:
            raise ValueError("weight_decay must be a non-negative finite number.")
        if self.gradient_clip_norm is not None and (
            not _is_number(self.gradient_clip_norm) or self.gradient_clip_norm <= 0
        ):
            raise ValueError("gradient_clip_norm must be positive or None.")
        _validate_device_string(self.device)
        for name in ("use_amp", "lowercase"):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} must be a bool.")
        if not _is_int(self.seed) or self.seed < 0:
            raise ValueError("seed must be an int >= 0.")
        if self.class_weight not in (None, "balanced"):
            raise ValueError("class_weight must be None or 'balanced'.")
        if self.early_stopping_patience is not None:
            _check_positive_int("early_stopping_patience", self.early_stopping_patience)
        if self.early_stopping_metric not in SUPPORTED_METRICS:
            raise ValueError(
                f"early_stopping_metric must be one of {SUPPORTED_METRICS}."
            )
        if (
            not _is_number(self.early_stopping_fraction)
            or not 0.0 < float(self.early_stopping_fraction) < 0.5
        ):
            raise ValueError("early_stopping_fraction must be in (0, 0.5).")
        _check_positive_int("min_token_frequency", self.min_token_frequency)
        if self.max_vocab_size is not None:
            _check_positive_int("max_vocab_size", self.max_vocab_size, minimum=len(SPECIAL_TOKENS) + 1)
        _check_positive_int("embedding_dim", self.embedding_dim, minimum=2)
        _check_positive_int("num_layers", self.num_layers)
        _check_positive_int("num_heads", self.num_heads)
        _check_positive_int("feedforward_dim", self.feedforward_dim)
        if self.embedding_dim % self.num_heads != 0:
            raise ValueError("embedding_dim must be divisible by num_heads.")
        if not _is_number(self.dropout) or not 0.0 <= float(self.dropout) < 1.0:
            raise ValueError("dropout must be in [0, 1).")
        if (
            not _is_number(self.max_memory_fraction)
            or not 0.0 < float(self.max_memory_fraction) <= 1.0
        ):
            raise ValueError("max_memory_fraction must be in (0, 1].")

    @property
    def resolved_eval_batch_size(self):
        return self.eval_batch_size or self.batch_size

    def to_dict(self):
        return _json_safe(asdict(self))


# ---------------------------------------------------------------------------
# Local model path checks (no downloads)
# ---------------------------------------------------------------------------


_WEIGHT_FILES = (
    "model.safetensors",
    "pytorch_model.bin",
    "model.safetensors.index.json",
    "pytorch_model.bin.index.json",
)


def validate_local_model_path(model_path):
    """Return a resolved local directory or raise ``ValueError``.

    The directory must exist and contain ``config.json``. A string that is
    not an existing directory (for example a hub name) is rejected, so no
    download can be triggered.
    """
    if not isinstance(model_path, (str, os.PathLike)) or not str(model_path).strip():
        raise ValueError("model_path must be a non-empty local directory path.")
    path = Path(model_path).expanduser()
    if not path.is_dir():
        raise ValueError(
            f"model_path '{model_path}' is not an existing local directory. "
            "Hub model names are not accepted and nothing is downloaded "
            "automatically; download a model yourself (after checking the "
            "competition rules) and pass its local folder."
        )
    if not (path / "config.json").is_file():
        raise ValueError(f"model_path '{model_path}' has no config.json.")
    if not any((path / name).is_file() for name in _WEIGHT_FILES):
        raise ValueError(
            f"model_path '{model_path}' has no weight file "
            f"({', '.join(_WEIGHT_FILES)})."
        )
    return path.resolve()


# ---------------------------------------------------------------------------
# Tokenizer (pure Python)
# ---------------------------------------------------------------------------


class WordTokenizer:
    """Word tokenizer for ``scratch_tiny``; the vocabulary comes from train only.

    Token ids: 0 = ``[PAD]``, 1 = ``[UNK]``, 2 = ``[CLS]``. Each encoded
    sequence starts with ``[CLS]`` and is truncated to ``max_length``.
    """

    def __init__(self, lowercase=True, min_token_frequency=1, max_vocab_size=None):
        self.lowercase = bool(lowercase)
        self.min_token_frequency = int(min_token_frequency)
        self.max_vocab_size = max_vocab_size
        self.vocab_ = None
        self.token_to_id_ = None

    def tokenize(self, text):
        if not isinstance(text, str):
            return []
        tokens = TOKEN_PATTERN.findall(text)
        if self.lowercase:
            tokens = [token if token == "[URL]" else token.lower() for token in tokens]
        return tokens

    def fit(self, texts):
        counts = {}
        for text in texts:
            for token in self.tokenize(text):
                counts[token] = counts.get(token, 0) + 1
        items = [
            (token, count)
            for token, count in counts.items()
            if count >= self.min_token_frequency and token not in SPECIAL_TOKENS
        ]
        items.sort(key=lambda item: (-item[1], item[0]))
        if self.max_vocab_size is not None:
            items = items[: max(0, self.max_vocab_size - len(SPECIAL_TOKENS))]
        self.vocab_ = list(SPECIAL_TOKENS) + [token for token, _ in items]
        self.token_to_id_ = {token: index for index, token in enumerate(self.vocab_)}
        return self

    def _check_fitted(self):
        if self.vocab_ is None:
            raise RuntimeError("WordTokenizer must be fitted before use.")

    @property
    def vocab_size(self):
        self._check_fitted()
        return len(self.vocab_)

    @property
    def pad_id(self):
        return 0

    def encode(self, text, max_length):
        self._check_fitted()
        unk = self.token_to_id_[UNK_TOKEN]
        ids = [self.token_to_id_[CLS_TOKEN]]
        ids.extend(self.token_to_id_.get(token, unk) for token in self.tokenize(text))
        return ids[:max_length]

    def encode_batch(self, texts, max_length):
        """Return ``(input_ids, attention_mask)`` as padded lists."""
        encoded = [self.encode(text, max_length) for text in texts]
        width = max((len(item) for item in encoded), default=1)
        input_ids = [item + [self.pad_id] * (width - len(item)) for item in encoded]
        mask = [[1] * len(item) + [0] * (width - len(item)) for item in encoded]
        return input_ids, mask

    def oov_rate(self, texts):
        self._check_fitted()
        total = 0
        unknown = 0
        for text in texts:
            for token in self.tokenize(text):
                total += 1
                if token not in self.token_to_id_:
                    unknown += 1
        return 0.0 if total == 0 else unknown / total

    def to_dict(self):
        self._check_fitted()
        return {
            "lowercase": self.lowercase,
            "min_token_frequency": self.min_token_frequency,
            "max_vocab_size": self.max_vocab_size,
            "vocab": list(self.vocab_),
        }

    @classmethod
    def from_dict(cls, data):
        tokenizer = cls(
            lowercase=data["lowercase"],
            min_token_frequency=data["min_token_frequency"],
            max_vocab_size=data["max_vocab_size"],
        )
        tokenizer.vocab_ = list(data["vocab"])
        tokenizer.token_to_id_ = {token: index for index, token in enumerate(tokenizer.vocab_)}
        return tokenizer


# ---------------------------------------------------------------------------
# Resource estimate
# ---------------------------------------------------------------------------


def estimate_scratch_parameters(config, vocab_size, num_classes):
    """Exact parameter count of the ``scratch_tiny`` model (no torch needed)."""
    d = config.embedding_dim
    f = config.feedforward_dim
    token_embedding = vocab_size * d
    position_embedding = config.max_length * d
    # nn.TransformerEncoderLayer: self-attention (in_proj 3d*d + 3d, out_proj
    # d*d + d), two linear layers, two LayerNorms.
    per_layer = (3 * d * d + 3 * d) + (d * d + d) + (d * f + f) + (f * d + d) + 4 * d
    final_norm = 2 * d
    head = d * num_classes + num_classes
    return int(
        token_embedding + position_embedding + config.num_layers * per_layer
        + final_norm + head
    )


def estimate_training_memory_mb(parameter_count, config, hidden_size=None, num_layers=None):
    """Rough training memory estimate in MB (weights, gradients, Adam, activations).

    This is an approximation for a go/no-go check, not a measurement.
    """
    bytes_per_value = 4
    weights = parameter_count * bytes_per_value * _TRAINING_TENSORS_PER_PARAMETER
    hidden = hidden_size or config.embedding_dim
    layers = num_layers or config.num_layers
    # Activations: about 16 hidden-size tensors per token per layer, plus
    # attention scores (heads * length^2) per layer.
    tokens = config.batch_size * config.max_length
    activations = (
        tokens * hidden * 16 * layers
        + config.batch_size * max(config.num_heads, 1) * config.max_length**2 * layers
    ) * bytes_per_value
    if config.use_amp:
        activations //= 2
    return round((weights + activations) / 1024**2, 2)


# ---------------------------------------------------------------------------
# Model builders (torch imported lazily)
# ---------------------------------------------------------------------------


def _build_scratch_model(torch, config, vocab_size, num_classes):
    nn = torch.nn

    class TinyTextTransformer(nn.Module):
        def __init__(self):
            super().__init__()
            self.token_embedding = nn.Embedding(vocab_size, config.embedding_dim, padding_idx=0)
            self.position_embedding = nn.Embedding(config.max_length, config.embedding_dim)
            layer = nn.TransformerEncoderLayer(
                d_model=config.embedding_dim,
                nhead=config.num_heads,
                dim_feedforward=config.feedforward_dim,
                dropout=float(config.dropout),
                batch_first=True,
                norm_first=True,
            )
            self.encoder = nn.TransformerEncoder(
                layer, num_layers=config.num_layers, enable_nested_tensor=False
            )
            self.norm = nn.LayerNorm(config.embedding_dim)
            self.dropout = nn.Dropout(float(config.dropout))
            self.classifier = nn.Linear(config.embedding_dim, num_classes)

        def forward(self, input_ids, attention_mask):
            positions = torch.arange(input_ids.shape[1], device=input_ids.device)
            hidden = self.token_embedding(input_ids) + self.position_embedding(positions)[None]
            padding = attention_mask == 0
            hidden = self.encoder(hidden, src_key_padding_mask=padding)
            hidden = self.norm(hidden)
            mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
            return self.classifier(self.dropout(pooled))

    return TinyTextTransformer()


def _resolve_device(torch, requested):
    value = _validate_device_string(requested)
    if value == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    device = torch.device(value)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available.")
        index = 0 if device.index is None else device.index
        if index >= torch.cuda.device_count():
            raise ValueError(f"CUDA device is unavailable: {value}")
    return device


def _set_seed(torch, seed):
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Classifier
# ---------------------------------------------------------------------------


def _holdout_split(labels, fraction, seed):
    """Indices for an internal early-stopping holdout taken from train only."""
    from sklearn.model_selection import train_test_split

    indices = np.arange(len(labels))
    counts = pd.Series(labels).value_counts()
    holdout_size = max(1, int(round(len(labels) * fraction)))
    stratify = None
    if counts.min() >= 2 and holdout_size >= len(counts):
        stratify = labels
    fit_index, holdout_index = train_test_split(
        indices, test_size=holdout_size, random_state=seed, stratify=stratify
    )
    return np.sort(fit_index), np.sort(holdout_index), stratify is not None


class TextTransformerClassifier:
    """Transformer text classifier trained on the training split only."""

    def __init__(self, text_columns, config=None, registry=None):
        self.text_columns = _normalize_columns(text_columns)
        if config is None:
            config = TextTransformerConfig()
        if not isinstance(config, TextTransformerConfig):
            raise TypeError("config must be a TextTransformerConfig.")
        self.config = config
        self.registry = registry or TextTransformerRegistry()
        self.spec = self.registry.get(config.model_id)
        self.model_ = None
        self.tokenizer_ = None
        self.device_ = None
        self.classes_ = None
        self.class_to_index_ = None
        self.history_ = []
        self.best_epoch_ = None
        self.stopped_early_ = False
        self.fit_rows_ = None
        self.holdout_rows_ = 0
        self.fit_warnings_ = []
        self.resources_ = {}
        self.model_source_ = {}
        self.is_fitted = False
        self.released = False

    # -- building ---------------------------------------------------------

    def _build(self, torch, train_texts, num_classes):
        config = self.config
        if config.model_id == SCRATCH_MODEL_ID:
            tokenizer = WordTokenizer(
                lowercase=config.lowercase,
                min_token_frequency=config.min_token_frequency,
                max_vocab_size=config.max_vocab_size,
            ).fit(train_texts)
            if tokenizer.vocab_size <= len(SPECIAL_TOKENS):
                raise ValueError("Training texts produced an empty vocabulary.")
            parameters = estimate_scratch_parameters(config, tokenizer.vocab_size, num_classes)
            self._check_memory(torch, parameters, config.embedding_dim, config.num_layers)
            _set_seed(torch, int(config.seed))
            model = _build_scratch_model(torch, config, tokenizer.vocab_size, num_classes)
            self.model_source_ = {
                "model_id": SCRATCH_MODEL_ID,
                "model_path": None,
                "pretrained_weights": False,
                "downloads": False,
                "vocab_size": tokenizer.vocab_size,
                "vocab_fit_on": "train",
            }
            return model, tokenizer
        transformers = _import_transformers()
        path = validate_local_model_path(config.model_path)
        model_config = transformers.AutoConfig.from_pretrained(
            str(path), local_files_only=True, trust_remote_code=False
        )
        hidden = int(getattr(model_config, "hidden_size", 0) or config.embedding_dim)
        layers = int(getattr(model_config, "num_hidden_layers", 0) or config.num_layers)
        tokenizer = transformers.AutoTokenizer.from_pretrained(
            str(path), local_files_only=True, trust_remote_code=False
        )
        _set_seed(torch, int(config.seed))
        labels = [str(label) for label in self.classes_]
        model = transformers.AutoModelForSequenceClassification.from_pretrained(
            str(path),
            num_labels=num_classes,
            id2label={index: label for index, label in enumerate(labels)},
            label2id={label: index for index, label in enumerate(labels)},
            ignore_mismatched_sizes=True,
            local_files_only=True,
            trust_remote_code=False,
        )
        parameters = int(sum(p.numel() for p in model.parameters()))
        try:
            self._check_memory(torch, parameters, hidden, layers)
        except Exception:
            del model
            gc.collect()
            raise
        self.model_source_ = {
            "model_id": LOCAL_PRETRAINED_MODEL_ID,
            "model_path": str(path),
            "model_type": str(getattr(model_config, "model_type", "unknown")),
            "pretrained_weights": True,
            "downloads": False,
            "local_files_only": True,
            "trust_remote_code": False,
            "vocab_size": int(getattr(tokenizer, "vocab_size", 0) or 0),
        }
        return model, tokenizer

    def _check_memory(self, torch, parameters, hidden, layers):
        config = self.config
        estimate = estimate_training_memory_mb(parameters, config, hidden, layers)
        device = _resolve_device(torch, config.device)
        resources = {
            "device": str(device),
            "parameters": int(parameters),
            "estimated_training_memory_mb": estimate,
            "free_cuda_memory_mb": None,
            "total_cuda_memory_mb": None,
            "cuda_device_name": None,
        }
        if device.type == "cuda":
            free, total = torch.cuda.mem_get_info(device)
            resources["free_cuda_memory_mb"] = round(free / 1024**2, 1)
            resources["total_cuda_memory_mb"] = round(total / 1024**2, 1)
            resources["cuda_device_name"] = str(torch.cuda.get_device_name(device))
            limit = free / 1024**2 * float(config.max_memory_fraction)
            if estimate > limit:
                raise MemoryError(
                    f"Estimated training memory {estimate} MB exceeds "
                    f"{config.max_memory_fraction:.0%} of free CUDA memory "
                    f"({resources['free_cuda_memory_mb']} MB). Lower batch_size "
                    "or max_length, or release other models first."
                )
        self.device_ = device
        self.resources_ = resources

    def _encode(self, texts):
        config = self.config
        if config.model_id == SCRATCH_MODEL_ID:
            ids, mask = self.tokenizer_.encode_batch(texts, config.max_length)
            return {"input_ids": ids, "attention_mask": mask}
        encoded = self.tokenizer_(
            list(texts),
            truncation=True,
            max_length=config.max_length,
            padding=True,
        )
        return {key: list(value) for key, value in encoded.items()}

    def _forward(self, torch, batch_texts):
        encoded = self._encode(batch_texts)
        tensors = {
            key: torch.tensor(value, dtype=torch.long, device=self.device_)
            for key, value in encoded.items()
        }
        if self.config.model_id == SCRATCH_MODEL_ID:
            return self.model_(tensors["input_ids"], tensors["attention_mask"])
        return self.model_(**tensors).logits

    def _autocast(self, torch):
        if self.config.use_amp and self.device_.type == "cuda":
            return torch.autocast(device_type="cuda", dtype=torch.float16)
        import contextlib

        return contextlib.nullcontext()

    # -- fit ----------------------------------------------------------------

    def fit(self, train_dataframe, target_column):
        if self.released:
            raise RuntimeError("This classifier was released; create a new one.")
        if not isinstance(train_dataframe, pd.DataFrame):
            raise TypeError("train_dataframe must be a pandas DataFrame.")
        if not isinstance(target_column, str) or target_column not in train_dataframe.columns:
            raise ValueError(f"Target column '{target_column}' does not exist in train.")
        if target_column in self.text_columns:
            raise ValueError("Target column cannot also be a text column.")
        if train_dataframe.empty:
            raise ValueError("Cannot fit on an empty training DataFrame.")
        labels = train_dataframe[target_column]
        if labels.isna().any():
            raise ValueError("Training labels contain missing values.")
        if labels.nunique() < 2:
            raise ValueError("At least two classes are required in train.")
        texts = combine_text_columns(train_dataframe, self.text_columns)
        if not any(text.strip() for text in texts):
            raise ValueError("All training texts are empty.")

        torch = _import_torch()
        config = self.config
        native_labels = [_to_native(label) for label in labels]
        self.classes_ = sorted({_label_key(v): v for v in native_labels}.values(), key=_label_key)
        self.class_to_index_ = {_label_key(label): i for i, label in enumerate(self.classes_)}
        targets = np.array([self.class_to_index_[_label_key(v)] for v in native_labels])

        warnings_list = []
        fit_index = np.arange(len(texts))
        holdout_index = np.array([], dtype=int)
        if config.early_stopping_patience is not None:
            if len(texts) < 10:
                warnings_list.append(
                    "Early stopping disabled: fewer than 10 training rows for a holdout."
                )
            else:
                fit_index, holdout_index, stratified = _holdout_split(
                    targets, float(config.early_stopping_fraction), int(config.seed)
                )
                if not stratified:
                    warnings_list.append(
                        "Early-stopping holdout is not stratified (a class has "
                        "fewer than 2 training rows)."
                    )
        fit_texts = [texts[i] for i in fit_index]
        fit_targets = targets[fit_index]
        holdout_texts = [texts[i] for i in holdout_index]
        holdout_targets = targets[holdout_index]
        missing = sorted(set(range(len(self.classes_))) - set(fit_targets.tolist()))
        if missing:
            warnings_list.append(
                "Classes missing from the fitting rows after the holdout: "
                f"{[str(self.classes_[i]) for i in missing]}"
            )

        model, tokenizer = self._build(torch, fit_texts, len(self.classes_))
        self.tokenizer_ = tokenizer
        self.model_ = model.to(self.device_)
        if config.model_id == SCRATCH_MODEL_ID:
            oov = tokenizer.oov_rate(holdout_texts) if holdout_texts else None
            self.model_source_["holdout_oov_rate"] = oov

        weight = None
        if config.class_weight == "balanced":
            counts = np.bincount(fit_targets, minlength=len(self.classes_)).astype(float)
            counts[counts == 0] = 1.0
            weight = torch.tensor(
                len(fit_targets) / (len(self.classes_) * counts),
                dtype=torch.float32,
                device=self.device_,
            )
        loss_fn = torch.nn.CrossEntropyLoss(weight=weight)
        optimizer = torch.optim.AdamW(
            self.model_.parameters(),
            lr=float(config.learning_rate),
            weight_decay=float(config.weight_decay),
        )
        use_scaler = config.use_amp and self.device_.type == "cuda"
        scaler = torch.amp.GradScaler("cuda") if use_scaler else None
        if config.use_amp and not use_scaler:
            warnings_list.append("use_amp ignored: mixed precision is only used on CUDA.")
        if self.device_.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device_)

        generator = np.random.default_rng(int(config.seed))
        history = []
        best_score = None
        best_state = None
        best_epoch = None
        epochs_without_improvement = 0
        stopped_early = False
        start = time.perf_counter()
        for epoch in range(1, config.epochs + 1):
            self.model_.train()
            order = generator.permutation(len(fit_texts))
            total_loss = 0.0
            seen = 0
            for begin in range(0, len(order), config.batch_size):
                batch = order[begin: begin + config.batch_size]
                batch_texts = [fit_texts[i] for i in batch]
                batch_targets = torch.tensor(
                    fit_targets[batch], dtype=torch.long, device=self.device_
                )
                optimizer.zero_grad(set_to_none=True)
                with self._autocast(torch):
                    logits = self._forward(torch, batch_texts)
                    loss = loss_fn(logits.float(), batch_targets)
                if not torch.isfinite(loss):
                    raise FloatingPointError(
                        f"Non-finite training loss at epoch {epoch}; lower learning_rate."
                    )
                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                else:
                    loss.backward()
                if config.gradient_clip_norm is not None:
                    torch.nn.utils.clip_grad_norm_(
                        self.model_.parameters(), float(config.gradient_clip_norm)
                    )
                if scaler is not None:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                total_loss += float(loss.detach()) * len(batch)
                seen += len(batch)
            entry = {"epoch": epoch, "train_loss": total_loss / max(seen, 1)}
            if len(holdout_texts):
                probabilities = self._predict_proba_texts(torch, holdout_texts)
                predicted = probabilities.argmax(axis=1)
                holdout_eval = evaluate_text_predictions(
                    holdout_targets.tolist(),
                    predicted.tolist(),
                    metrics=[config.early_stopping_metric],
                    labels=list(range(len(self.classes_))),
                )
                score = holdout_eval["metrics"][config.early_stopping_metric]
                entry[f"holdout_{config.early_stopping_metric}"] = score
                if best_score is None or score > best_score + 1e-12:
                    best_score = score
                    best_epoch = epoch
                    best_state = {
                        key: value.detach().to("cpu").clone()
                        for key, value in self.model_.state_dict().items()
                    }
                    epochs_without_improvement = 0
                else:
                    epochs_without_improvement += 1
            history.append(entry)
            if (
                len(holdout_texts)
                and config.early_stopping_patience is not None
                and epochs_without_improvement >= config.early_stopping_patience
            ):
                stopped_early = epoch < config.epochs
                break

        if best_state is not None:
            self.model_.load_state_dict(best_state)
            del best_state
        else:
            best_epoch = len(history)
        self.resources_["training_seconds"] = round(time.perf_counter() - start, 3)
        if self.device_.type == "cuda":
            self.resources_["peak_cuda_memory_mb"] = round(
                torch.cuda.max_memory_allocated(self.device_) / 1024**2, 1
            )
        else:
            self.resources_["peak_cuda_memory_mb"] = None
        self.model_.eval()
        self.history_ = _json_safe(history)
        self.best_epoch_ = best_epoch
        self.stopped_early_ = bool(stopped_early)
        self.fit_rows_ = int(len(fit_texts))
        self.holdout_rows_ = int(len(holdout_texts))
        self.fit_warnings_ = warnings_list
        self.is_fitted = True
        return self

    # -- inference ------------------------------------------------------------

    def _check_fitted(self):
        if self.released:
            raise RuntimeError("This classifier was released; its model is no longer loaded.")
        if not self.is_fitted:
            raise RuntimeError("TextTransformerClassifier must be fitted before use.")

    def _predict_proba_texts(self, torch, texts):
        was_training = self.model_.training
        self.model_.eval()
        outputs = []
        size = self.config.resolved_eval_batch_size
        with torch.inference_mode():
            for begin in range(0, len(texts), size):
                with self._autocast(torch):
                    logits = self._forward(torch, texts[begin: begin + size])
                outputs.append(torch.softmax(logits.float(), dim=-1).to("cpu").numpy())
        if was_training:
            self.model_.train()
        if not outputs:
            return np.zeros((0, len(self.classes_)), dtype=np.float32)
        return np.concatenate(outputs, axis=0)

    def predict_proba(self, dataframe):
        """Class probabilities (columns follow ``classes_``) from text columns only."""
        self._check_fitted()
        torch = _import_torch()
        texts = combine_text_columns(dataframe, self.text_columns)
        return self._predict_proba_texts(torch, texts)

    def predict(self, dataframe):
        """Predict labels using only the text columns of ``dataframe``."""
        probabilities = self.predict_proba(dataframe)
        if len(probabilities) == 0:
            return np.array([], dtype=object)
        indices = probabilities.argmax(axis=1)
        return np.array([self.classes_[i] for i in indices], dtype=object)

    # -- lifecycle ------------------------------------------------------------

    def release(self):
        """Free the model from GPU/CPU memory. The classifier cannot predict after this."""
        if self.model_ is not None:
            try:
                torch = _import_torch()
                self.model_.to("cpu")
            except Exception:
                torch = None
            self.model_ = None
            gc.collect()
            if torch is not None and torch.cuda.is_available():
                torch.cuda.empty_cache()
        self.released = True

    def get_state(self):
        if not self.is_fitted:
            raise RuntimeError("TextTransformerClassifier must be fitted before use.")
        return _json_safe(
            {
                "text_columns": list(self.text_columns),
                "config": self.config.to_dict(),
                "classes": list(self.classes_),
                "fit_rows": self.fit_rows_,
                "holdout_rows": self.holdout_rows_,
                "fit_split": "train",
                "holdout_source": "train" if self.holdout_rows_ else None,
                "model_source": dict(self.model_source_),
                "resources": dict(self.resources_),
                "history": list(self.history_),
                "best_epoch": self.best_epoch_,
                "stopped_early": self.stopped_early_,
                "fit_warnings": list(self.fit_warnings_),
            }
        )

    def save(self, output_dir):
        """Save weights and metadata to a new directory. Never overwrites."""
        self._check_fitted()
        torch = _import_torch()
        output_dir = Path(output_dir)
        if output_dir.exists() and any(output_dir.iterdir()):
            raise FileExistsError(f"Refusing to overwrite non-empty directory: {output_dir}")
        output_dir.mkdir(parents=True, exist_ok=True)
        files = {"state": str(output_dir / "transformer_state.json")}
        if self.config.model_id == SCRATCH_MODEL_ID:
            weights = output_dir / "model_state_dict.pt"
            torch.save(
                {k: v.detach().to("cpu") for k, v in self.model_.state_dict().items()},
                weights,
            )
            tokenizer_path = output_dir / "tokenizer.json"
            tokenizer_path.write_text(
                json.dumps(self.tokenizer_.to_dict(), ensure_ascii=False), encoding="utf-8"
            )
            files["weights"] = str(weights)
            files["tokenizer"] = str(tokenizer_path)
        else:
            model_dir = output_dir / "model"
            self.model_.save_pretrained(str(model_dir))
            self.tokenizer_.save_pretrained(str(model_dir))
            files["model_dir"] = str(model_dir)
        Path(files["state"]).write_text(
            json.dumps(self.get_state(), indent=2, ensure_ascii=False), encoding="utf-8"
        )
        return files


# ---------------------------------------------------------------------------
# End-to-end run
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TextTransformerResult:
    classifier: TextTransformerClassifier
    valid_predictions: pd.DataFrame
    test_predictions: pd.DataFrame | None
    report: dict = field(default_factory=dict)


def run_text_transformer(
    prepared=None,
    config=None,
    metrics=DEFAULT_METRICS,
    train=None,
    valid=None,
    test=None,
    text_columns=None,
    target_column=None,
    id_column=None,
):
    """Fit on train, evaluate on valid, and predict test without labels.

    Same inputs and metrics as ``run_text_baseline`` (Phase 6.5). The
    validation split is used for evaluation only; early stopping uses a
    holdout taken from the training split.
    """
    if config is None:
        config = TextTransformerConfig()
    if not isinstance(config, TextTransformerConfig):
        raise TypeError("config must be a TextTransformerConfig.")
    if isinstance(metrics, str):
        metrics = [metrics]
    metrics = list(metrics)
    unknown = [name for name in metrics if name not in SUPPORTED_METRICS]
    if unknown or not metrics:
        raise ValueError(f"metrics must be a non-empty subset of {SUPPORTED_METRICS}.")
    train, valid, test, text_columns, target_column = _resolve_inputs(
        prepared, train, valid, test, text_columns, target_column
    )
    if id_column is not None:
        for name, frame in (("train", train), ("valid", valid), ("test", test)):
            if frame is not None and id_column not in frame.columns:
                raise ValueError(f"id_column '{id_column}' does not exist in {name}.")
        if id_column in text_columns or id_column == target_column:
            raise ValueError("id_column must differ from text and target columns.")
    if valid.empty:
        raise ValueError("Validation DataFrame is empty.")
    if valid[target_column].isna().any():
        raise ValueError("Validation labels contain missing values.")

    classifier = TextTransformerClassifier(text_columns, config)
    classifier.fit(train, target_column)

    report_warnings = list(classifier.fit_warnings_)
    train_counts = train[target_column].value_counts()
    small = sorted(
        str(label) for label, count in train_counts.items()
        if count < MIN_ROWS_PER_CLASS_WARNING
    )
    if small:
        report_warnings.append(
            f"Classes with fewer than {MIN_ROWS_PER_CLASS_WARNING} training rows: {small}"
        )
    if len(train) < 200:
        report_warnings.append(
            "Fewer than 200 training rows; transformer results are likely unstable. "
            "Compare against the Phase 6.5 baseline before trusting them."
        )
    train_keys = {_label_key(label) for label in classifier.classes_}
    unseen = sorted(
        {str(label) for label in valid[target_column]
         if _label_key(_to_native(label)) not in train_keys}
    )
    if unseen:
        report_warnings.append(
            f"Validation labels not present in train (never predicted): {unseen}"
        )

    valid_pred = classifier.predict(valid)
    labels = _ordered_labels(classifier.classes_, valid[target_column], valid_pred)
    evaluation = evaluate_text_predictions(
        valid[target_column], valid_pred, metrics=metrics, labels=labels
    )
    valid_predictions = _prediction_frame(valid, valid_pred, id_column)
    valid_predictions.insert(
        len(valid_predictions.columns) - 1,
        target_column,
        [_to_native(value) for value in valid[target_column]],
    )
    valid_predictions["correct"] = (
        valid_predictions[target_column].astype(str)
        == valid_predictions[PREDICTION_COLUMN].astype(str)
    )

    test_predictions = None
    test_report = None
    if test is not None:
        dropped = []
        test_input = test
        if target_column in test_input.columns:
            test_input = test_input.drop(columns=[target_column])
            dropped.append(target_column)
            report_warnings.append("Test data had a target column; it was dropped and not used.")
        empty_texts = sum(1 for text in combine_text_columns(test_input, text_columns) if not text)
        test_pred = classifier.predict(test_input)
        test_predictions = _prediction_frame(test_input, test_pred, id_column)
        test_report = {
            "rows": int(len(test_input)),
            "labels_used": False,
            "dropped_columns": dropped,
            "empty_text_rows": int(empty_texts),
            "prediction_distribution": _distribution(test_predictions[PREDICTION_COLUMN]),
        }

    primary = metrics[0]
    state = classifier.get_state()
    report = {
        "phase": PHASE,
        "task": "text_classification_transformer",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seed": int(config.seed),
        "config": config.to_dict(),
        "text_columns": list(text_columns),
        "target_column": target_column,
        "id_column": id_column,
        "classes": list(classifier.classes_),
        "rows": {
            "train": int(len(train)),
            "valid": int(len(valid)),
            "test": None if test is None else int(len(test)),
        },
        "label_distribution": {
            "train": _distribution(train[target_column]),
            "valid": _distribution(valid[target_column]),
        },
        "model_source": state["model_source"],
        "resources": state["resources"],
        "training": {
            "history": state["history"],
            "best_epoch": state["best_epoch"],
            "epochs_completed": len(state["history"]),
            "stopped_early": state["stopped_early"],
            "fit_rows": state["fit_rows"],
            "holdout_rows": state["holdout_rows"],
        },
        "model_state": state,
        "validation": evaluation,
        "primary_metric": {"name": primary, "value": evaluation["metrics"][primary]},
        "test": test_report,
        "leakage_guards": {
            "fit_on": "train",
            "tokenizer_vocab_fit_on": (
                "train" if config.model_id == SCRATCH_MODEL_ID else "pretrained (local files)"
            ),
            "early_stopping_on": "holdout from train" if state["holdout_rows"] else None,
            "valid_used_for": "evaluation only",
            "test_labels_used": False,
        },
        "preprocessing": None,
        "warnings": report_warnings,
        "disclaimer": DISCLAIMER,
    }
    if prepared is not None:
        report["preprocessing"] = {
            "seed": prepared.report.get("seed"),
            "source_path": prepared.report.get("source_path"),
            "split": prepared.report.get("split"),
            "cleaning_config": prepared.report.get("cleaning_config"),
        }
    return TextTransformerResult(
        classifier=classifier,
        valid_predictions=valid_predictions,
        test_predictions=test_predictions,
        report=_json_safe(report),
    )


def run_text_transformers(
    prepared=None,
    configs=None,
    metrics=DEFAULT_METRICS,
    primary_metric=None,
    keep_models=False,
    **kwargs,
):
    """Run configurations one after another and rank them on validation.

    Only one model is in memory at a time: unless ``keep_models`` is true,
    each classifier is released before the next configuration is built
    (its report and predictions are kept). Returns ``(results, comparison)``.
    """
    if configs is None:
        configs = [TextTransformerConfig()]
    configs = list(configs)
    if not configs:
        raise ValueError("At least one configuration is required.")
    if isinstance(metrics, str):
        metrics = [metrics]
    metrics = list(metrics)
    if primary_metric is None:
        primary_metric = metrics[0] if metrics else None
    if primary_metric not in metrics:
        raise ValueError("primary_metric must be one of the selected metrics.")
    results = []
    for config in configs:
        result = run_text_transformer(prepared=prepared, config=config, metrics=metrics, **kwargs)
        if not keep_models:
            result.classifier.release()
        results.append(result)
    ranking = sorted(
        range(len(results)),
        key=lambda i: (-results[i].report["validation"]["metrics"][primary_metric], i),
    )
    comparison = _json_safe(
        {
            "phase": PHASE,
            "primary_metric": primary_metric,
            "ranking": [
                {
                    "rank": rank + 1,
                    "index": index,
                    "model_id": results[index].report["config"]["model_id"],
                    "config": results[index].report["config"],
                    "metrics": results[index].report["validation"]["metrics"],
                }
                for rank, index in enumerate(ranking)
            ],
            "best_index": ranking[0],
            "selection_split": "valid",
            "models_released": not keep_models,
            "disclaimer": DISCLAIMER,
        }
    )
    return results, comparison


def compare_with_baseline(baseline_report, transformer_report, metrics=None):
    """Compare a Phase 6.5 baseline report with a Phase 6.6 report.

    Both must come from the same validation split; mismatches in row counts,
    classes, target or text columns are reported as warnings and
    ``comparable`` is set to false.
    """
    for name, report in (("baseline_report", baseline_report), ("transformer_report", transformer_report)):
        if not isinstance(report, dict) or "validation" not in report:
            raise ValueError(f"{name} must be a report dict with a 'validation' section.")
    base_metrics = baseline_report["validation"]["metrics"]
    trans_metrics = transformer_report["validation"]["metrics"]
    if metrics is None:
        metrics = [name for name in base_metrics if name in trans_metrics]
    elif isinstance(metrics, str):
        metrics = [metrics]
    metrics = list(metrics)
    if not metrics:
        raise ValueError("The reports share no metric.")
    missing = [m for m in metrics if m not in base_metrics or m not in trans_metrics]
    if missing:
        raise ValueError(f"Metrics missing from a report: {missing}")
    warnings_list = []
    checks = (
        ("valid rows", baseline_report.get("rows", {}).get("valid"), transformer_report.get("rows", {}).get("valid")),
        ("target column", baseline_report.get("target_column"), transformer_report.get("target_column")),
        ("text columns", baseline_report.get("text_columns"), transformer_report.get("text_columns")),
        ("valid label distribution",
         baseline_report.get("label_distribution", {}).get("valid"),
         transformer_report.get("label_distribution", {}).get("valid")),
    )
    for label, left, right in checks:
        if left != right:
            warnings_list.append(f"Different {label}: baseline={left!r}, transformer={right!r}")
    base_pre = (baseline_report.get("preprocessing") or {}).get("seed")
    trans_pre = (transformer_report.get("preprocessing") or {}).get("seed")
    if base_pre != trans_pre:
        warnings_list.append(
            f"Different preprocessing seed: baseline={base_pre!r}, transformer={trans_pre!r}"
        )
    rows = []
    for name in metrics:
        base_value = float(base_metrics[name])
        trans_value = float(trans_metrics[name])
        rows.append(
            {
                "metric": name,
                "baseline": base_value,
                "transformer": trans_value,
                "difference": trans_value - base_value,
                "better": (
                    "transformer" if trans_value > base_value
                    else "baseline" if base_value > trans_value else "tie"
                ),
            }
        )
    return _json_safe(
        {
            "phase": PHASE,
            "baseline_phase": baseline_report.get("phase"),
            "transformer_phase": transformer_report.get("phase"),
            "baseline_model": (baseline_report.get("config") or {}).get("model"),
            "transformer_model": (transformer_report.get("config") or {}).get("model_id"),
            "comparable": not warnings_list,
            "metrics": rows,
            "warnings": warnings_list,
            "note": (
                "A single validation split; small differences can be noise. "
                + DISCLAIMER
            ),
        }
    )


def save_text_transformer_artifacts(result, output_dir, save_model=False):
    """Write the JSON report, prediction CSVs and optionally the model.

    Existing files are never overwritten.
    """
    if not isinstance(result, TextTransformerResult):
        raise TypeError("result must be a TextTransformerResult.")
    output_dir = Path(output_dir)
    targets = {
        "report": output_dir / "transformer_report.json",
        "valid_predictions": output_dir / "valid_predictions.csv",
    }
    if result.test_predictions is not None:
        targets["test_predictions"] = output_dir / "test_predictions.csv"
    model_dir = output_dir / "model"
    existing = [str(path) for path in targets.values() if path.exists()]
    if save_model and model_dir.exists():
        existing.append(str(model_dir))
    if existing:
        raise FileExistsError(f"Refusing to overwrite existing artifacts: {existing}")
    if save_model:
        result.classifier._check_fitted()
    output_dir.mkdir(parents=True, exist_ok=True)
    targets["report"].write_text(
        json.dumps(result.report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    result.valid_predictions.to_csv(targets["valid_predictions"], encoding="utf-8")
    if result.test_predictions is not None:
        result.test_predictions.to_csv(targets["test_predictions"], encoding="utf-8")
    paths = {name: str(path) for name, path in targets.items()}
    if save_model:
        paths["model"] = result.classifier.save(model_dir)
    return paths


def load_scratch_classifier(model_dir, device="cpu"):
    """Load a ``scratch_tiny`` model saved by ``TextTransformerClassifier.save``."""
    torch = _import_torch()
    model_dir = Path(model_dir)
    state = json.loads((model_dir / "transformer_state.json").read_text(encoding="utf-8"))
    config_data = dict(state["config"])
    if config_data.get("model_id") != SCRATCH_MODEL_ID:
        raise ValueError("Only scratch_tiny checkpoints can be loaded with this helper.")
    config_data["device"] = device
    config = TextTransformerConfig(**config_data)
    classifier = TextTransformerClassifier(state["text_columns"], config)
    tokenizer = WordTokenizer.from_dict(
        json.loads((model_dir / "tokenizer.json").read_text(encoding="utf-8"))
    )
    classes = list(state["classes"])
    model = _build_scratch_model(torch, config, tokenizer.vocab_size, len(classes))
    weights = torch.load(model_dir / "model_state_dict.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(weights)
    classifier.device_ = _resolve_device(torch, device)
    classifier.model_ = model.to(classifier.device_).eval()
    classifier.tokenizer_ = tokenizer
    classifier.classes_ = classes
    classifier.class_to_index_ = {_label_key(label): i for i, label in enumerate(classes)}
    classifier.model_source_ = dict(state.get("model_source") or {})
    classifier.resources_ = dict(state.get("resources") or {})
    classifier.history_ = list(state.get("history") or [])
    classifier.best_epoch_ = state.get("best_epoch")
    classifier.stopped_early_ = bool(state.get("stopped_early"))
    classifier.fit_rows_ = state.get("fit_rows")
    classifier.holdout_rows_ = int(state.get("holdout_rows") or 0)
    classifier.fit_warnings_ = list(state.get("fit_warnings") or [])
    classifier.is_fitted = True
    return classifier
