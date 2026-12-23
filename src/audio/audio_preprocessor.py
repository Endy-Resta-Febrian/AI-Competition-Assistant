"""Phase 7.2 - Leakage-safe audio preprocessing on top of ``AudioDataset``.

Main pieces:

* Signal helpers (pure NumPy, SciPy for polyphase resampling):
  ``decode_audio``, ``to_mono``, ``resample_audio``, ``trim_silence``,
  ``normalize_amplitude``, ``fix_length``, ``chunk_signal``, and
  ``write_wav``.
* ``AudioPreprocessingConfig``: validated, JSON-serializable settings.
* ``AudioPreprocessor``: fit/transform pipeline. ``fit`` only receives the
  TRAINING records and never reads labels. It learns the target sample
  rate (``"auto"``: most common train rate), the fixed duration
  (``"auto"``: percentile of trimmed train durations), and the RMS target
  level (``"auto"``: median trimmed train RMS). ``transform`` applies the
  same frozen state to train, valid, and test.
* ``split_audio_train_valid``: reproducible split with a recorded seed,
  stratified by label when possible and grouped by SHA-256 so identical
  files never end up on both sides.
* ``prepare_audio_dataset``: end-to-end helper. It profiles the dataset
  (Phase 7.1), COPIES problem files into a quarantine folder (never
  deletes), splits, fits on train only, writes processed WAV files into a
  separate output folder, ignores test labels, writes manifests, the
  fitted state, and a JSONL audit log, and verifies that the original
  files were not modified.
* ``AudioPreprocessingAuditLog``: every change is recorded.

Decoding: WAV (PCM 8/16/24/32-bit and IEEE float) is decoded with the
standard library and NumPy. FLAC, MP3, and OGG need an optional backend
(``soundfile``, ``torchaudio``, or ``librosa``), imported lazily. When none
is installed the file is quarantined with reason ``dependency_missing``
and a clear install hint. No new required dependency.

CLI::

    python -m src.audio.audio_preprocessor DATA_DIR_OR_MANIFEST --output OUT
"""

import argparse
import csv
import json
import math
import re
import shutil
import struct
import sys
import warnings
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from src.audio.audio_inspector import (
    STATUS_OK,
    _decode_pcm,
    _try_import,
    parse_wav_header,
)
from src.audio.audio_loader import AudioDataset, load_audio_dataset
from src.audio.audio_profiler import AudioProfiler


TRAIN = "train"
VALID = "valid"
TEST = "test"
SPLIT_ALIASES = {
    "train": TRAIN, "training": TRAIN,
    "val": VALID, "valid": VALID, "validation": VALID, "dev": VALID,
    "test": TEST, "testing": TEST,
}

MONO_POLICIES = ("mean", "first", "keep")
NORMALIZATION_MODES = ("none", "peak", "rms")
LENGTH_MODES = ("none", "fixed", "chunk")
CROP_POSITIONS = ("start", "center", "end")
PAD_POSITIONS = ("end", "center")
RESAMPLE_METHODS = ("polyphase", "linear")
OUTPUT_FORMATS = ("pcm16", "float32")

# Profile quarantine reasons applied before preprocessing by default.
DEFAULT_QUARANTINE_REASONS = (
    "missing",
    "empty",
    "corrupt",
    "unsupported_format",
    "too_short",
    "silent",
    "truncated_data",
    "cross_label_duplicate",
)

_DEPENDENCY_HINT = (
    "requires an optional audio backend (soundfile, torchaudio, or "
    "librosa). Install one inside .venv, for example: "
    ".\\.venv\\Scripts\\python.exe -m pip install soundfile"
)


class AudioDecodeError(ValueError):
    """The file could not be decoded."""


class AudioDependencyError(ImportError):
    """An optional backend is required but not installed."""


def _json_safe(value):
    if value is None or isinstance(value, (str, bool)):
        return value
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        value = float(value)
        if math.isnan(value) or math.isinf(value):
            return None
        return value
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    return str(value)


def _to_dbfs(value):
    if value is None or value <= 0:
        return None
    return float(20.0 * math.log10(value))


def _from_dbfs(value):
    return float(10.0 ** (value / 20.0))


# ---------------------------------------------------------------------------
# Decoding
# ---------------------------------------------------------------------------


def _as_2d(samples):
    samples = np.asarray(samples, dtype=np.float64)
    if samples.ndim == 1:
        samples = samples[:, None]
    if samples.ndim != 2:
        raise ValueError("samples must be 1-D or 2-D (frames, channels).")
    return samples


def _decode_wav(path):
    header = parse_wav_header(path)
    if header["codec"] not in ("pcm", "float"):
        raise AudioDecodeError(f"Unsupported WAV codec '{header['codec']}'.")
    block_align = header["block_align"]
    channels = header["channels"]
    with Path(path).open("rb") as handle:
        handle.seek(header["data_offset"])
        raw = handle.read(header["available_data_size"])
    raw = raw[: len(raw) - (len(raw) % block_align)]
    samples = _decode_pcm(
        raw, header["codec"], header["bits_per_sample"], channels
    )
    if samples is None:
        raise AudioDecodeError(
            f"Unsupported WAV bit depth {header['bits_per_sample']}."
        )
    usable = samples.size - (samples.size % channels)
    samples = samples[:usable].reshape(-1, channels)
    return samples, int(header["sample_rate"])


def _decode_with_backend(path):
    errors = []
    attempted = []
    soundfile = _try_import("soundfile")
    if soundfile is not None:
        attempted.append("soundfile")
        try:
            data, rate = soundfile.read(
                str(path), dtype="float64", always_2d=True
            )
            return np.asarray(data, dtype=np.float64), int(rate), "soundfile"
        except Exception as exc:  # noqa: BLE001
            errors.append(f"soundfile: {exc}")
    torchaudio = _try_import("torchaudio")
    if torchaudio is not None and hasattr(torchaudio, "load"):
        attempted.append("torchaudio")
        try:
            tensor, rate = torchaudio.load(str(path))
            data = tensor.detach().cpu().numpy().astype(np.float64).T
            return data, int(rate), "torchaudio"
        except Exception as exc:  # noqa: BLE001
            errors.append(f"torchaudio: {exc}")
    librosa = _try_import("librosa")
    if librosa is not None:
        attempted.append("librosa")
        try:
            data, rate = librosa.load(str(path), sr=None, mono=False)
            data = np.asarray(data, dtype=np.float64)
            data = data.T if data.ndim == 2 else data[:, None]
            return data, int(rate), "librosa"
        except Exception as exc:  # noqa: BLE001
            errors.append(f"librosa: {exc}")
    if not attempted:
        raise AudioDependencyError(
            f"Decoding '{Path(path).suffix.lower()}' audio {_DEPENDENCY_HINT}."
        )
    raise AudioDecodeError("; ".join(errors))


def decode_audio(path):
    """Decode a file to float64 samples shaped ``(frames, channels)``.

    Returns ``(samples, sample_rate, backend)``. The file is only read.
    Raises ``AudioDependencyError`` when an optional backend is needed but
    missing, and ``AudioDecodeError`` for unreadable content.
    """
    path = Path(path)
    if not path.is_file():
        raise AudioDecodeError(f"File does not exist: {path}")
    with path.open("rb") as handle:
        head = handle.read(12)
    if len(head) >= 12 and head[:4] == b"RIFF" and head[8:12] == b"WAVE":
        try:
            samples, rate = _decode_wav(path)
        except (struct.error, OSError, ValueError) as exc:
            if isinstance(exc, AudioDecodeError):
                raise
            raise AudioDecodeError(f"{type(exc).__name__}: {exc}") from exc
        backend = "builtin_wav"
    else:
        samples, rate, backend = _decode_with_backend(path)
    samples = _as_2d(samples)
    if samples.shape[0] == 0:
        raise AudioDecodeError("Audio contains no frames.")
    if not np.all(np.isfinite(samples)):
        raise AudioDecodeError("Audio contains NaN or infinite samples.")
    return samples, rate, backend


# ---------------------------------------------------------------------------
# Signal operations (all return new arrays; inputs are never modified)
# ---------------------------------------------------------------------------


def to_mono(samples, policy="mean"):
    """Down-mix ``(frames, channels)`` to ``(frames, 1)``."""
    if policy not in MONO_POLICIES:
        raise ValueError(f"policy must be one of {MONO_POLICIES}.")
    samples = _as_2d(samples)
    if policy == "keep" or samples.shape[1] == 1:
        return samples.copy()
    if policy == "first":
        return samples[:, :1].copy()
    return samples.mean(axis=1, keepdims=True)


def resample_audio(samples, orig_rate, target_rate, method="polyphase"):
    """Resample along the frame axis.

    ``polyphase`` uses ``scipy.signal.resample_poly`` (anti-aliased);
    ``linear`` uses NumPy interpolation (no SciPy, lower quality).
    """
    if method not in RESAMPLE_METHODS:
        raise ValueError(f"method must be one of {RESAMPLE_METHODS}.")
    orig_rate = int(orig_rate)
    target_rate = int(target_rate)
    if orig_rate <= 0 or target_rate <= 0:
        raise ValueError("Sample rates must be positive.")
    samples = _as_2d(samples)
    if orig_rate == target_rate:
        return samples.copy()
    frames = samples.shape[0]
    out_frames = max(1, int(round(frames * target_rate / orig_rate)))
    if method == "linear":
        old_t = np.arange(frames) / orig_rate
        new_t = np.arange(out_frames) / target_rate
        return np.stack(
            [np.interp(new_t, old_t, samples[:, c])
             for c in range(samples.shape[1])],
            axis=1,
        )
    try:
        from scipy.signal import resample_poly
    except ImportError as exc:  # pragma: no cover - scipy is a dependency
        raise AudioDependencyError(
            "Polyphase resampling needs scipy. Install it in .venv or use "
            "resample_method='linear'."
        ) from exc
    divisor = math.gcd(orig_rate, target_rate)
    up = target_rate // divisor
    down = orig_rate // divisor
    result = resample_poly(samples, up, down, axis=0)
    if result.shape[0] > out_frames:
        result = result[:out_frames]
    elif result.shape[0] < out_frames:
        pad = np.zeros((out_frames - result.shape[0], samples.shape[1]))
        result = np.concatenate([result, pad], axis=0)
    return np.asarray(result, dtype=np.float64)


def trim_silence(samples, sample_rate, threshold_dbfs=-50.0, frame_ms=20.0,
                 keep_ms=10.0):
    """Remove leading/trailing frames whose RMS is below the threshold.

    Returns ``(trimmed, start_frame, end_frame)``. When everything is
    below the threshold an empty array is returned (start == end == 0).
    """
    samples = _as_2d(samples)
    if threshold_dbfs >= 0:
        raise ValueError("threshold_dbfs must be negative.")
    frames = samples.shape[0]
    window = max(1, int(round(sample_rate * frame_ms / 1000.0)))
    keep = max(0, int(round(sample_rate * keep_ms / 1000.0)))
    energy = np.square(samples).mean(axis=1)
    n_windows = int(math.ceil(frames / window))
    padded = np.zeros(n_windows * window)
    padded[:frames] = energy
    rms = np.sqrt(padded.reshape(n_windows, window).mean(axis=1))
    loud = np.nonzero(rms > _from_dbfs(threshold_dbfs))[0]
    if loud.size == 0:
        return samples[:0].copy(), 0, 0
    start = max(0, int(loud[0]) * window - keep)
    end = min(frames, (int(loud[-1]) + 1) * window + keep)
    return samples[start:end].copy(), start, end


def signal_levels(samples):
    samples = _as_2d(samples)
    if samples.size == 0:
        return {"peak": 0.0, "rms": 0.0, "peak_dbfs": None, "rms_dbfs": None}
    peak = float(np.max(np.abs(samples)))
    rms = float(np.sqrt(np.mean(np.square(samples))))
    return {
        "peak": peak,
        "rms": rms,
        "peak_dbfs": _to_dbfs(peak),
        "rms_dbfs": _to_dbfs(rms),
    }


def normalize_amplitude(samples, mode="peak", target_dbfs=-1.0,
                        max_gain_db=30.0):
    """Scale to a peak or RMS target. Returns ``(scaled, info)``.

    Gain is capped at ``max_gain_db`` (so near-silent noise is not blown
    up) and the result is peak-limited to 1.0 to avoid clipping.
    """
    if mode not in NORMALIZATION_MODES:
        raise ValueError(f"mode must be one of {NORMALIZATION_MODES}.")
    samples = _as_2d(samples)
    levels = signal_levels(samples)
    info = {"mode": mode, "gain_db": 0.0, "gain_capped": False,
            "peak_limited": False}
    if mode == "none" or levels["peak"] == 0.0:
        return samples.copy(), info
    reference = levels["peak"] if mode == "peak" else levels["rms"]
    gain = _from_dbfs(target_dbfs) / reference
    if max_gain_db is not None and gain > _from_dbfs(max_gain_db):
        gain = _from_dbfs(max_gain_db)
        info["gain_capped"] = True
    scaled = samples * gain
    peak = float(np.max(np.abs(scaled)))
    if peak > 1.0:
        scaled = scaled / peak
        gain = gain / peak
        info["peak_limited"] = True
    info["gain_db"] = float(20.0 * math.log10(gain))
    return scaled, info


def fix_length(samples, target_frames, crop="center", pad="end"):
    """Crop or zero-pad to exactly ``target_frames``.

    Returns ``(fixed, action)`` where action is ``unchanged``, ``cropped``,
    or ``padded``.
    """
    if crop not in CROP_POSITIONS:
        raise ValueError(f"crop must be one of {CROP_POSITIONS}.")
    if pad not in PAD_POSITIONS:
        raise ValueError(f"pad must be one of {PAD_POSITIONS}.")
    target_frames = int(target_frames)
    if target_frames < 1:
        raise ValueError("target_frames must be >= 1.")
    samples = _as_2d(samples)
    frames = samples.shape[0]
    if frames == target_frames:
        return samples.copy(), "unchanged"
    if frames > target_frames:
        excess = frames - target_frames
        start = {"start": 0, "center": excess // 2, "end": excess}[crop]
        return samples[start:start + target_frames].copy(), "cropped"
    missing = target_frames - frames
    before = missing // 2 if pad == "center" else 0
    after = missing - before
    fixed = np.pad(samples, ((before, after), (0, 0)))
    return fixed, "padded"


def chunk_signal(samples, chunk_frames, hop_frames=None,
                 min_last_fraction=0.5):
    """Split into fixed-size chunks (the last chunk is zero-padded).

    A trailing chunk shorter than ``min_last_fraction`` of a chunk is
    dropped, except when the whole signal is shorter than one chunk (it is
    then padded so every file yields at least one chunk).
    """
    chunk_frames = int(chunk_frames)
    if chunk_frames < 1:
        raise ValueError("chunk_frames must be >= 1.")
    hop_frames = chunk_frames if hop_frames is None else int(hop_frames)
    if hop_frames < 1:
        raise ValueError("hop_frames must be >= 1.")
    if not 0 <= min_last_fraction <= 1:
        raise ValueError("min_last_fraction must be between 0 and 1.")
    samples = _as_2d(samples)
    frames = samples.shape[0]
    if frames <= chunk_frames:
        return [fix_length(samples, chunk_frames, pad="end")[0]]
    chunks = []
    start = 0
    while start < frames:
        piece = samples[start:start + chunk_frames]
        if piece.shape[0] < chunk_frames:
            if piece.shape[0] < min_last_fraction * chunk_frames:
                break
            piece = fix_length(piece, chunk_frames, pad="end")[0]
        chunks.append(piece.copy())
        if start + chunk_frames >= frames:
            break
        start += hop_frames
    return chunks


def write_wav(path, samples, sample_rate, output_format="pcm16"):
    """Write float samples in [-1, 1] as a WAV file (new file only).

    Returns the number of samples that had to be clipped.
    """
    if output_format not in OUTPUT_FORMATS:
        raise ValueError(f"output_format must be one of {OUTPUT_FORMATS}.")
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    samples = _as_2d(samples)
    clipped = int(np.count_nonzero(np.abs(samples) > 1.0))
    data = np.clip(samples, -1.0, 1.0)
    channels = samples.shape[1]
    if output_format == "pcm16":
        payload = np.round(data * 32767.0).astype("<i2").tobytes()
        tag, bits = 1, 16
    else:
        payload = data.astype("<f4").tobytes()
        tag, bits = 3, 32
    block_align = channels * bits // 8
    header = b"RIFF" + struct.pack("<I", 36 + len(payload)) + b"WAVE"
    header += b"fmt " + struct.pack(
        "<IHHIIHH", 16, tag, channels, int(sample_rate),
        int(sample_rate) * block_align, block_align, bits,
    )
    header += b"data" + struct.pack("<I", len(payload))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as handle:
        handle.write(header)
        handle.write(payload)
        if len(payload) % 2:
            handle.write(b"\x00")
    return clipped


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AudioPreprocessingConfig:
    target_sample_rate: object = 16000
    resample_method: str = "polyphase"
    mono: str = "mean"
    trim_silence: bool = True
    trim_threshold_dbfs: float = -50.0
    trim_frame_ms: float = 20.0
    trim_keep_ms: float = 10.0
    normalization: str = "peak"
    target_dbfs: object = -1.0
    max_gain_db: float = 30.0
    length_mode: str = "fixed"
    target_duration_seconds: object = 1.0
    duration_percentile: float = 95.0
    max_auto_duration_seconds: float = 30.0
    crop: str = "center"
    pad: str = "end"
    chunk_hop_seconds: object = None
    min_last_chunk_fraction: float = 0.5
    output_format: str = "pcm16"

    def __post_init__(self):
        rate = self.target_sample_rate
        if not (rate is None or rate == "auto" or (
            isinstance(rate, int) and not isinstance(rate, bool) and rate > 0
        )):
            raise ValueError(
                "target_sample_rate must be a positive int, 'auto', or None."
            )
        if self.resample_method not in RESAMPLE_METHODS:
            raise ValueError(
                f"resample_method must be one of {RESAMPLE_METHODS}."
            )
        if self.mono not in MONO_POLICIES:
            raise ValueError(f"mono must be one of {MONO_POLICIES}.")
        if self.trim_threshold_dbfs >= 0:
            raise ValueError("trim_threshold_dbfs must be negative.")
        if self.trim_frame_ms <= 0 or self.trim_keep_ms < 0:
            raise ValueError("trim_frame_ms > 0 and trim_keep_ms >= 0.")
        if self.normalization not in NORMALIZATION_MODES:
            raise ValueError(
                f"normalization must be one of {NORMALIZATION_MODES}."
            )
        target = self.target_dbfs
        if target == "auto":
            if self.normalization != "rms":
                raise ValueError("target_dbfs='auto' requires rms mode.")
        elif isinstance(target, bool) or not isinstance(
            target, (int, float)
        ) or target > 0:
            raise ValueError("target_dbfs must be <= 0 or 'auto'.")
        if self.max_gain_db is not None and self.max_gain_db < 0:
            raise ValueError("max_gain_db must be >= 0 or None.")
        if self.length_mode not in LENGTH_MODES:
            raise ValueError(f"length_mode must be one of {LENGTH_MODES}.")
        duration = self.target_duration_seconds
        if self.length_mode != "none":
            if not (duration == "auto" or (
                isinstance(duration, (int, float))
                and not isinstance(duration, bool) and duration > 0
            )):
                raise ValueError(
                    "target_duration_seconds must be > 0 or 'auto' when "
                    "length_mode is 'fixed' or 'chunk'."
                )
        if not 0 < self.duration_percentile <= 100:
            raise ValueError("duration_percentile must be in (0, 100].")
        if self.max_auto_duration_seconds <= 0:
            raise ValueError("max_auto_duration_seconds must be positive.")
        if self.crop not in CROP_POSITIONS:
            raise ValueError(f"crop must be one of {CROP_POSITIONS}.")
        if self.pad not in PAD_POSITIONS:
            raise ValueError(f"pad must be one of {PAD_POSITIONS}.")
        hop = self.chunk_hop_seconds
        if hop is not None and (isinstance(hop, bool) or hop <= 0):
            raise ValueError("chunk_hop_seconds must be positive or None.")
        if not 0 <= self.min_last_chunk_fraction <= 1:
            raise ValueError("min_last_chunk_fraction must be in [0, 1].")
        if self.output_format not in OUTPUT_FORMATS:
            raise ValueError(
                f"output_format must be one of {OUTPUT_FORMATS}."
            )

    def to_dict(self):
        return _json_safe(asdict(self))


# ---------------------------------------------------------------------------
# Audit log
# ---------------------------------------------------------------------------


class AudioPreprocessingAuditLog:
    """Append-only record of every preprocessing decision and change."""

    def __init__(self):
        self._events = []

    def record(self, step, action, split=None, row=None, relative_path=None,
               reason=None, details=None):
        event = {
            "event_id": len(self._events) + 1,
            "step": str(step),
            "action": str(action),
            "split": split,
            "row": _json_safe(row),
            "relative_path": relative_path,
            "reason": reason,
            "details": _json_safe(details) if details is not None else None,
        }
        self._events.append(event)
        return event

    @property
    def events(self):
        return [dict(event) for event in self._events]

    def __len__(self):
        return len(self._events)

    def summary(self):
        counts = Counter(f"{e['step']}:{e['action']}" for e in self._events)
        return dict(sorted(counts.items()))

    def write_jsonl(self, path, overwrite=False):
        path = Path(path)
        if path.exists() and not overwrite:
            raise FileExistsError(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8", newline="\n") as handle:
            for event in self._events:
                handle.write(json.dumps(event, ensure_ascii=False))
                handle.write("\n")
        return path


# ---------------------------------------------------------------------------
# Fit / transform
# ---------------------------------------------------------------------------


class AudioPreprocessor:
    """Fit/transform audio preprocessor.

    ``fit(train_paths)`` receives file paths only (never labels). The
    learned state is frozen and applied unchanged to every split.
    """

    def __init__(self, config=None):
        self.config = config or AudioPreprocessingConfig()
        if not isinstance(self.config, AudioPreprocessingConfig):
            raise TypeError("config must be an AudioPreprocessingConfig.")
        self.state_ = None

    @property
    def is_fitted(self):
        return self.state_ is not None

    def _base_signal(self, path, target_rate):
        samples, rate, backend = decode_audio(path)
        info = {
            "backend": backend,
            "original_sample_rate": rate,
            "original_channels": int(samples.shape[1]),
            "original_frames": int(samples.shape[0]),
            "steps": [],
        }
        mono = to_mono(samples, self.config.mono)
        if mono.shape[1] != samples.shape[1]:
            info["steps"].append("downmixed")
        if target_rate is not None and rate != target_rate:
            mono = resample_audio(
                mono, rate, target_rate, self.config.resample_method
            )
            info["steps"].append("resampled")
            rate = target_rate
        if self.config.trim_silence:
            trimmed, start, end = trim_silence(
                mono, rate, self.config.trim_threshold_dbfs,
                self.config.trim_frame_ms, self.config.trim_keep_ms,
            )
            if trimmed.shape[0] != mono.shape[0]:
                info["steps"].append("trimmed")
            info["trim_start_frame"] = int(start)
            info["trim_end_frame"] = int(end)
            mono = trimmed
        return mono, rate, info

    def fit(self, train_paths):
        paths = [str(p) for p in train_paths]
        if not paths:
            raise ValueError("fit needs at least one training file.")
        config = self.config
        rates = []
        decoded = []
        failures = []
        for path in paths:
            try:
                samples, rate, _ = decode_audio(path)
            except (AudioDecodeError, AudioDependencyError) as exc:
                failures.append({"path": path, "error": str(exc)})
                continue
            rates.append(rate)
            decoded.append(path)
        if not decoded:
            raise ValueError("No training file could be decoded.")

        if config.target_sample_rate == "auto":
            counts = Counter(rates)
            target_rate = max(counts, key=lambda r: (counts[r], r))
        else:
            target_rate = config.target_sample_rate

        durations = []
        rms_levels = []
        for path in decoded:
            signal, rate, _ = self._base_signal(path, target_rate)
            if signal.shape[0] == 0:
                continue
            durations.append(signal.shape[0] / rate)
            level = signal_levels(signal)["rms_dbfs"]
            if level is not None:
                rms_levels.append(level)

        duration = config.target_duration_seconds
        if config.length_mode == "none":
            duration = None
        elif duration == "auto":
            if not durations:
                raise ValueError(
                    "Cannot learn target duration: all training files are "
                    "silent after trimming."
                )
            duration = float(np.percentile(
                durations, config.duration_percentile
            ))
            duration = min(duration, config.max_auto_duration_seconds)
        target_dbfs = config.target_dbfs
        if target_dbfs == "auto":
            if not rms_levels:
                raise ValueError("Cannot learn RMS target: no signal.")
            target_dbfs = float(np.median(rms_levels))

        self.state_ = {
            "fitted_on": TRAIN,
            "fit_files": len(paths),
            "fit_files_decoded": len(decoded),
            "fit_failures": failures,
            "uses_labels": False,
            "target_sample_rate": target_rate,
            "target_duration_seconds": duration,
            "target_frames": (
                int(round(duration * target_rate))
                if duration is not None and target_rate is not None
                else None
            ),
            "target_dbfs": target_dbfs,
            "train_sample_rates": dict(sorted(
                (str(k), v) for k, v in Counter(rates).items()
            )),
            "train_trimmed_duration_seconds": {
                "min": float(min(durations)) if durations else None,
                "median": float(np.median(durations)) if durations else None,
                "max": float(max(durations)) if durations else None,
            },
            "train_rms_dbfs_median": (
                float(np.median(rms_levels)) if rms_levels else None
            ),
        }
        return self

    def _check_fitted(self):
        if self.state_ is None:
            raise RuntimeError("AudioPreprocessor is not fitted; call fit.")

    def transform_file(self, path):
        """Process one file. Returns ``(segments, sample_rate, info)``.

        Raises ``AudioDecodeError``/``AudioDependencyError`` when the file
        cannot be decoded, and ``AudioDecodeError`` when it is silent after
        trimming.
        """
        self._check_fitted()
        state = self.state_
        config = self.config
        signal, rate, info = self._base_signal(
            path, state["target_sample_rate"]
        )
        if signal.shape[0] == 0:
            raise AudioDecodeError("silent_after_trim")
        signal, norm = normalize_amplitude(
            signal, config.normalization, state["target_dbfs"]
            if config.normalization != "none" else -1.0,
            config.max_gain_db,
        )
        info["normalization"] = norm
        if config.normalization != "none":
            info["steps"].append("normalized")
        if config.length_mode == "none" or state["target_duration_seconds"] is None:
            segments = [signal]
        else:
            frames = int(round(state["target_duration_seconds"] * rate))
            frames = max(1, frames)
            if config.length_mode == "fixed":
                fixed, action = fix_length(
                    signal, frames, config.crop, config.pad
                )
                if action != "unchanged":
                    info["steps"].append(action)
                segments = [fixed]
            else:
                hop = config.chunk_hop_seconds
                hop_frames = (
                    None if hop is None else max(1, int(round(hop * rate)))
                )
                segments = chunk_signal(
                    signal, frames, hop_frames,
                    config.min_last_chunk_fraction,
                )
                info["steps"].append("chunked")
        info["sample_rate"] = int(rate)
        info["segments"] = len(segments)
        info["output_frames"] = [int(s.shape[0]) for s in segments]
        return segments, rate, info

    def get_state(self):
        self._check_fitted()
        return {"config": self.config.to_dict(),
                "state": _json_safe(self.state_)}


# ---------------------------------------------------------------------------
# Split
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AudioSplitResult:
    train_rows: list
    valid_rows: list
    seed: int
    valid_size: float
    strategy: str
    stratified: bool
    grouped: bool
    group_count: int
    duplicate_rows_grouped: int
    groups_crossing_splits: int
    class_distribution: dict
    warnings: list = field(default_factory=list)

    def to_dict(self):
        total = len(self.train_rows) + len(self.valid_rows)
        return {
            "seed": self.seed,
            "valid_size": self.valid_size,
            "actual_valid_ratio": (
                len(self.valid_rows) / total if total else 0.0
            ),
            "strategy": self.strategy,
            "stratified": self.stratified,
            "grouped": self.grouped,
            "train_rows": len(self.train_rows),
            "valid_rows": len(self.valid_rows),
            "group_count": self.group_count,
            "duplicate_rows_grouped": self.duplicate_rows_grouped,
            "groups_crossing_splits": self.groups_crossing_splits,
            "class_distribution": _json_safe(self.class_distribution),
            "warnings": list(self.warnings),
        }


def _distribution(values):
    counts = Counter(str(v) for v in values if v is not None)
    return dict(sorted(counts.items()))


def _split_groups(records, group_key, group_duplicates):
    """Group id per record: rows that share a group value stay together, and
    (with ``group_duplicates``) so do groups that share an identical file."""
    parent = {}

    def find(node):
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    nodes = []
    for record in records:
        value = record.get(group_key)
        if value is None or not str(value).strip():
            raise ValueError(
                f"Row {record['row']} has no '{group_key}' value; every "
                "train/valid file needs one for a grouped split.")
        node = ("group", str(value).strip())
        parent.setdefault(node, node)
        if group_duplicates and record.get("sha256"):
            other = ("sha256", record["sha256"])
            parent.setdefault(other, other)
            parent[find(other)] = find(node)
        nodes.append(node)
    return np.array(["|".join(find(node)) for node in nodes], dtype=object)


def split_audio_train_valid(records, valid_size=0.2, seed=42,
                            stratify="auto", group_duplicates=True,
                            group_key=None):
    """Split records (dicts with ``row``, ``label``, ``sha256``).

    Identical files (same SHA-256) stay in the same split when
    ``group_duplicates`` is True. The seed is stored in the result.
    With ``group_key`` (a record key such as ``"group"``) all records with
    the same value, for example one person, stay in the same split.
    """
    from sklearn.model_selection import (
        GroupShuffleSplit,
        StratifiedGroupKFold,
        train_test_split,
    )

    if isinstance(valid_size, bool) or not 0 < valid_size < 1:
        raise ValueError("valid_size must be a float between 0 and 1.")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise TypeError("seed must be an integer.")
    if stratify not in ("auto", True, False):
        raise ValueError("stratify must be 'auto', True, or False.")
    records = list(records)
    if len(records) < 2:
        raise ValueError("At least two records are required to split.")
    seed = int(seed)
    notes = []
    labels = [r.get("label") for r in records]
    use_stratify = False
    if stratify is not False:
        if any(label is None for label in labels):
            if stratify is True:
                raise ValueError("Cannot stratify: some labels are missing.")
            if any(label is not None for label in labels):
                notes.append("stratify_skipped_missing_labels")
        else:
            counts = Counter(labels)
            if len(counts) < 2:
                notes.append("stratify_skipped_single_class")
            elif min(counts.values()) < 2:
                if stratify is True:
                    raise ValueError(
                        "Cannot stratify: a class has fewer than two files."
                    )
                notes.append("stratify_skipped_rare_class")
            else:
                use_stratify = True

    groups = np.array([
        r.get("sha256") or f"row:{r['row']}" for r in records
    ], dtype=object)
    group_count = int(len(set(groups)))
    duplicate_rows = int(len(groups) - group_count)
    use_groups = bool(group_duplicates) and duplicate_rows > 0
    if group_key is not None:
        groups = _split_groups(records, group_key, group_duplicates)
        group_count = int(len(set(groups)))
        use_groups = True
        if group_count < 2:
            raise ValueError(
                "A grouped split needs at least two independent groups; "
                f"'{group_key}' gives {group_count}.")
    if use_groups and group_count < 2:
        raise ValueError("All files are identical; cannot split by group.")

    positions = np.arange(len(records))
    label_array = np.array([str(label) for label in labels], dtype=object)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        if use_groups and use_stratify:
            n_splits = max(2, int(round(1 / valid_size)))
            n_splits = min(n_splits, group_count)
            splitter = StratifiedGroupKFold(
                n_splits=n_splits, shuffle=True, random_state=seed
            )
            train_pos, valid_pos = next(
                splitter.split(positions, label_array, groups)
            )
            strategy = "stratified_group_kfold_first_fold"
        elif use_groups:
            splitter = GroupShuffleSplit(
                n_splits=1, test_size=valid_size, random_state=seed
            )
            train_pos, valid_pos = next(
                splitter.split(positions, groups=groups)
            )
            strategy = "group_shuffle_split"
        elif use_stratify:
            train_pos, valid_pos = train_test_split(
                positions, test_size=valid_size, random_state=seed,
                stratify=label_array,
            )
            strategy = "stratified_shuffle_split"
        else:
            train_pos, valid_pos = train_test_split(
                positions, test_size=valid_size, random_state=seed,
                shuffle=True,
            )
            strategy = "shuffle_split"
    for item in caught:
        notes.append(f"sklearn_warning: {item.message}")
    train_pos = np.sort(np.asarray(train_pos))
    valid_pos = np.sort(np.asarray(valid_pos))
    if len(train_pos) == 0 or len(valid_pos) == 0:
        raise ValueError(
            "Split produced an empty train or valid set; use more data or "
            "a different valid_size."
        )
    crossing = len(set(groups[train_pos]) & set(groups[valid_pos]))
    if crossing and not use_groups:
        notes.append("duplicate_files_cross_splits")
    distribution = {}
    if any(label is not None for label in labels):
        distribution = {
            TRAIN: _distribution(labels[i] for i in train_pos),
            VALID: _distribution(labels[i] for i in valid_pos),
        }
        missing = sorted(set(distribution[TRAIN]) - set(distribution[VALID]))
        if use_stratify and missing:
            notes.append(f"classes_missing_in_valid: {missing}")
        missing = sorted(set(distribution[VALID]) - set(distribution[TRAIN]))
        if group_key is not None and missing:
            notes.append(f"classes_missing_in_train: {missing}")
    return AudioSplitResult(
        train_rows=[records[i]["row"] for i in train_pos],
        valid_rows=[records[i]["row"] for i in valid_pos],
        seed=seed,
        valid_size=float(valid_size),
        strategy=strategy,
        stratified=use_stratify,
        grouped=use_groups,
        group_count=group_count,
        duplicate_rows_grouped=duplicate_rows if use_groups else 0,
        groups_crossing_splits=int(crossing),
        class_distribution=distribution,
        warnings=notes,
    )


# ---------------------------------------------------------------------------
# End-to-end preparation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PreparedAudioData:
    output_dir: str
    processed: pd.DataFrame
    split_manifest: pd.DataFrame
    quarantine: pd.DataFrame
    split: dict
    state: dict
    audit_log: AudioPreprocessingAuditLog
    originals_unchanged: bool
    paths: dict
    warnings: list


def _is_inside(child, parent):
    try:
        Path(child).resolve().relative_to(Path(parent).resolve())
        return True
    except ValueError:
        return False


def _fingerprint(path):
    try:
        stat = Path(path).stat()
    except OSError:
        return None
    return (stat.st_size, stat.st_mtime_ns)


_SAFE = re.compile(r"[^A-Za-z0-9._-]+")


def _safe_name(text, fallback="file"):
    cleaned = _SAFE.sub("_", str(text)).strip("._")
    return cleaned[:80] or fallback


def _canonical_split(value):
    if value is None:
        return None
    return SPLIT_ALIASES.get(str(value).strip().casefold())


def _copy_to_quarantine(record, quarantine_dir, reasons):
    files_dir = Path(quarantine_dir) / "files"
    source = Path(record["audio_path"]) if record.get("audio_path") else None
    relative = record.get("relative_path") or f"row_{record['row']}"
    destination = files_dir / relative
    if not _is_inside(destination, files_dir):
        destination = files_dir / "_external" / Path(relative).name
    copied = False
    note = ""
    if source is not None and source.is_file():
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            note = "already present"
        else:
            shutil.copy2(source, destination)
        copied = True
    else:
        note = "source file missing; nothing copied"
    return {
        "row": record["row"],
        "relative_path": record.get("relative_path"),
        "original_path": record.get("audio_path"),
        "quarantine_path": str(destination) if copied else "",
        "split": record.get("split"),
        "reasons": ";".join(reasons),
        "sha256": record.get("sha256") or "",
        "copied": copied,
        "note": note,
    }


def _write_csv(path, rows, columns):
    path = Path(path)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(columns))
        writer.writeheader()
        for row in rows:
            writer.writerow({
                key: ";".join(map(str, value))
                if isinstance(value, (list, tuple))
                else ("" if value is None else value)
                for key, value in ((c, row.get(c)) for c in columns)
            })
    return path


_PROCESSED_COLUMNS = (
    "row", "segment", "split", "label", "relative_path", "output_path",
    "sample_rate", "frames", "duration_seconds", "sha256", "steps",
    "original_sample_rate", "original_channels", "gain_db",
)
_QUARANTINE_COLUMNS = (
    "row", "relative_path", "original_path", "quarantine_path", "split",
    "reasons", "sha256", "copied", "note",
)
_SPLIT_COLUMNS = ("row", "relative_path", "split", "label", "sha256")


def prepare_audio_dataset(
    source,
    output_dir,
    config=None,
    valid_size=0.2,
    seed=42,
    stratify="auto",
    group_duplicates=True,
    respect_existing_split=True,
    quarantine_reasons=DEFAULT_QUARANTINE_REASONS,
    quarantine_exact_duplicates=False,
    profiler=None,
    **loader_kwargs,
):
    """Profile, quarantine, split, fit on train, and write processed audio.

    ``source`` is a folder, a CSV manifest, or an ``AudioDataset``.
    ``output_dir`` must be new or empty and, for folder datasets, outside
    the dataset root. Original files are never modified or deleted.
    Labels of test rows are never used and are not written to outputs.
    """
    config = config or AudioPreprocessingConfig()
    if isinstance(source, AudioDataset):
        if loader_kwargs:
            raise ValueError("loader kwargs are not allowed with a dataset.")
        dataset = source
    else:
        dataset = load_audio_dataset(source, **loader_kwargs)

    output = Path(output_dir).resolve()
    root = Path(dataset.root_dir).resolve()
    if output == root or (
        dataset.source_kind == "folder" and _is_inside(output, root)
    ):
        raise ValueError(
            f"output_dir must be outside the dataset root ({root})."
        )
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(
            f"output_dir is not empty: {output}. Choose a new folder; "
            "existing outputs are never overwritten."
        )
    unknown = set(quarantine_reasons) - set(DEFAULT_QUARANTINE_REASONS) - {
        "exact_duplicate", "too_long"
    }
    if unknown:
        raise ValueError(f"Unknown quarantine reasons: {sorted(unknown)}")
    selected_reasons = set(quarantine_reasons)
    if quarantine_exact_duplicates:
        selected_reasons.add("exact_duplicate")

    audit = AudioPreprocessingAuditLog()
    notes = []
    report = (profiler or AudioProfiler()).profile(dataset)
    records = report["files"]
    before = {
        r["audio_path"]: _fingerprint(r["audio_path"])
        for r in records if r.get("audio_path")
    }
    audit.record("profile", "dataset_profiled", details={
        "files": len(records),
        "status_counts": report["status_counts"],
        "readiness": report["readiness"]["status"],
    })

    output.mkdir(parents=True, exist_ok=True)
    quarantine_dir = output / "quarantine"
    quarantine_rows = []

    def quarantine(record, reasons, step):
        row = _copy_to_quarantine(record, quarantine_dir, reasons)
        quarantine_rows.append(row)
        audit.record(step, "file_quarantined", split=record.get("split"),
                     row=record["row"],
                     relative_path=record.get("relative_path"),
                     reason=";".join(reasons),
                     details={"copied": row["copied"]})

    # 1. canonical splits; test labels are dropped here and never used.
    test_labels_ignored = 0
    for record in records:
        canonical = _canonical_split(record.get("split"))
        if record.get("split") is not None and canonical is None:
            notes.append(f"unknown_split_value: {record['split']}")
        record["_split"] = canonical
        if canonical == TEST and record.get("label") is not None:
            record["label"] = None
            test_labels_ignored += 1
    if test_labels_ignored:
        audit.record("labels", "test_labels_ignored", split=TEST,
                     details={"rows": test_labels_ignored})

    # 2. quarantine from the profile (copy only).
    labeled_dataset = dataset.label_column is not None
    usable = []
    for record in records:
        reasons = [r for r in record.get("quarantine_reasons", [])
                   if r in selected_reasons]
        if record["status"] != STATUS_OK and record["status"] not in reasons:
            if record["status"] != "dependency_missing":
                reasons.append(record["status"])
        if (
            labeled_dataset and record["_split"] != TEST
            and record.get("label") is None
        ):
            reasons.append("missing_label")
        if reasons:
            quarantine(record, reasons, "quarantine")
        else:
            usable.append(record)

    # 3. split.
    test_records = [r for r in usable if r["_split"] == TEST]
    pool = [r for r in usable if r["_split"] != TEST]
    predefined_valid = [r for r in pool if r["_split"] == VALID]
    if not pool:
        raise ValueError("No usable train/valid files after quarantine.")
    if respect_existing_split and predefined_valid:
        train_records = [r for r in pool if r["_split"] != VALID]
        valid_records = predefined_valid
        train_hashes = {r["sha256"] for r in train_records if r["sha256"]}
        crossing = sum(
            1 for h in {r["sha256"] for r in valid_records if r["sha256"]}
            if h in train_hashes
        )
        split_info = {
            "seed": int(seed),
            "strategy": "predefined",
            "stratified": False,
            "grouped": False,
            "train_rows": len(train_records),
            "valid_rows": len(valid_records),
            "groups_crossing_splits": int(crossing),
            "class_distribution": {
                TRAIN: _distribution(r["label"] for r in train_records),
                VALID: _distribution(r["label"] for r in valid_records),
            },
            "warnings": (
                ["duplicate_files_cross_predefined_splits"]
                if crossing else []
            ),
        }
    else:
        result = split_audio_train_valid(
            pool, valid_size=valid_size, seed=seed, stratify=stratify,
            group_duplicates=group_duplicates,
        )
        valid_set = set(result.valid_rows)
        train_records = [r for r in pool if r["row"] not in valid_set]
        valid_records = [r for r in pool if r["row"] in valid_set]
        split_info = result.to_dict()
    if not train_records:
        raise ValueError("Training split is empty after quarantine.")
    test_hashes = {r["sha256"] for r in test_records if r["sha256"]}
    leaking = {
        r["sha256"] for r in train_records + valid_records
        if r["sha256"] in test_hashes
    }
    if leaking:
        split_info["warnings"].append(
            f"duplicate_files_shared_with_test: {len(leaking)}"
        )
    split_info["test_rows"] = len(test_records)
    for record in train_records:
        record["_split"] = TRAIN
    for record in valid_records:
        record["_split"] = VALID
    audit.record("split", "train_valid_split", details=split_info)
    notes.extend(split_info["warnings"])

    # 4. fit on train only (paths only; labels are never passed).
    preprocessor = AudioPreprocessor(config)
    preprocessor.fit([r["audio_path"] for r in train_records])
    audit.record("fit", "preprocessor_fitted", split=TRAIN,
                 details=preprocessor.state_)

    # 5. transform every split and write new files.
    processed_dir = output / "processed"
    processed_rows = []
    for split_name, split_records in (
        (TRAIN, train_records), (VALID, valid_records), (TEST, test_records)
    ):
        for record in split_records:
            try:
                segments, rate, info = preprocessor.transform_file(
                    record["audio_path"]
                )
            except AudioDependencyError as exc:
                record["split"] = split_name
                quarantine(record, ["dependency_missing"], "transform")
                notes.append(str(exc))
                continue
            except AudioDecodeError as exc:
                reason = (
                    "silent_after_trim" if str(exc) == "silent_after_trim"
                    else "decode_failed"
                )
                record["split"] = split_name
                quarantine(record, [reason], "transform")
                continue
            label = record.get("label") if split_name != TEST else None
            folder = processed_dir / split_name
            if label is not None:
                folder = folder / _safe_name(label, "label")
            stem = _safe_name(Path(record.get("relative_path") or "").stem)
            for index, segment in enumerate(segments):
                suffix = f"_c{index:03d}" if len(segments) > 1 or (
                    config.length_mode == "chunk"
                ) else ""
                name = f"{int(record['row']):06d}_{stem}{suffix}.wav"
                target = folder / name
                clipped = write_wav(target, segment, rate,
                                    config.output_format)
                if clipped:
                    audit.record("transform", "samples_clipped",
                                 split=split_name, row=record["row"],
                                 details={"samples": clipped})
                processed_rows.append({
                    "row": record["row"],
                    "segment": index,
                    "split": split_name,
                    "label": label,
                    "relative_path": record.get("relative_path"),
                    "output_path": target.relative_to(output).as_posix(),
                    "sample_rate": rate,
                    "frames": int(segment.shape[0]),
                    "duration_seconds": float(segment.shape[0] / rate),
                    "sha256": record.get("sha256"),
                    "steps": info["steps"],
                    "original_sample_rate": info["original_sample_rate"],
                    "original_channels": info["original_channels"],
                    "gain_db": info["normalization"]["gain_db"],
                })
            audit.record("transform", "file_processed", split=split_name,
                         row=record["row"],
                         relative_path=record.get("relative_path"),
                         details={k: info[k] for k in (
                             "steps", "original_sample_rate",
                             "original_channels", "segments",
                         )})

    # 6. integrity check and outputs.
    after = {path: _fingerprint(path) for path in before}
    unchanged = before == after
    audit.record("integrity", "originals_checked",
                 details={"files": len(before), "unchanged": unchanged})
    if not unchanged:
        notes.append("original_files_changed_during_preprocessing")

    split_rows = []
    for record in train_records + valid_records + test_records:
        split_rows.append({
            "row": record["row"],
            "relative_path": record.get("relative_path"),
            "split": record["_split"],
            "label": record.get("label") if record["_split"] != TEST
            else None,
            "sha256": record.get("sha256"),
        })
    paths = {
        "processed_manifest": str(_write_csv(
            output / "processed_manifest.csv", processed_rows,
            _PROCESSED_COLUMNS)),
        "split_manifest": str(_write_csv(
            output / "split_manifest.csv", split_rows, _SPLIT_COLUMNS)),
        "quarantine_manifest": str(_write_csv(
            output / "quarantine_manifest.csv", quarantine_rows,
            _QUARANTINE_COLUMNS)),
    }
    state = {
        "phase": "7.2",
        "source": report["source"],
        "seed": int(seed),
        "valid_size": float(valid_size),
        "split": split_info,
        "preprocessor": preprocessor.get_state(),
        "quarantine_reasons_applied": sorted(selected_reasons),
        "counts": {
            "input_files": len(records),
            "quarantined": len(quarantine_rows),
            "train_files": len(train_records),
            "valid_files": len(valid_records),
            "test_files": len(test_records),
            "processed_segments": len(processed_rows),
        },
        "test_labels_ignored": test_labels_ignored,
        "originals_unchanged": unchanged,
        "warnings": notes,
    }
    state_path = output / "preprocessing_state.json"
    state_path.write_text(json.dumps(_json_safe(state), indent=2),
                          encoding="utf-8")
    paths["state_json"] = str(state_path)
    audit.record("output", "artifacts_written", details=paths)
    paths["audit_log"] = str(audit.write_jsonl(output / "audit_log.jsonl"))

    return PreparedAudioData(
        output_dir=str(output),
        processed=pd.DataFrame(processed_rows, columns=_PROCESSED_COLUMNS),
        split_manifest=pd.DataFrame(split_rows, columns=_SPLIT_COLUMNS),
        quarantine=pd.DataFrame(quarantine_rows, columns=_QUARANTINE_COLUMNS),
        split=split_info,
        state=_json_safe(state),
        audit_log=audit,
        originals_unchanged=unchanged,
        paths=paths,
        warnings=notes,
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _number_or_auto(value, kind):
    if value == "auto":
        return "auto"
    if value in ("none", "None"):
        return None
    return kind(value)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Leakage-safe audio preprocessing (Phase 7.2). "
        "Original files are never modified."
    )
    parser.add_argument("source", help="Dataset folder or CSV manifest.")
    parser.add_argument("--output", required=True,
                        help="New/empty output folder.")
    parser.add_argument("--path-column", default="path")
    parser.add_argument("--label-column", default=None)
    parser.add_argument("--split-column", default=None)
    parser.add_argument("--audio-root", default=None)
    parser.add_argument("--target-sr", default="16000",
                        help="Integer, 'auto', or 'none'.")
    parser.add_argument("--mono", default="mean", choices=MONO_POLICIES)
    parser.add_argument("--normalization", default="peak",
                        choices=NORMALIZATION_MODES)
    parser.add_argument("--target-dbfs", default="-1.0")
    parser.add_argument("--no-trim", action="store_true")
    parser.add_argument("--length-mode", default="fixed",
                        choices=LENGTH_MODES)
    parser.add_argument("--duration", default="1.0",
                        help="Seconds or 'auto'.")
    parser.add_argument("--valid-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    loader_kwargs = {"path_column": args.path_column}
    if args.label_column:
        loader_kwargs["label_column"] = args.label_column
    if args.split_column:
        loader_kwargs["split_column"] = args.split_column
    if args.audio_root:
        loader_kwargs["audio_root"] = args.audio_root
    if Path(args.source).is_dir():
        loader_kwargs = {}
    try:
        config = AudioPreprocessingConfig(
            target_sample_rate=_number_or_auto(args.target_sr, int),
            mono=args.mono,
            normalization=args.normalization,
            target_dbfs=_number_or_auto(args.target_dbfs, float),
            trim_silence=not args.no_trim,
            length_mode=args.length_mode,
            target_duration_seconds=_number_or_auto(args.duration, float),
        )
        prepared = prepare_audio_dataset(
            args.source, args.output, config=config,
            valid_size=args.valid_size, seed=args.seed, **loader_kwargs,
        )
    except (ValueError, FileExistsError, FileNotFoundError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    counts = prepared.state["counts"]
    print("Audio preprocessing (Phase 7.2)")
    print(f"  output       : {prepared.output_dir}")
    print(f"  train/valid/test files: {counts['train_files']}/"
          f"{counts['valid_files']}/{counts['test_files']}")
    print(f"  segments     : {counts['processed_segments']}")
    print(f"  quarantined  : {counts['quarantined']} (copied, originals kept)")
    print(f"  seed         : {prepared.state['seed']}")
    print(f"  originals unchanged: {prepared.originals_unchanged}")
    for note in prepared.warnings:
        print(f"  warning: {note}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
