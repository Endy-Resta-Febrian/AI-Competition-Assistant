"""Phase 7.3 - Audio feature extraction (log-mel, MFCC, summary statistics).

Everything is implemented with NumPy and SciPy only:

* ``stft_power``: framed, windowed real FFT (Hann by default, optional
  centre padding) returning a power or magnitude spectrogram shaped
  ``(n_freq, n_frames)``.
* ``mel_filterbank``: triangular mel filters, Slaney (default, like
  librosa) or HTK mel scale, optional Slaney area normalisation.
* ``power_to_db``: ``10 * log10(max(S, amin) / ref)`` with optional
  ``top_db`` clipping.
* ``log_mel_spectrogram`` and ``mfcc`` (orthonormal DCT-II via
  ``scipy.fft.dct``, optional liftering), ``compute_deltas``
  (Savitzky-Golay first/second derivative, same rule as librosa).
* Frame descriptors: ``zero_crossing_rate``, ``spectral_centroid``,
  ``spectral_rolloff``, ``rms_energy``.
* ``AudioFeatureConfig``: validated, JSON-serializable parameters with a
  stable ``config_id`` hash.
* ``AudioFeatureExtractor``: turns a mono signal or a file into frame
  level features and a fixed-length summary vector (mean/std per
  coefficient, by default) with stable, documented column names.
* ``extract_audio_features``: dataset level helper. It reads a Phase 7.2
  output folder (``processed_manifest.csv``), a CSV manifest, or a plain
  folder of audio files, writes a tabular feature matrix
  (``features.csv`` + ``feature_matrix.npz``) to a NEW output folder,
  never modifies the input files, drops test labels, copies files that
  fail into ``quarantine/`` and records them, optionally caches frame
  level features as ``.npz`` files, fits a standardisation scaler on the
  TRAIN rows only (stored, not applied), and writes a JSONL audit log.

``librosa`` and ``torchaudio`` are NOT required. They are only imported
lazily by the optional comparison tests when they happen to be installed.

CLI::

    python -m src.audio.audio_features PREPROCESSED_DIR --output OUT_DIR \
        --n-fft 512 --hop-length 160 --n-mels 40 --n-mfcc 13

The features are generic signal descriptors. They say nothing about the
accuracy a model will reach on a real competition dataset.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import scipy.fft
import scipy.signal

from .audio_preprocessor import (
    AudioDecodeError,
    AudioDependencyError,
    AudioPreprocessingAuditLog,
    decode_audio,
    resample_audio,
    to_mono,
)

__all__ = [
    "FEATURE_MANIFEST_NAME",
    "MEL_SCALES",
    "SUMMARY_STATS",
    "AudioFeatureConfig",
    "AudioFeatureError",
    "AudioFeatureExtractor",
    "AudioFeatureResult",
    "compute_deltas",
    "extract_audio_features",
    "fit_feature_scaler",
    "frame_signal",
    "hz_to_mel",
    "log_mel_spectrogram",
    "mel_filterbank",
    "mel_to_hz",
    "mfcc",
    "power_to_db",
    "rms_energy",
    "spectral_centroid",
    "spectral_rolloff",
    "stft_power",
    "zero_crossing_rate",
    "main",
]

FEATURE_MANIFEST_NAME = "processed_manifest.csv"
MEL_SCALES = ("slaney", "htk")
MEL_NORMS = ("slaney", "none")
PAD_MODES = ("constant", "reflect", "edge")
SUMMARY_STATS = ("mean", "std", "min", "max", "median")
WINDOWS = ("hann", "hamming", "blackman", "boxcar")
AUDIO_EXTENSIONS = (".wav", ".flac", ".mp3", ".ogg")
_ID_COLUMNS = ("row", "segment", "split", "label", "relative_path",
               "source_path")
_FAILURE_COLUMNS = ("row", "segment", "split", "relative_path",
                    "source_path", "quarantine_path", "reason", "error")


class AudioFeatureError(ValueError):
    """Raised when features cannot be computed for a signal."""


# ---------------------------------------------------------------------------
# Mel scale
# ---------------------------------------------------------------------------


def hz_to_mel(frequencies, scale="slaney"):
    """Convert Hz to mel. ``slaney`` is linear below 1 kHz, log above."""
    f = np.asarray(frequencies, dtype=np.float64)
    if scale == "htk":
        return 2595.0 * np.log10(1.0 + f / 700.0)
    if scale != "slaney":
        raise ValueError(f"Unknown mel scale {scale!r}; use one of {MEL_SCALES}.")
    f_sp = 200.0 / 3.0
    mels = f / f_sp
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = np.log(6.4) / 27.0
    return np.where(
        f >= min_log_hz,
        min_log_mel + np.log(np.maximum(f, min_log_hz) / min_log_hz) / logstep,
        mels,
    )


def mel_to_hz(mels, scale="slaney"):
    """Inverse of :func:`hz_to_mel`."""
    m = np.asarray(mels, dtype=np.float64)
    if scale == "htk":
        return 700.0 * (10.0 ** (m / 2595.0) - 1.0)
    if scale != "slaney":
        raise ValueError(f"Unknown mel scale {scale!r}; use one of {MEL_SCALES}.")
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = np.log(6.4) / 27.0
    return np.where(
        m >= min_log_mel,
        min_log_hz * np.exp(logstep * (m - min_log_mel)),
        f_sp * m,
    )


def mel_filterbank(sample_rate, n_fft, n_mels=40, fmin=0.0, fmax=None,
                   scale="slaney", norm="slaney"):
    """Triangular mel filterbank shaped ``(n_mels, n_fft // 2 + 1)``."""
    sample_rate = float(sample_rate)
    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive.")
    if fmax is None:
        fmax = sample_rate / 2.0
    if not 0.0 <= fmin < fmax <= sample_rate / 2.0 + 1e-9:
        raise ValueError(
            f"Need 0 <= fmin < fmax <= sample_rate / 2 (got fmin={fmin}, "
            f"fmax={fmax}, sample_rate={sample_rate}).")
    if norm not in MEL_NORMS:
        raise ValueError(f"Unknown mel norm {norm!r}; use one of {MEL_NORMS}.")
    n_freq = int(n_fft) // 2 + 1
    fft_freqs = np.linspace(0.0, sample_rate / 2.0, n_freq)
    mel_points = np.linspace(hz_to_mel(fmin, scale), hz_to_mel(fmax, scale),
                             int(n_mels) + 2)
    hz_points = mel_to_hz(mel_points, scale)
    widths = np.diff(hz_points)
    ramps = hz_points[:, None] - fft_freqs[None, :]
    weights = np.zeros((int(n_mels), n_freq), dtype=np.float64)
    for i in range(int(n_mels)):
        lower = -ramps[i] / widths[i]
        upper = ramps[i + 2] / widths[i + 1]
        weights[i] = np.maximum(0.0, np.minimum(lower, upper))
    if norm == "slaney":
        enorm = 2.0 / (hz_points[2:int(n_mels) + 2] - hz_points[:int(n_mels)])
        weights *= enorm[:, None]
    return weights


# ---------------------------------------------------------------------------
# Framing and spectra
# ---------------------------------------------------------------------------


def _as_mono_1d(signal):
    y = np.asarray(signal, dtype=np.float64)
    if y.ndim == 2:
        if y.shape[1] == 1:
            y = y[:, 0]
        else:
            raise AudioFeatureError(
                "Expected a mono signal; down-mix with to_mono() first.")
    if y.ndim != 1:
        raise AudioFeatureError(f"Expected a 1-D signal, got shape {y.shape}.")
    if y.size == 0:
        raise AudioFeatureError("Signal is empty.")
    if not np.all(np.isfinite(y)):
        raise AudioFeatureError("Signal contains NaN or infinite values.")
    return y


def frame_signal(signal, frame_length, hop_length, center=True,
                 pad_mode="constant"):
    """Return a copy of the framed signal shaped ``(n_frames, frame_length)``.

    With ``center=True`` the signal is padded by ``frame_length // 2`` on
    both sides so frame ``t`` is centred on sample ``t * hop_length``;
    there are then ``1 + len(signal) // hop_length`` frames. Without
    centring, short signals are zero padded to one full frame.
    """
    y = _as_mono_1d(signal)
    frame_length = int(frame_length)
    hop_length = int(hop_length)
    if frame_length <= 0 or hop_length <= 0:
        raise ValueError("frame_length and hop_length must be positive.")
    if pad_mode not in PAD_MODES:
        raise ValueError(f"Unknown pad_mode {pad_mode!r}; use one of {PAD_MODES}.")
    if center:
        pad = frame_length // 2
        mode = pad_mode
        if mode == "reflect" and y.size <= pad:
            mode = "constant"
        y = np.pad(y, (pad, pad), mode=mode)
    if y.size < frame_length:
        y = np.pad(y, (0, frame_length - y.size))
    n_frames = 1 + (y.size - frame_length) // hop_length
    view = np.lib.stride_tricks.sliding_window_view(y, frame_length)
    return np.array(view[::hop_length][:n_frames], dtype=np.float64)


def _window(name, length, n_fft):
    if name not in WINDOWS:
        raise ValueError(f"Unknown window {name!r}; use one of {WINDOWS}.")
    win = scipy.signal.get_window(name, int(length), fftbins=True)
    win = np.asarray(win, dtype=np.float64)
    if length < n_fft:
        left = (n_fft - length) // 2
        win = np.pad(win, (left, n_fft - length - left))
    return win


def stft_power(signal, n_fft=512, hop_length=160, win_length=None,
               window="hann", center=True, pad_mode="constant", power=2.0):
    """Spectrogram ``|STFT|**power`` shaped ``(n_fft // 2 + 1, n_frames)``."""
    n_fft = int(n_fft)
    win_length = n_fft if win_length is None else int(win_length)
    if not 0 < win_length <= n_fft:
        raise ValueError("Need 0 < win_length <= n_fft.")
    if power <= 0:
        raise ValueError("power must be positive.")
    frames = frame_signal(signal, n_fft, hop_length, center=center,
                          pad_mode=pad_mode)
    spectrum = np.fft.rfft(frames * _window(window, win_length, n_fft), axis=1)
    magnitude = np.abs(spectrum).T
    if power == 1.0:
        return magnitude
    if power == 2.0:
        return magnitude * magnitude
    return magnitude ** float(power)


def power_to_db(spectrogram, ref=1.0, amin=1e-10, top_db=80.0):
    """``10 * log10(max(S, amin) / ref)``; clip to ``max - top_db`` if set."""
    if amin <= 0:
        raise ValueError("amin must be positive.")
    s = np.asarray(spectrogram, dtype=np.float64)
    log_spec = 10.0 * np.log10(np.maximum(amin, s))
    log_spec -= 10.0 * np.log10(max(amin, float(ref)))
    if top_db is not None:
        if top_db < 0:
            raise ValueError("top_db must be non-negative.")
        log_spec = np.maximum(log_spec, log_spec.max() - float(top_db))
    return log_spec


def log_mel_spectrogram(signal, sample_rate, n_fft=512, hop_length=160,
                        win_length=None, window="hann", center=True,
                        pad_mode="constant", n_mels=40, fmin=0.0, fmax=None,
                        mel_scale="slaney", mel_norm="slaney", amin=1e-10,
                        top_db=80.0):
    """Log-mel power spectrogram in dB, shaped ``(n_mels, n_frames)``."""
    power = stft_power(signal, n_fft=n_fft, hop_length=hop_length,
                       win_length=win_length, window=window, center=center,
                       pad_mode=pad_mode, power=2.0)
    bank = mel_filterbank(sample_rate, n_fft, n_mels=n_mels, fmin=fmin,
                          fmax=fmax, scale=mel_scale, norm=mel_norm)
    return power_to_db(bank @ power, amin=amin, top_db=top_db)


def mfcc(log_mel, n_mfcc=13, lifter=0):
    """Orthonormal DCT-II of a log-mel spectrogram: ``(n_mfcc, n_frames)``."""
    log_mel = np.asarray(log_mel, dtype=np.float64)
    if log_mel.ndim != 2:
        raise ValueError("log_mel must be 2-D (n_mels, n_frames).")
    n_mfcc = int(n_mfcc)
    if not 0 < n_mfcc <= log_mel.shape[0]:
        raise ValueError("Need 0 < n_mfcc <= n_mels.")
    coeffs = scipy.fft.dct(log_mel, type=2, axis=0, norm="ortho")[:n_mfcc]
    if lifter and lifter > 0:
        k = np.arange(n_mfcc, dtype=np.float64)
        coeffs = coeffs * (1.0 + (lifter / 2.0) * np.sin(np.pi * (k + 1) / lifter))[:, None]
    return coeffs


def compute_deltas(features, width=9, order=1):
    """Savitzky-Golay derivative along time (``mode='interp'``).

    For fewer frames than ``width`` the window shrinks to the largest odd
    size available (minimum 3); with fewer than 3 frames zeros are returned.
    """
    data = np.asarray(features, dtype=np.float64)
    if order not in (1, 2):
        raise ValueError("order must be 1 or 2.")
    width = int(width)
    if width < 3 or width % 2 == 0:
        raise ValueError("width must be an odd integer >= 3.")
    n_frames = data.shape[-1]
    if n_frames < width:
        width = n_frames if n_frames % 2 == 1 else n_frames - 1
    if width < 3:
        return np.zeros_like(data)
    return scipy.signal.savgol_filter(data, window_length=width,
                                      polyorder=order, deriv=order,
                                      axis=-1, mode="interp")


def zero_crossing_rate(signal, frame_length=512, hop_length=160, center=True):
    """Fraction of sign changes per frame, shaped ``(n_frames,)``."""
    frames = frame_signal(signal, frame_length, hop_length, center=center,
                          pad_mode="edge")
    signs = np.signbit(frames)
    crossings = np.count_nonzero(signs[:, 1:] != signs[:, :-1], axis=1)
    return crossings / float(frame_length)


def rms_energy(signal, frame_length=512, hop_length=160, center=True):
    """Root mean square amplitude per frame, shaped ``(n_frames,)``."""
    frames = frame_signal(signal, frame_length, hop_length, center=center,
                          pad_mode="constant")
    return np.sqrt(np.mean(frames * frames, axis=1))


def _fft_freqs(sample_rate, n_fft):
    return np.linspace(0.0, float(sample_rate) / 2.0, int(n_fft) // 2 + 1)


def spectral_centroid(magnitude, sample_rate, n_fft):
    """Magnitude-weighted mean frequency (Hz) per frame; 0 for silence."""
    mag = np.asarray(magnitude, dtype=np.float64)
    freqs = _fft_freqs(sample_rate, n_fft)
    total = mag.sum(axis=0)
    weighted = (freqs[:, None] * mag).sum(axis=0)
    return np.divide(weighted, total, out=np.zeros_like(total),
                     where=total > 0)


def spectral_rolloff(magnitude, sample_rate, n_fft, roll_percent=0.85):
    """Lowest frequency (Hz) below which ``roll_percent`` of energy lies."""
    if not 0.0 < roll_percent < 1.0:
        raise ValueError("roll_percent must be in (0, 1).")
    mag = np.asarray(magnitude, dtype=np.float64)
    freqs = _fft_freqs(sample_rate, n_fft)
    cumulative = np.cumsum(mag, axis=0)
    threshold = roll_percent * cumulative[-1]
    index = np.argmax(cumulative >= threshold[None, :] - 1e-12, axis=0)
    result = freqs[index]
    result[cumulative[-1] <= 0] = 0.0
    return result


# ---------------------------------------------------------------------------
# Configuration and extractor
# ---------------------------------------------------------------------------


@dataclass
class AudioFeatureConfig:
    """Validated feature parameters. ``sample_rate=None`` keeps file rates."""

    sample_rate: int | None = None
    n_fft: int = 512
    hop_length: int = 160
    win_length: int | None = None
    window: str = "hann"
    center: bool = True
    pad_mode: str = "constant"
    n_mels: int = 40
    fmin: float = 0.0
    fmax: float | None = None
    mel_scale: str = "slaney"
    mel_norm: str = "slaney"
    amin: float = 1e-10
    top_db: float | None = 80.0
    n_mfcc: int = 13
    lifter: int = 0
    include_delta: bool = True
    include_delta2: bool = False
    delta_width: int = 9
    include_log_mel_stats: bool = True
    include_spectral: bool = True
    roll_percent: float = 0.85
    stats: tuple = ("mean", "std")

    def __post_init__(self):
        self.stats = tuple(self.stats)
        if self.sample_rate is not None and int(self.sample_rate) <= 0:
            raise ValueError("sample_rate must be a positive integer or None.")
        if int(self.n_fft) < 16:
            raise ValueError("n_fft must be >= 16.")
        if int(self.hop_length) <= 0:
            raise ValueError("hop_length must be positive.")
        if self.win_length is not None and not 0 < int(self.win_length) <= int(self.n_fft):
            raise ValueError("Need 0 < win_length <= n_fft.")
        if self.window not in WINDOWS:
            raise ValueError(f"window must be one of {WINDOWS}.")
        if self.pad_mode not in PAD_MODES:
            raise ValueError(f"pad_mode must be one of {PAD_MODES}.")
        if int(self.n_mels) <= 0:
            raise ValueError("n_mels must be positive.")
        if not 0 < int(self.n_mfcc) <= int(self.n_mels):
            raise ValueError("Need 0 < n_mfcc <= n_mels.")
        if self.fmin < 0:
            raise ValueError("fmin must be >= 0.")
        if self.fmax is not None and self.fmax <= self.fmin:
            raise ValueError("fmax must be greater than fmin.")
        if self.mel_scale not in MEL_SCALES:
            raise ValueError(f"mel_scale must be one of {MEL_SCALES}.")
        if self.mel_norm not in MEL_NORMS:
            raise ValueError(f"mel_norm must be one of {MEL_NORMS}.")
        if self.amin <= 0:
            raise ValueError("amin must be positive.")
        if self.top_db is not None and self.top_db < 0:
            raise ValueError("top_db must be >= 0 or None.")
        if int(self.lifter) < 0:
            raise ValueError("lifter must be >= 0.")
        if int(self.delta_width) < 3 or int(self.delta_width) % 2 == 0:
            raise ValueError("delta_width must be an odd integer >= 3.")
        if not 0.0 < self.roll_percent < 1.0:
            raise ValueError("roll_percent must be in (0, 1).")
        if not self.stats:
            raise ValueError("stats must not be empty.")
        unknown = [s for s in self.stats if s not in SUMMARY_STATS]
        if unknown:
            raise ValueError(f"Unknown stats {unknown}; use {SUMMARY_STATS}.")
        if len(set(self.stats)) != len(self.stats):
            raise ValueError("stats must not contain duplicates.")

    def to_dict(self):
        data = asdict(self)
        data["stats"] = list(self.stats)
        return data

    @classmethod
    def from_dict(cls, data):
        return cls(**dict(data))

    @property
    def config_id(self):
        payload = json.dumps(self.to_dict(), sort_keys=True)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


_STAT_FUNCS = {
    "mean": lambda a: np.mean(a, axis=-1),
    "std": lambda a: np.std(a, axis=-1),
    "min": lambda a: np.min(a, axis=-1),
    "max": lambda a: np.max(a, axis=-1),
    "median": lambda a: np.median(a, axis=-1),
}


class AudioFeatureExtractor:
    """Frame-level features and fixed-length summary vectors."""

    def __init__(self, config=None):
        self.config = config or AudioFeatureConfig()
        if not isinstance(self.config, AudioFeatureConfig):
            raise TypeError("config must be an AudioFeatureConfig.")

    # -- frame level -------------------------------------------------------
    def frame_features(self, signal, sample_rate):
        """Return a dict of frame-level arrays for a mono signal."""
        cfg = self.config
        y = _as_mono_1d(signal)
        sample_rate = int(sample_rate)
        if sample_rate <= 0:
            raise AudioFeatureError("sample_rate must be positive.")
        fmax = cfg.fmax if cfg.fmax is not None else sample_rate / 2.0
        if fmax > sample_rate / 2.0 + 1e-9:
            raise AudioFeatureError(
                f"fmax={fmax} exceeds the Nyquist frequency "
                f"{sample_rate / 2.0} of the {sample_rate} Hz signal.")
        magnitude = stft_power(y, n_fft=cfg.n_fft, hop_length=cfg.hop_length,
                               win_length=cfg.win_length, window=cfg.window,
                               center=cfg.center, pad_mode=cfg.pad_mode,
                               power=1.0)
        power = magnitude * magnitude
        bank = mel_filterbank(sample_rate, cfg.n_fft, n_mels=cfg.n_mels,
                              fmin=cfg.fmin, fmax=fmax, scale=cfg.mel_scale,
                              norm=cfg.mel_norm)
        log_mel = power_to_db(bank @ power, amin=cfg.amin, top_db=cfg.top_db)
        coeffs = mfcc(log_mel, n_mfcc=cfg.n_mfcc, lifter=cfg.lifter)
        result = {"log_mel": log_mel, "mfcc": coeffs}
        if cfg.include_delta:
            result["mfcc_delta"] = compute_deltas(coeffs, cfg.delta_width, 1)
        if cfg.include_delta2:
            result["mfcc_delta2"] = compute_deltas(coeffs, cfg.delta_width, 2)
        if cfg.include_spectral:
            frame_length = cfg.n_fft
            result["zcr"] = zero_crossing_rate(y, frame_length, cfg.hop_length,
                                               cfg.center)
            result["rms"] = rms_energy(y, frame_length, cfg.hop_length,
                                       cfg.center)
            result["spectral_centroid"] = spectral_centroid(
                magnitude, sample_rate, cfg.n_fft)
            result["spectral_rolloff"] = spectral_rolloff(
                magnitude, sample_rate, cfg.n_fft, cfg.roll_percent)
        for key, value in result.items():
            if not np.all(np.isfinite(value)):
                raise AudioFeatureError(f"Non-finite values in {key}.")
        return result

    # -- summary -----------------------------------------------------------
    def _blocks(self):
        cfg = self.config
        blocks = [("mfcc", "mfcc", cfg.n_mfcc)]
        if cfg.include_delta:
            blocks.append(("mfcc_delta", "mfcc_delta", cfg.n_mfcc))
        if cfg.include_delta2:
            blocks.append(("mfcc_delta2", "mfcc_delta2", cfg.n_mfcc))
        if cfg.include_log_mel_stats:
            blocks.append(("log_mel", "logmel", cfg.n_mels))
        if cfg.include_spectral:
            for key in ("zcr", "rms", "spectral_centroid", "spectral_rolloff"):
                blocks.append((key, key, None))
        return blocks

    def feature_names(self):
        names = []
        for _key, prefix, count in self._blocks():
            if count is None:
                names.extend(f"{prefix}_{stat}" for stat in self.config.stats)
            else:
                for index in range(count):
                    names.extend(f"{prefix}_{index:02d}_{stat}"
                                 for stat in self.config.stats)
        names.extend(["duration_seconds", "n_frames"])
        return names

    def summarize(self, frames, duration_seconds):
        """Fixed-length vector (float64) in :meth:`feature_names` order."""
        values = []
        n_frames = int(frames["mfcc"].shape[-1])
        for key, _prefix, count in self._blocks():
            data = np.asarray(frames[key], dtype=np.float64)
            if count is None:
                values.extend(float(_STAT_FUNCS[s](data)) for s in self.config.stats)
            else:
                stats = np.stack([_STAT_FUNCS[s](data) for s in self.config.stats],
                                 axis=1)
                values.extend(stats.reshape(-1).tolist())
        values.extend([float(duration_seconds), float(n_frames)])
        vector = np.asarray(values, dtype=np.float64)
        if not np.all(np.isfinite(vector)):
            raise AudioFeatureError("Summary vector contains non-finite values.")
        return vector

    def extract_signal(self, signal, sample_rate):
        """Return ``(vector, frames)`` for a mono signal."""
        y = _as_mono_1d(signal)
        frames = self.frame_features(y, sample_rate)
        return self.summarize(frames, y.size / float(sample_rate)), frames

    def load_signal(self, path):
        """Decode (Phase 7.2 decoder), down-mix, optionally resample."""
        samples, rate, _backend = decode_audio(path)
        mono = to_mono(samples, "mean")[:, 0]
        target = self.config.sample_rate
        if target is not None and int(target) != int(rate):
            mono = resample_audio(mono[:, None], rate, int(target))[:, 0]
            rate = int(target)
        return mono, int(rate)

    def extract_file(self, path):
        y, rate = self.load_signal(path)
        vector, frames = self.extract_signal(y, rate)
        return vector, frames, rate


# ---------------------------------------------------------------------------
# Train-only scaler
# ---------------------------------------------------------------------------


def fit_feature_scaler(table, feature_names, split_column="split",
                       train_value="train"):
    """Mean/std per feature computed on TRAIN rows only (not applied)."""
    if split_column not in table.columns:
        return None
    train = table[table[split_column].astype(str) == train_value]
    if train.empty:
        return None
    values = train[list(feature_names)].to_numpy(dtype=np.float64)
    mean = values.mean(axis=0)
    std = values.std(axis=0)
    safe_std = np.where(std > 0, std, 1.0)
    return {
        "fitted_on": train_value,
        "n_rows": int(values.shape[0]),
        "feature_names": list(feature_names),
        "mean": mean.tolist(),
        "std": std.tolist(),
        "scale": safe_std.tolist(),
    }


# ---------------------------------------------------------------------------
# Dataset helper
# ---------------------------------------------------------------------------


@dataclass
class AudioFeatureResult:
    output_dir: str
    features: pd.DataFrame
    feature_names: list
    failures: pd.DataFrame
    scaler: dict | None
    state: dict
    audit_log: AudioPreprocessingAuditLog
    originals_unchanged: bool
    paths: dict = field(default_factory=dict)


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


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _text(value):
    if value is None:
        return ""
    if isinstance(value, float) and np.isnan(value):
        return ""
    return str(value)


def _load_entries(source, path_column="path", label_column=None,
                  split_column=None, audio_root=None):
    """Return ``(entries, source_kind, base_dir)`` without reading audio."""
    source = Path(source)
    entries = []
    if source.is_dir() and (source / FEATURE_MANIFEST_NAME).is_file():
        manifest = pd.read_csv(source / FEATURE_MANIFEST_NAME, dtype=str,
                               keep_default_na=False)
        missing = {"row", "split", "output_path"} - set(manifest.columns)
        if missing:
            raise ValueError(f"{FEATURE_MANIFEST_NAME} lacks columns {sorted(missing)}.")
        for item in manifest.to_dict("records"):
            entries.append({
                "row": item.get("row", ""),
                "segment": item.get("segment", "0") or "0",
                "split": item.get("split", ""),
                "label": item.get("label", ""),
                "relative_path": item.get("relative_path", ""),
                "source_path": str(source / item["output_path"]),
            })
        return entries, "phase7_2_output", source
    if source.is_file() and source.suffix.lower() == ".csv":
        manifest = pd.read_csv(source, dtype=str, keep_default_na=False)
        if path_column not in manifest.columns:
            raise ValueError(f"Manifest has no column {path_column!r}.")
        base = Path(audio_root) if audio_root else source.parent
        for index, item in enumerate(manifest.to_dict("records")):
            raw = Path(item[path_column])
            full = raw if raw.is_absolute() else base / raw
            entries.append({
                "row": str(index),
                "segment": "0",
                "split": item.get(split_column, "") if split_column else "",
                "label": item.get(label_column, "") if label_column else "",
                "relative_path": item[path_column],
                "source_path": str(full),
            })
        return entries, "csv_manifest", base
    if source.is_dir():
        files = sorted(p for p in source.rglob("*")
                       if p.is_file() and p.suffix.lower() in AUDIO_EXTENSIONS)
        for index, path in enumerate(files):
            entries.append({
                "row": str(index),
                "segment": "0",
                "split": "",
                "label": "",
                "relative_path": path.relative_to(source).as_posix(),
                "source_path": str(path),
            })
        return entries, "folder", source
    raise FileNotFoundError(f"Source not found or unsupported: {source}")


def _copy_failure(entry, quarantine_dir, reason, error):
    source = Path(entry["source_path"])
    relative = entry.get("relative_path") or f"row_{entry['row']}"
    files_dir = Path(quarantine_dir) / "files"
    destination = files_dir / str(entry.get("split") or "unknown") / relative
    if not _is_inside(destination, files_dir):
        destination = files_dir / "_external" / Path(relative).name
    copied_to = ""
    if source.is_file():
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not destination.exists():
            shutil.copy2(source, destination)
        copied_to = str(destination)
    return {
        "row": entry["row"],
        "segment": entry.get("segment", "0"),
        "split": entry.get("split", ""),
        "relative_path": entry.get("relative_path", ""),
        "source_path": str(source),
        "quarantine_path": copied_to,
        "reason": reason,
        "error": error,
    }


def _write_rows(path, rows, columns):
    with Path(path).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(columns))
        writer.writeheader()
        for row in rows:
            writer.writerow({c: _text(row.get(c)) for c in columns})
    return Path(path)


def _versions():
    return {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "pandas": pd.__version__,
    }


def extract_audio_features(source, output_dir, config=None, cache=False,
                           cache_dir=None, save_frames=False,
                           path_column="path", label_column=None,
                           split_column=None, audio_root=None):
    """Extract a tabular feature matrix for every file of ``source``.

    ``source`` is a Phase 7.2 output folder (``processed_manifest.csv``),
    a CSV manifest, or a folder of audio files. ``output_dir`` must be new
    or empty and must not be inside the source folder. Input files are
    only read. With ``cache=True`` frame-level features are stored as
    ``<cache_dir>/<sha256>_<config_id>.npz`` (default
    ``<output_dir>/cache``) and reused when the same file and config are
    seen again. Labels of rows whose split is ``test`` are never written.
    """
    config = config or AudioFeatureConfig()
    extractor = AudioFeatureExtractor(config)
    entries, source_kind, base_dir = _load_entries(
        source, path_column=path_column, label_column=label_column,
        split_column=split_column, audio_root=audio_root)

    output = Path(output_dir)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output folder is not empty: {output}")
    source_path = Path(source)
    source_dir = source_path if source_path.is_dir() else source_path.parent
    if _is_inside(output, source_dir):
        raise ValueError("Output folder must not be inside the source folder.")
    if source_path.is_dir() and _is_inside(source_dir, output):
        raise ValueError("Output folder must not contain the source folder.")
    output.mkdir(parents=True, exist_ok=True)
    cache_root = None
    if cache:
        cache_root = Path(cache_dir) if cache_dir else output / "cache"
        if _is_inside(cache_root, source_dir):
            raise ValueError("Cache folder must not be inside the source folder.")
        cache_root.mkdir(parents=True, exist_ok=True)
    frames_dir = output / "frames"
    if save_frames:
        frames_dir.mkdir(parents=True, exist_ok=True)

    audit = AudioPreprocessingAuditLog()
    audit.record("setup", "config", details={
        "source": str(source), "source_kind": source_kind,
        "config": config.to_dict(), "config_id": config.config_id,
        "cache": bool(cache), "cache_dir": str(cache_root) if cache_root else None,
        "versions": _versions()})

    before = {e["source_path"]: _fingerprint(e["source_path"]) for e in entries}
    names = extractor.feature_names()
    rows, vectors, failures = [], [], []
    cache_hits = cache_misses = 0
    test_labels_ignored = 0

    for entry in entries:
        split = _text(entry.get("split")).strip()
        label = _text(entry.get("label"))
        if split == "test" and label:
            test_labels_ignored += 1
            label = ""
        entry = dict(entry, split=split, label=label)
        path = Path(entry["source_path"])
        if not path.is_file():
            failures.append(_copy_failure(entry, output / "quarantine",
                                          "missing", "file not found"))
            audit.record("extract", "quarantined", split=split,
                         row=entry["row"], relative_path=entry["relative_path"],
                         reason="missing")
            continue
        try:
            digest = _sha256(path)
            cached = None
            cache_file = None
            if cache_root is not None:
                cache_file = cache_root / f"{digest}_{config.config_id}.npz"
                if cache_file.is_file():
                    with np.load(cache_file, allow_pickle=False) as data:
                        if str(data["config_id"]) == config.config_id:
                            cached = {k: np.array(data[k]) for k in data.files
                                      if k not in ("config_id", "sample_rate",
                                                   "duration_seconds")}
                            duration = float(data["duration_seconds"])
                            rate = int(data["sample_rate"])
            if cached is not None:
                frames = cached
                vector = extractor.summarize(frames, duration)
                cache_hits += 1
            else:
                y, rate = extractor.load_signal(path)
                duration = y.size / float(rate)
                vector, frames = extractor.extract_signal(y, rate)
                if cache_file is not None:
                    cache_misses += 1
                    tmp = cache_file.with_name(cache_file.stem + ".tmp.npz")
                    np.savez(tmp, config_id=np.array(config.config_id),
                             sample_rate=np.array(rate),
                             duration_seconds=np.array(duration), **frames)
                    tmp.replace(cache_file)
        except AudioDependencyError as exc:
            reason, error = "dependency_missing", str(exc)
        except AudioDecodeError as exc:
            reason, error = "decode_failed", str(exc)
        except AudioFeatureError as exc:
            reason, error = "feature_failed", str(exc)
        except (OSError, ValueError) as exc:
            reason, error = "feature_failed", f"{type(exc).__name__}: {exc}"
        else:
            reason = None
        if reason is not None:
            failures.append(_copy_failure(entry, output / "quarantine",
                                          reason, error))
            audit.record("extract", "quarantined", split=split,
                         row=entry["row"], relative_path=entry["relative_path"],
                         reason=reason, details={"error": error})
            continue
        if save_frames:
            frame_file = frames_dir / f"row{entry['row']}_seg{entry['segment']}.npz"
            np.savez(frame_file, **frames)
        row = {c: entry.get(c, "") for c in _ID_COLUMNS}
        row["sample_rate"] = rate
        row["sha256"] = digest
        rows.append(row)
        vectors.append(vector)
        audit.record("extract", "features_computed", split=split,
                     row=entry["row"], relative_path=entry["relative_path"],
                     details={"segment": entry["segment"], "sample_rate": rate,
                              "n_frames": int(frames["mfcc"].shape[-1])})

    after = {p: _fingerprint(p) for p in before}
    unchanged = all(before[p] == after[p] for p in before)

    id_frame = pd.DataFrame(rows, columns=list(_ID_COLUMNS) + ["sample_rate", "sha256"])
    matrix = (np.vstack(vectors) if vectors
              else np.zeros((0, len(names)), dtype=np.float64))
    feature_frame = pd.DataFrame(matrix, columns=names)
    table = pd.concat([id_frame.reset_index(drop=True), feature_frame], axis=1)
    failures_frame = pd.DataFrame(failures, columns=_FAILURE_COLUMNS)
    scaler = fit_feature_scaler(table, names)

    paths = {}
    features_csv = output / "features.csv"
    table.to_csv(features_csv, index=False, float_format="%.10g",
                 lineterminator="\n")
    paths["features_csv"] = str(features_csv)
    matrix_path = output / "feature_matrix.npz"
    np.savez(matrix_path, X=matrix, feature_names=np.array(names),
             row=id_frame["row"].astype(str).to_numpy(),
             segment=id_frame["segment"].astype(str).to_numpy(),
             split=id_frame["split"].astype(str).to_numpy(),
             label=id_frame["label"].astype(str).to_numpy())
    paths["feature_matrix"] = str(matrix_path)
    paths["failures_csv"] = str(_write_rows(output / "feature_failures.csv",
                                            failures, _FAILURE_COLUMNS))
    scaler_path = output / "feature_scaler.json"
    scaler_path.write_text(json.dumps(scaler, indent=2), encoding="utf-8")
    paths["scaler_json"] = str(scaler_path)
    paths["feature_names_json"] = str(output / "feature_names.json")
    (output / "feature_names.json").write_text(json.dumps(names, indent=2),
                                               encoding="utf-8")

    split_counts = {}
    for value in id_frame["split"].astype(str):
        split_counts[value or "unspecified"] = split_counts.get(value or "unspecified", 0) + 1
    state = {
        "phase": "7.3",
        "source": str(source),
        "source_kind": source_kind,
        "config": config.to_dict(),
        "config_id": config.config_id,
        "n_features": len(names),
        "n_rows": int(matrix.shape[0]),
        "n_failures": len(failures),
        "rows_per_split": split_counts,
        "failure_reasons": dict(pd.Series([f["reason"] for f in failures],
                                          dtype=object).value_counts().items())
        if failures else {},
        "cache": {"enabled": bool(cache),
                  "dir": str(cache_root) if cache_root else None,
                  "hits": cache_hits, "misses": cache_misses},
        "test_labels_ignored": test_labels_ignored,
        "scaler_fitted_on": "train" if scaler else None,
        "originals_unchanged": unchanged,
        "versions": _versions(),
        "note": ("Generic signal descriptors; no claim about accuracy on a "
                 "real dataset."),
    }
    state_path = output / "feature_state.json"
    state_path.write_text(json.dumps(state, indent=2, default=str),
                          encoding="utf-8")
    paths["state_json"] = str(state_path)
    audit.record("output", "artifacts_written", details=paths)
    paths["audit_log"] = str(audit.write_jsonl(output / "audit_log.jsonl"))
    return AudioFeatureResult(
        output_dir=str(output), features=table, feature_names=names,
        failures=failures_frame, scaler=scaler, state=state,
        audit_log=audit, originals_unchanged=unchanged, paths=paths)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _optional_float(value):
    return None if str(value).lower() in ("none", "") else float(value)


def _optional_int(value):
    return None if str(value).lower() in ("none", "") else int(value)


def build_parser():
    parser = argparse.ArgumentParser(
        prog="python -m src.audio.audio_features",
        description="Phase 7.3 audio feature extraction (log-mel, MFCC, "
                    "summary statistics) with NumPy/SciPy only.")
    parser.add_argument("source", help="Phase 7.2 output folder, CSV manifest, or audio folder.")
    parser.add_argument("--output", required=True, help="New or empty output folder.")
    parser.add_argument("--sample-rate", type=_optional_int, default=None,
                        help="Resample to this rate (default: keep file rate).")
    parser.add_argument("--n-fft", type=int, default=512)
    parser.add_argument("--hop-length", type=int, default=160)
    parser.add_argument("--win-length", type=_optional_int, default=None)
    parser.add_argument("--window", choices=WINDOWS, default="hann")
    parser.add_argument("--n-mels", type=int, default=40)
    parser.add_argument("--n-mfcc", type=int, default=13)
    parser.add_argument("--fmin", type=float, default=0.0)
    parser.add_argument("--fmax", type=_optional_float, default=None)
    parser.add_argument("--mel-scale", choices=MEL_SCALES, default="slaney")
    parser.add_argument("--top-db", type=_optional_float, default=80.0)
    parser.add_argument("--no-delta", action="store_true")
    parser.add_argument("--delta2", action="store_true")
    parser.add_argument("--no-log-mel-stats", action="store_true")
    parser.add_argument("--stats", default="mean,std",
                        help=f"Comma list from {','.join(SUMMARY_STATS)}.")
    parser.add_argument("--cache", action="store_true",
                        help="Cache frame features as .npz (default <output>/cache).")
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--save-frames", action="store_true")
    parser.add_argument("--path-column", default="path")
    parser.add_argument("--label-column", default=None)
    parser.add_argument("--split-column", default=None)
    parser.add_argument("--audio-root", default=None)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        config = AudioFeatureConfig(
            sample_rate=args.sample_rate, n_fft=args.n_fft,
            hop_length=args.hop_length, win_length=args.win_length,
            window=args.window, n_mels=args.n_mels, n_mfcc=args.n_mfcc,
            fmin=args.fmin, fmax=args.fmax, mel_scale=args.mel_scale,
            top_db=args.top_db, include_delta=not args.no_delta,
            include_delta2=args.delta2,
            include_log_mel_stats=not args.no_log_mel_stats,
            stats=tuple(s.strip() for s in args.stats.split(",") if s.strip()))
        result = extract_audio_features(
            args.source, args.output, config=config, cache=args.cache,
            cache_dir=args.cache_dir, save_frames=args.save_frames,
            path_column=args.path_column, label_column=args.label_column,
            split_column=args.split_column, audio_root=args.audio_root)
    except (ValueError, FileExistsError, FileNotFoundError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    state = result.state
    print(f"Features: {state['n_rows']} rows x {state['n_features']} columns "
          f"(config {state['config_id']})")
    print(f"Rows per split: {state['rows_per_split']}")
    print(f"Quarantined: {state['n_failures']} {state['failure_reasons']}")
    print(f"Originals unchanged: {state['originals_unchanged']}")
    print(f"Output: {result.output_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
