"""Sound files for the frozen audio models: reading, cutting into windows, and one vector per file."""
from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path

import numpy as np

from src.audio.audio_inspector import (
    KNOWN_UNSUPPORTED_AUDIO_EXTENSIONS,
    SUPPORTED_AUDIO_EXTENSIONS,
)

AUDIO_SUFFIXES = SUPPORTED_AUDIO_EXTENSIONS | KNOWN_UNSUPPORTED_AUDIO_EXTENSIONS
WINDOWS = 6                     # most windows per file; a longer file is sampled evenly
SHORTEST = 0.5                  # seconds; a shorter sound gets silence behind it


def list_audio(root):
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"Folder not found: {root}")
    files = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in AUDIO_SUFFIXES)
    if not files:
        kinds = sorted({p.suffix.lower() or "no extension" for p in root.rglob("*") if p.is_file()})
        raise ValueError(f"No sound file in {root}. File types there: {kinds[:10]}")
    return files


def _read_with_av(path, rate):
    import av
    parts = []
    with av.open(str(path)) as source:
        if not source.streams.audio:
            raise ValueError("the file has no sound")
        resampler = av.AudioResampler(format="flt", layout="mono", rate=rate)
        for frame in source.decode(audio=0):
            parts += [f.to_ndarray().ravel() for f in resampler.resample(frame)]
        parts += [f.to_ndarray().ravel() for f in resampler.resample(None)]
    if not parts:
        raise ValueError("the file has no sound")
    return np.concatenate(parts)


def read_audio(path, rate):
    """One channel as float32 at ``rate`` samples per second."""
    from src.audio.audio_preprocessor import (
        AudioDecodeError,
        AudioDependencyError,
        decode_audio,
        resample_audio,
        to_mono,
    )
    try:
        samples, original, _ = decode_audio(path)
        signal = resample_audio(to_mono(samples), original, rate)[:, 0]
    except (AudioDecodeError, AudioDependencyError):    # m4a, aac, opus, ...
        signal = _read_with_av(path, rate)
    if not signal.size:
        raise ValueError("the file has no sound")
    return np.pad(signal, (0, max(0, int(SHORTEST * rate) - len(signal)))).astype(np.float32)


def cut(signal, length, most):
    """(windows, length): the whole signal, or windows of ``length`` spread evenly from start to end."""
    if len(signal) <= length:
        return signal[None]
    count = min(most, math.ceil(len(signal) / length))
    starts = np.linspace(0, len(signal) - length, count) if count > 1 else [(len(signal) - length) / 2]
    return np.stack([signal[int(s):int(s) + length] for s in starts])


@lru_cache
def _extractor(front):
    import transformers
    # The default values are those of the published models.
    return {"ast": transformers.ASTFeatureExtractor, "whisper": transformers.WhisperFeatureExtractor}[front]()


def read_windows(path, spec, most):
    """(model input per window, share of the window that is sound)."""
    length = int(spec.seconds * spec.size)
    windows = cut(read_audio(path, spec.size), length, most)
    share = windows.shape[1] / length
    if spec.front == "wave":
        spread = np.sqrt(windows.var(1, keepdims=True) + 1e-7)
        return (windows - windows.mean(1, keepdims=True)) / spread, share
    found = _extractor(spec.front)(list(windows), sampling_rate=spec.size, return_tensors="np")
    return np.asarray(found["input_values" if spec.front == "ast" else "input_features"], np.float32), share


def _layer_mean(layers):
    return sum(layer.float() for layer in layers) / len(layers)


def _tokens(network, spec, batch):
    """(window, moment, width) and, for AST, the summary vector of each window."""
    if spec.front == "wave":
        # The middle layers hold more about voice and mood than the last one.
        return _layer_mean(network(batch, output_hidden_states=True).hidden_states[1:]), None
    out = network(batch)
    if spec.front == "whisper":
        return out.last_hidden_state.float(), None
    c = network.config
    moments = (c.max_length - c.patch_size) // c.time_stride + 1
    patches = out.last_hidden_state.float()[:, 2:]      # after the two summary tokens
    return patches.unflatten(1, (-1, moments)).mean(1), out.pooler_output.float()


def features(network, spec, items):
    """One vector per file: mean over all moments with sound, and the spread or the summary."""
    import torch
    device = next(network.parameters()).device
    cuda = device.type == "cuda"
    # Sound waves of different length cannot share a batch; spectrograms can.
    groups = [[item] for item in items] if spec.front == "wave" else [items]
    vectors = []
    with torch.no_grad(), torch.autocast(device.type, torch.float16 if cuda else None, enabled=cuda):
        for group in groups:
            batch = torch.from_numpy(np.concatenate([a for a, _ in group])).to(device)
            tokens, summary = _tokens(network, spec, batch)
            start = 0
            for windows, share in group:
                part = slice(start, start + len(windows))
                start += len(windows)
                heard = tokens[part, :max(1, math.ceil(share * tokens.shape[1]))].flatten(0, 1)
                second = heard.std(0, correction=0) if summary is None else summary[part].mean(0)
                vectors.append(torch.cat([heard.mean(0), second]))
    return torch.stack(vectors).cpu().numpy()
