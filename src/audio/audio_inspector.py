"""Phase 7.1 - Read-only inspection of single audio files.

``inspect_audio_file`` returns one plain-Python dictionary per file with
its status, metadata (duration, sample rate, channels, bit depth), SHA-256
hash, and optional simple signal statistics (peak and RMS amplitude).

Backends:

* WAV (RIFF/WAVE, PCM, IEEE float, WAVE_FORMAT_EXTENSIBLE) and FLAC
  metadata are parsed with the Python standard library only. WAV signal
  statistics use NumPy, which is already a project dependency.
* MP3, OGG, and other containers need an optional backend. ``soundfile``,
  ``torchaudio``, and ``librosa`` are tried in that order, imported lazily.
  When none can be imported, the file gets status ``dependency_missing``
  with a clear install hint. No backend is a required dependency.

The inspector only opens files for reading. It never writes, moves,
renames, or deletes anything.
"""

import hashlib
import math
import struct
from importlib import import_module
from importlib.util import find_spec
from pathlib import Path

import numpy as np


NATIVE_EXTENSIONS = frozenset({".wav", ".wave", ".flac"})
OPTIONAL_BACKEND_EXTENSIONS = frozenset({".mp3", ".ogg", ".oga"})
SUPPORTED_AUDIO_EXTENSIONS = NATIVE_EXTENSIONS | OPTIONAL_BACKEND_EXTENSIONS
KNOWN_UNSUPPORTED_AUDIO_EXTENSIONS = frozenset({
    ".m4a", ".aac", ".wma", ".aif", ".aiff", ".opus", ".amr", ".mp4",
    ".webm", ".mid", ".midi",
})

OPTIONAL_BACKENDS = ("soundfile", "torchaudio", "librosa")

STATUS_OK = "ok"
STATUS_MISSING = "missing"
STATUS_EMPTY = "empty"
STATUS_CORRUPT = "corrupt"
STATUS_UNSUPPORTED = "unsupported_format"
STATUS_DEPENDENCY = "dependency_missing"

ALL_STATUSES = (
    STATUS_OK,
    STATUS_MISSING,
    STATUS_EMPTY,
    STATUS_CORRUPT,
    STATUS_UNSUPPORTED,
    STATUS_DEPENDENCY,
)

_WAVE_FORMAT_PCM = 0x0001
_WAVE_FORMAT_IEEE_FLOAT = 0x0003
_WAVE_FORMAT_EXTENSIBLE = 0xFFFE
_HASH_CHUNK = 1024 * 1024


class AudioFormatError(ValueError):
    """Raised when an audio header is malformed."""


def available_audio_backends():
    """Report which optional audio backends are installed (no import)."""
    return {
        name: find_spec(name) is not None for name in OPTIONAL_BACKENDS
    }


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while True:
            chunk = handle.read(_HASH_CHUNK)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def sniff_audio_format(header):
    """Guess the container from the first bytes (not from the extension)."""
    if len(header) >= 12 and header[:4] == b"RIFF" and header[8:12] == b"WAVE":
        return "wav"
    if len(header) >= 4 and header[:4] in (b"RIFX", b"RF64"):
        return "wav_variant"
    if header[:4] == b"fLaC":
        return "flac"
    if header[:3] == b"ID3":
        return "mp3"
    if len(header) >= 2 and header[0] == 0xFF and (header[1] & 0xE0) == 0xE0:
        return "mp3"
    if header[:4] == b"OggS":
        return "ogg"
    return None


_EXTENSION_FORMAT = {
    ".wav": "wav",
    ".wave": "wav",
    ".flac": "flac",
    ".mp3": "mp3",
    ".ogg": "ogg",
    ".oga": "ogg",
}


def empty_audio_record(path):
    """Blank inspection record (all metadata None)."""
    path = Path(path) if path is not None else None
    return {
        "audio_path": str(path) if path is not None else None,
        "extension": path.suffix.lower() if path is not None else None,
        "size_bytes": None,
        "status": None,
        "error": None,
        "flags": [],
        "backend": None,
        "container": None,
        "codec": None,
        "sample_rate": None,
        "channels": None,
        "bit_depth": None,
        "num_frames": None,
        "duration_seconds": None,
        "sha256": None,
        "peak_amplitude": None,
        "rms_amplitude": None,
        "peak_dbfs": None,
        "rms_dbfs": None,
    }


# ---------------------------------------------------------------------------
# WAV
# ---------------------------------------------------------------------------

def parse_wav_header(path):
    """Parse RIFF/WAVE chunks without decoding samples.

    Returns a dictionary with codec, format tag, channels, sample rate,
    bit depth, block align, data offset, declared and available data size.
    Raises ``AudioFormatError`` for malformed headers.
    """
    path = Path(path)
    file_size = path.stat().st_size
    with path.open("rb") as handle:
        riff = handle.read(12)
        if len(riff) < 12 or riff[:4] != b"RIFF" or riff[8:12] != b"WAVE":
            raise AudioFormatError("Not a RIFF/WAVE file.")

        fmt = None
        data_offset = None
        data_size = None

        while True:
            chunk_header = handle.read(8)
            if len(chunk_header) < 8:
                break
            chunk_id = chunk_header[:4]
            chunk_size = struct.unpack("<I", chunk_header[4:])[0]
            chunk_start = handle.tell()

            if chunk_id == b"fmt ":
                body = handle.read(min(chunk_size, 64))
                if len(body) < 16:
                    raise AudioFormatError("fmt chunk is too short.")
                (
                    format_tag,
                    channels,
                    sample_rate,
                    byte_rate,
                    block_align,
                    bits,
                ) = struct.unpack("<HHIIHH", body[:16])
                sub_format = None
                valid_bits = None
                if format_tag == _WAVE_FORMAT_EXTENSIBLE:
                    if len(body) < 40:
                        raise AudioFormatError(
                            "WAVE_FORMAT_EXTENSIBLE fmt chunk is too short."
                        )
                    valid_bits = struct.unpack("<H", body[18:20])[0]
                    sub_format = struct.unpack("<H", body[24:26])[0]
                fmt = {
                    "format_tag": format_tag,
                    "sub_format": sub_format,
                    "channels": channels,
                    "sample_rate": sample_rate,
                    "byte_rate": byte_rate,
                    "block_align": block_align,
                    "bits_per_sample": bits,
                    "valid_bits": valid_bits,
                }
            elif chunk_id == b"data":
                data_offset = chunk_start
                data_size = chunk_size
                if fmt is not None:
                    break

            next_chunk = chunk_start + chunk_size + (chunk_size % 2)
            if next_chunk > file_size:
                break
            handle.seek(next_chunk)

    if fmt is None:
        raise AudioFormatError("Missing fmt chunk.")
    if data_offset is None:
        raise AudioFormatError("Missing data chunk.")
    if fmt["channels"] < 1:
        raise AudioFormatError("Header declares zero channels.")
    if fmt["sample_rate"] < 1:
        raise AudioFormatError("Header declares zero sample rate.")
    if fmt["block_align"] < 1:
        raise AudioFormatError("Header declares zero block align.")

    effective_tag = fmt["format_tag"]
    if effective_tag == _WAVE_FORMAT_EXTENSIBLE:
        effective_tag = fmt["sub_format"]

    if effective_tag == _WAVE_FORMAT_PCM:
        codec = "pcm"
    elif effective_tag == _WAVE_FORMAT_IEEE_FLOAT:
        codec = "float"
    else:
        codec = f"format_0x{effective_tag:04x}"

    available = max(0, file_size - data_offset)
    return {
        **fmt,
        "codec": codec,
        "data_offset": data_offset,
        "declared_data_size": data_size,
        "available_data_size": min(data_size, available),
        "truncated": data_size > available,
    }


def _decode_pcm(raw, codec, bits, channels):
    if codec == "float":
        if bits == 32:
            samples = np.frombuffer(raw, dtype="<f4").astype(np.float64)
        elif bits == 64:
            samples = np.frombuffer(raw, dtype="<f8").astype(np.float64)
        else:
            return None
    elif codec == "pcm":
        if bits == 8:
            samples = (
                np.frombuffer(raw, dtype=np.uint8).astype(np.float64) - 128.0
            ) / 128.0
        elif bits == 16:
            samples = np.frombuffer(raw, dtype="<i2").astype(np.float64)
            samples /= 32768.0
        elif bits == 24:
            usable = len(raw) - (len(raw) % 3)
            triplets = np.frombuffer(raw[:usable], dtype=np.uint8).reshape(
                -1, 3
            ).astype(np.int32)
            values = (
                triplets[:, 0]
                | (triplets[:, 1] << 8)
                | (triplets[:, 2] << 16)
            )
            values = np.where(values >= 1 << 23, values - (1 << 24), values)
            samples = values.astype(np.float64) / float(1 << 23)
        elif bits == 32:
            samples = np.frombuffer(raw, dtype="<i4").astype(np.float64)
            samples /= float(1 << 31)
        else:
            return None
    else:
        return None
    return samples


def _signal_stats(samples):
    if samples is None or samples.size == 0:
        return None
    finite = samples[np.isfinite(samples)]
    if finite.size == 0:
        return None
    peak = float(np.max(np.abs(finite)))
    rms = float(np.sqrt(np.mean(np.square(finite))))
    return {
        "peak_amplitude": peak,
        "rms_amplitude": rms,
        "peak_dbfs": _to_dbfs(peak),
        "rms_dbfs": _to_dbfs(rms),
    }


def _to_dbfs(value):
    if value is None or value <= 0:
        return None
    result = 20.0 * math.log10(value)
    if math.isnan(result) or math.isinf(result):
        return None
    return float(result)


def _inspect_wav(path, record, analyze_signal, max_signal_seconds):
    header = parse_wav_header(path)
    record["container"] = "wav"
    record["codec"] = header["codec"]
    record["backend"] = "builtin_wav"
    record["channels"] = int(header["channels"])
    record["sample_rate"] = int(header["sample_rate"])
    bits = header["valid_bits"] or header["bits_per_sample"]
    record["bit_depth"] = int(bits) if bits else None

    block_align = header["block_align"]
    frames = header["available_data_size"] // block_align
    record["num_frames"] = int(frames)
    record["duration_seconds"] = float(frames / header["sample_rate"])

    if header["truncated"]:
        record["flags"].append("truncated_data")
    if header["codec"] not in ("pcm", "float"):
        record["flags"].append("non_pcm_codec")

    if frames == 0:
        record["status"] = STATUS_EMPTY
        record["error"] = "WAV header is valid but contains no audio frames."
        return record

    record["status"] = STATUS_OK

    if analyze_signal and header["codec"] in ("pcm", "float"):
        frame_limit = frames
        if max_signal_seconds is not None:
            frame_limit = min(
                frames,
                int(max_signal_seconds * header["sample_rate"]),
            )
        container_bits = header["bits_per_sample"]
        with Path(path).open("rb") as handle:
            handle.seek(header["data_offset"])
            raw = handle.read(frame_limit * block_align)
        raw = raw[: len(raw) - (len(raw) % block_align)]
        samples = _decode_pcm(
            raw,
            header["codec"],
            container_bits,
            header["channels"],
        )
        stats = _signal_stats(samples)
        if stats is not None:
            record.update(stats)
    return record


# ---------------------------------------------------------------------------
# FLAC
# ---------------------------------------------------------------------------

def parse_flac_streaminfo(path):
    """Read the mandatory FLAC STREAMINFO block (stdlib only)."""
    with Path(path).open("rb") as handle:
        magic = handle.read(4)
        if magic[:3] == b"ID3":
            rest = handle.read(6)
            if len(rest) < 6:
                raise AudioFormatError("Truncated ID3 tag.")
            size_bytes = rest[2:6]
            tag_size = 0
            for byte in size_bytes:
                tag_size = (tag_size << 7) | (byte & 0x7F)
            handle.seek(10 + tag_size)
            magic = handle.read(4)
        if magic != b"fLaC":
            raise AudioFormatError("Not a FLAC stream.")
        block_header = handle.read(4)
        if len(block_header) < 4:
            raise AudioFormatError("Missing FLAC metadata block.")
        block_type = block_header[0] & 0x7F
        block_length = int.from_bytes(block_header[1:4], "big")
        if block_type != 0 or block_length < 34:
            raise AudioFormatError("First FLAC block is not STREAMINFO.")
        body = handle.read(34)
        if len(body) < 34:
            raise AudioFormatError("Truncated FLAC STREAMINFO block.")

    packed = int.from_bytes(body[10:18], "big")
    sample_rate = packed >> 44
    channels = ((packed >> 41) & 0x7) + 1
    bits = ((packed >> 36) & 0x1F) + 1
    total_samples = packed & ((1 << 36) - 1)
    if sample_rate == 0:
        raise AudioFormatError("FLAC STREAMINFO declares zero sample rate.")
    return {
        "sample_rate": int(sample_rate),
        "channels": int(channels),
        "bit_depth": int(bits),
        "total_samples": int(total_samples),
    }


def _inspect_flac(path, record, analyze_signal, max_signal_seconds):
    info = parse_flac_streaminfo(path)
    record["container"] = "flac"
    record["codec"] = "flac"
    record["backend"] = "builtin_flac"
    record["sample_rate"] = info["sample_rate"]
    record["channels"] = info["channels"]
    record["bit_depth"] = info["bit_depth"]
    if info["total_samples"] == 0:
        record["flags"].append("unknown_length")
    else:
        record["num_frames"] = info["total_samples"]
        record["duration_seconds"] = float(
            info["total_samples"] / info["sample_rate"]
        )
    record["status"] = STATUS_OK

    if analyze_signal:
        stats = _backend_signal_stats(path, max_signal_seconds)
        if stats is not None:
            record.update(stats)
    return record


# ---------------------------------------------------------------------------
# Optional backends (lazy imports)
# ---------------------------------------------------------------------------

def _try_import(name):
    if find_spec(name) is None:
        return None
    try:
        return import_module(name)
    except Exception:  # noqa: BLE001 - broken native libs, etc.
        return None


def _backend_signal_stats(path, max_signal_seconds):
    soundfile = _try_import("soundfile")
    if soundfile is None:
        return None
    try:
        info = soundfile.info(str(path))
        frames = -1
        if max_signal_seconds is not None:
            frames = int(max_signal_seconds * info.samplerate)
        data, _ = soundfile.read(
            str(path), frames=frames, dtype="float64", always_2d=True
        )
    except Exception:  # noqa: BLE001
        return None
    return _signal_stats(np.asarray(data).reshape(-1))


def _bit_depth_from_subtype(subtype):
    if not subtype:
        return None
    digits = "".join(ch for ch in str(subtype) if ch.isdigit())
    return int(digits) if digits else None


def _inspect_with_backend(path, record, analyze_signal, max_signal_seconds):
    attempted = []
    errors = []

    soundfile = _try_import("soundfile")
    if soundfile is not None:
        attempted.append("soundfile")
        try:
            info = soundfile.info(str(path))
            record["backend"] = "soundfile"
            record["codec"] = str(getattr(info, "subtype", None) or "")
            record["sample_rate"] = int(info.samplerate)
            record["channels"] = int(info.channels)
            record["bit_depth"] = _bit_depth_from_subtype(
                getattr(info, "subtype", None)
            )
            record["num_frames"] = int(info.frames)
            if info.samplerate:
                record["duration_seconds"] = float(
                    info.frames / info.samplerate
                )
            if analyze_signal:
                stats = _backend_signal_stats(path, max_signal_seconds)
                if stats is not None:
                    record.update(stats)
            return _finish_backend_record(record)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"soundfile: {exc}")

    torchaudio = _try_import("torchaudio")
    if torchaudio is not None and hasattr(torchaudio, "info"):
        attempted.append("torchaudio")
        try:
            info = torchaudio.info(str(path))
            record["backend"] = "torchaudio"
            record["codec"] = str(getattr(info, "encoding", "") or "")
            record["sample_rate"] = int(info.sample_rate)
            record["channels"] = int(info.num_channels)
            bits = int(getattr(info, "bits_per_sample", 0) or 0)
            record["bit_depth"] = bits or None
            record["num_frames"] = int(info.num_frames)
            if info.sample_rate:
                record["duration_seconds"] = float(
                    info.num_frames / info.sample_rate
                )
            return _finish_backend_record(record)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"torchaudio: {exc}")

    librosa = _try_import("librosa")
    if librosa is not None:
        attempted.append("librosa")
        try:
            sample_rate = int(librosa.get_samplerate(str(path)))
            duration = float(librosa.get_duration(path=str(path)))
            record["backend"] = "librosa"
            record["sample_rate"] = sample_rate
            record["duration_seconds"] = duration
            record["num_frames"] = int(round(duration * sample_rate))
            return _finish_backend_record(record)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"librosa: {exc}")

    if not attempted:
        record["status"] = STATUS_DEPENDENCY
        record["error"] = (
            f"Reading '{record['extension'] or record['container']}' audio "
            "requires an optional backend (soundfile, torchaudio, or "
            "librosa). Install one inside .venv, for example: "
            ".\\.venv\\Scripts\\python.exe -m pip install soundfile "
            "(MP3 needs libsndfile >= 1.1)."
        )
        return record

    record["status"] = STATUS_CORRUPT
    record["error"] = "; ".join(errors) or "Backend could not read file."
    return record


def _finish_backend_record(record):
    if not record["num_frames"]:
        record["status"] = STATUS_EMPTY
        record["error"] = "Audio stream contains no frames."
    else:
        record["status"] = STATUS_OK
    return record


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def inspect_audio_file(
    path,
    compute_hash=True,
    analyze_signal=True,
    max_signal_seconds=None,
):
    """Inspect one audio file without modifying it.

    ``status`` is one of ``ok``, ``missing``, ``empty``, ``corrupt``,
    ``unsupported_format``, or ``dependency_missing``. ``flags`` holds
    non-fatal observations such as ``truncated_data`` or
    ``extension_mismatch``.
    """
    if max_signal_seconds is not None and max_signal_seconds <= 0:
        raise ValueError("max_signal_seconds must be positive or None.")

    path = Path(path)
    record = empty_audio_record(path)

    if not path.is_file():
        record["status"] = STATUS_MISSING
        record["error"] = "File does not exist."
        return record

    record["size_bytes"] = int(path.stat().st_size)
    if record["size_bytes"] == 0:
        record["status"] = STATUS_EMPTY
        record["error"] = "File is empty (0 bytes)."
        return record

    if compute_hash:
        record["sha256"] = file_sha256(path)

    with path.open("rb") as handle:
        header = handle.read(16)

    sniffed = sniff_audio_format(header)
    expected = _EXTENSION_FORMAT.get(record["extension"])
    if sniffed is not None and expected is not None:
        if sniffed.split("_")[0] != expected:
            record["flags"].append("extension_mismatch")

    container = sniffed or expected
    record["container"] = container

    if container is None:
        if record["extension"] in SUPPORTED_AUDIO_EXTENSIONS:
            record["status"] = STATUS_CORRUPT
            record["error"] = (
                "File content is not a recognized audio container."
            )
        else:
            record["status"] = STATUS_UNSUPPORTED
            record["error"] = (
                f"Unsupported audio extension '{record['extension']}'."
            )
        return record

    try:
        if container == "wav":
            return _inspect_wav(
                path, record, analyze_signal, max_signal_seconds
            )
        if container == "flac":
            return _inspect_flac(
                path, record, analyze_signal, max_signal_seconds
            )
        return _inspect_with_backend(
            path, record, analyze_signal, max_signal_seconds
        )
    except AudioFormatError as exc:
        record["status"] = STATUS_CORRUPT
        record["error"] = str(exc)
        return record
    except (OSError, struct.error, ValueError) as exc:
        record["status"] = STATUS_CORRUPT
        record["error"] = f"{type(exc).__name__}: {exc}"
        return record
