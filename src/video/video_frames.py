"""Phase 8.2 - Frame decoding, time-based sampling, and frame transforms.

``decode_clip`` turns one video file into a fixed number of RGB frames:

1. metadata (duration, frame rate, rotation) comes from the Phase 8.1
   inspector;
2. target times are chosen in the clip (``uniform``: the centre of N equal
   time segments; ``center``: N consecutive frames around the middle);
3. frames are decoded in order and, for each target time, the frame that
   is on screen at that time (last frame with timestamp <= target) is
   kept. Timestamps come from the decoder, so variable frame rate files
   are sampled by time, not by index. Decoding stops after the last
   target;
4. the clockwise rotation from the container is applied, then the frame
   is resized (``letterbox``, ``center_crop``, ``stretch``, or ``none``);
5. simple quality statistics are computed on the sampled frames (black
   frames, frozen video).

Decoders (tried in this order with ``decoder="auto"``; all optional,
imported lazily, nothing is downloaded):

* ``av`` (PyAV, ``pip install av``; bundles FFmpeg, no other dependency),
* ``cv2`` (``pip install opencv-python-headless``),
* ``ffmpeg`` (the FFmpeg executable on PATH, raw RGB through a pipe),
* ``builtin``: standard library + NumPy + Pillow reader for AVI files with
  uncompressed RGB (BI_RGB 24/32-bit) or MJPEG frames. It always works for
  those files and is what the tests use.

When no decoder can read a file, ``VideoDecoderMissingError`` explains
what to install. Files are only opened for reading.
"""

import io
import math
import shutil
import struct
import subprocess
import tempfile
from dataclasses import dataclass, field
from importlib import import_module
from importlib.util import find_spec
from pathlib import Path

import numpy as np

from src.video.video_inspector import (
    STATUS_OK,
    inspect_video_file,
    parse_avi_header,
)


DECODERS = ("av", "cv2", "ffmpeg", "builtin")
SAMPLING_MODES = ("uniform", "center")
RESIZE_MODES = ("letterbox", "center_crop", "stretch", "none")
INSTALL_HINT = (
    "Install a video decoder in the virtual environment, for example "
    "'.venv\\Scripts\\python.exe -m pip install av' (PyAV, recommended) or "
    "'... -m pip install opencv-python-headless', or put FFmpeg (ffmpeg.exe) "
    "on PATH. Without a decoder only uncompressed or MJPEG AVI files can be "
    "read."
)
_FFMPEG_TIMEOUT = 600


class VideoDecodeError(ValueError):
    """The file could not be decoded (corrupt stream, no frames...)."""


class VideoDecoderMissingError(ImportError):
    """No available decoder supports this file."""


def available_video_decoders():
    """Which decoders can be used (no import side effects)."""
    result = {}
    for name in ("av", "cv2"):
        try:
            result[name] = find_spec(name) is not None
        except (ImportError, ValueError):
            result[name] = False
    result["ffmpeg"] = shutil.which("ffmpeg") is not None
    result["builtin"] = True
    return result


# ---------------------------------------------------------------------------
# Frame transforms
# ---------------------------------------------------------------------------

def rotate_frame(frame, rotation):
    """Rotate an (H, W, 3) frame clockwise by 0/90/180/270 degrees."""
    rotation = int(rotation or 0) % 360
    if rotation not in (0, 90, 180, 270):
        raise ValueError("rotation must be 0, 90, 180 or 270.")
    if rotation == 0:
        return frame
    return np.ascontiguousarray(np.rot90(frame, k=-(rotation // 90)))


def _size_tuple(size):
    if size is None:
        return None
    if isinstance(size, (int, np.integer)) and not isinstance(size, bool):
        if size <= 0:
            raise ValueError("frame size must be positive.")
        return int(size), int(size)
    height, width = size
    if int(height) <= 0 or int(width) <= 0:
        raise ValueError("frame size must be positive.")
    return int(height), int(width)


def resize_frame(frame, size, mode="letterbox"):
    """Resize an RGB uint8 frame to ``size`` (int or (height, width))."""
    from PIL import Image

    if mode not in RESIZE_MODES:
        raise ValueError(f"mode must be one of {RESIZE_MODES}.")
    size = _size_tuple(size)
    if mode == "none" or size is None:
        return frame
    target_h, target_w = size
    height, width = frame.shape[:2]
    if (height, width) == (target_h, target_w):
        return frame
    image = Image.fromarray(frame)
    resample = Image.BILINEAR
    if mode == "stretch":
        return np.asarray(image.resize((target_w, target_h), resample))
    if mode == "letterbox":
        scale = min(target_w / width, target_h / height)
    else:
        scale = max(target_w / width, target_h / height)
    new_w = max(1, int(round(width * scale)))
    new_h = max(1, int(round(height * scale)))
    resized = np.asarray(image.resize((new_w, new_h), resample))
    if mode == "letterbox":
        canvas = np.zeros((target_h, target_w, 3), dtype=np.uint8)
        top = (target_h - new_h) // 2
        left = (target_w - new_w) // 2
        canvas[top:top + new_h, left:left + new_w] = resized
        return canvas
    top = (new_h - target_h) // 2
    left = (new_w - target_w) // 2
    return np.ascontiguousarray(
        resized[top:top + target_h, left:left + target_w])


def frame_statistics(frames, black_threshold=8.0, frozen_threshold=0.5):
    """Brightness and motion statistics of sampled frames (N, H, W, 3)."""
    frames = np.asarray(frames)
    if frames.ndim != 4 or frames.shape[0] == 0:
        raise ValueError("frames must have shape (n, height, width, 3).")
    as_float = frames.astype(np.float32)
    brightness = as_float.mean(axis=(1, 2, 3))
    black = brightness < float(black_threshold)
    if frames.shape[0] > 1:
        diffs = np.abs(np.diff(as_float, axis=0)).mean(axis=(1, 2, 3))
    else:
        diffs = np.zeros(0, dtype=np.float32)
    frozen = bool(frames.shape[0] > 1 and float(diffs.max())
                  < float(frozen_threshold))
    return {
        "mean_brightness": float(brightness.mean()),
        "min_brightness": float(brightness.min()),
        "black_frames": int(black.sum()),
        "all_black": bool(black.all()),
        "mean_motion": float(diffs.mean()) if diffs.size else None,
        "max_motion": float(diffs.max()) if diffs.size else None,
        "frozen": frozen,
    }


# ---------------------------------------------------------------------------
# Sampling
# ---------------------------------------------------------------------------

def target_times(duration, num_frames, mode="uniform", fps=None):
    """Target timestamps (seconds) for ``num_frames`` samples."""
    if mode not in SAMPLING_MODES:
        raise ValueError(f"mode must be one of {SAMPLING_MODES}.")
    if isinstance(num_frames, bool) or int(num_frames) < 1:
        raise ValueError("num_frames must be >= 1.")
    num_frames = int(num_frames)
    duration = float(duration or 0.0)
    if duration <= 0:
        return [0.0] * num_frames
    if mode == "uniform":
        step = duration / num_frames
        return [(index + 0.5) * step for index in range(num_frames)]
    step = 1.0 / float(fps) if fps else duration / max(num_frames, 1)
    start = max(0.0, duration / 2.0 - step * num_frames / 2.0)
    return [start + (index + 0.5) * step for index in range(num_frames)]


def select_frames(frame_iter, targets):
    """Pick, for each target time, the frame on screen at that time.

    ``frame_iter`` yields ``(index, time_seconds, payload)`` in display
    order; payloads must stay valid after the iterator advances. Times
    are taken relative to the first frame. Returns a list of ``(target, index, time, payload)``. Targets past the
    last frame get the last frame. Iteration stops after the last target.
    """
    targets = sorted(float(t) for t in targets)
    chosen = []
    previous = None
    position = 0
    origin = None
    for index, raw_time, payload in frame_iter:
        # Times are made relative to the first decoded frame, so streams
        # with a non-zero start time (MPEG-PS/TS, edit lists) line up.
        if origin is None:
            origin = float(raw_time)
        time = float(raw_time) - origin
        item = (index, time, payload)
        while position < len(targets) and previous is not None and (
                time > targets[position]):
            chosen.append((targets[position],) + previous)
            position += 1
        if position >= len(targets):
            break
        previous = item
    if previous is None:
        raise VideoDecodeError("The video stream yielded no frame.")
    while position < len(targets):
        chosen.append((targets[position],) + previous)
        position += 1
    return chosen


# ---------------------------------------------------------------------------
# Built-in AVI reader (uncompressed RGB, MJPEG)
# ---------------------------------------------------------------------------

def _avi_movi_chunks(path):
    """Yield (chunk_id, offset, size) of data chunks inside LIST movi."""
    path = Path(path)
    file_size = path.stat().st_size
    with path.open("rb") as handle:
        head = handle.read(12)
        if len(head) < 12 or head[:4] != b"RIFF" or head[8:12] != b"AVI ":
            raise VideoDecodeError("Not a RIFF/AVI file.")
        offset = 12
        movi = None
        while offset + 12 <= file_size:
            handle.seek(offset)
            chunk_head = handle.read(12)
            kind, size = struct.unpack("<4sI", chunk_head[:8])
            if kind == b"LIST" and chunk_head[8:12] == b"movi":
                movi = (offset + 12, min(offset + 8 + size, file_size))
                break
            offset += 8 + size + (size & 1)
        if movi is None:
            raise VideoDecodeError("AVI has no 'movi' list.")
        stack = [movi]
        while stack:
            start, end = stack.pop(0)
            position = start
            while position + 8 <= end:
                handle.seek(position)
                chunk_head = handle.read(12)
                kind, size = struct.unpack("<4sI", chunk_head[:8])
                if kind == b"LIST":
                    stack.insert(0, (position + 12,
                                     min(position + 8 + size, end)))
                    position += 8 + size + (size & 1)
                    continue
                if position + 8 + size > file_size:
                    return
                yield kind, position + 8, size
                position += 8 + size + (size & 1)


def _builtin_avi_frames(path):
    """Generator of (index, time, rgb) for raw/MJPEG AVI files."""
    info = parse_avi_header(path)
    streams = info["streams"]
    video_index = next((i for i, s in enumerate(streams)
                        if s.get("type") == "vids"), None)
    if video_index is None:
        raise VideoDecodeError("The AVI file has no video stream.")
    stream = streams[video_index]
    strf = stream.get("strf") or b""
    if len(strf) < 20:
        raise VideoDecodeError("AVI video format header is missing.")
    width, height = struct.unpack("<ii", strf[4:12])
    bit_count = struct.unpack("<H", strf[14:16])[0]
    compression = strf[16:20]
    if compression == b"\x00\x00\x00\x00":
        if bit_count not in (24, 32):
            raise VideoDecoderMissingError(
                f"Built-in AVI reader supports 24/32-bit RGB only, not "
                f"{bit_count}-bit. " + INSTALL_HINT)
        kind = "raw"
    elif compression.upper() in (b"MJPG", b"AVRN", b"LJPG", b"JPGL"):
        kind = "mjpeg"
    else:
        raise VideoDecoderMissingError(
            "Built-in reader cannot decode AVI codec "
            f"'{compression.decode('latin-1').strip()}'. " + INSTALL_HINT)
    fps = None
    if stream.get("scale") and stream.get("rate"):
        fps = stream["rate"] / stream["scale"]
    elif info["main"]["usec_per_frame"]:
        fps = 1_000_000 / info["main"]["usec_per_frame"]
    if not fps:
        raise VideoDecodeError("AVI frame rate is unknown.")
    prefix = f"{video_index:02d}".encode("ascii")
    bottom_up = height > 0
    width, height = abs(width), abs(height)
    channels = bit_count // 8
    stride = (width * channels + 3) & ~3
    index = 0
    with Path(path).open("rb") as handle:
        for chunk_id, offset, size in _avi_movi_chunks(path):
            if chunk_id[:2] != prefix or chunk_id[2:] not in (b"db", b"dc"):
                continue
            if size == 0:
                index += 1
                continue
            handle.seek(offset)
            data = handle.read(size)
            if kind == "raw":
                if len(data) < stride * height:
                    raise VideoDecodeError(
                        f"Frame {index} is truncated.")
                rows = np.frombuffer(data[:stride * height], dtype=np.uint8)
                rows = rows.reshape(height, stride)[:, :width * channels]
                pixels = rows.reshape(height, width, channels)[:, :, :3]
                if bottom_up:
                    pixels = pixels[::-1]
                frame = np.ascontiguousarray(pixels[:, :, ::-1])
            else:
                from PIL import Image

                try:
                    with Image.open(io.BytesIO(data)) as image:
                        frame = np.asarray(image.convert("RGB"))
                except OSError as exc:
                    raise VideoDecodeError(
                        f"Frame {index}: invalid JPEG data ({exc}).") from exc
            yield index, index / fps, frame
            index += 1


# ---------------------------------------------------------------------------
# Optional decoders
# ---------------------------------------------------------------------------

def _av_frames(path):
    av = import_module("av")
    try:
        container = av.open(str(path))
    except Exception as exc:  # noqa: BLE001 - PyAV raises many error types
        raise VideoDecodeError(f"PyAV could not open the file: {exc}") from exc
    try:
        if not container.streams.video:
            raise VideoDecodeError("The file has no video stream.")
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        fps = float(stream.average_rate) if stream.average_rate else None
        index = 0
        try:
            for frame in container.decode(stream):
                if frame.time is not None:
                    time = float(frame.time)
                elif fps:
                    time = index / fps
                else:
                    time = float(index)
                yield index, time, frame
                index += 1
        except av.error.FFmpegError as exc:
            if index == 0:
                raise VideoDecodeError(f"PyAV decode error: {exc}") from exc
    finally:
        container.close()


def _cv2_frames(path):
    cv2 = import_module("cv2")
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise VideoDecodeError("OpenCV could not open the file.")
        if hasattr(cv2, "CAP_PROP_ORIENTATION_AUTO"):
            capture.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)
        fps = capture.get(cv2.CAP_PROP_FPS) or None
        index = 0
        while True:
            ok, bgr = capture.read()
            if not ok:
                break
            msec = capture.get(cv2.CAP_PROP_POS_MSEC)
            if index == 0 or msec > 0:
                time = msec / 1000.0
            else:
                time = index / fps if fps else float(index)
            yield index, time, np.ascontiguousarray(bgr[:, :, ::-1])
            index += 1
    finally:
        capture.release()


def _ffmpeg_frames(path, width, height, fps):
    if not (width and height):
        raise VideoDecodeError("Frame size is unknown; ffmpeg needs it.")
    executable = shutil.which("ffmpeg")
    command = [
        executable, "-v", "error", "-noautorotate", "-i", str(path),
        "-map", "0:v:0", "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-fps_mode", "passthrough", "-",
    ]
    # stderr goes to a file: a pipe nobody reads fills up on a damaged video
    # and ffmpeg then blocks forever.
    log = tempfile.TemporaryFile()
    try:
        process = subprocess.Popen(command, stdout=subprocess.PIPE,
                                   stderr=log)
    except BaseException:
        log.close()
        raise
    frame_bytes = int(width) * int(height) * 3
    index = 0
    try:
        while True:
            data = process.stdout.read(frame_bytes)
            if len(data) < frame_bytes:
                break
            frame = np.frombuffer(data, dtype=np.uint8).reshape(
                int(height), int(width), 3)
            yield index, (index / fps if fps else float(index)), frame
            index += 1
    finally:
        process.stdout.close()
        try:
            process.kill()
        except OSError:
            pass
        process.wait(timeout=_FFMPEG_TIMEOUT)
        log.seek(0, io.SEEK_END)
        log.seek(max(0, log.tell() - 4096))
        stderr = log.read().decode("utf-8", "replace")
        log.close()
        if index == 0:
            raise VideoDecodeError(
                f"ffmpeg produced no frame: {stderr.strip()[-300:]}")


def _payload_to_rgb(decoder, payload):
    if decoder == "av":
        return payload.to_ndarray(format="rgb24")
    return payload


def _frame_source(decoder, path, record):
    if decoder == "builtin":
        if record.get("container") != "avi":
            raise VideoDecoderMissingError(
                "Built-in reader supports AVI (uncompressed RGB or MJPEG) "
                "only. " + INSTALL_HINT)
        return _builtin_avi_frames(path)
    if decoder == "av":
        return _av_frames(path)
    if decoder == "cv2":
        return _cv2_frames(path)
    if decoder == "ffmpeg":
        return _ffmpeg_frames(path, record.get("width"),
                              record.get("height"), record.get("fps"))
    raise ValueError(f"decoder must be 'auto' or one of {DECODERS}.")


def _decoder_order(decoder, record):
    available = available_video_decoders()
    if decoder != "auto":
        if decoder not in DECODERS:
            raise ValueError(f"decoder must be 'auto' or one of {DECODERS}.")
        if not available.get(decoder):
            raise VideoDecoderMissingError(
                f"Decoder '{decoder}' is not available. " + INSTALL_HINT)
        return [decoder]
    order = []
    if record.get("container") == "avi":
        # cheap and exact for raw/MJPEG AVI; other codecs fall through.
        order.append("builtin")
    order.extend(name for name in ("av", "cv2", "ffmpeg")
                 if available.get(name))
    return order


@dataclass
class ClipFrames:
    frames: np.ndarray
    timestamps: list
    source_indices: list
    target_times: list
    decoder: str
    rotation: int
    duration_seconds: float
    original_size: tuple
    flags: list = field(default_factory=list)
    stats: dict = field(default_factory=dict)

    def to_dict(self):
        return {
            "shape": list(self.frames.shape),
            "timestamps": [round(float(t), 6) for t in self.timestamps],
            "source_indices": [int(i) for i in self.source_indices],
            "target_times": [round(float(t), 6) for t in self.target_times],
            "decoder": self.decoder,
            "rotation": int(self.rotation),
            "duration_seconds": float(self.duration_seconds),
            "original_size": list(self.original_size),
            "flags": list(self.flags),
            "stats": dict(self.stats),
        }


def _count_frames(decoder, path, record):
    last_time = None
    count = 0
    for _index, time, _payload in _frame_source(decoder, path, record):
        last_time = time
        count += 1
    if count == 0:
        raise VideoDecodeError("The video stream yielded no frame.")
    step = (1.0 / record["fps"]) if record.get("fps") else (
        last_time / max(count - 1, 1) if count > 1 else 1.0)
    return last_time + step


def decode_clip(
    path,
    num_frames=16,
    sampling="uniform",
    size=224,
    resize_mode="letterbox",
    decoder="auto",
    record=None,
    rotation=None,
    black_threshold=8.0,
    frozen_threshold=0.5,
):
    """Decode ``num_frames`` RGB frames from one video (see module doc).

    ``record`` is an optional Phase 8.1 inspection record (inspected when
    omitted). ``rotation`` overrides the container rotation (clockwise).
    Raises ``VideoDecoderMissingError`` or ``VideoDecodeError``.
    """
    if sampling not in SAMPLING_MODES:
        raise ValueError(f"sampling must be one of {SAMPLING_MODES}.")
    if resize_mode not in RESIZE_MODES:
        raise ValueError(f"resize_mode must be one of {RESIZE_MODES}.")
    if isinstance(num_frames, bool) or int(num_frames) < 1:
        raise ValueError("num_frames must be >= 1.")
    num_frames = int(num_frames)
    path = Path(path)
    if record is None:
        record = inspect_video_file(path, compute_hash=False)
    if record.get("status") != STATUS_OK:
        raise VideoDecodeError(
            f"File is not decodable (status {record.get('status')}: "
            f"{record.get('error')}).")
    if rotation is None:
        rotation = int(record.get("rotation") or 0)
    order = _decoder_order(decoder, record)
    if not order:
        raise VideoDecoderMissingError(
            f"No decoder available for {record.get('container')} / "
            f"{record.get('video_codec')}. " + INSTALL_HINT)
    errors = []
    decode_failed = False
    for name in order:
        flags = []
        try:
            duration = record.get("duration_seconds")
            if not duration:
                duration = _count_frames(name, path, record)
                flags.append("duration_from_decode")
            targets = target_times(duration, num_frames, sampling,
                                   record.get("fps"))
            source = _frame_source(name, path, record)
            try:
                chosen = select_frames(source, targets)
            finally:
                source.close()
        except VideoDecoderMissingError as exc:
            errors.append(f"{name}: {exc}")
            continue
        except ImportError as exc:
            errors.append(f"{name}: {type(exc).__name__}: {exc}")
            continue
        except VideoDecodeError as exc:
            if decoder != "auto":
                raise
            errors.append(f"{name}: {exc}")
            decode_failed = True
            continue
        frames = []
        original_size = None
        for _target, _index, _time, payload in chosen:
            rgb = _payload_to_rgb(name, payload)
            if rgb.ndim != 3 or rgb.shape[2] != 3:
                raise VideoDecodeError("Decoder returned a non-RGB frame.")
            original_size = (int(rgb.shape[0]), int(rgb.shape[1]))
            rgb = rotate_frame(rgb, rotation)
            frames.append(resize_frame(rgb, size, resize_mode))
        shapes = {frame.shape for frame in frames}
        if len(shapes) > 1:
            raise VideoDecodeError(
                "Sampled frames differ in size; use resize_mode other than "
                "'none'.")
        stacked = np.stack(frames).astype(np.uint8)
        indices = [int(item[1]) for item in chosen]
        if len(set(indices)) < len(indices):
            flags.append("frames_repeated")
        stats = frame_statistics(stacked, black_threshold, frozen_threshold)
        if stats["all_black"]:
            flags.append("black_video")
        elif stats["black_frames"]:
            flags.append("black_frames")
        if stats["frozen"]:
            flags.append("frozen_video")
        if rotation:
            flags.append("rotation_applied")
        if name in ("ffmpeg", "builtin") and record.get(
                "fps_mode") == "variable":
            flags.append("vfr_sampled_by_index")
        return ClipFrames(
            frames=stacked,
            timestamps=[float(item[2]) for item in chosen],
            source_indices=indices,
            target_times=[float(item[0]) for item in chosen],
            decoder=name,
            rotation=int(rotation),
            duration_seconds=float(duration),
            original_size=original_size,
            flags=flags,
            stats=stats,
        )
    if decode_failed:
        raise VideoDecodeError(
            "No decoder could read this file (" + "; ".join(errors) + ").")
    raise VideoDecoderMissingError(
        "No decoder could read this file ("
        + "; ".join(errors) + "). " + INSTALL_HINT)
