"""Phase 8.1 - Read-only inspection of single video files.

``inspect_video_file`` returns one plain-Python dictionary per file with
its status, container/stream metadata (codec, width, height, rotation,
frame rate, frame count, duration, audio track), SHA-256 hash, and flags.

Backends:

* MP4/MOV/M4V/3GP (ISO base media), AVI (RIFF), and MKV/WebM (Matroska
  EBML) headers are parsed with the Python standard library only. No
  frame is decoded; only container metadata is read.
* Other containers (MPEG-PS/TS, WMV/ASF, FLV, OGV) need an optional
  backend: the ``ffprobe`` executable (FFmpeg), ``cv2`` (OpenCV), or
  ``av`` (PyAV), tried in that order and imported lazily. When none is
  available the file gets status ``dependency_missing``. No backend is a
  required dependency.

The inspector only opens files for reading. It never writes, moves,
renames, or deletes anything.
"""

import hashlib
import json
import math
import shutil
import struct
import subprocess
from fractions import Fraction
from importlib import import_module
from importlib.util import find_spec
from pathlib import Path


ISO_EXTENSIONS = frozenset({".mp4", ".m4v", ".mov", ".3gp", ".3g2"})
NATIVE_EXTENSIONS = ISO_EXTENSIONS | frozenset({".avi", ".mkv", ".webm"})
OPTIONAL_BACKEND_EXTENSIONS = frozenset({
    ".mpg", ".mpeg", ".ts", ".mts", ".m2ts", ".wmv", ".asf", ".flv",
    ".ogv",
})
SUPPORTED_VIDEO_EXTENSIONS = NATIVE_EXTENSIONS | OPTIONAL_BACKEND_EXTENSIONS
KNOWN_UNSUPPORTED_VIDEO_EXTENSIONS = frozenset({
    ".gif", ".rm", ".rmvb", ".vob", ".swf", ".f4v", ".divx", ".dav",
    ".h264", ".h265", ".hevc", ".yuv", ".y4m",
})

OPTIONAL_BACKENDS = ("ffprobe", "cv2", "av")

STATUS_OK = "ok"
STATUS_MISSING = "missing"
STATUS_EMPTY = "empty"
STATUS_CORRUPT = "corrupt"
STATUS_UNSUPPORTED = "unsupported_format"
STATUS_DEPENDENCY = "dependency_missing"
STATUS_NO_VIDEO = "no_video_stream"

ALL_STATUSES = (
    STATUS_OK,
    STATUS_MISSING,
    STATUS_EMPTY,
    STATUS_CORRUPT,
    STATUS_UNSUPPORTED,
    STATUS_DEPENDENCY,
    STATUS_NO_VIDEO,
)

_HASH_CHUNK = 1024 * 1024
_MAX_HEADER_BYTES = 256 * 1024 * 1024
_FFPROBE_TIMEOUT = 60

_EXTENSION_FORMAT = {
    ".mp4": "mp4", ".m4v": "mp4", ".3gp": "mp4", ".3g2": "mp4",
    ".mov": "mov",
    ".avi": "avi",
    ".mkv": "matroska",
    ".webm": "webm",
    ".mpg": "mpeg_ps", ".mpeg": "mpeg_ps",
    ".ts": "mpeg_ts", ".mts": "mpeg_ts", ".m2ts": "mpeg_ts",
    ".wmv": "asf", ".asf": "asf",
    ".flv": "flv",
    ".ogv": "ogg",
}

# Container families that are considered the same for extension checks.
_FAMILY = {
    "mp4": "iso", "mov": "iso",
    "matroska": "ebml", "webm": "ebml",
}


class VideoFormatError(ValueError):
    """Raised when a container header is malformed."""


def _ffprobe_path():
    return shutil.which("ffprobe")


def available_video_backends():
    """Which optional backends can be used (no import side effects)."""
    result = {"ffprobe": _ffprobe_path() is not None}
    for name in ("cv2", "av"):
        try:
            result[name] = find_spec(name) is not None
        except (ImportError, ValueError):
            result[name] = False
    return result


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while True:
            chunk = handle.read(_HASH_CHUNK)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def sniff_video_format(header):
    """Container name from the first bytes of a file, or None."""
    if len(header) >= 12 and header[4:8] == b"ftyp":
        brand = header[8:12]
        return "mov" if brand == b"qt  " else "mp4"
    if len(header) >= 8 and header[4:8] in (b"moov", b"mdat", b"wide",
                                            b"free", b"skip", b"pnot"):
        return "mov"
    if len(header) >= 12 and header[:4] == b"RIFF" and header[8:12] in (
            b"AVI ", b"AVIX"):
        return "avi"
    if header[:4] == b"\x1a\x45\xdf\xa3":
        doc_type = _ebml_doc_type(header)
        return "webm" if doc_type == "webm" else "matroska"
    if header[:4] == b"\x00\x00\x01\xba":
        return "mpeg_ps"
    if (len(header) >= 377 and header[0] == 0x47 and header[188] == 0x47
            and header[376] == 0x47):
        return "mpeg_ts"
    if header[:3] == b"FLV":
        return "flv"
    if header[:4] == b"\x30\x26\xb2\x75":
        return "asf"
    if header[:4] == b"OggS":
        return "ogg"
    return None


def empty_video_record(path):
    """Blank inspection record (all metadata None)."""
    path = Path(path) if path is not None else None
    return {
        "video_path": str(path) if path is not None else None,
        "extension": path.suffix.lower() if path is not None else None,
        "size_bytes": None,
        "status": None,
        "error": None,
        "flags": [],
        "backend": None,
        "container": None,
        "video_codec": None,
        "audio_codec": None,
        "video_streams": 0,
        "audio_streams": 0,
        "has_audio": None,
        "width": None,
        "height": None,
        "rotation": None,
        "display_width": None,
        "display_height": None,
        "fps": None,
        "fps_mode": None,
        "num_frames": None,
        "duration_seconds": None,
        "bit_rate": None,
        "sha256": None,
    }


def _clean_float(value):
    if value is None:
        return None
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(value) or math.isinf(value):
        return None
    return value


def _normalize_rotation(value):
    if value is None:
        return 0
    value = int(round(float(value))) % 360
    return min((0, 90, 180, 270, 360), key=lambda r: abs(r - value)) % 360


# ---------------------------------------------------------------------------
# ISO base media (MP4 / MOV)
# ---------------------------------------------------------------------------

def _iter_boxes(data, start=0, end=None):
    """Yield (type, payload_start, payload_end) for boxes in ``data``."""
    end = len(data) if end is None else end
    offset = start
    while offset + 8 <= end:
        size, kind = struct.unpack(">I4s", data[offset:offset + 8])
        header = 8
        if size == 1:
            if offset + 16 > end:
                raise VideoFormatError("Truncated 64-bit box header.")
            size = struct.unpack(">Q", data[offset + 8:offset + 16])[0]
            header = 16
        elif size == 0:
            size = end - offset
        if size < header:
            raise VideoFormatError(
                f"Invalid box size {size} for '{kind!r}' at {offset}."
            )
        if offset + size > end:
            raise VideoFormatError(
                f"Box '{kind.decode('latin-1')}' extends past its parent."
            )
        yield kind, offset + header, offset + size
        offset += size


def _find_box(data, start, end, kind):
    for box_kind, payload_start, payload_end in _iter_boxes(data, start, end):
        if box_kind == kind:
            return payload_start, payload_end
    return None


def _scan_top_level_boxes(handle, file_size):
    """Top-level boxes: list of (type, offset, size, header) from the file."""
    boxes = []
    offset = 0
    while offset + 8 <= file_size:
        handle.seek(offset)
        head = handle.read(16)
        size, kind = struct.unpack(">I4s", head[:8])
        header = 8
        if size == 1:
            if len(head) < 16:
                raise VideoFormatError("Truncated 64-bit box header.")
            size = struct.unpack(">Q", head[8:16])[0]
            header = 16
        elif size == 0:
            size = file_size - offset
        if size < header:
            raise VideoFormatError(
                f"Invalid top-level box size {size} at offset {offset}."
            )
        boxes.append((kind, offset, size, header))
        offset += size
    return boxes


def _rotation_from_matrix(matrix_bytes):
    a, b, _u, c, d = struct.unpack(">iiiii", matrix_bytes[:20])
    if a == 0 and b == 0:
        return 0
    angle = math.degrees(math.atan2(b / 65536.0, a / 65536.0))
    return _normalize_rotation(angle)


def _parse_tkhd(data, start, end):
    version = data[start]
    id_offset = start + (20 if version == 1 else 12)
    track_id = None
    if id_offset + 4 <= end:
        track_id = struct.unpack(">I", data[id_offset:id_offset + 4])[0]
    # version 0: 4 (ver/flags) + 20 (times, id, reserved, duration)
    #            + 8 reserved + 8 (layer, group, volume, reserved) = 40
    # version 1: 4 + 32 + 8 + 8 = 52
    matrix_offset = start + (52 if version == 1 else 40)
    if matrix_offset + 44 > end:
        raise VideoFormatError("tkhd box is too short.")
    matrix = data[matrix_offset:matrix_offset + 36]
    width_fixed, height_fixed = struct.unpack(
        ">II", data[matrix_offset + 36:matrix_offset + 44]
    )
    return {
        "track_id": track_id,
        "rotation": _rotation_from_matrix(matrix),
        "width": width_fixed / 65536.0,
        "height": height_fixed / 65536.0,
    }


def _parse_mdhd(data, start, end):
    version = data[start]
    if version == 1:
        if start + 4 + 28 > end:
            raise VideoFormatError("mdhd box is too short.")
        timescale, duration = struct.unpack(
            ">IQ", data[start + 20:start + 32]
        )
    else:
        if start + 4 + 16 > end:
            raise VideoFormatError("mdhd box is too short.")
        timescale, duration = struct.unpack(
            ">II", data[start + 12:start + 20]
        )
    return timescale, duration


def _parse_mvhd(data, start, end):
    return _parse_mdhd(data, start, end)


def _parse_stsd(data, start, end, handler):
    if start + 8 > end:
        raise VideoFormatError("stsd box is too short.")
    count = struct.unpack(">I", data[start + 4:start + 8])[0]
    if count == 0:
        return {"codec": None}
    entry_start = start + 8
    if entry_start + 8 > end:
        raise VideoFormatError("stsd entry is truncated.")
    entry_size, fourcc = struct.unpack(
        ">I4s", data[entry_start:entry_start + 8]
    )
    codec = fourcc.decode("latin-1").strip() or None
    result = {"codec": codec}
    if handler == "vide" and entry_start + 36 <= end:
        width, height = struct.unpack(
            ">HH", data[entry_start + 32:entry_start + 36]
        )
        result["width"] = width
        result["height"] = height
    if codec in ("encv", "enca"):
        result["encrypted"] = True
    return result


def _parse_stts(data, start, end):
    if start + 8 > end:
        raise VideoFormatError("stts box is too short.")
    count = struct.unpack(">I", data[start + 4:start + 8])[0]
    if start + 8 + count * 8 > end:
        raise VideoFormatError("stts table is truncated.")
    entries = []
    for index in range(count):
        offset = start + 8 + index * 8
        entries.append(struct.unpack(">II", data[offset:offset + 8]))
    return entries


def _parse_stsz_count(data, start, end):
    if start + 12 > end:
        return None
    return struct.unpack(">I", data[start + 8:start + 12])[0]


def _frame_timing(entries, timescale):
    """(num_frames, fps, fps_mode) from stts entries."""
    frames = sum(count for count, _delta in entries)
    total = sum(count * delta for count, delta in entries)
    if frames == 0 or total == 0 or not timescale:
        return frames, None, None
    fps = frames * timescale / total
    # The final sample often has a different duration; ignore a trailing
    # single-sample run when deciding constant vs variable frame rate.
    core = list(entries)
    if len(core) > 1 and core[-1][0] == 1:
        core = core[:-1]
    deltas = {delta for count, delta in core if count}
    mode = "constant" if len(deltas) <= 1 else "variable"
    if mode == "constant" and core:
        fps = timescale / core[0][1] if core[0][1] else fps
    return frames, fps, mode


def _parse_trak(data, start, end):
    track = {"handler": None}
    tkhd = _find_box(data, start, end, b"tkhd")
    if tkhd:
        track.update(_parse_tkhd(data, *tkhd))
    mdia = _find_box(data, start, end, b"mdia")
    if not mdia:
        return track
    mdhd = _find_box(data, mdia[0], mdia[1], b"mdhd")
    if mdhd:
        track["timescale"], track["media_duration"] = _parse_mdhd(
            data, *mdhd)
    hdlr = _find_box(data, mdia[0], mdia[1], b"hdlr")
    if hdlr and hdlr[0] + 12 <= hdlr[1]:
        track["handler"] = data[hdlr[0] + 8:hdlr[0] + 12].decode("latin-1")
    minf = _find_box(data, mdia[0], mdia[1], b"minf")
    stbl = _find_box(data, minf[0], minf[1], b"stbl") if minf else None
    if not stbl:
        return track
    stsd = _find_box(data, stbl[0], stbl[1], b"stsd")
    if stsd:
        sample = _parse_stsd(data, stsd[0], stsd[1], track["handler"])
        track["codec"] = sample.get("codec")
        if sample.get("width"):
            track["sample_width"] = sample["width"]
            track["sample_height"] = sample["height"]
        if sample.get("encrypted"):
            track["encrypted"] = True
    stts = _find_box(data, stbl[0], stbl[1], b"stts")
    if stts:
        track["stts"] = _parse_stts(data, *stts)
    stsz = _find_box(data, stbl[0], stbl[1], b"stsz")
    if stsz:
        track["sample_count"] = _parse_stsz_count(data, *stsz)
    return track


def _parse_trex(data, start, end):
    """Default sample duration per track id from ``mvex/trex``."""
    defaults = {}
    mvex = _find_box(data, start, end, b"mvex")
    if not mvex:
        return defaults
    for kind, b_start, b_end in _iter_boxes(data, *mvex):
        if kind == b"trex" and b_start + 16 <= b_end:
            track_id, _index, duration = struct.unpack(
                ">III", data[b_start + 4:b_start + 16])
            defaults[track_id] = duration
    return defaults


def _parse_moof(data, trex_defaults):
    """{track_id: [sample_count, total_duration, durations]} from one moof."""
    result = {}
    for kind, t_start, t_end in _iter_boxes(data):
        if kind != b"traf":
            continue
        track_id = None
        default_duration = None
        for sub, s_start, s_end in _iter_boxes(data, t_start, t_end):
            if sub == b"tfhd" and s_start + 8 <= s_end:
                flags = struct.unpack(">I", data[s_start:s_start + 4])[0]
                flags &= 0xFFFFFF
                track_id = struct.unpack(">I", data[s_start + 4:s_start + 8])[0]
                offset = s_start + 8
                if flags & 0x01:
                    offset += 8
                if flags & 0x02:
                    offset += 4
                if flags & 0x08 and offset + 4 <= s_end:
                    default_duration = struct.unpack(
                        ">I", data[offset:offset + 4])[0]
            elif sub == b"trun" and s_start + 8 <= s_end:
                flags = struct.unpack(">I", data[s_start:s_start + 4])[0]
                flags &= 0xFFFFFF
                count = struct.unpack(">I", data[s_start + 4:s_start + 8])[0]
                offset = s_start + 8
                if flags & 0x01:
                    offset += 4
                if flags & 0x04:
                    offset += 4
                fields = sum(4 for bit in (0x100, 0x200, 0x400, 0x800)
                             if flags & bit)
                if default_duration is None:
                    default_duration = trex_defaults.get(track_id, 0)
                entry = result.setdefault(track_id, [0, 0, set()])
                entry[0] += count
                if flags & 0x100:
                    for index in range(count):
                        position = offset + index * fields
                        if position + 4 > s_end:
                            raise VideoFormatError("trun table is truncated.")
                        value = struct.unpack(
                            ">I", data[position:position + 4])[0]
                        entry[1] += value
                        entry[2].add(value)
                else:
                    entry[1] += count * (default_duration or 0)
                    entry[2].add(default_duration or 0)
    return result


def parse_iso_media(path):
    """Parse MP4/MOV metadata (``moov`` box) without decoding samples."""
    path = Path(path)
    file_size = path.stat().st_size
    flags = []
    with path.open("rb") as handle:
        try:
            boxes = _scan_top_level_boxes(handle, file_size)
        except struct.error as exc:
            raise VideoFormatError(f"Malformed top-level box: {exc}") from exc
        kinds = [kind for kind, *_rest in boxes]
        moov = next((b for b in boxes if b[0] == b"moov"), None)
        if moov is None:
            if any(offset + size > file_size
                   for _kind, offset, size, _h in boxes):
                raise VideoFormatError(
                    "No 'moov' box found and the file is truncated "
                    "(incomplete download or recording?)."
                )
            raise VideoFormatError("No 'moov' box found.")
        kind, offset, size, header = moov
        if offset + size > file_size:
            raise VideoFormatError("The 'moov' box is truncated.")
        if size > _MAX_HEADER_BYTES:
            raise VideoFormatError("The 'moov' box is unreasonably large.")
        handle.seek(offset + header)
        moov_data = handle.read(size - header)
    for kind, offset, size, _header in boxes:
        if offset + size > file_size:
            flags.append("truncated_data")
            break
    fragments = {}
    if b"moof" in kinds:
        flags.append("fragmented")
        trex_defaults = _parse_trex(moov_data, 0, len(moov_data))
        with path.open("rb") as handle:
            for kind, offset, size, header in boxes:
                if kind != b"moof" or offset + size > file_size:
                    continue
                if size > _MAX_HEADER_BYTES:
                    raise VideoFormatError("A 'moof' box is too large.")
                handle.seek(offset + header)
                moof = handle.read(size - header)
                for track_id, (count, total, deltas) in _parse_moof(
                        moof, trex_defaults).items():
                    entry = fragments.setdefault(track_id, [0, 0, set()])
                    entry[0] += count
                    entry[1] += total
                    entry[2] |= deltas
    if b"mdat" not in kinds:
        flags.append("no_media_data")
    if kinds and kinds[0] != b"ftyp" and b"ftyp" in kinds:
        flags.append("ftyp_not_first")
    moov_index = kinds.index(b"moov")
    if b"mdat" in kinds and kinds.index(b"mdat") < moov_index:
        flags.append("moov_at_end")

    movie_duration = None
    mvhd = _find_box(moov_data, 0, len(moov_data), b"mvhd")
    if mvhd:
        timescale, duration = _parse_mvhd(moov_data, *mvhd)
        if timescale:
            movie_duration = duration / timescale
    tracks = [
        _parse_trak(moov_data, start, end)
        for kind, start, end in _iter_boxes(moov_data)
        if kind == b"trak"
    ]
    for track in tracks:
        fragment = fragments.get(track.get("track_id"))
        if fragment:
            track["fragment_samples"] = fragment[0]
            track["fragment_duration"] = fragment[1]
            track["fragment_deltas"] = sorted(fragment[2])
    return {"tracks": tracks, "movie_duration": movie_duration,
            "flags": flags}


def _inspect_iso(path, record):
    info = parse_iso_media(path)
    record["backend"] = "builtin_iso"
    record["flags"].extend(info["flags"])
    videos = [t for t in info["tracks"] if t.get("handler") == "vide"]
    audios = [t for t in info["tracks"] if t.get("handler") == "soun"]
    record["video_streams"] = len(videos)
    record["audio_streams"] = len(audios)
    record["has_audio"] = bool(audios)
    if audios:
        record["audio_codec"] = audios[0].get("codec")
    if not videos:
        record["status"] = STATUS_NO_VIDEO
        record["error"] = "The file has no video track."
        record["duration_seconds"] = _clean_float(info["movie_duration"])
        return record
    if len(videos) > 1:
        record["flags"].append("multiple_video_streams")
    track = videos[0]
    record["video_codec"] = track.get("codec")
    if track.get("encrypted"):
        record["flags"].append("encrypted")
    width = track.get("sample_width") or track.get("width")
    height = track.get("sample_height") or track.get("height")
    record["width"] = int(round(width)) if width else None
    record["height"] = int(round(height)) if height else None
    record["rotation"] = int(track.get("rotation") or 0)
    timescale = track.get("timescale")
    entries = track.get("stts") or []
    frames, fps, mode = _frame_timing(entries, timescale)
    if not frames and track.get("sample_count"):
        frames = track["sample_count"]
    record["num_frames"] = int(frames) if frames else 0
    record["fps"] = _clean_float(fps)
    record["fps_mode"] = mode
    duration = None
    if timescale and track.get("media_duration"):
        duration = track["media_duration"] / timescale
    if not duration:
        duration = info["movie_duration"]
    if track.get("fragment_samples"):
        record["num_frames"] = (record["num_frames"] or 0) + int(
            track["fragment_samples"])
        if timescale and track.get("fragment_duration"):
            fragment_seconds = track["fragment_duration"] / timescale
            duration = (duration or 0) + fragment_seconds
            if duration:
                record["fps"] = _clean_float(record["num_frames"] / duration)
            deltas = [d for d in track.get("fragment_deltas", []) if d]
            record["fps_mode"] = (
                "constant" if len(deltas) <= 1 else "variable")
    record["duration_seconds"] = _clean_float(duration) or None
    if "fragmented" in record["flags"] and not record["num_frames"]:
        record["num_frames"] = None
        record["flags"].append("frame_count_unknown")
    return _finish_record(record)


# ---------------------------------------------------------------------------
# AVI (RIFF)
# ---------------------------------------------------------------------------

_WAVE_TAGS = {
    0x0001: "pcm_s16le", 0x0003: "pcm_f32le", 0x0055: "mp3",
    0x00FF: "aac", 0x2000: "ac3", 0x0050: "mp2", 0x0161: "wmav2",
    0x1610: "aac",
}


def _riff_chunks(data, start, end):
    offset = start
    while offset + 8 <= end:
        kind, size = struct.unpack("<4sI", data[offset:offset + 8])
        payload_start = offset + 8
        payload_end = payload_start + size
        yield kind, payload_start, min(payload_end, end), payload_end > end
        offset = payload_end + (size & 1)


def parse_avi_header(path):
    """Parse the AVI ``hdrl`` list (avih, strh, strf) without decoding."""
    path = Path(path)
    file_size = path.stat().st_size
    flags = []
    with path.open("rb") as handle:
        head = handle.read(12)
        if len(head) < 12 or head[:4] != b"RIFF" or head[8:12] != b"AVI ":
            raise VideoFormatError("Not a RIFF/AVI file.")
        riff_size = struct.unpack("<I", head[4:8])[0]
        if riff_size + 8 > file_size:
            flags.append("truncated_data")
        hdrl = None
        has_movi = False
        has_index = False
        offset = 12
        while offset + 12 <= file_size:
            handle.seek(offset)
            chunk_head = handle.read(12)
            kind, size = struct.unpack("<4sI", chunk_head[:8])
            if kind == b"LIST" and chunk_head[8:12] == b"hdrl":
                if size > _MAX_HEADER_BYTES:
                    raise VideoFormatError("AVI header list is too large.")
                handle.seek(offset + 12)
                hdrl = handle.read(size - 4)
                if len(hdrl) < size - 4:
                    raise VideoFormatError("AVI header list is truncated.")
            elif kind == b"LIST" and chunk_head[8:12] == b"movi":
                has_movi = True
            elif kind == b"idx1":
                has_index = True
            offset += 8 + size + (size & 1)
    if hdrl is None:
        raise VideoFormatError("AVI 'hdrl' header list not found.")
    if not has_movi:
        flags.append("no_media_data")
    elif not has_index:
        flags.append("no_index")

    main = None
    streams = []
    total_frames_odml = None
    for kind, start, end, _cut in _riff_chunks(hdrl, 0, len(hdrl)):
        if kind == b"avih" and end - start >= 40:
            values = struct.unpack("<10I", hdrl[start:start + 40])
            main = {
                "usec_per_frame": values[0],
                "total_frames": values[4],
                "streams": values[6],
                "width": values[8],
                "height": values[9],
            }
        elif kind == b"LIST" and hdrl[start:start + 4] == b"strl":
            stream = {}
            for sub, s_start, s_end, _c in _riff_chunks(hdrl, start + 4, end):
                if sub == b"strh" and s_end - s_start >= 36:
                    fcc_type = hdrl[s_start:s_start + 4]
                    handler = hdrl[s_start + 4:s_start + 8]
                    scale, rate, _start, length = struct.unpack(
                        "<IIII", hdrl[s_start + 20:s_start + 36]
                    )
                    stream.update({
                        "type": fcc_type.decode("latin-1"),
                        "handler": handler.decode("latin-1"),
                        "scale": scale, "rate": rate, "length": length,
                    })
                elif sub == b"strf":
                    stream["strf"] = hdrl[s_start:s_end]
            streams.append(stream)
        elif kind == b"LIST" and hdrl[start:start + 4] == b"odml":
            for sub, s_start, s_end, _c in _riff_chunks(hdrl, start + 4, end):
                if sub == b"dmlh" and s_end - s_start >= 4:
                    total_frames_odml = struct.unpack(
                        "<I", hdrl[s_start:s_start + 4])[0]
    if main is None:
        raise VideoFormatError("AVI main header 'avih' not found.")
    return {"main": main, "streams": streams, "flags": flags,
            "total_frames_odml": total_frames_odml}


def _avi_video_codec(stream):
    strf = stream.get("strf") or b""
    if len(strf) >= 20:
        width, height = struct.unpack("<ii", strf[4:12])
        compression = strf[16:20]
        if compression == b"\x00\x00\x00\x00":
            codec = "rawvideo"
        elif compression == b"\x01\x00\x00\x00":
            codec = "rle8"
        else:
            codec = compression.decode("latin-1").strip() or None
        return codec, abs(width), abs(height)
    handler = (stream.get("handler") or "").strip()
    return handler or None, None, None


def _inspect_avi(path, record):
    info = parse_avi_header(path)
    record["backend"] = "builtin_avi"
    record["flags"].extend(info["flags"])
    videos = [s for s in info["streams"] if s.get("type") == "vids"]
    audios = [s for s in info["streams"] if s.get("type") == "auds"]
    record["video_streams"] = len(videos)
    record["audio_streams"] = len(audios)
    record["has_audio"] = bool(audios)
    if audios:
        strf = audios[0].get("strf") or b""
        if len(strf) >= 2:
            tag = struct.unpack("<H", strf[:2])[0]
            record["audio_codec"] = _WAVE_TAGS.get(tag, f"0x{tag:04x}")
    if not videos:
        record["status"] = STATUS_NO_VIDEO
        record["error"] = "The file has no video stream."
        return record
    if len(videos) > 1:
        record["flags"].append("multiple_video_streams")
    stream = videos[0]
    codec, width, height = _avi_video_codec(stream)
    main = info["main"]
    record["video_codec"] = codec
    record["width"] = int(width or main["width"]) or None
    record["height"] = int(height or main["height"]) or None
    record["rotation"] = 0
    fps = None
    if stream.get("scale") and stream.get("rate"):
        fps = stream["rate"] / stream["scale"]
    elif main["usec_per_frame"]:
        fps = 1_000_000 / main["usec_per_frame"]
    frames = stream.get("length") or info["total_frames_odml"] or main[
        "total_frames"]
    record["fps"] = _clean_float(fps)
    record["fps_mode"] = "constant" if fps else None
    record["num_frames"] = int(frames or 0)
    if fps and frames:
        record["duration_seconds"] = frames / fps
    return _finish_record(record)


# ---------------------------------------------------------------------------
# Matroska / WebM (EBML)
# ---------------------------------------------------------------------------

_EBML_HEADER = 0x1A45DFA3
_SEGMENT = 0x18538067
_INFO = 0x1549A966
_TRACKS = 0x1654AE6B
_CLUSTER = 0x1F43B675
_TRACK_ENTRY = 0xAE
_TRACK_TYPE = 0x83
_CODEC_ID = 0x86
_DEFAULT_DURATION = 0x23E383
_VIDEO = 0xE0
_PIXEL_WIDTH = 0xB0
_PIXEL_HEIGHT = 0xBA
_DISPLAY_WIDTH = 0x54B0
_DISPLAY_HEIGHT = 0x54BA
_TIMECODE_SCALE = 0x2AD7B1
_DURATION = 0x4489
_DOC_TYPE = 0x4282
_FLAG_ENABLED = 0xB9
_PROJECTION = 0x7670
_PROJECTION_ROLL = 0x7675

_MKV_VIDEO_CODECS = {
    "V_MPEG4/ISO/AVC": "h264", "V_MPEGH/ISO/HEVC": "hevc", "V_VP8": "vp8",
    "V_VP9": "vp9", "V_AV1": "av1", "V_MJPEG": "mjpeg",
    "V_MPEG4/ISO/ASP": "mpeg4", "V_MPEG2": "mpeg2video",
    "V_UNCOMPRESSED": "rawvideo", "V_THEORA": "theora",
}
_MKV_AUDIO_CODECS = {
    "A_OPUS": "opus", "A_VORBIS": "vorbis", "A_AAC": "aac", "A_MPEG/L3": "mp3",
    "A_AC3": "ac3", "A_FLAC": "flac", "A_PCM/INT/LIT": "pcm",
}


def _read_vint(data, offset, keep_marker):
    if offset >= len(data):
        raise VideoFormatError("Unexpected end of EBML data.")
    first = data[offset]
    if first == 0:
        raise VideoFormatError("Invalid EBML variable-size integer.")
    length = 1
    mask = 0x80
    while not first & mask:
        mask >>= 1
        length += 1
    if offset + length > len(data):
        raise VideoFormatError("Truncated EBML variable-size integer.")
    raw = data[offset:offset + length]
    value = int.from_bytes(raw, "big")
    unknown = False
    if not keep_marker:
        value &= (1 << (7 * length)) - 1
        unknown = value == (1 << (7 * length)) - 1
    return value, length, unknown


def _iter_ebml(data, start, end):
    offset = start
    while offset < end:
        element_id, id_len, _u = _read_vint(data, offset, True)
        size, size_len, unknown = _read_vint(data, offset + id_len, False)
        payload_start = offset + id_len + size_len
        payload_end = end if unknown else payload_start + size
        yield element_id, payload_start, payload_end, unknown
        if unknown:
            return
        offset = payload_end


def _ebml_uint_value(data, start, end):
    return int.from_bytes(data[start:end], "big") if end > start else 0


def _ebml_float_value(data, start, end):
    size = end - start
    if size == 4:
        return struct.unpack(">f", data[start:end])[0]
    if size == 8:
        return struct.unpack(">d", data[start:end])[0]
    return None


def _ebml_string(data, start, end):
    return data[start:end].split(b"\x00")[0].decode("utf-8", "replace")


def _ebml_doc_type(header):
    try:
        for element_id, start, end, _u in _iter_ebml(header, 0, len(header)):
            if element_id == _EBML_HEADER:
                end = min(end, len(header))
                for sub_id, s_start, s_end, _s in _iter_ebml(header, start,
                                                             end):
                    if sub_id == _DOC_TYPE:
                        return _ebml_string(header, s_start, s_end)
            break
    except VideoFormatError:
        return None
    return None


def _parse_mkv_track(data, start, end):
    track = {}
    for element_id, s_start, s_end, _u in _iter_ebml(data, start, end):
        if element_id == _TRACK_TYPE:
            track["type"] = _ebml_uint_value(data, s_start, s_end)
        elif element_id == _CODEC_ID:
            track["codec_id"] = _ebml_string(data, s_start, s_end)
        elif element_id == _DEFAULT_DURATION:
            track["default_duration"] = _ebml_uint_value(data, s_start, s_end)
        elif element_id == _FLAG_ENABLED:
            track["enabled"] = _ebml_uint_value(data, s_start, s_end)
        elif element_id == _VIDEO:
            for v_id, v_start, v_end, _v in _iter_ebml(data, s_start, s_end):
                if v_id == _PIXEL_WIDTH:
                    track["width"] = _ebml_uint_value(data, v_start, v_end)
                elif v_id == _PIXEL_HEIGHT:
                    track["height"] = _ebml_uint_value(data, v_start, v_end)
                elif v_id == _DISPLAY_WIDTH:
                    track["display_width"] = _ebml_uint_value(
                        data, v_start, v_end)
                elif v_id == _DISPLAY_HEIGHT:
                    track["display_height"] = _ebml_uint_value(
                        data, v_start, v_end)
                elif v_id == _PROJECTION:
                    for p_id, p_start, p_end, _p in _iter_ebml(
                            data, v_start, v_end):
                        if p_id == _PROJECTION_ROLL:
                            track["roll"] = _ebml_float_value(
                                data, p_start, p_end)
    return track


def parse_matroska_header(path, max_scan_bytes=64 * 1024 * 1024):
    """Parse Matroska/WebM Info and Tracks without reading clusters."""
    path = Path(path)
    file_size = path.stat().st_size
    flags = []
    with path.open("rb") as handle:
        data = handle.read(min(file_size, max_scan_bytes))
    doc_type = None
    info = {"timecode_scale": 1_000_000, "duration": None}
    tracks = []
    segment_found = False
    for element_id, start, end, unknown in _iter_ebml(data, 0, len(data)):
        if element_id == _EBML_HEADER:
            for sub_id, s_start, s_end, _u in _iter_ebml(
                    data, start, min(end, len(data))):
                if sub_id == _DOC_TYPE:
                    doc_type = _ebml_string(data, s_start, s_end)
            continue
        if element_id != _SEGMENT:
            continue
        segment_found = True
        if unknown:
            flags.append("unknown_segment_size")
        elif end > file_size:
            flags.append("truncated_data")
        seg_end = min(end, len(data))
        try:
            for child_id, c_start, c_end, _cu in _iter_ebml(data, start,
                                                            seg_end):
                if c_end > len(data) and child_id in (_INFO, _TRACKS):
                    raise VideoFormatError(
                        "Matroska header element is truncated.")
                if child_id == _INFO:
                    for i_id, i_start, i_end, _iu in _iter_ebml(
                            data, c_start, c_end):
                        if i_id == _TIMECODE_SCALE:
                            info["timecode_scale"] = _ebml_uint_value(
                                data, i_start, i_end) or 1_000_000
                        elif i_id == _DURATION:
                            info["duration"] = _ebml_float_value(
                                data, i_start, i_end)
                elif child_id == _TRACKS:
                    for t_id, t_start, t_end, _tu in _iter_ebml(
                            data, c_start, c_end):
                        if t_id == _TRACK_ENTRY:
                            tracks.append(_parse_mkv_track(
                                data, t_start, t_end))
                elif child_id == _CLUSTER:
                    break
        except VideoFormatError:
            if not tracks:
                raise
            flags.append("truncated_data")
        break
    if not segment_found:
        raise VideoFormatError("Matroska Segment element not found.")
    if not tracks:
        raise VideoFormatError("Matroska Tracks element not found.")
    return {"doc_type": doc_type, "info": info, "tracks": tracks,
            "flags": flags}


def _inspect_matroska(path, record):
    info = parse_matroska_header(path)
    record["backend"] = "builtin_matroska"
    record["flags"].extend(info["flags"])
    if info["doc_type"] == "webm":
        record["container"] = "webm"
    videos = [t for t in info["tracks"] if t.get("type") == 1]
    audios = [t for t in info["tracks"] if t.get("type") == 2]
    record["video_streams"] = len(videos)
    record["audio_streams"] = len(audios)
    record["has_audio"] = bool(audios)
    if audios:
        codec_id = audios[0].get("codec_id")
        record["audio_codec"] = _MKV_AUDIO_CODECS.get(codec_id, codec_id)
    scale = info["info"]["timecode_scale"]
    duration = info["info"]["duration"]
    if duration is not None:
        record["duration_seconds"] = _clean_float(duration * scale / 1e9)
    if not videos:
        record["status"] = STATUS_NO_VIDEO
        record["error"] = "The file has no video track."
        return record
    if len(videos) > 1:
        record["flags"].append("multiple_video_streams")
    track = videos[0]
    codec_id = track.get("codec_id")
    record["video_codec"] = _MKV_VIDEO_CODECS.get(codec_id, codec_id)
    record["width"] = track.get("width")
    record["height"] = track.get("height")
    roll = track.get("roll")
    record["rotation"] = _normalize_rotation(-roll if roll else 0)
    default_duration = track.get("default_duration")
    if default_duration:
        record["fps"] = _clean_float(1e9 / default_duration)
        record["fps_mode"] = "constant"
    if record["duration_seconds"] is None:
        record["flags"].append("duration_unknown")
    if record["fps"] and record["duration_seconds"]:
        record["num_frames"] = int(round(
            record["duration_seconds"] * record["fps"]))
        record["flags"].append("frame_count_estimated")
    else:
        record["flags"].append("frame_count_unknown")
    return _finish_record(record)


# ---------------------------------------------------------------------------
# Optional backends (lazy)
# ---------------------------------------------------------------------------

def _parse_rate(text):
    if text in (None, "", "0/0"):
        return None
    try:
        value = Fraction(str(text))
    except (ValueError, ZeroDivisionError):
        return None
    return float(value) if value > 0 else None


def parse_ffprobe_json(data):
    """Convert ``ffprobe -show_format -show_streams`` JSON to record fields."""
    streams = data.get("streams") or []
    fmt = data.get("format") or {}
    videos = [s for s in streams if s.get("codec_type") == "video"
              and not (s.get("disposition") or {}).get("attached_pic")]
    audios = [s for s in streams if s.get("codec_type") == "audio"]
    result = {
        "container": (fmt.get("format_name") or "").split(",")[0] or None,
        "video_streams": len(videos),
        "audio_streams": len(audios),
        "has_audio": bool(audios),
        "audio_codec": audios[0].get("codec_name") if audios else None,
        "duration_seconds": _clean_float(fmt.get("duration")),
        "bit_rate": _clean_float(fmt.get("bit_rate")),
    }
    if not videos:
        return result
    video = videos[0]
    rotation = 0
    tags = video.get("tags") or {}
    if "rotate" in tags:
        rotation = -float(tags["rotate"])
    for side in video.get("side_data_list") or []:
        if "rotation" in side:
            rotation = float(side["rotation"])
    avg = _parse_rate(video.get("avg_frame_rate"))
    real = _parse_rate(video.get("r_frame_rate"))
    fps = avg or real
    mode = None
    if avg and real:
        mode = "constant" if abs(avg - real) <= 0.01 * real else "variable"
    frames = video.get("nb_frames")
    duration = _clean_float(video.get("duration")) or result[
        "duration_seconds"]
    estimated = False
    try:
        frames = int(frames) if frames not in (None, "", "N/A") else None
    except ValueError:
        frames = None
    if frames is None and fps and duration:
        frames = int(round(fps * duration))
        estimated = True
    result.update({
        "video_codec": video.get("codec_name"),
        "width": video.get("width"),
        "height": video.get("height"),
        "rotation": _normalize_rotation(-rotation if rotation else 0),
        "fps": _clean_float(fps),
        "fps_mode": mode,
        "num_frames": frames,
        "duration_seconds": duration,
        "frame_count_estimated": estimated,
    })
    return result


def _probe_ffprobe(path):
    executable = _ffprobe_path()
    completed = subprocess.run(
        [executable, "-v", "error", "-print_format", "json",
         "-show_format", "-show_streams", str(path)],
        capture_output=True, timeout=_FFPROBE_TIMEOUT, check=False,
    )
    if completed.returncode != 0:
        message = completed.stderr.decode("utf-8", "replace").strip()
        raise VideoFormatError(f"ffprobe failed: {message[:300]}")
    return parse_ffprobe_json(json.loads(completed.stdout.decode("utf-8")))


def _probe_cv2(path):
    cv2 = import_module("cv2")
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise VideoFormatError("OpenCV could not open the file.")
        fps = _clean_float(capture.get(cv2.CAP_PROP_FPS)) or None
        frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fourcc = int(capture.get(cv2.CAP_PROP_FOURCC) or 0)
        codec = "".join(chr((fourcc >> (8 * i)) & 0xFF) for i in range(4))
        result = {
            "video_streams": 1,
            "audio_streams": None,
            "has_audio": None,
            "video_codec": codec.strip("\x00 ") or None,
            "width": int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0) or None,
            "height": int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
            or None,
            "rotation": 0,
            "fps": fps,
            "fps_mode": None,
            "num_frames": frames if frames > 0 else None,
            "frame_count_estimated": True,
        }
        if fps and frames > 0:
            result["duration_seconds"] = frames / fps
        return result
    finally:
        capture.release()


def _probe_av(path):
    av = import_module("av")
    with av.open(str(path)) as container:
        videos = list(container.streams.video)
        audios = list(container.streams.audio)
        result = {
            "container": container.format.name.split(",")[0],
            "video_streams": len(videos),
            "audio_streams": len(audios),
            "has_audio": bool(audios),
            "audio_codec": audios[0].codec_context.name if audios else None,
        }
        if container.duration:
            result["duration_seconds"] = container.duration / 1_000_000
        if videos:
            stream = videos[0]
            fps = _clean_float(stream.average_rate) if stream.average_rate \
                else None
            frames = int(stream.frames or 0) or None
            if stream.duration and stream.time_base:
                result["duration_seconds"] = float(
                    stream.duration * stream.time_base)
            estimated = False
            if frames is None and fps and result.get("duration_seconds"):
                frames = int(round(fps * result["duration_seconds"]))
                estimated = True
            result.update({
                "video_codec": stream.codec_context.name,
                "width": stream.codec_context.width,
                "height": stream.codec_context.height,
                "rotation": 0,
                "fps": fps,
                "fps_mode": None,
                "num_frames": frames,
                "frame_count_estimated": estimated,
            })
        return result


_PROBES = {"ffprobe": _probe_ffprobe, "cv2": _probe_cv2, "av": _probe_av}


def _inspect_with_backend(path, record):
    available = available_video_backends()
    errors = []
    for name in OPTIONAL_BACKENDS:
        if not available.get(name):
            continue
        try:
            result = _PROBES[name](path)
        except (ImportError, OSError, subprocess.SubprocessError) as exc:
            errors.append(f"{name}: {type(exc).__name__}: {exc}")
            continue
        except (VideoFormatError, ValueError, KeyError) as exc:
            record["backend"] = name
            record["status"] = STATUS_CORRUPT
            record["error"] = str(exc)
            return record
        record["backend"] = name
        estimated = result.pop("frame_count_estimated", False)
        container = result.pop("container", None)
        if container and not record["container"]:
            record["container"] = container
        for key, value in result.items():
            record[key] = value
        if estimated and record.get("num_frames") is not None:
            record["flags"].append("frame_count_estimated")
        if not record["video_streams"]:
            record["status"] = STATUS_NO_VIDEO
            record["error"] = "The file has no video stream."
            return record
        return _finish_record(record)
    record["status"] = STATUS_DEPENDENCY
    record["error"] = (
        "No optional video backend is available for this container. "
        "Install FFmpeg (ffprobe on PATH), opencv-python, or av."
        + (f" Errors: {'; '.join(errors)}" if errors else "")
    )
    return record


def _finish_record(record):
    width, height = record.get("width"), record.get("height")
    rotation = record.get("rotation") or 0
    if width and height:
        if rotation in (90, 270):
            record["display_width"], record["display_height"] = height, width
        else:
            record["display_width"], record["display_height"] = width, height
    if rotation:
        record["flags"].append("rotated")
    if record.get("fps") is not None:
        record["fps"] = round(float(record["fps"]), 3)
    if record.get("fps_mode") == "variable":
        record["flags"].append("variable_frame_rate")
    duration = record.get("duration_seconds")
    if duration and record.get("size_bytes") and record.get("bit_rate") is None:
        record["bit_rate"] = record["size_bytes"] * 8 / duration
    if record.get("num_frames") == 0:
        record["status"] = STATUS_EMPTY
        record["error"] = "Video stream contains no frames."
    elif not width or not height:
        record["status"] = STATUS_CORRUPT
        record["error"] = "Video stream has no frame size."
    else:
        record["status"] = STATUS_OK
    return record


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def inspect_video_file(path, compute_hash=True, use_backend_for_native=False):
    """Inspect one video file without modifying or decoding it.

    ``status`` is one of ``ok``, ``missing``, ``empty``, ``corrupt``,
    ``unsupported_format``, ``dependency_missing``, or ``no_video_stream``.
    ``flags`` holds non-fatal observations such as ``truncated_data``,
    ``variable_frame_rate``, ``rotated``, or ``extension_mismatch``.
    ``use_backend_for_native=True`` asks an optional backend (if any)
    instead of the built-in parsers for MP4/MOV/AVI/MKV/WebM.
    """
    path = Path(path)
    record = empty_video_record(path)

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
        header = handle.read(4096)

    sniffed = sniff_video_format(header)
    expected = _EXTENSION_FORMAT.get(record["extension"])
    if sniffed is not None and expected is not None:
        if _FAMILY.get(sniffed, sniffed) != _FAMILY.get(expected, expected):
            record["flags"].append("extension_mismatch")

    container = sniffed or expected
    record["container"] = container

    if sniffed is None:
        if record["extension"] in SUPPORTED_VIDEO_EXTENSIONS:
            if record["extension"] in NATIVE_EXTENSIONS:
                record["status"] = STATUS_CORRUPT
                record["error"] = (
                    "File content is not a recognized video container."
                )
                return record
        else:
            record["status"] = STATUS_UNSUPPORTED
            record["error"] = (
                f"Unsupported video extension '{record['extension']}'."
            )
            return record

    try:
        native = sniffed in ("mp4", "mov", "avi", "matroska", "webm")
        if native and use_backend_for_native and any(
                available_video_backends().values()):
            return _inspect_with_backend(path, record)
        if sniffed in ("mp4", "mov"):
            return _inspect_iso(path, record)
        if sniffed == "avi":
            return _inspect_avi(path, record)
        if sniffed in ("matroska", "webm"):
            return _inspect_matroska(path, record)
        return _inspect_with_backend(path, record)
    except VideoFormatError as exc:
        record["status"] = STATUS_CORRUPT
        record["error"] = str(exc)
        return record
    except (OSError, struct.error, ValueError, IndexError) as exc:
        record["status"] = STATUS_CORRUPT
        record["error"] = f"{type(exc).__name__}: {exc}"
        return record
