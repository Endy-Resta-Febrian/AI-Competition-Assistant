"""Phase 8.1 - Small synthetic video files for tests and demos.

These writers create tiny, structurally valid container files with the
Python standard library and NumPy only (no encoder, no download):

* ``write_synthetic_avi``: RIFF/AVI with real uncompressed RGB frames
  (``DIB `` / BI_RGB), an optional PCM audio stream, ``idx1`` index.
  The file is fully decodable by any AVI reader.
* ``write_synthetic_mp4``: ISO base media (MP4/MOV) with a complete
  ``moov`` box (mvhd, tkhd, mdhd, hdlr, stsd, stts, stsz) and a dummy
  ``mdat`` payload. Metadata is valid; the sample bytes are NOT real
  H.264 data, so a decoder cannot show frames.
* ``write_synthetic_mkv``: Matroska/WebM EBML header, Info and Tracks
  with a dummy Cluster. Metadata only, like the MP4 writer.

The options that break files on purpose (``truncate``, ``omit_moov``,
``variable_deltas``...) exist to test the inspector's error handling.
Nothing here reads or modifies user data.
"""

import struct
from pathlib import Path

import numpy as np


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _prepare(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _box(kind, payload):
    return struct.pack(">I", 8 + len(payload)) + kind + payload


def _full_box(kind, version, flags, payload):
    return _box(kind, struct.pack(">I", (version << 24) | flags) + payload)


_ROTATION_MATRIX = {
    0: (1, 0, 0, 1),
    90: (0, 1, -1, 0),
    180: (-1, 0, 0, -1),
    270: (0, -1, 1, 0),
}


def _matrix(rotation):
    a, b, c, d = _ROTATION_MATRIX[rotation]
    return struct.pack(
        ">9i",
        a << 16, b << 16, 0,
        c << 16, d << 16, 0,
        0, 0, 1 << 30,
    )


# ---------------------------------------------------------------------------
# MP4 / MOV
# ---------------------------------------------------------------------------

def _mp4_video_trak(width, height, timescale, deltas, duration_ts,
                    rotation, codec, sample_size):
    tkhd = _full_box(b"tkhd", 0, 3, struct.pack(
        ">IIIII", 0, 0, 1, 0, duration_ts
    ) + b"\x00" * 8 + struct.pack(">hhhh", 0, 0, 0, 0)
        + _matrix(rotation)
        + struct.pack(">II", width << 16, height << 16))
    mdhd = _full_box(b"mdhd", 0, 0, struct.pack(
        ">IIII", 0, 0, timescale, duration_ts
    ) + struct.pack(">HH", 0x55C4, 0))
    hdlr = _full_box(b"hdlr", 0, 0, struct.pack(">I", 0) + b"vide"
                     + b"\x00" * 12 + b"VideoHandler\x00")
    entry_body = (
        b"\x00" * 6 + struct.pack(">H", 1)
        + b"\x00" * 16
        + struct.pack(">HH", width, height)
        + struct.pack(">II", 0x00480000, 0x00480000)
        + struct.pack(">I", 0) + struct.pack(">H", 1)
        + b"\x00" * 32
        + struct.pack(">Hh", 0x18, -1)
    )
    stsd = _full_box(b"stsd", 0, 0, struct.pack(">I", 1)
                     + _box(codec, entry_body))
    runs = []
    for delta in deltas:
        if runs and runs[-1][1] == delta:
            runs[-1][0] += 1
        else:
            runs.append([1, delta])
    stts = _full_box(b"stts", 0, 0, struct.pack(">I", len(runs)) + b"".join(
        struct.pack(">II", count, delta) for count, delta in runs
    ))
    stsz = _full_box(b"stsz", 0, 0, struct.pack(
        ">II", sample_size, len(deltas)))
    stbl = _box(b"stbl", stsd + stts + stsz)
    minf = _box(b"minf", stbl)
    mdia = _box(b"mdia", mdhd + hdlr + minf)
    return _box(b"trak", tkhd + mdia)


def _mp4_audio_trak(duration_seconds, sample_rate=16000, codec=b"mp4a"):
    duration_ts = int(round(duration_seconds * sample_rate))
    tkhd = _full_box(b"tkhd", 0, 3, struct.pack(
        ">IIIII", 0, 0, 2, 0, duration_ts
    ) + b"\x00" * 8 + struct.pack(">hhhh", 0, 0, 0x0100, 0)
        + _matrix(0) + struct.pack(">II", 0, 0))
    mdhd = _full_box(b"mdhd", 0, 0, struct.pack(
        ">IIII", 0, 0, sample_rate, duration_ts
    ) + struct.pack(">HH", 0x55C4, 0))
    hdlr = _full_box(b"hdlr", 0, 0, struct.pack(">I", 0) + b"soun"
                     + b"\x00" * 12 + b"SoundHandler\x00")
    entry_body = (
        b"\x00" * 6 + struct.pack(">H", 1) + b"\x00" * 8
        + struct.pack(">HHHH", 1, 16, 0, 0)
        + struct.pack(">I", sample_rate << 16)
    )
    stsd = _full_box(b"stsd", 0, 0, struct.pack(">I", 1)
                     + _box(codec, entry_body))
    frames = max(1, duration_ts // 1024)
    stts = _full_box(b"stts", 0, 0, struct.pack(">III", 1, frames, 1024))
    stbl = _box(b"stbl", stsd + stts)
    mdia = _box(b"mdia", mdhd + hdlr + _box(b"minf", stbl))
    return _box(b"trak", tkhd + mdia)


def write_synthetic_mp4(
    path,
    width=64,
    height=48,
    fps=10.0,
    num_frames=20,
    with_audio=False,
    rotation=0,
    brand="isom",
    codec="avc1",
    variable_deltas=None,
    moov_first=True,
    omit_moov=False,
    truncate=False,
    no_video=False,
    sample_size=64,
    fragments=None,
):
    """Write an MP4/MOV file with a valid ``moov`` box and dummy samples.

    ``fragments`` (list of frame counts) writes a fragmented MP4: empty
    sample tables in ``moov``, ``mvex/trex`` defaults, and one
    ``moof`` + ``mdat`` pair per fragment.

    ``variable_deltas`` (list of per-frame durations in timescale units,
    timescale 1000) creates a variable frame rate track. ``truncate``
    declares an ``mdat`` larger than the bytes written. ``brand='qt  '``
    produces a QuickTime (.mov) file type.
    """
    if rotation not in _ROTATION_MATRIX:
        raise ValueError("rotation must be 0, 90, 180 or 270.")
    path = _prepare(path)
    if variable_deltas is not None:
        timescale = 1000
        deltas = [int(delta) for delta in variable_deltas]
    else:
        timescale = int(round(float(fps) * 1000))
        deltas = [1000] * int(num_frames)
    duration_ts = int(sum(deltas))
    duration_seconds = duration_ts / timescale if timescale else 0.0
    if fragments is not None:
        deltas = []
        duration_ts = 0
        duration_seconds = 0.0

    movie_timescale = 1000
    mvhd = _full_box(b"mvhd", 0, 0, struct.pack(
        ">IIII", 0, 0, movie_timescale,
        int(round(duration_seconds * movie_timescale)),
    ) + struct.pack(">IH", 0x00010000, 0x0100) + b"\x00" * 10
        + _matrix(0) + b"\x00" * 24 + struct.pack(">I", 3))
    traks = b""
    if not no_video:
        traks += _mp4_video_trak(
            int(width), int(height), timescale, deltas, duration_ts,
            int(rotation), codec.encode("ascii")[:4].ljust(4), sample_size,
        )
    if with_audio:
        traks += _mp4_audio_trak(duration_seconds)
    if fragments is not None:
        trex = _full_box(b"trex", 0, 0, struct.pack(">IIIII", 1, 1, 1000,
                                                     sample_size, 0))
        traks += _box(b"mvex", trex)
    moov = _box(b"moov", mvhd + traks)
    brand_bytes = brand.encode("ascii")[:4].ljust(4)
    ftyp = _box(b"ftyp", brand_bytes + struct.pack(">I", 512)
                + brand_bytes + b"mp41")
    payload = bytes(range(256)) * max(1, (sample_size * len(deltas)) // 256)
    if truncate:
        mdat = struct.pack(">I", 8 + len(payload) * 4) + b"mdat" + payload
    else:
        mdat = _box(b"mdat", payload)
    parts = [ftyp]
    if fragments is not None:
        parts.append(moov)
        for sequence, count in enumerate(fragments, start=1):
            mfhd = _full_box(b"mfhd", 0, 0, struct.pack(">I", sequence))
            tfhd = _full_box(b"tfhd", 0, 0x020000, struct.pack(">I", 1))
            trun = _full_box(b"trun", 0, 0, struct.pack(">I", int(count)))
            parts.append(_box(b"moof", mfhd + _box(b"traf", tfhd + trun)))
            parts.append(_box(b"mdat", b"\x00" * (sample_size * int(count))))
        path.write_bytes(b"".join(parts))
        return path
    if omit_moov:
        parts.append(mdat)
    elif moov_first or truncate:
        parts.extend([moov, mdat])
    else:
        parts.extend([mdat, moov])
    path.write_bytes(b"".join(parts))
    return path


# ---------------------------------------------------------------------------
# AVI
# ---------------------------------------------------------------------------

def _riff_chunk(kind, payload):
    data = kind + struct.pack("<I", len(payload)) + payload
    if len(payload) % 2:
        data += b"\x00"
    return data


def _riff_list(kind, payload):
    return _riff_chunk(b"LIST", kind + payload)


def synthetic_frames(num_frames, width, height, seed=0, static=False):
    """Deterministic RGB uint8 frames (num_frames, height, width, 3)."""
    rng = np.random.default_rng(seed)
    base = rng.integers(0, 256, size=(height, width, 3), dtype=np.uint8)
    frames = []
    for index in range(int(num_frames)):
        if static:
            frames.append(base.copy())
        else:
            shift = (index * 7) % 256
            frames.append(((base.astype(np.int32) + shift) % 256)
                          .astype(np.uint8))
    return np.stack(frames) if frames else np.zeros(
        (0, height, width, 3), dtype=np.uint8)


def write_synthetic_avi(
    path,
    width=32,
    height=24,
    fps=10.0,
    num_frames=10,
    frames=None,
    with_audio=False,
    audio_sample_rate=8000,
    truncate=False,
    seed=0,
    codec="raw",
    jpeg_quality=95,
    bottom_up=False,
):
    """Write an AVI with uncompressed RGB (BI_RGB BGR rows, top-down by
    default like FFmpeg, ``bottom_up=True`` for the classic layout) or,
    with ``codec="mjpeg"``, JPEG-compressed frames (Pillow).

    ``frames`` may be an array (n, height, width, 3) of RGB uint8; by
    default ``synthetic_frames`` is used. ``truncate`` cuts the last
    third of the file to simulate an incomplete copy.
    """
    path = _prepare(path)
    if frames is None:
        frames = synthetic_frames(num_frames, width, height, seed=seed)
    frames = np.asarray(frames, dtype=np.uint8)
    if frames.ndim != 4 or frames.shape[3] != 3:
        raise ValueError("frames must have shape (n, height, width, 3).")
    num_frames, height, width = (int(frames.shape[0]), int(frames.shape[1]),
                                 int(frames.shape[2]))
    if codec not in ("raw", "mjpeg"):
        raise ValueError("codec must be 'raw' or 'mjpeg'.")
    row_bytes = width * 3
    stride = (row_bytes + 3) & ~3
    frame_size = stride * height
    payloads = []
    for frame in frames:
        if codec == "raw":
            bgr = frame[::-1, :, ::-1] if bottom_up else frame[:, :, ::-1]
            rows = bgr.reshape(height, row_bytes)
            if stride != row_bytes:
                rows = np.pad(rows, ((0, 0), (0, stride - row_bytes)))
            payloads.append(rows.tobytes())
        else:
            import io

            from PIL import Image

            buffer = io.BytesIO()
            Image.fromarray(frame).save(buffer, format="JPEG",
                                        quality=int(jpeg_quality))
            payloads.append(buffer.getvalue())
    if codec == "mjpeg":
        frame_size = max(len(p) for p in payloads) if payloads else 0
    fourcc = b"DIB " if codec == "raw" else b"MJPG"
    compression = 0 if codec == "raw" else struct.unpack("<I", b"MJPG")[0]
    chunk_id = b"00db" if codec == "raw" else b"00dc"
    scale, rate = 1000, int(round(float(fps) * 1000))
    usec = int(round(1_000_000 / float(fps)))

    avih = struct.pack(
        "<10I", usec, frame_size * rate // scale, 0, 0x10, num_frames,
        0, 2 if with_audio else 1, frame_size, width, height,
    ) + b"\x00" * 16
    strh_v = b"vids" + fourcc + struct.pack(
        "<IHHIIIIIIIIhhhh", 0, 0, 0, 0, scale, rate, 0, num_frames,
        frame_size, 0xFFFFFFFF, 0, 0, 0, width, height,
    )
    strf_v = struct.pack(
        "<IiiHHIIiiII", 40, width,
        height if (bottom_up or codec == "mjpeg") else -height, 1, 24,
        compression, frame_size,
        0, 0, 0, 0,
    )
    strl = _riff_list(b"strl", _riff_chunk(b"strh", strh_v)
                      + _riff_chunk(b"strf", strf_v))
    audio_chunk = b""
    if with_audio:
        samples_per_frame = int(round(audio_sample_rate / float(fps)))
        total_samples = samples_per_frame * num_frames
        strh_a = b"auds" + b"\x00\x00\x00\x00" + struct.pack(
            "<IHHIIIIIIIIhhhh", 0, 0, 0, 0, 1, audio_sample_rate, 0,
            total_samples, 0, 0xFFFFFFFF, 2, 0, 0, 0, 0,
        )
        strf_a = struct.pack("<HHIIHH", 1, 1, audio_sample_rate,
                             audio_sample_rate * 2, 2, 16)
        strl += _riff_list(b"strl", _riff_chunk(b"strh", strh_a)
                           + _riff_chunk(b"strf", strf_a))
        audio_chunk = b"\x00\x00" * samples_per_frame
    hdrl = _riff_list(b"hdrl", _riff_chunk(b"avih", avih) + strl)

    movi_parts = []
    index_entries = []
    offset = 4
    for payload in payloads:
        chunk = _riff_chunk(chunk_id, payload)
        index_entries.append(struct.pack("<4sIII", chunk_id, 0x10, offset,
                                          len(payload)))
        movi_parts.append(chunk)
        offset += len(chunk)
        if with_audio:
            chunk = _riff_chunk(b"01wb", audio_chunk)
            index_entries.append(struct.pack("<4sIII", b"01wb", 0x10,
                                              offset, len(audio_chunk)))
            movi_parts.append(chunk)
            offset += len(chunk)
    movi = _riff_list(b"movi", b"".join(movi_parts))
    idx1 = _riff_chunk(b"idx1", b"".join(index_entries))
    body = b"AVI " + hdrl + movi + idx1
    data = b"RIFF" + struct.pack("<I", len(body)) + body
    if truncate:
        data = data[: max(len(data) * 2 // 3, len(hdrl) + 32)]
    path.write_bytes(data)
    return path


# ---------------------------------------------------------------------------
# Matroska / WebM
# ---------------------------------------------------------------------------

_UNKNOWN_SIZE = b"\x01\xff\xff\xff\xff\xff\xff\xff"


def _ebml(element_id, payload, unknown_size=False):
    if unknown_size:
        size = _UNKNOWN_SIZE
    else:
        size = b"\x01" + len(payload).to_bytes(7, "big")
    return element_id + size + payload


def _ebml_uint(element_id, value):
    value = int(value)
    length = max(1, (value.bit_length() + 7) // 8)
    return _ebml(element_id, value.to_bytes(length, "big"))


def _ebml_str(element_id, text):
    return _ebml(element_id, text.encode("ascii"))


def write_synthetic_mkv(
    path,
    width=64,
    height=48,
    fps=25.0,
    duration_seconds=2.0,
    doc_type="matroska",
    video_codec="V_MPEG4/ISO/AVC",
    with_audio=False,
    include_duration=True,
    include_default_duration=True,
    unknown_segment_size=False,
    truncate=False,
    no_video=False,
):
    """Write a Matroska/WebM file with Info and Tracks (dummy Cluster)."""
    path = _prepare(path)
    header = _ebml(b"\x1a\x45\xdf\xa3",
                   _ebml_uint(b"\x42\x86", 1)
                   + _ebml_uint(b"\x42\xf7", 1)
                   + _ebml_str(b"\x42\x82", doc_type)
                   + _ebml_uint(b"\x42\x87", 4)
                   + _ebml_uint(b"\x42\x85", 2))
    info = _ebml_uint(b"\x2a\xd7\xb1", 1_000_000)
    if include_duration:
        info += _ebml(b"\x44\x89", struct.pack(">d",
                                               duration_seconds * 1000.0))
    info += _ebml_str(b"\x4d\x80", "synthetic")
    tracks = b""
    if not no_video:
        video = _ebml_uint(b"\xb0", width) + _ebml_uint(b"\xba", height)
        entry = (_ebml_uint(b"\xd7", 1) + _ebml_uint(b"\x73\xc5", 1)
                 + _ebml_uint(b"\x83", 1) + _ebml_str(b"\x86", video_codec))
        if include_default_duration:
            entry += _ebml_uint(b"\x23\xe3\x83",
                                int(round(1e9 / float(fps))))
        entry += _ebml(b"\xe0", video)
        tracks += _ebml(b"\xae", entry)
    if with_audio:
        audio = _ebml(b"\xb5", struct.pack(">d", 48000.0)) + _ebml_uint(
            b"\x9f", 2)
        entry = (_ebml_uint(b"\xd7", 2) + _ebml_uint(b"\x73\xc5", 2)
                 + _ebml_uint(b"\x83", 2) + _ebml_str(b"\x86", "A_OPUS")
                 + _ebml(b"\xe1", audio))
        tracks += _ebml(b"\xae", entry)
    cluster = _ebml(b"\x1f\x43\xb6\x75",
                    _ebml_uint(b"\xe7", 0) + _ebml(b"\xa3", b"\x81\x00\x00\x80"
                                                   + b"\x00" * 64))
    segment_body = (_ebml(b"\x15\x49\xa9\x66", info)
                    + _ebml(b"\x16\x54\xae\x6b", tracks) + cluster)
    segment = _ebml(b"\x18\x53\x80\x67", segment_body,
                    unknown_size=unknown_segment_size)
    data = header + segment
    if truncate:
        data = data[: len(data) - len(cluster) // 2]
    path.write_bytes(data)
    return path
