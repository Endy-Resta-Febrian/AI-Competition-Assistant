"""Video intelligence components (Stage 8).

Phase 8.1: dataset loader (class folders or CSV manifest), single-file
inspector, and read-only dataset profiler. MP4/MOV, AVI, and MKV/WebM
container metadata is parsed with the standard library; other containers
use an optional backend (ffprobe, OpenCV, or PyAV) when one is present.
No frame is decoded in Phase 8.1. ``video_synthetic`` writes tiny valid
test videos without an encoder.
Phase 8.2: frame decoding (optional PyAV, OpenCV or FFmpeg; built-in
reader for uncompressed/MJPEG AVI), time-based frame sampling, rotation,
resize, black/frozen checks, and a leakage-safe frame cache (quarantine
by copy, SHA-256-grouped split, train-only statistics, audit log).
All components are read-only with respect to the original dataset.
"""

from src.video.video_frames import (
    ClipFrames,
    VideoDecodeError,
    VideoDecoderMissingError,
    available_video_decoders,
    decode_clip,
    frame_statistics,
    resize_frame,
    rotate_frame,
    select_frames,
    target_times,
)
from src.video.video_inspector import (
    ALL_STATUSES,
    SUPPORTED_VIDEO_EXTENSIONS,
    VideoFormatError,
    available_video_backends,
    file_sha256,
    inspect_video_file,
    parse_avi_header,
    parse_ffprobe_json,
    parse_iso_media,
    parse_matroska_header,
    sniff_video_format,
)
from src.video.video_loader import VideoDataset, load_video_dataset
from src.video.video_preprocessor import (
    PreparedVideoFrames,
    VideoFrameConfig,
    VideoPreprocessingAuditLog,
    load_clip_frames,
    load_frame_manifest,
    prepare_video_frames,
)
from src.video.video_profiler import (
    VideoProfiler,
    format_video_profile_summary,
    profile_video_dataset,
    quarantine_video_files,
    save_video_profile,
    select_usable_records,
)
from src.video.video_synthetic import (
    synthetic_frames,
    write_synthetic_avi,
    write_synthetic_mkv,
    write_synthetic_mp4,
)

__all__ = [
    "ALL_STATUSES",
    "ClipFrames",
    "PreparedVideoFrames",
    "VideoDecodeError",
    "VideoDecoderMissingError",
    "VideoFrameConfig",
    "VideoPreprocessingAuditLog",
    "available_video_decoders",
    "decode_clip",
    "frame_statistics",
    "load_clip_frames",
    "load_frame_manifest",
    "prepare_video_frames",
    "resize_frame",
    "rotate_frame",
    "select_frames",
    "target_times",
    "SUPPORTED_VIDEO_EXTENSIONS",
    "VideoDataset",
    "VideoFormatError",
    "VideoProfiler",
    "available_video_backends",
    "file_sha256",
    "format_video_profile_summary",
    "inspect_video_file",
    "load_video_dataset",
    "parse_avi_header",
    "parse_ffprobe_json",
    "parse_iso_media",
    "parse_matroska_header",
    "profile_video_dataset",
    "quarantine_video_files",
    "save_video_profile",
    "select_usable_records",
    "sniff_video_format",
    "synthetic_frames",
    "write_synthetic_avi",
    "write_synthetic_mkv",
    "write_synthetic_mp4",
]
