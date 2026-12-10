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
Phase 8.3: clip-level features from the 8.2 frame cache (per-frame
colour/texture/layout statistics, frame-difference motion, scene cuts,
temporal pooling, optional embeddings from a LOCAL torchvision backbone
checkpoint), written in the Stage 7.3 features.csv layout so the Stage 7.4
baselines can read it, plus per-clip sequences for a temporal model.
Phase 8.4: classical baseline on the 8.3 clip features, reusing the Stage
7.4 models and metrics, with feature-group selection, train-median
imputation, an optional feature-group ablation, a confusion matrix and a
per-class report.
Phase 8.5: optional temporal model (GRU or dilated 1-D CNN, PyTorch lazy,
trained from scratch, no downloads) on the 8.3 per-frame sequences, with
train-only normalisation, early stopping on a train holdout, and a
comparison with the 8.4 baseline.
Phase 8.6: end-to-end pipeline (8.2 -> 8.3 -> 8.4 + optional 8.5 ->
model choice on valid -> refit -> test predictions -> submission CSV).
All components are read-only with respect to the original dataset.
"""

from src.video.video_baseline import (
    FEATURE_GROUPS,
    VideoBaselineError,
    VideoBaselineRun,
    format_video_baseline_summary,
    impute_with_train_median,
    load_video_feature_table,
    run_feature_group_ablation,
    run_video_baseline_folder,
    run_video_baselines,
    save_video_baseline_artifacts,
    select_feature_groups,
)
from src.video.video_features import (
    BACKBONES,
    LocalBackboneEmbedder,
    VideoFeatureConfig,
    VideoFeatureError,
    VideoFeatureResult,
    clip_feature_names,
    compute_clip_features,
    compute_frame_features,
    compute_motion_features,
    extract_video_features,
    fit_feature_scaler,
    format_features_summary,
    frame_feature_names,
    load_sequence,
    motion_feature_names,
)
from src.video.video_temporal import (
    VideoSequenceData,
    VideoTemporalClassifier,
    VideoTemporalConfig,
    VideoTemporalDependencyError,
    VideoTemporalResult,
    compare_with_video_baseline,
    load_sequence_inputs,
    load_video_baseline_report,
    load_video_temporal_classifier,
    run_video_temporal,
    save_video_temporal_artifacts,
)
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
from src.video.video_pipeline import (
    VideoPipelineConfig,
    VideoPipelineResult,
    VideoSubmissionConfig,
    detect_video_source,
    format_video_pipeline_summary,
    load_video_pipeline_model,
    run_video_pipeline,
    select_video_model,
)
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
    "BACKBONES",
    "FEATURE_GROUPS",
    "LocalBackboneEmbedder",
    "VideoFeatureConfig",
    "VideoFeatureError",
    "VideoFeatureResult",
    "VideoBaselineError",
    "VideoPipelineConfig",
    "VideoPipelineResult",
    "VideoSubmissionConfig",
    "detect_video_source",
    "format_video_pipeline_summary",
    "load_video_pipeline_model",
    "run_video_pipeline",
    "select_video_model",
    "VideoSequenceData",
    "VideoTemporalClassifier",
    "VideoTemporalConfig",
    "VideoTemporalDependencyError",
    "VideoTemporalResult",
    "compare_with_video_baseline",
    "load_sequence_inputs",
    "load_video_baseline_report",
    "load_video_temporal_classifier",
    "run_video_temporal",
    "save_video_temporal_artifacts",
    "VideoBaselineRun",
    "format_video_baseline_summary",
    "impute_with_train_median",
    "load_video_feature_table",
    "run_feature_group_ablation",
    "run_video_baseline_folder",
    "run_video_baselines",
    "save_video_baseline_artifacts",
    "select_feature_groups",
    "clip_feature_names",
    "compute_clip_features",
    "compute_frame_features",
    "compute_motion_features",
    "extract_video_features",
    "fit_feature_scaler",
    "format_features_summary",
    "frame_feature_names",
    "load_sequence",
    "motion_feature_names",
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
