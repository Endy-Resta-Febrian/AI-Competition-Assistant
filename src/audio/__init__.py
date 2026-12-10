"""Audio intelligence components (Stage 7).

Phase 7.1: dataset loader, single-file inspector, and dataset profiler.
Phase 7.2: leakage-safe preprocessing (decode, mono, resample, trim,
normalize, fixed length or chunks), hash-grouped split, quarantine copies,
and a JSONL audit log. Processed audio is written to a separate folder.
Phase 7.3: NumPy/SciPy feature extraction (log-mel spectrogram, MFCC with
deltas, ZCR, spectral centroid/rolloff, RMS) summarised into a tabular
feature matrix, optional .npz cache, train-only scaler statistics.
Phase 7.4: classical baseline on the 7.3 features (majority reference,
logistic regression, linear SVC, random forest, optional LightGBM) with
train-only scaling, per-file score averaging, validation metrics, and
test predictions without test labels.
All components are read-only with respect to the original dataset.
"""

from src.audio.audio_baseline import (
    AudioBaselineClassifier,
    AudioBaselineConfig,
    AudioBaselineResult,
    aggregate_segment_scores,
    evaluate_audio_predictions,
    load_feature_table,
    run_audio_baseline,
    run_audio_baselines,
    save_audio_baseline_artifacts,
)
from src.audio.audio_features import (
    AudioFeatureConfig,
    AudioFeatureError,
    AudioFeatureExtractor,
    AudioFeatureResult,
    compute_deltas,
    extract_audio_features,
    fit_feature_scaler,
    log_mel_spectrogram,
    mel_filterbank,
    mfcc,
    stft_power,
)
from src.audio.audio_inspector import (
    ALL_STATUSES,
    SUPPORTED_AUDIO_EXTENSIONS,
    AudioFormatError,
    available_audio_backends,
    file_sha256,
    inspect_audio_file,
    parse_flac_streaminfo,
    parse_wav_header,
)
from src.audio.audio_loader import AudioDataset, load_audio_dataset
from src.audio.audio_preprocessor import (
    AudioDecodeError,
    AudioDependencyError,
    AudioPreprocessingAuditLog,
    AudioPreprocessingConfig,
    AudioPreprocessor,
    AudioSplitResult,
    PreparedAudioData,
    chunk_signal,
    decode_audio,
    fix_length,
    normalize_amplitude,
    prepare_audio_dataset,
    resample_audio,
    split_audio_train_valid,
    to_mono,
    trim_silence,
    write_wav,
)
from src.audio.audio_profiler import (
    AudioProfiler,
    format_audio_profile_summary,
    profile_audio_dataset,
    quarantine_audio_files,
    save_audio_profile,
    select_usable_records,
)

__all__ = [
    "ALL_STATUSES",
    "AudioBaselineClassifier",
    "AudioBaselineConfig",
    "AudioBaselineResult",
    "AudioDataset",
    "AudioDecodeError",
    "AudioDependencyError",
    "AudioFeatureConfig",
    "AudioFeatureError",
    "AudioFeatureExtractor",
    "AudioFeatureResult",
    "AudioFormatError",
    "AudioPreprocessingAuditLog",
    "AudioPreprocessingConfig",
    "AudioPreprocessor",
    "AudioProfiler",
    "AudioSplitResult",
    "PreparedAudioData",
    "SUPPORTED_AUDIO_EXTENSIONS",
    "aggregate_segment_scores",
    "available_audio_backends",
    "chunk_signal",
    "compute_deltas",
    "decode_audio",
    "evaluate_audio_predictions",
    "extract_audio_features",
    "file_sha256",
    "fit_feature_scaler",
    "fix_length",
    "format_audio_profile_summary",
    "inspect_audio_file",
    "load_audio_dataset",
    "load_feature_table",
    "log_mel_spectrogram",
    "mel_filterbank",
    "mfcc",
    "normalize_amplitude",
    "parse_flac_streaminfo",
    "parse_wav_header",
    "prepare_audio_dataset",
    "profile_audio_dataset",
    "quarantine_audio_files",
    "resample_audio",
    "run_audio_baseline",
    "run_audio_baselines",
    "save_audio_baseline_artifacts",
    "save_audio_profile",
    "select_usable_records",
    "split_audio_train_valid",
    "stft_power",
    "to_mono",
    "trim_silence",
    "write_wav",
]
