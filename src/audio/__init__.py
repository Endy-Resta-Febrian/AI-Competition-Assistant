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
Phase 7.5: optional local neural model (small CNN trained from scratch on
the log-mel spectrograms of the 7.3 rows; PyTorch imported lazily, no
downloads) with train-only normalisation, early stopping on a holdout
from train, the same validation metrics as 7.4, and a comparison with
the 7.4 baseline.
Phase 7.6: end-to-end pipeline (raw audio, 7.2 or 7.3 output -> features ->
7.4 baselines + optional 7.5 CNN -> model choice on valid -> refit ->
file-level test predictions) with evaluation outputs and validated
submission files.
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
from src.audio.audio_neural import (
    AudioLogMelData,
    AudioNeuralClassifier,
    AudioNeuralConfig,
    AudioNeuralDependencyError,
    AudioNeuralResult,
    check_audio_neural_dependencies,
    compare_with_audio_baseline,
    estimate_cnn_memory_mb,
    estimate_cnn_parameters,
    load_audio_baseline_report,
    load_audio_neural_classifier,
    load_log_mel_inputs,
    run_audio_neural,
    save_audio_neural_artifacts,
    torch_available,
)
from src.audio.audio_pipeline import (
    AudioPipelineConfig,
    AudioPipelineResult,
    detect_audio_source,
    format_audio_pipeline_summary,
    load_audio_pipeline_model,
    resolve_audio_metric,
    run_audio_pipeline,
    select_audio_model,
)
from src.audio.audio_profiler import (
    AudioProfiler,
    format_audio_profile_summary,
    profile_audio_dataset,
    quarantine_audio_files,
    save_audio_profile,
    select_usable_records,
)
from src.audio.audio_submission import (
    AudioSubmissionConfig,
    audio_file_ids,
    build_audio_submission,
    read_sample_submission,
    save_audio_submission,
    validate_audio_submission,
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
    "AudioLogMelData",
    "AudioNeuralClassifier",
    "AudioNeuralConfig",
    "AudioNeuralDependencyError",
    "AudioNeuralResult",
    "AudioPipelineConfig",
    "AudioPipelineResult",
    "AudioPreprocessingAuditLog",
    "AudioPreprocessingConfig",
    "AudioPreprocessor",
    "AudioProfiler",
    "AudioSplitResult",
    "AudioSubmissionConfig",
    "PreparedAudioData",
    "SUPPORTED_AUDIO_EXTENSIONS",
    "aggregate_segment_scores",
    "audio_file_ids",
    "available_audio_backends",
    "build_audio_submission",
    "check_audio_neural_dependencies",
    "chunk_signal",
    "compare_with_audio_baseline",
    "compute_deltas",
    "decode_audio",
    "detect_audio_source",
    "estimate_cnn_memory_mb",
    "estimate_cnn_parameters",
    "evaluate_audio_predictions",
    "extract_audio_features",
    "file_sha256",
    "fit_feature_scaler",
    "fix_length",
    "format_audio_pipeline_summary",
    "format_audio_profile_summary",
    "inspect_audio_file",
    "load_audio_baseline_report",
    "load_audio_dataset",
    "load_audio_neural_classifier",
    "load_audio_pipeline_model",
    "load_feature_table",
    "load_log_mel_inputs",
    "log_mel_spectrogram",
    "mel_filterbank",
    "mfcc",
    "normalize_amplitude",
    "parse_flac_streaminfo",
    "parse_wav_header",
    "prepare_audio_dataset",
    "profile_audio_dataset",
    "quarantine_audio_files",
    "read_sample_submission",
    "resample_audio",
    "resolve_audio_metric",
    "run_audio_baseline",
    "run_audio_baselines",
    "run_audio_neural",
    "run_audio_pipeline",
    "save_audio_baseline_artifacts",
    "save_audio_neural_artifacts",
    "save_audio_profile",
    "save_audio_submission",
    "select_audio_model",
    "select_usable_records",
    "split_audio_train_valid",
    "stft_power",
    "to_mono",
    "torch_available",
    "trim_silence",
    "validate_audio_submission",
    "write_wav",
]
