"""Multimodal intelligence components (Stage 9).

Phase 9.1: per-sample multimodal loader (CSV manifest with text, image,
audio, video, and tabular columns, or a per-sample folder layout) and a
read-only profiler: per-modality availability, missing and broken rates,
broken paths, modality-combination counts, duplicates across samples,
labels, splits, and modalities, label- and split-dependent missingness,
label distribution and imbalance, quarantine candidates (copy only), and
readiness. Assets are inspected with the existing Stage 5 image, Stage 6
text, Stage 7 audio, and Stage 8 video components. No new required
dependency; optional audio/video backends stay lazy.

Phase 9.2: preprocessing and modality alignment. Per-modality tables are
joined on a normalised sample id; samples are split (grouped on shared
content, valid carved from train only), missing modalities follow a
drop/impute/mask policy, everything is fitted on TRAIN only with the
existing Stage 6 text, Stage 5/8 frame, and Stage 7 audio preprocessors,
and audio windows are aligned to video frame timestamps.

Phase 9.3: classic per-modality features in one table with uniform
column names (<modality>__<column>__<feature>, mask__...): Stage 8
hand-crafted image/clip features (optional local backbone), TF-IDF and
text statistics, Stage 7 audio features, audio-video window features,
and tabular values/one-hot. Learned parts are fitted on TRAIN only.

Phase 9.4: classic fusion baselines on the Phase 9.3 table: early fusion
(one model on all features and masks), late fusion (one model per
modality, combined by presence-aware mean, out-of-fold weighted mean, or
stacking), per-modality ablations, and missing-modality robustness
checks. Fitted on TRAIN only, evaluated on VALID.

Phase 9.5: neural fusion on the Phase 9.3 table: one MLP encoder per
modality, concat/gated/attention fusion, modality dropout, and
mask-aware handling of missing modalities. PyTorch is imported lazily
(never installed or downloaded); TRAIN-only fitting with early stopping
on a TRAIN holdout, selection on VALID, comparison with Phase 9.4.

Phase 9.6: one entry point (run_multimodal_pipeline / CLI
python -m src.multimodal.multimodal_pipeline) from data to a submission:
source detection, Phase 9.4 and optional 9.5 fusion, strategy selection
on VALID (Stage 7.6 rule), evaluation per modality and per combination
of missing modalities, and a Stage 7/8-style submission file.
All components are read-only with respect to the original dataset.
"""

from src.multimodal.multimodal_fusion import (
    MultimodalFusionConfig,
    MultimodalFusionError,
    MultimodalFusionResult,
    format_fusion_summary,
    modality_feature_groups,
    modality_presence,
    run_multimodal_fusion,
)
from src.multimodal.multimodal_loader import (
    FILE_MODALITIES,
    MODALITIES,
    MultimodalDataset,
    infer_modality_columns,
    load_multimodal_dataset,
    modality_for_extension,
)
from src.multimodal.multimodal_features import (
    MultimodalFeatureConfig,
    MultimodalFeatureError,
    MultimodalFeatureResult,
    extract_multimodal_features,
    feature_column,
    format_features_summary,
    load_multimodal_features,
    select_feature_columns,
)
from src.multimodal.multimodal_neural import (
    FUSIONS,
    ModalityInputs,
    MultimodalNeuralDependencyError,
    MultimodalNeuralError,
    NeuralFusionClassifier,
    NeuralFusionConfig,
    NeuralFusionResult,
    apply_modality_dropout,
    build_modality_inputs,
    compare_with_fusion_baseline,
    format_neural_summary,
    grouped_holdout,
    load_fusion_baseline,
    load_neural_fusion_classifier,
    masked_softmax,
    run_neural_fusion,
    torch_available,
)
from src.multimodal.multimodal_pipeline import (
    MultimodalPipelineConfig,
    MultimodalPipelineError,
    MultimodalPipelineResult,
    detect_multimodal_source,
    format_multimodal_pipeline_summary,
    load_multimodal_pipeline_report,
    route_multimodal_dataset,
    run_multimodal_pipeline,
)
from src.multimodal.multimodal_preprocessor import (
    MultimodalPreprocessingConfig,
    MultimodalPreprocessingError,
    PreparedMultimodalData,
    align_modality_tables,
    format_prepared_summary,
    load_prepared_multimodal,
    load_sample_arrays,
    normalize_sample_id,
    prepare_multimodal_dataset,
    write_aligned_manifest,
)
from src.multimodal.multimodal_profiler import (
    ASSET_STATUSES,
    QUARANTINE_REASONS,
    MultimodalProfiler,
    format_multimodal_profile_summary,
    inspect_asset,
    profile_multimodal_dataset,
    quarantine_multimodal_samples,
    save_multimodal_profile,
    select_usable_samples,
)

__all__ = [
    "ASSET_STATUSES",
    "FILE_MODALITIES",
    "FUSIONS",
    "MODALITIES",
    "ModalityInputs",
    "MultimodalDataset",
    "MultimodalFeatureConfig",
    "MultimodalFeatureError",
    "MultimodalFeatureResult",
    "MultimodalFusionConfig",
    "MultimodalFusionError",
    "MultimodalFusionResult",
    "MultimodalNeuralDependencyError",
    "MultimodalNeuralError",
    "MultimodalPipelineConfig",
    "MultimodalPipelineError",
    "MultimodalPipelineResult",
    "MultimodalPreprocessingConfig",
    "MultimodalPreprocessingError",
    "MultimodalProfiler",
    "NeuralFusionClassifier",
    "NeuralFusionConfig",
    "NeuralFusionResult",
    "PreparedMultimodalData",
    "QUARANTINE_REASONS",
    "align_modality_tables",
    "apply_modality_dropout",
    "build_modality_inputs",
    "compare_with_fusion_baseline",
    "detect_multimodal_source",
    "extract_multimodal_features",
    "feature_column",
    "format_features_summary",
    "format_fusion_summary",
    "format_multimodal_pipeline_summary",
    "format_multimodal_profile_summary",
    "format_neural_summary",
    "format_prepared_summary",
    "grouped_holdout",
    "infer_modality_columns",
    "inspect_asset",
    "load_fusion_baseline",
    "load_multimodal_dataset",
    "load_multimodal_features",
    "load_multimodal_pipeline_report",
    "load_prepared_multimodal",
    "load_neural_fusion_classifier",
    "load_sample_arrays",
    "masked_softmax",
    "modality_feature_groups",
    "modality_for_extension",
    "modality_presence",
    "normalize_sample_id",
    "prepare_multimodal_dataset",
    "profile_multimodal_dataset",
    "quarantine_multimodal_samples",
    "route_multimodal_dataset",
    "run_multimodal_fusion",
    "run_multimodal_pipeline",
    "run_neural_fusion",
    "save_multimodal_profile",
    "select_feature_columns",
    "select_usable_samples",
    "torch_available",
    "write_aligned_manifest",
]
