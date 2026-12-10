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
All components are read-only with respect to the original dataset.
"""

from src.multimodal.multimodal_loader import (
    FILE_MODALITIES,
    MODALITIES,
    MultimodalDataset,
    infer_modality_columns,
    load_multimodal_dataset,
    modality_for_extension,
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
    "MODALITIES",
    "MultimodalDataset",
    "MultimodalPreprocessingConfig",
    "MultimodalPreprocessingError",
    "MultimodalProfiler",
    "PreparedMultimodalData",
    "QUARANTINE_REASONS",
    "align_modality_tables",
    "format_multimodal_profile_summary",
    "format_prepared_summary",
    "infer_modality_columns",
    "inspect_asset",
    "load_multimodal_dataset",
    "load_prepared_multimodal",
    "load_sample_arrays",
    "modality_for_extension",
    "normalize_sample_id",
    "prepare_multimodal_dataset",
    "profile_multimodal_dataset",
    "quarantine_multimodal_samples",
    "save_multimodal_profile",
    "select_usable_samples",
    "write_aligned_manifest",
]
