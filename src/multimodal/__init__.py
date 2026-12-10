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
    "MultimodalProfiler",
    "QUARANTINE_REASONS",
    "format_multimodal_profile_summary",
    "infer_modality_columns",
    "inspect_asset",
    "load_multimodal_dataset",
    "modality_for_extension",
    "profile_multimodal_dataset",
    "quarantine_multimodal_samples",
    "save_multimodal_profile",
    "select_usable_samples",
]
