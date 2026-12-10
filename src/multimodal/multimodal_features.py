"""Classic per-modality feature extraction (Stage 9, Phase 9.3).

Input is a Phase 9.2 output folder (``samples.csv``, ``arrays/*.npz``,
``preprocess_state.json``). Output is ONE wide feature table with a
uniform column naming scheme::

    <modality>__<column>__<feature>

for example ``image__photo__rgb_mean_r``, ``text__caption__tfidf_0003``,
``audio__audio__mfcc_00_mean``, ``video__clip__motion_diff_mean_mean``,
``tab__age__value``, ``tab__colour__is_red``, ``av__audio__video__rms_mean``
and availability flags ``mask__<modality>`` (whole modality) and
``mask__<modality>__<column>`` (one source column).

Every learned part is fitted on TRAIN rows only and never sees labels:
the TF-IDF vocabulary and IDF (plus the optional SVD), the tabular
one-hot categories, and the standardisation statistics (recorded, not
applied). Existing components are reused:

* image: Stage 8 ``compute_frame_features`` (hand-crafted colour,
  histogram, sharpness, edge, and grid features of one frame), optional
  Stage 8 ``LocalBackboneEmbedder`` (local weights only, PyTorch lazy);
* text: scikit-learn ``TfidfVectorizer`` as in the Stage 6 baseline, plus
  simple length/character statistics;
* audio: Stage 7 ``AudioFeatureExtractor`` (MFCC, deltas, log-mel,
  spectral statistics) on the Phase 9.2 audio array;
* video: Stage 8 ``compute_clip_features`` (pooled appearance, motion,
  scene cuts, optional backbone embeddings);
* audio-video: per-window RMS statistics of the Phase 9.2 sync windows
  and their correlation with frame motion.

A missing or masked modality gives ``missing_fill`` (0.0 by default, or
NaN) in its feature columns and 0 in its mask columns. Nothing is ever
downloaded, and the Phase 9.2 folder is only read.
"""

import argparse
import hashlib
import json
import re
import string
import sys
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

from src.audio.audio_features import AudioFeatureConfig, AudioFeatureExtractor
from src.audio.audio_preprocessor import AudioPreprocessingAuditLog
from src.multimodal.multimodal_loader import MODALITIES
from src.multimodal.multimodal_preprocessor import (
    load_prepared_multimodal,
    load_sample_arrays,
)
from src.video.video_features import (
    LocalBackboneEmbedder,
    VideoFeatureConfig,
    clip_feature_names,
    compute_clip_features,
    compute_frame_features,
    fit_feature_scaler,
    frame_feature_names,
)

PHASE = "9.3"
MODALITY_PREFIX = {
    "text": "text", "image": "image", "audio": "audio", "video": "video",
    "tabular": "tab",
}
ID_COLUMNS = ("sample_id", "split", "label", "group_id")
MISSING_FILLS = ("zero", "nan")
TEXT_STATS = ("char_count", "word_count", "mean_word_length", "upper_ratio",
              "digit_ratio", "punct_ratio", "space_ratio")
AV_FEATURES = ("rms_mean", "rms_std", "rms_max", "silent_window_ratio",
               "rms_motion_corr")
UNSEEN_CATEGORY = "__unseen__"
_SAFE = re.compile(r"[^0-9A-Za-z_]+")
_PUNCT = set(string.punctuation)


class MultimodalFeatureError(ValueError):
    """Raised when features cannot be extracted."""


def _safe(text):
    cleaned = _SAFE.sub("_", str(text)).strip("_").lower()
    return cleaned or "x"


def feature_column(modality, column, feature):
    """Uniform column name ``<modality>__<column>__<feature>``."""
    prefix = MODALITY_PREFIX.get(modality, modality)
    return f"{prefix}__{_safe(column)}__{_safe(feature)}"


def _json_safe(value):
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def _is_inside(child, parent):
    try:
        Path(child).resolve().relative_to(Path(parent).resolve())
        return True
    except ValueError:
        return False


def _fingerprint(path):
    stat = Path(path).stat()
    return stat.st_size, stat.st_mtime_ns


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class MultimodalFeatureConfig:
    """Feature options. Every option is recorded in ``feature_state.json``."""

    modalities: tuple = MODALITIES
    missing_fill: str = "zero"
    # text
    text_max_features: int = 256
    text_ngram_range: tuple = (1, 2)
    text_min_df: int = 1
    text_sublinear_tf: bool = True
    text_char_ngrams: bool = False
    text_svd_components: int | None = None
    text_stats: bool = True
    # image / video (Stage 8 hand-crafted features)
    hist_bins: int = 8
    channel_hist_bins: int = 4
    grid: int = 3
    video_frame_stats: tuple = ("mean", "std", "min", "max", "slope")
    video_motion_stats: tuple = ("mean", "std", "max")
    backbone: object = None
    backbone_weights: object = None
    device: str = "auto"
    # audio (Stage 7 features)
    audio_n_mfcc: int = 13
    audio_n_mels: int = 40
    audio_n_fft: int = 512
    audio_hop_length: int = 160
    audio_include_delta: bool = True
    audio_include_log_mel_stats: bool = False
    audio_stats: tuple = ("mean", "std")
    # audio-video
    av_features: bool = True
    av_silence_rms: float = 1e-3
    # tabular
    tabular_max_categories: int = 50
    seed: int = 42

    def __post_init__(self):
        self.modalities = tuple(self.modalities)
        unknown = [m for m in self.modalities if m not in MODALITIES]
        if unknown or not self.modalities:
            raise MultimodalFeatureError(
                f"modalities must be a non-empty subset of {MODALITIES}.")
        if self.missing_fill not in MISSING_FILLS:
            raise MultimodalFeatureError(
                f"missing_fill must be one of {MISSING_FILLS}.")
        for name in ("text_max_features", "text_min_df",
                     "tabular_max_categories"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or (
                    value < 1):
                raise MultimodalFeatureError(f"{name} must be an int >= 1.")
        rng = tuple(self.text_ngram_range)
        if len(rng) != 2 or any(isinstance(v, bool) or not isinstance(v, int)
                                for v in rng) or not 1 <= rng[0] <= rng[1]:
            raise MultimodalFeatureError(
                "text_ngram_range must be (min, max) with 1 <= min <= max.")
        self.text_ngram_range = rng
        if self.text_svd_components is not None and (
                isinstance(self.text_svd_components, bool)
                or not isinstance(self.text_svd_components, int)
                or self.text_svd_components < 1):
            raise MultimodalFeatureError(
                "text_svd_components must be None or an int >= 1.")
        if self.av_silence_rms < 0:
            raise MultimodalFeatureError("av_silence_rms must be >= 0.")
        self.video_frame_stats = tuple(self.video_frame_stats)
        self.video_motion_stats = tuple(self.video_motion_stats)
        self.audio_stats = tuple(self.audio_stats)
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise MultimodalFeatureError("seed must be an integer.")
        # Delegate validation to the Stage 7 / Stage 8 configs.
        try:
            self.video_feature_config()
            self.audio_feature_config(16000)
        except ValueError as exc:
            raise MultimodalFeatureError(str(exc)) from exc

    def video_feature_config(self):
        return VideoFeatureConfig(
            hist_bins=self.hist_bins,
            channel_hist_bins=self.channel_hist_bins,
            grid=self.grid,
            frame_stats=self.video_frame_stats,
            motion_stats=self.video_motion_stats,
            backbone=self.backbone,
            backbone_weights=self.backbone_weights,
            device=self.device,
            save_sequences=False,
        )

    def audio_feature_config(self, sample_rate):
        return AudioFeatureConfig(
            sample_rate=sample_rate,
            n_fft=self.audio_n_fft,
            hop_length=self.audio_hop_length,
            n_mels=self.audio_n_mels,
            n_mfcc=self.audio_n_mfcc,
            include_delta=self.audio_include_delta,
            include_log_mel_stats=self.audio_include_log_mel_stats,
            stats=self.audio_stats,
        )

    def to_dict(self):
        data = asdict(self)
        for key in ("modalities", "text_ngram_range", "video_frame_stats",
                    "video_motion_stats", "audio_stats"):
            data[key] = list(data[key])
        return data

    @property
    def config_id(self):
        data = self.to_dict()
        data.pop("device", None)
        payload = json.dumps(data, sort_keys=True, default=str)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


@dataclass
class MultimodalFeatureResult:
    output_dir: str
    features: pd.DataFrame
    feature_manifest: list
    state: dict
    audit_log: object
    paths: dict
    warnings: list

    def columns_for(self, modality=None, column=None, kind=None):
        """Feature column names filtered by modality, source column, kind."""
        return select_feature_columns(self.feature_manifest, modality,
                                      column, kind)


def select_feature_columns(manifest, modality=None, column=None, kind=None):
    names = []
    for entry in manifest:
        if modality is not None and entry["modality"] not in (
                [modality] if isinstance(modality, str) else modality):
            continue
        if column is not None and entry["column"] != column:
            continue
        if kind is not None and entry["kind"] != kind:
            continue
        names.append(entry["name"])
    return names


# ---------------------------------------------------------------------------
# Per-modality helpers
# ---------------------------------------------------------------------------

def text_statistics(text):
    """Simple language-independent statistics of one cleaned text."""
    text = text or ""
    chars = len(text)
    words = text.split()
    if not chars:
        return np.zeros(len(TEXT_STATS), dtype=np.float64)
    letters = [c for c in text if c.isalpha()]
    return np.array([
        float(chars),
        float(len(words)),
        float(np.mean([len(w) for w in words])) if words else 0.0,
        sum(c.isupper() for c in letters) / len(letters) if letters else 0.0,
        sum(c.isdigit() for c in text) / chars,
        sum(c in _PUNCT for c in text) / chars,
        sum(c.isspace() for c in text) / chars,
    ], dtype=np.float64)


def av_window_features(windows, motion=None, silence_rms=1e-3):
    """Features of the (T, W) Phase 9.2 sync windows.

    ``motion`` is an optional (T,) frame-motion series (mean absolute
    luma difference to the previous frame); the Pearson correlation of
    window RMS and motion is 0.0 when either is constant.
    """
    windows = np.asarray(windows, dtype=np.float64)
    if windows.ndim != 2 or windows.shape[0] == 0:
        raise MultimodalFeatureError("windows must have shape (T, W).")
    rms = np.sqrt(np.mean(windows ** 2, axis=1))
    corr = 0.0
    if motion is not None:
        motion = np.asarray(motion, dtype=np.float64)
        if motion.shape == rms.shape and rms.std() > 0 and motion.std() > 0:
            corr = float(np.corrcoef(rms, motion)[0, 1])
    return np.array([rms.mean(), rms.std(), rms.max(),
                     float((rms <= silence_rms).mean()), corr],
                    dtype=np.float64)


def _audio_rate(prepared_state, column):
    info = prepared_state["state"]["columns"].get(column, {})
    rate = (info.get("state") or {}).get("target_sample_rate")
    if rate is None:
        rate = (prepared_state.get("config", {}).get("audio_config") or {}
                ).get("target_sample_rate")
    if rate is None:
        raise MultimodalFeatureError(
            f"No sample rate recorded for audio column '{column}'.")
    return int(rate)


def _columns_by_modality(prepared_state):
    columns = {m: [] for m in MODALITIES}
    for column, info in prepared_state["state"]["columns"].items():
        modality = info.get("modality")
        if modality in columns:
            columns[modality].append(column)
    return columns


def _mask(row, column):
    value = row.get(f"column_mask_{column}")
    try:
        return int(value) == 1
    except (TypeError, ValueError):
        return False


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def extract_multimodal_features(prepared_dir, output_dir, config=None):
    """Extract one uniform feature table from a Phase 9.2 output folder."""
    if config is None:
        config = MultimodalFeatureConfig()
    if not isinstance(config, MultimodalFeatureConfig):
        raise TypeError("config must be a MultimodalFeatureConfig.")
    prepared_dir = Path(prepared_dir).resolve()
    if not (prepared_dir / "samples.csv").is_file() or not (
            prepared_dir / "preprocess_state.json").is_file():
        raise MultimodalFeatureError(
            f"Not a Phase 9.2 output folder (samples.csv and "
            f"preprocess_state.json needed): {prepared_dir}")
    output = Path(output_dir).resolve()
    if output == prepared_dir or _is_inside(output, prepared_dir):
        raise MultimodalFeatureError(
            "output_dir must be outside the Phase 9.2 folder (read-only).")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"output_dir is not empty: {output}")

    samples, prepared_state = load_prepared_multimodal(prepared_dir)
    if samples.empty:
        raise MultimodalFeatureError("The Phase 9.2 folder has no samples.")
    inputs = sorted(p for p in prepared_dir.rglob("*") if p.is_file())
    before = {str(p): _fingerprint(p) for p in inputs}

    output.mkdir(parents=True, exist_ok=True)
    audit = AudioPreprocessingAuditLog()
    warnings = []
    fill = 0.0 if config.missing_fill == "zero" else np.nan
    columns = _columns_by_modality(prepared_state)
    for modality in MODALITIES:
        if modality not in config.modalities:
            columns[modality] = []
    splits = samples["split"].astype(str)
    is_train = (splits == "train").to_numpy()
    if not is_train.any():
        raise MultimodalFeatureError(
            "No TRAIN rows: every learned part is fitted on TRAIN only.")
    n = len(samples)
    rows = [samples.iloc[i].to_dict() for i in range(n)]
    blocks = []      # (names, matrix, modality, column, kind)
    state = {"fitted_on": "train", "uses_labels": False, "columns": {}}

    def add_block(names, matrix, modality, column, kind):
        blocks.append((list(names), np.asarray(matrix, dtype=np.float64),
                       modality, column, kind))

    # -- arrays are loaded once per sample, lazily --------------------------
    cache = {}

    def arrays_for(index):
        if index not in cache:
            cache.clear()
            cache[index] = load_sample_arrays(prepared_dir,
                                              rows[index]["arrays_path"])
        return cache[index]

    # -- text ----------------------------------------------------------------
    for column in columns["text"]:
        present = np.array([_mask(r, column) for r in rows])
        texts = ["" if not present[i] or not isinstance(rows[i].get(column),
                                                         str)
                 else rows[i][column] for i in range(n)]
        train_texts = [texts[i] for i in range(n) if is_train[i] and present[i]
                       and texts[i].strip()]
        info = {"modality": "text", "train_documents": len(train_texts)}
        if not train_texts:
            warnings.append(f"no_train_text:{column}")
            info["vocabulary_size"] = 0
        else:
            vectorizers = [TfidfVectorizer(
                analyzer="word", token_pattern=r"(?u)\b\w+\b",
                ngram_range=config.text_ngram_range,
                min_df=config.text_min_df,
                max_features=config.text_max_features,
                sublinear_tf=config.text_sublinear_tf, dtype=np.float64)]
            if config.text_char_ngrams:
                vectorizers.append(TfidfVectorizer(
                    analyzer="char_wb", ngram_range=(2, 4),
                    min_df=config.text_min_df,
                    max_features=config.text_max_features,
                    sublinear_tf=config.text_sublinear_tf, dtype=np.float64))
            parts, vocabulary = [], []
            try:
                for vec, tag in zip(vectorizers, ("w", "c")):
                    vec.fit(train_texts)
                    parts.append(vec.transform(texts).toarray())
                    vocabulary += [f"{tag}:{t}"
                                   for t in vec.get_feature_names_out()]
            except ValueError as exc:   # empty vocabulary
                warnings.append(f"text_vocabulary_empty:{column}")
                audit.record("fit", "text_failed", reason=str(exc),
                             details={"column": column})
                parts = []
            if parts:
                matrix = np.hstack(parts)
                matrix[~present] = 0.0
                info["vocabulary_size"] = len(vocabulary)
                info["vocabulary"] = vocabulary
                if config.text_svd_components is not None:
                    k = min(config.text_svd_components,
                            matrix.shape[1] - 1, int(is_train.sum()) - 1)
                    if k >= 1:
                        svd = TruncatedSVD(n_components=k,
                                           random_state=config.seed)
                        svd.fit(matrix[is_train & present])
                        reduced = svd.transform(matrix)
                        info["svd_components"] = k
                        info["svd_explained_variance"] = float(
                            svd.explained_variance_ratio_.sum())
                        names = [feature_column("text", column, f"svd_{i:03d}")
                                 for i in range(k)]
                        add_block(names, reduced, "text", column, "svd")
                    else:
                        warnings.append(f"text_svd_skipped:{column}")
                        info["svd_components"] = 0
                if config.text_svd_components is None or not info.get(
                        "svd_components"):
                    names = [feature_column("text", column, f"tfidf_{i:04d}")
                             for i in range(matrix.shape[1])]
                    add_block(names, matrix, "text", column, "tfidf")
                audit.record("fit", "text_tfidf", details={
                    "column": column, "documents": len(train_texts),
                    "vocabulary": len(vocabulary)})
            else:
                info["vocabulary_size"] = 0
        if config.text_stats:
            matrix = np.vstack([text_statistics(t) for t in texts])
            matrix[~present] = fill
            names = [feature_column("text", column, s) for s in TEXT_STATS]
            add_block(names, matrix, "text", column, "stats")
        state["columns"][column] = info

    # -- image ---------------------------------------------------------------
    video_config = config.video_feature_config()
    embedder = None
    if config.backbone is not None and (columns["image"] or columns["video"]):
        embedder = LocalBackboneEmbedder(
            config.backbone, config.backbone_weights, device=config.device)
        state["backbone"] = {"name": embedder.name, "dim": embedder.dim,
                             "weights_sha256": embedder.weights_sha256}
    try:
        base_names = frame_feature_names(video_config)
        for column in columns["image"]:
            names = [feature_column("image", column, f) for f in base_names]
            matrix = np.full((n, len(names)), fill)
            emb = None
            if embedder is not None:
                emb = np.full((n, embedder.dim), fill)
            for i in range(n):
                if not _mask(rows[i], column):
                    continue
                image = arrays_for(i)[column]
                matrix[i] = compute_frame_features(image, video_config)
                if embedder is not None:
                    emb[i] = embedder.embed(image[None])[0]
            add_block(names, matrix, "image", column, "handcrafted")
            if emb is not None:
                add_block([feature_column("image", column, f"emb_{j:04d}")
                           for j in range(emb.shape[1])], emb, "image",
                          column, "embedding")
            state["columns"][column] = {"modality": "image",
                                        "features": len(names)}

        # -- video -----------------------------------------------------------
        dim = embedder.dim if embedder is not None else 0
        base_names = clip_feature_names(video_config, embedding_dim=dim)
        motion_index = len(frame_feature_names(video_config))
        motion_series = {}
        for column in columns["video"]:
            names = [feature_column("video", column, f) for f in base_names]
            matrix = np.full((n, len(names)), fill)
            for i in range(n):
                if not _mask(rows[i], column):
                    continue
                arrays = arrays_for(i)
                frames = arrays[column]
                stamps = arrays.get(f"{column}__timestamps")
                duration = None
                if stamps is not None and len(stamps) > 1:
                    step = float(np.median(np.diff(stamps)))
                    duration = float(stamps[-1] - stamps[0] + max(step, 0.0))
                aspect = frames.shape[2] / frames.shape[1]
                embeddings = embedder.embed(frames) if embedder else None
                vector, sequence = compute_clip_features(
                    frames, video_config, duration_seconds=duration,
                    aspect_ratio=aspect, embeddings=embeddings)
                matrix[i] = vector
                motion_series[(column, i)] = sequence[:, motion_index]
            add_block(names, matrix, "video", column, "handcrafted")
            state["columns"][column] = {"modality": "video",
                                        "features": len(names),
                                        "duration_from": "frame_timestamps"}
    finally:
        if embedder is not None:
            embedder.close()

    # -- audio ---------------------------------------------------------------
    for column in columns["audio"]:
        rate = _audio_rate(prepared_state, column)
        try:
            extractor = AudioFeatureExtractor(
                config.audio_feature_config(rate))
        except ValueError as exc:
            raise MultimodalFeatureError(
                f"Audio feature config invalid for {rate} Hz: {exc}") from exc
        base = extractor.feature_names()
        names = [feature_column("audio", column, f) for f in base]
        matrix = np.full((n, len(names)), fill)
        failed = 0
        for i in range(n):
            if not _mask(rows[i], column):
                continue
            signal = arrays_for(i)[column]
            try:
                vector, _ = extractor.extract_signal(signal, rate)
            except ValueError as exc:
                failed += 1
                audit.record("extract", "audio_failed", row=i,
                             reason=str(exc), details={"column": column})
                continue
            matrix[i] = vector
        if failed:
            warnings.append(f"audio_feature_failures:{column}:{failed}")
        add_block(names, matrix, "audio", column, "handcrafted")
        state["columns"][column] = {"modality": "audio", "sample_rate": rate,
                                    "features": len(names),
                                    "failures": failed}

    # -- audio-video ---------------------------------------------------------
    av = prepared_state["state"].get("av_sync")
    if (config.av_features and av and av["audio_column"] in columns["audio"]
            and av["video_column"] in columns["video"]):
        key = av["array_key"]
        names = [f"av__{_safe(av['audio_column'])}__"
                 f"{_safe(av['video_column'])}__{f}" for f in AV_FEATURES]
        matrix = np.full((n, len(names)), fill)
        present = np.zeros(n, dtype=bool)
        for i in range(n):
            if not (_mask(rows[i], av["audio_column"])
                    and _mask(rows[i], av["video_column"])):
                continue
            arrays = arrays_for(i)
            if key not in arrays:
                continue
            motion = motion_series.get((av["video_column"], i))
            matrix[i] = av_window_features(arrays[key], motion,
                                           config.av_silence_rms)
            present[i] = True
        add_block(names, matrix, "av", f"{av['audio_column']}+"
                  f"{av['video_column']}", "sync")
        state["av"] = {"array_key": key, "samples_with_windows":
                       int(present.sum())}

    # -- tabular -------------------------------------------------------------
    for column in columns["tabular"]:
        info = dict(prepared_state["state"]["columns"][column])
        values = [r.get(column) for r in rows]
        present = np.array([_mask(r, column) for r in rows])
        if info.get("kind") == "numeric":
            numeric = pd.to_numeric(pd.Series(values, dtype=object),
                                    errors="coerce").to_numpy(dtype=float, copy=True)
            numeric[np.isnan(numeric)] = fill
            add_block([feature_column("tabular", column, "value")],
                      numeric[:, None], "tabular", column, "numeric")
            state["columns"][column] = {"modality": "tabular",
                                        "kind": "numeric"}
        else:
            train_values = [str(values[i]) for i in range(n)
                            if is_train[i] and present[i]
                            and not pd.isna(values[i])]
            counts = Counter(train_values)
            kept = [c for c, _ in sorted(counts.items(),
                                         key=lambda item: (-item[1], item[0]))
                    ][:config.tabular_max_categories]
            if len(counts) > len(kept):
                warnings.append(f"tabular_categories_capped:{column}")
            matrix = np.zeros((n, len(kept) + 1))
            for i, value in enumerate(values):
                if pd.isna(value):
                    continue
                text = str(value)
                if text in kept:
                    matrix[i, kept.index(text)] = 1.0
                else:
                    matrix[i, -1] = 1.0
            names = [feature_column("tabular", column, f"is_{c}")
                     for c in kept]
            names.append(feature_column("tabular", column, "is_other"))
            if len(set(names)) != len(names):
                raise MultimodalFeatureError(
                    f"Category names of '{column}' collide after cleaning.")
            add_block(names, matrix, "tabular", column, "onehot")
            state["columns"][column] = {"modality": "tabular",
                                        "kind": "categorical",
                                        "categories": kept}

    # -- masks ---------------------------------------------------------------
    for modality in config.modalities:
        key = f"modality_mask_{modality}"
        if key in samples.columns:
            add_block([f"mask__{modality}"],
                      samples[key].fillna(0).to_numpy(dtype=float)[:, None],
                      "mask", modality, "mask")
    for modality in config.modalities:
        for column in columns[modality]:
            key = f"column_mask_{column}"
            if key in samples.columns:
                add_block([f"mask__{MODALITY_PREFIX[modality]}__"
                           f"{_safe(column)}"],
                          samples[key].fillna(0).to_numpy(dtype=float)[:, None],
                          "mask", column, "mask")

    if not blocks:
        raise MultimodalFeatureError("No feature was extracted.")

    # -- assemble ------------------------------------------------------------
    names = [name for block in blocks for name in block[0]]
    duplicates = [k for k, v in Counter(names).items() if v > 1]
    if duplicates:
        raise MultimodalFeatureError(
            f"Duplicate feature names after cleaning: {duplicates[:5]}")
    matrix = np.hstack([block[1] for block in blocks])
    features = pd.DataFrame(matrix, columns=names)
    ids = samples[[c for c in ID_COLUMNS if c in samples.columns]].copy()
    ids.loc[ids["split"].astype(str) == "test", "label"] = np.nan
    table = pd.concat([ids.reset_index(drop=True), features], axis=1)
    manifest = []
    for block_names, _matrix, modality, column, kind in blocks:
        for name in block_names:
            manifest.append({"name": name, "modality": modality,
                             "column": column, "kind": kind})

    numeric_names = [e["name"] for e in manifest if e["kind"] != "mask"]
    scaler = fit_feature_scaler(table, numeric_names)
    train_values = features.loc[is_train, numeric_names]
    constant = [c for c in numeric_names
                if train_values[c].nunique(dropna=True) <= 1]
    nan_counts = features[numeric_names].isna().sum()
    state.update({
        "scaler": scaler,
        "constant_in_train": constant,
        "nan_columns": {k: int(v) for k, v in nan_counts.items() if v},
    })

    # -- write ---------------------------------------------------------------
    features_path = output / "features.csv"
    table.to_csv(features_path, index=False, encoding="utf-8")
    manifest_path = output / "feature_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    after = {str(p): _fingerprint(p) for p in inputs}
    unchanged = after == before
    if not unchanged:
        warnings.append("phase_9_2_folder_changed_during_run")
    counts = Counter(e["modality"] for e in manifest)
    full_state = {
        "phase": PHASE,
        "source": str(prepared_dir),
        "config": config.to_dict(),
        "config_id": config.config_id,
        "rows": int(n),
        "rows_by_split": dict(sorted(Counter(splits).items())),
        "feature_count": len(names),
        "features_by_modality": dict(sorted(counts.items())),
        "naming": ("<modality>__<column>__<feature>; masks: mask__<modality>"
                   " and mask__<modality>__<column>"),
        "missing_fill": config.missing_fill,
        "state": state,
        "inputs_unchanged": unchanged,
        "warnings": sorted(set(warnings)),
    }
    audit.record("write", "features", details={
        "rows": int(n), "features": len(names)})
    full_state["audit_summary"] = audit.summary()
    state_path = output / "feature_state.json"
    state_path.write_text(json.dumps(_json_safe(full_state), indent=2,
                                     default=str), encoding="utf-8")
    audit_path = audit.write_jsonl(output / "audit_log.jsonl")
    return MultimodalFeatureResult(
        output_dir=str(output),
        features=table,
        feature_manifest=manifest,
        state=full_state,
        audit_log=audit,
        paths={"features_csv": str(features_path),
               "feature_manifest": str(manifest_path),
               "feature_state": str(state_path),
               "audit_log": str(audit_path)},
        warnings=full_state["warnings"],
    )


def load_multimodal_features(output_dir):
    """Return ``(features_frame, manifest, state)`` of a Phase 9.3 run."""
    output = Path(output_dir)
    features = pd.read_csv(output / "features.csv",
                           dtype={"sample_id": str, "label": str,
                                  "split": str, "group_id": str})
    manifest = json.loads((output / "feature_manifest.json")
                          .read_text(encoding="utf-8"))
    state = json.loads((output / "feature_state.json")
                       .read_text(encoding="utf-8"))
    return features, manifest, state


def format_features_summary(result):
    state = result.state
    lines = [
        "Multimodal features (Phase 9.3)",
        f"  output    : {result.output_dir}",
        f"  rows      : {state['rows']} {state['rows_by_split']}",
        f"  features  : {state['feature_count']} "
        f"{state['features_by_modality']}",
        f"  inputs    : "
        f"{'unchanged' if state['inputs_unchanged'] else 'CHANGED'}",
    ]
    for warning in result.warnings:
        lines.append(f"    warning: {warning}")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Extract classic multimodal features (Phase 9.3) from a "
                    "Phase 9.2 output folder.")
    parser.add_argument("prepared_dir", help="Phase 9.2 output folder.")
    parser.add_argument("--output", required=True, help="New output folder.")
    parser.add_argument("--modalities", default=",".join(MODALITIES))
    parser.add_argument("--missing-fill", default="zero",
                        choices=MISSING_FILLS)
    parser.add_argument("--text-max-features", type=int, default=256)
    parser.add_argument("--text-svd", type=int, default=None)
    parser.add_argument("--char-ngrams", action="store_true")
    parser.add_argument("--n-mfcc", type=int, default=13)
    parser.add_argument("--backbone", default=None)
    parser.add_argument("--backbone-weights", default=None)
    parser.add_argument("--no-av", action="store_true")
    args = parser.parse_args(argv)
    config = MultimodalFeatureConfig(
        modalities=tuple(m.strip() for m in args.modalities.split(",")
                         if m.strip()),
        missing_fill=args.missing_fill,
        text_max_features=args.text_max_features,
        text_svd_components=args.text_svd,
        text_char_ngrams=args.char_ngrams,
        audio_n_mfcc=args.n_mfcc,
        backbone=args.backbone,
        backbone_weights=args.backbone_weights,
        av_features=not args.no_av,
    )
    result = extract_multimodal_features(args.prepared_dir, args.output,
                                         config)
    print(format_features_summary(result))
    print(f"Saved: {result.paths['features_csv']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
