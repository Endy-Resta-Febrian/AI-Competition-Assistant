# Audio Intelligence (Stage 7)

Status: Phase 7.1 (dataset loader, file inspector, and dataset
profiler), Phase 7.2 (audio preprocessing), Phase 7.3 (feature
extraction), Phase 7.4 (classical baseline), Phase 7.5 (local neural
model, optional PyTorch), and Phase 7.6 (end-to-end pipeline and
submission) are implemented.
Stage 7 is READY (2026-12-10, full regression 1638 tests, skipped: 6).

## Phase 7.1 - Loader, Inspector, Profiler

Code that audio, video and multimodal share (feature-table classifiers,
train/valid split, model selection, submission files) is in
`src/media_common/`; the audio modules keep the earlier names.

Modules in `src/audio/`:

| Module | Purpose |
|---|---|
| `audio_inspector.py` | Read-only inspection of one file: status, container, codec, sample rate, channels, bit depth, frames, duration, SHA-256, peak/RMS amplitude. |
| `audio_loader.py` | `load_audio_dataset`: index a folder (labels from class sub-folders, optional `train/`, `valid/`, `test/` split folders) or a CSV manifest (path column + optional label/split columns). |
| `audio_profiler.py` | `AudioProfiler`: dataset report, quarantine candidates, readiness; `quarantine_audio_files` (copy only); CLI. |

### Formats and dependencies

- WAV (PCM 8/16/24/32-bit, IEEE float 32/64-bit, WAVE_FORMAT_EXTENSIBLE):
  header parsed with the Python standard library; signal statistics use
  NumPy. No extra dependency.
- FLAC: STREAMINFO header (sample rate, channels, bit depth, length) parsed
  with the standard library. Peak/RMS for FLAC only when `soundfile` is
  installed.
- MP3 / OGG: need an optional backend. `soundfile`, `torchaudio`, and
  `librosa` are tried in that order with lazy imports. Without any of them
  the file gets status `dependency_missing` and a clear install hint; it is
  NOT treated as corrupt and NOT quarantined.
- Other audio extensions (`.m4a`, `.aac`, `.aiff`, ...) are indexed and
  reported as `unsupported_format`.

No new required dependency was added.

### File status and flags

Status: `ok`, `missing`, `empty` (0 bytes or no frames), `corrupt`,
`unsupported_format`, `dependency_missing`.

Flags: `too_short` (below `min_duration_seconds`, default 0.1 s),
`too_long` (only when `max_duration_seconds` is set; reported, not
quarantined), `silent` (peak below `silence_threshold_dbfs`, default -60
dBFS), `truncated_data`, `extension_mismatch`, `unknown_length`,
`duplicate`, `exact_duplicate`, `cross_label_duplicate`,
`cross_split_duplicate`.

### Report contents

Summary counts, status and flag counts, sample-rate / channel / bit-depth /
container distributions (with `mixed_sample_rates` and `mixed_channels`),
duration statistics overall and per label, label distribution, proportions,
imbalance ratio, classes below a minimum sample count, per-split label
counts, exact duplicate groups (SHA-256), loader issues (missing files,
empty paths, duplicate manifest rows, missing labels), the
`UniversalSchemaProfiler` profile of the index/manifest columns, quarantine
candidates, and a readiness verdict (`ready`, `needs_review`, `not_ready`).

### Quarantine policy

- The original dataset is never modified, moved, or deleted.
- `quarantine_audio_files` COPIES candidates to `<quarantine_dir>/files/`
  and writes `quarantine_manifest.csv` with reasons and hashes.
- For folder datasets the quarantine folder must be outside the dataset
  root, otherwise the copies would be indexed again.
- Same-label exact duplicates: the first copy (sorted by path) is kept, the
  others become `exact_duplicate` candidates. Identical files with
  different labels are all marked `cross_label_duplicate` for review.

### Usage

```powershell
.\.venv\Scripts\python.exe -m src.audio.audio_profiler D:/data/my_audio --output D:/reports/audio_profile
.\.venv\Scripts\python.exe -m src.audio.audio_profiler D:/data/train.csv --path-column file --label-column target --output D:/reports/audio_profile --quarantine-dir D:/reports/audio_quarantine
```

```python
from src.audio import AudioProfiler, profile_audio_dataset, save_audio_profile

report = profile_audio_dataset("D:/data/my_audio", profiler=AudioProfiler(min_duration_seconds=0.5))
save_audio_profile(report, "D:/reports/audio_profile")
```

### Known limitations

- Duplicate detection is exact (byte-identical files) only; near-duplicate
  audio (re-encoded or trimmed copies) is not detected yet.
- Silence detection uses peak amplitude of the whole file; partially silent
  clips are not detected.
- MP3/OGG inspection was not exercised with a real backend in the tests
  (the no-backend path is tested with a mock).
- Tests use small synthetic WAV/FLAC headers; they validate code paths, not
  behaviour on a real competition dataset.
- Not wired into the interactive orchestrator or agent tools.

## Phase 7.2 - Audio Preprocessing

Module: `src/audio/audio_preprocessor.py`.

| Piece | Purpose |
|---|---|
| `decode_audio` | Decode to float64 `(frames, channels)`. WAV (PCM 8/16/24/32, float) built in; FLAC/MP3/OGG through optional `soundfile`, `torchaudio`, or `librosa` (lazy import; `AudioDependencyError` with an install hint when none is present). |
| `to_mono` | Down-mix policy: `mean` (default), `first`, or `keep`. |
| `resample_audio` | `polyphase` (`scipy.signal.resample_poly`, anti-aliased) or `linear` (NumPy only). |
| `trim_silence` | Remove leading/trailing frames below an RMS threshold (default -50 dBFS, 20 ms windows, 10 ms kept). |
| `normalize_amplitude` | `peak` (default -1 dBFS), `rms`, or `none`; gain capped by `max_gain_db`, result peak-limited to 1.0. |
| `fix_length` / `chunk_signal` | Crop (`start`/`center`/`end`) or zero-pad (`end`/`center`) to a fixed duration, or split into fixed chunks with optional hop. |
| `AudioPreprocessor` | `fit(train_paths)` learns from TRAIN files only and never sees labels: target sample rate (`"auto"` = most common train rate), target duration (`"auto"` = percentile of trimmed train durations, capped), RMS target (`"auto"` = median train RMS). `transform_file` applies the frozen state to any split. |
| `split_audio_train_valid` | Reproducible split with the seed stored; stratified by label when every class has 2+ files; files with the same SHA-256 are grouped so identical audio never lands in both train and valid. |
| `prepare_audio_dataset` | End-to-end: profile (7.1), copy problem files to `quarantine/` (never deleted), split (predefined `valid/` folders are respected), fit on train, write processed WAV files, ignore test labels, write manifests, state, and audit log, then verify the originals are unchanged. |

Outputs in the (new, empty) output folder:

```
processed/<split>/<label>/<row>_<name>.wav   (test: processed/test/<row>_<name>.wav)
quarantine/files/...                        copies of quarantined files
processed_manifest.csv                      one row per written file/chunk
split_manifest.csv                          row, path, split, label (test label empty)
quarantine_manifest.csv                     reasons per quarantined file
preprocessing_state.json                    config, fitted state, seed, split summary
audit_log.jsonl                             every decision and change
```

Default quarantine reasons: missing, empty, corrupt, unsupported_format,
too_short, silent, truncated_data, cross_label_duplicate, plus
missing_label for labeled train/valid rows. Exact duplicates with the
same label are kept and grouped by default (`quarantine_exact_duplicates=True`
quarantines the redundant copies). Files that cannot be decoded at
transform time are quarantined as `dependency_missing`, `decode_failed`,
or `silent_after_trim`.

Safety rules:

- The output folder must be new or empty and, for folder datasets, outside
  the dataset root. Nothing is overwritten.
- Original files are only read; size and modification time are checked
  before and after (`originals_unchanged` in the state).
- Labels of test rows are dropped before any step and never written.

CLI:

```
.\.venv\Scripts\python.exe -m src.audio.audio_preprocessor DATA_DIR --output OUT_DIR --target-sr 16000 --duration 1.0 --seed 42
```

Options: `--target-sr` (int, `auto`, `none`), `--mono`, `--normalization`,
`--target-dbfs`, `--no-trim`, `--length-mode` (`fixed`, `chunk`, `none`),
`--duration` (seconds or `auto`), `--valid-size`, `--seed`, and for CSV
manifests `--path-column`, `--label-column`, `--split-column`,
`--audio-root`.

### Phase 7.2 limitations

- Silence trimming is energy based (no voice activity detection).
- Loudness normalisation is peak/RMS, not LUFS.
- Polyphase resampling quality depends on SciPy's default filter.
- Decoding with a real FLAC/MP3/OGG backend is exercised only when that
  optional backend is installed; synthetic tests use WAV files.
- Not wired into the orchestrator or agent tools.

## Phase 7.3 - Audio Feature Extraction

Module: `src/audio/audio_features.py`. NumPy and SciPy only; `librosa` and
`torchaudio` are not required (they are used only by optional comparison
tests when installed).

| Piece | Purpose |
|---|---|
| `stft_power` | Framed, windowed real FFT (Hann default, centre padding) returning a power or magnitude spectrogram `(n_fft // 2 + 1, n_frames)`; `1 + len // hop` frames when centred. |
| `mel_filterbank` | Triangular mel filters `(n_mels, n_fft // 2 + 1)`, Slaney (default) or HTK mel scale, optional Slaney area normalisation, `fmin`/`fmax`. |
| `power_to_db` / `log_mel_spectrogram` | `10 * log10(max(S, amin) / ref)` with optional `top_db` clipping (default 80 dB). |
| `mfcc` | Orthonormal DCT-II (`scipy.fft.dct`) of the log-mel spectrogram, first `n_mfcc` coefficients, optional liftering. |
| `compute_deltas` | Savitzky-Golay first/second derivative over time (`width` 9, `mode="interp"`). |
| Frame descriptors | `zero_crossing_rate`, `rms_energy`, `spectral_centroid` (Hz), `spectral_rolloff` (Hz, 85 % default). Silent frames give 0, never NaN. |
| `AudioFeatureConfig` | Validated, JSON-serializable parameters (`sample_rate`, `n_fft`, `hop_length`, `win_length`, `window`, `n_mels`, `fmin`, `fmax`, `mel_scale`, `top_db`, `n_mfcc`, `lifter`, delta options, `stats`) with a stable `config_id` hash. |
| `AudioFeatureExtractor` | Frame-level arrays and a fixed-length summary vector: per-coefficient statistics (default mean and std) of MFCC, MFCC delta, log-mel bands, ZCR, RMS, centroid, rolloff, plus `duration_seconds` and `n_frames`. Column names such as `mfcc_00_mean`, `logmel_23_std`, `zcr_mean`. |
| `extract_audio_features` | Dataset helper: reads a Phase 7.2 output folder (`processed_manifest.csv`), a CSV manifest, or a folder of audio files, and writes the feature table to a NEW output folder. |

Outputs in the (new, empty) output folder:

```
features.csv              id columns (row, segment, split, label, relative_path,
                          source_path, sample_rate, sha256) + feature columns
feature_matrix.npz        X (float64), feature_names, row, segment, split, label
feature_names.json        column order of X
feature_scaler.json       mean/std per feature fitted on TRAIN rows only (not applied)
feature_failures.csv      files that failed, with reason and quarantine copy
quarantine/files/...      copies of failed files (originals untouched)
feature_state.json        config, config_id, counts, cache stats, library versions
audit_log.jsonl           every decision
cache/<sha256>_<config_id>.npz   optional frame-level cache (--cache)
frames/row<r>_seg<s>.npz         optional frame-level arrays (--save-frames)
```

Rules: input files are only read (size and mtime are checked before and
after, `originals_unchanged`); the output folder must be new or empty and
outside the source folder; labels of rows with split `test` are never
written; failures are quarantined with reason `missing`,
`dependency_missing`, `decode_failed`, or `feature_failed`. The results
are deterministic for the same input and configuration.

CLI:

```
.\.venv\Scripts\python.exe -m src.audio.audio_features D:/work/audio_prepared --output D:/work/audio_features --n-fft 512 --hop-length 160 --n-mels 40 --n-mfcc 13 --cache
```

Options: `--sample-rate`, `--n-fft`, `--hop-length`, `--win-length`,
`--window`, `--n-mels`, `--n-mfcc`, `--fmin`, `--fmax`, `--mel-scale`,
`--top-db`, `--no-delta`, `--delta2`, `--no-log-mel-stats`, `--stats`
(comma list of mean, std, min, max, median), `--cache`, `--cache-dir`,
`--save-frames`, and for CSV manifests `--path-column`, `--label-column`,
`--split-column`, `--audio-root`.

### Phase 7.3 limitations

- Features are generic signal descriptors; they say nothing about the
  accuracy a model will reach on a real competition dataset.
- Tests use synthetic sine/noise signals. Agreement with librosa is
  checked only when librosa is installed (not part of the default
  environment).
- Summary statistics discard temporal order; sequence models come later.
- Not wired into the orchestrator or agent tools.

## Pretrained audio models

`src.pretrained extract --audio` uses AST, HuBERT or Whisper as a frozen model; see
[Frozen pretrained models](../pretrained/README.md#audio).

## Phase 7.4 - Classical Audio Baseline

Module: `src/audio/audio_baseline.py`. scikit-learn (already required) and
optional LightGBM (lazy import; skipped with a note when it cannot be
imported). No new dependency, nothing is downloaded.

| Piece | Purpose |
|---|---|
| `load_feature_table` | Reads a Phase 7.3 output folder: `features.csv` (id columns as text, features as float), `feature_names.json`, `feature_state.json`. |
| `AudioBaselineConfig` | Validated options recorded in every report: `model` (`majority`, `logistic_regression`, `linear_svc`, `random_forest`, `lightgbm`), `seed`, `class_weight` (`None`/`balanced`), `scale_features`, `C`, `max_iter`, `n_estimators`, `max_depth`, `min_samples_leaf`, `learning_rate`, `num_leaves`, `min_child_samples`. |
| `AudioBaselineClassifier` | `StandardScaler` + model in one pipeline, fitted on TRAIN rows only. Prediction reads only the feature columns. `scores` returns probabilities (decision scores for `linear_svc`). `feature_importance` lists the top features. |
| `aggregate_segment_scores` | Averages segment scores per file (`row`), so chunked files (Phase 7.2 chunk mode) get one prediction. |
| `evaluate_audio_predictions` | Selected metrics (`accuracy`, `balanced_accuracy`, `macro_f1`, `weighted_f1`, `macro_precision`, `macro_recall`), per-class precision/recall/F1/support, confusion matrix. |
| `run_audio_baseline` | Fit on train, evaluate on valid (file level by default, `level="segment"` optional), predict test with test labels blanked; JSON-safe report with seed, config, Phase 7.3 `config_id`, label distributions, warnings (small classes, unseen valid labels, train/valid overlap), library versions. |
| `run_audio_baselines` | Runs several models plus the majority-class reference, ranks them on a validation metric (first selected metric by default), and gives a simple recommendation: the best model only when it beats the reference by more than 0.02. |
| `save_audio_baseline_artifacts` | Writes `comparison.json` and one folder per model (`baseline_report.json`, `valid_predictions.csv`, `test_predictions.csv`) into a NEW or empty folder; nothing is overwritten. |

CLI:

```
.\.venv\Scripts\python.exe -m src.audio.audio_baseline D:/work/audio_features --output D:/work/audio_baseline --models logistic_regression,linear_svc,random_forest,lightgbm --metrics macro_f1,accuracy,weighted_f1 --seed 42
```

Options: `--models`, `--metrics`, `--primary-metric`, `--seed`,
`--class-weight` (`none`, `balanced`), `--level` (`file`, `segment`),
`--no-reference`.

### Phase 7.4 limitations

- Model selection uses one validation split; there is no cross-validation
  or hyper-parameter search yet. Small validation sets give noisy rankings.
- Reported metrics are validation metrics on the data provided. They are
  not a claim about real-world or leaderboard accuracy. Tests use
  synthetic tones of different frequencies, which are easy to separate.
- Summary features discard temporal order; Phase 7.5 adds a small CNN on
  log-mel spectrograms.
- Trained models are not saved to disk; the next phase can refit them from
  the recorded configuration and seed.
- Not wired into the orchestrator or agent tools.

## Phase 7.5 - Local Neural Audio Model (small CNN on log-mel)

Module: `src/audio/audio_neural.py`. PyTorch is OPTIONAL and imported
lazily: without it, config, input loading, estimates and the comparison
still work, and training raises `AudioNeuralDependencyError` with a clear
message. Nothing is downloaded, no cloud service is used, and initial
weights can only come from a local file.

| Piece | Purpose |
|---|---|
| `load_log_mel_inputs` | Log-mel spectrogram for every row of a Phase 7.3 output folder, aligned with `features.csv`: saved `frames/` first, then the `.npz` cache, else recomputed from `source_path` with the exact Phase 7.3 config (sha256 checked). Same rows and split as the Phase 7.4 baseline. |
| `AudioNeuralConfig` | Validated options recorded in every report: `seed`, `device` (`auto`, `cpu`, `cuda`, `cuda:N`), `epochs`, `batch_size`, `learning_rate`, `weight_decay`, `channels`, `dropout`, `max_frames`, `holdout_fraction`, `early_stopping_patience`, `monitor` (`loss`, `accuracy`, `macro_f1`), `class_weight`, `augment_time_shift`, `augment_noise_std`, `use_amp`, `max_memory_fraction`, `init_weights_path`. |
| `AudioNeuralClassifier` | Small 2-D CNN trained from scratch (Conv-BatchNorm-ReLU-MaxPool blocks, global average pooling, linear head). Per-mel-band normalisation from the train fit part only. Early stopping on a holdout taken from TRAIN (grouped by file), never from valid; the best epoch is restored. Augmentation (random time shift, Gaussian noise) on training batches only. `predict_proba`, `predict`, `release`, `save`. |
| `estimate_cnn_parameters`, `estimate_cnn_memory_mb` | Exact parameter count and rough training/inference VRAM/RAM estimate; on CUDA, training stops early with `MemoryError` when the estimate exceeds `max_memory_fraction` of free memory. |
| `run_audio_neural` | Fit on train, evaluate on valid with the Phase 7.4 metrics (accuracy, macro/weighted F1, per-class report, confusion matrix; per-file averaging of segment probabilities), predict test with labels blanked. Report holds seed, config, history, resources, leakage guards, Phase 7.3 `config_id`, versions. Only one model is in memory at a time; the model is released after prediction unless `keep_model=True`. |
| `load_audio_baseline_report`, `compare_with_audio_baseline` | Read a Phase 7.4 `baseline_report.json` (or pick the recommended model from a 7.4 output folder) and compare metrics on the same validation split; mismatched rows, level, labels or `config_id` make `comparable` false. |
| `save_audio_neural_artifacts`, `load_audio_neural_classifier` | `neural_report.json`, `training_history.csv`, `valid_predictions.csv`, `test_predictions.csv`, `comparison_with_baseline.json`, optional `model/` (`model_state.pt` + `model_metadata.json`) in a NEW or empty folder; loading uses `torch.load(weights_only=True)` from a local folder. |

CLI:

```
.\.venv\Scripts\python.exe -m src.audio.audio_neural D:/work/audio_features --output D:/work/audio_neural --baseline D:/work/audio_baseline --epochs 30 --batch-size 32 --device auto --seed 42
```

Options: `--baseline`, `--baseline-model`, `--metrics`, `--level`,
`--seed`, `--device`, `--epochs`, `--batch-size`, `--learning-rate`,
`--weight-decay`, `--channels` (e.g. `16,32,64`), `--dropout`,
`--max-frames`, `--holdout-fraction`, `--patience`, `--monitor`,
`--class-weight`, `--time-shift`, `--noise-std`, `--amp`,
`--init-weights`, `--frame-source` (`auto`, `frames`, `cache`,
`recompute`), `--save-model`.

### Phase 7.5 limitations

- Trained from scratch without pretraining. On small datasets a CNN
  usually does NOT beat the Phase 7.4 classical baseline; use the
  comparison before choosing it.
- One validation split; small metric differences can be noise. Reported
  metrics are not a claim about real-world or leaderboard accuracy.
  Tests use synthetic tones and synthetic spectrograms.
- Memory figures are estimates, not measurements (peak CUDA memory is
  recorded after training on GPU).
- Inputs are cropped (start kept) or zero-padded to `max_frames`; long
  recordings should be chunked in Phase 7.2.
- Not wired into the orchestrator or agent tools.

## Phase 7.6 - End-to-end Pipeline, Evaluation and Submission

Modules: `src/audio/audio_pipeline.py` and `src/audio/audio_submission.py`.
No new dependency, nothing is downloaded. Inputs are only read; every
output goes to a NEW or empty folder.

Steps of `run_audio_pipeline(source, output_dir, config)`:

1. Source detection (`detect_audio_source`): a raw audio folder or CSV
   manifest runs Phase 7.2 (`prepared/`); a Phase 7.2 output folder
   (`processed_manifest.csv`) runs Phase 7.3 (`features/`, with the
   `.npz` cache so Phase 7.5 can reuse the log-mel); a Phase 7.3 output
   folder (`features.csv`) is used as is.
2. Phase 7.4 baselines with the majority reference (`baseline/`).
3. Phase 7.5 small CNN (`neural/`) when `neural="auto"` and PyTorch can
   be imported, or always with `neural="on"` (fails clearly without
   PyTorch); `neural="off"` skips it. Same train/valid/test rows as 7.4.
4. Model choice on VALID (`select_audio_model`): highest primary metric;
   ties go to the simpler model; the CNN must beat the best baseline by
   `min_improvement` (default 0.01), otherwise the baseline is chosen.
   Cautions when the choice does not beat the majority reference by more
   than 0.02 or when valid has fewer than 30 files.
5. Refit of the chosen model: `refit="train_valid"` (default) fits it
   again on train + valid with the recorded config and seed (Phase 7.4
   models are not stored, so they are always refitted); `refit="train"`
   keeps a model fitted on train only. Validation metrics always describe
   the model fitted on train only.
6. File-level test predictions (segment scores averaged per file; test
   labels blanked and never read) and a validated submission
   (`submission.csv`).
7. Evaluation of the chosen model on valid: all six metrics, per-class
   report, confusion matrix, most frequent confusions, misclassified
   files.

| Output | Content |
|---|---|
| `pipeline_report.json` | Status (`COMPLETED`, or `COMPLETED_NO_TEST_SPLIT` when there is no test split), source kind, config, per-step status and duration, file counts, baseline ranking, neural status, selection with reason and cautions, final model (fit on, segments), submission report, leakage guards, warnings. |
| `summary.txt` | Short text summary (also printed by the CLI). |
| `evaluation.json`, `per_class_metrics.csv`, `confusion_matrix.csv` | Validation evaluation of the chosen model. |
| `valid_predictions.csv`, `valid_errors.csv` | Validation predictions of the chosen model; misclassified files only. |
| `test_predictions.csv` | One row per test file: `submission_id`, `row`, `segments`, `relative_path`, `prediction`, `confidence`, `proba_<class>` (when the model gives probabilities). |
| `submission.csv`, `submission_report.json` | Submission and its checks. |
| `final_model/` | Only with `save_model=True` / `--save-model`: `final_model.json` plus `baseline_model.joblib` (pickle: load only files you created) or `neural/` (Phase 7.5 format). `load_audio_pipeline_model` reads it. |

Submission (`AudioSubmissionConfig`): `id_column` (default `id`),
`target_column` (default `label`), `id_source` (`auto`, `filename`,
`stem`, `relative_path`, `row`), optional `label_mapping` and
`allowed_labels`. With a sample submission, `auto` picks the id kind
whose id set equals the sample ids, and the sample's row and column order
are kept (a two-column sample also gives the column names). Without a
sample, `auto` means the file name. Checks: row count, id set, unique
ids, no missing targets, allowed labels; the file is read back after
writing and never overwritten.

Competition metric names: `resolve_audio_metric` accepts the Phase 7.4
names and aliases such as `f1_macro`, `acc`, `balanced_acc`, `uar`
(= macro recall). Every metric is "higher is better".

CLI:

```
.\.venv\Scripts\python.exe -m src.audio.audio_pipeline D:/data/audio_competition --output D:/work/audio_run_01 --sample-submission D:/data/audio_competition/sample_submission.csv --primary-metric macro_f1 --neural auto --epochs 30 --device auto --seed 42
```

Options: `--sample-submission`, `--id-column`, `--target-column`,
`--id-source`, `--label-mapping` (JSON text or file), `--metrics`,
`--primary-metric`, `--models`, `--class-weight`, `--level`, `--seed`,
`--neural` (`auto`, `on`, `off`), `--epochs`, `--batch-size`, `--device`,
`--min-improvement`, `--refit` (`train_valid`, `train`), `--valid-size`
(raw source only), `--save-model`.

`--folds 5` scores every labelled file instead of one split: see [K-fold scores](../pipeline_folds.md).

### Phase 7.6 limitations

- Classification only (one label per file). One validation split, no
  cross-validation or hyper-parameter search; small valid sets give
  noisy model choices.
- Validation metrics are measured on the data provided and describe the
  model fitted on train only; the refitted model has no held-out score.
  Nothing here is a claim about real-world or leaderboard accuracy.
  Tests use synthetic tones.
- Phase 7.2/7.3 run with their default settings unless a config is
  passed in Python (the CLI exposes only the common options).
- Not wired into the orchestrator or agent tools.
