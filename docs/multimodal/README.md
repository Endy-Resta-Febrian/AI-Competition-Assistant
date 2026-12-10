# Multimodal Intelligence (Stage 9)

Status: Phase 9.1 (loader and profiler) is implemented. Phase 9.2 and
later are not started. Stage 9 is NOT READY.

## Phase 9.1 - Loader and Profiler

Modules in `src/multimodal/`:

| Module | Purpose |
|---|---|
| `multimodal_loader.py` | `load_multimodal_dataset`: one row per sample from a CSV manifest (columns per modality) or a per-sample folder layout. Returns a `MultimodalDataset` with the sample table, a long asset table (one row per sample and modality column), the modality-to-column mapping, and loader issues. |
| `multimodal_profiler.py` | `MultimodalProfiler`: per-modality availability, missing and broken rates, broken paths, modality combinations, duplicates and leakage, labels, quarantine candidates, readiness; `quarantine_multimodal_samples` (copy only); CLI. |

Assets are inspected with the existing components; nothing is
re-implemented:

| Modality | Inspector |
|---|---|
| image | `src.vision.image_inspector.ImageInspector` (Pillow verify + load) |
| audio | `src.audio.audio_inspector.inspect_audio_file` (no signal analysis) |
| video | `src.video.video_inspector.inspect_video_file` (metadata only) |
| text | read as UTF-8, normalised with `src.nlp.text_profiler.normalize_text` for duplicate checks, word count with `tokenize_words` |
| tabular | plain columns (manifest) or flat JSON keys (folder); profiled with `UniversalSchemaProfiler` |

No new required dependency. Optional audio (`soundfile`, `torchaudio`,
`librosa`) and video (`ffprobe`, `cv2`, `av`) backends stay lazy, exactly
as in Stage 7 and Stage 8. An asset that needs a missing backend gets
status `dependency_missing`; it is reported but NOT quarantined.

### Input layouts

**CSV manifest** (one row per sample):

```csv
id,caption,image,audio,video,age,city,label,split
s1,a red car on a road,img/1.jpg,aud/1.wav,vid/1.mp4,3,Bandung,car,train
s2,notes/s2.txt,img/2.jpg,,,4,Jakarta,bike,valid
s3,a bike leaning on a wall,,aud/3.wav,,,,bike,test
```

- `modality_columns` maps modalities to columns, for example
  `{"text": "caption", "image": ["front", "back"], "audio": "wav",
  "tabular": ["age", "city"]}`. A modality may have several columns.
- Without `modality_columns` the mapping is inferred
  (`infer_modality_columns`): file extensions of the values first, then
  column-name hints (`image`, `photo`, `audio`, `video`, `caption`,
  `text`, `review`, ...), then long strings with spaces as text, else
  tabular. The rule used for every column is stored in
  `dataset.modality_inference`. Check it and pass the mapping
  explicitly when the guess is wrong.
- Paths are relative to `data_root` (default: the manifest's folder) or
  absolute; `\` separators are accepted.
- A text cell is inline text, unless it is a single-line value ending in
  `.txt` or `.md`, which is read as a UTF-8 file.
- `id_column`, `label_column`, `split_column` default to `sample_id`/
  `id`/`uid`/`uuid`/`key`, `label`/`target`/`class`, and
  `split`/`fold_split`/`subset` when those columns exist. Without an id
  column, ids are `row_<n>`.
- An empty modality cell is NOT an error: it is a missing modality,
  reported by the profiler.

**Per-sample folders**:

```text
root/
  train/
    car/
      s1/  image.jpg  audio.wav  clip.mp4  text.txt  meta.json
      s2/  image.jpg  text.txt
  test/
    s9/    image.jpg  audio.wav  meta.json
```

- Every directory that directly contains at least one modality file is
  one sample; `sample_id` is its relative path.
- `split` comes from a first folder named `train`, `valid`, `val`,
  `validation`, `dev`, `test`, ...; `label` from the next folder (same
  rules as the audio and video loaders). Folder names are candidate
  labels, not verified annotations.
- The modality of a file comes from its extension (supported image,
  video, audio extensions; `.txt`/`.md` text; `.json` tabular). Known
  unsupported extensions (`.heic`, `.m4a`, `.rmvb`, ...) are indexed and
  reported as `unsupported_format`; other files are ignored and counted.
- Several files of one modality give the columns `image`, `image_2`,
  ... (a file named `image.*` first, then by file name).
- `*.json` must be a flat object. Scalar values become tabular columns;
  nested values are skipped (issue). A `label`/`target` key is used as
  the label when the sample is not in a label folder; a different label
  than the folder's is reported as `label_conflict`.
- Files directly in the root are not a sample (issue
  `file_outside_sample_folder`).

Loader issues: `missing_file`, `unsupported_extension`,
`missing_label`, `missing_sample_id`, `duplicate_sample_id`,
`multiple_files_for_modality`, `nested_sample_folders`, `deep_nesting`,
`unreadable_tabular_file`, `nested_tabular_values_skipped`,
`duplicate_tabular_key`, `label_conflict`, `file_outside_sample_folder`.

### Asset status

`ok`, `absent` (no value for this sample), `missing` (path given, file
not found), `empty`, `corrupt`, `unsupported_format`,
`dependency_missing`, `no_video_stream`. Broken = `missing`, `empty`,
`corrupt`, `unsupported_format`, `no_video_stream`.

### Report contents

`multimodal_profile.json` plus `multimodal_samples.csv`,
`multimodal_assets.csv`, `quarantine_candidates.csv`:

- `columns` and `modalities`: for each modality column and each
  modality, the missing rate (no value), broken rate (value present but
  unusable), and availability rate (usable), overall, per split, and per
  label;
- `combinations`: modality combination per sample (for example
  `text+image+tabular`), counts overall, per split, and per label, and
  the number of samples that have every modality;
- `broken_assets`: every broken or uninspectable path with its status
  and error;
- `duplicates.asset_groups`: identical files (SHA-256) and identical
  normalised texts shared by several samples or columns, with
  `cross_label`, `cross_split`, `cross_modality`, and `within_sample`
  flags; `duplicates.sample_groups`: samples that are identical in every
  modality column and tabular value;
- `leakage`: cross-split asset groups (per modality), samples sharing an
  asset across splits, identical samples across splits, sample ids in
  several splits, label-dependent missingness (availability of a column
  differs between labels by at least `missingness_gap_threshold`: the
  model could learn the label from which modality is missing), and
  split-dependent missingness (for example a modality that is
  unavailable in `test`);
- `labels`: distribution, imbalance ratio, classes below minimum, per
  split;
- `metadata`: image formats and resolutions, audio sample rates and
  durations, video resolutions, frame rates and durations, text length
  in characters and words, tabular column kind, missing rate, unique
  count, constant columns;
- `quarantine_candidates` and `readiness` (`ready`, `needs_review`,
  `not_ready`) with blocking reasons and warnings.

Missingness checks compare only labels and splits that have at least
`min_group_size` samples (default 5) so tiny groups do not create noise.

### Quarantine

Sample-level reasons: `missing_file`, `empty_file`, `corrupt_file`,
`unsupported_format`, `no_video_stream` (any referenced asset is
broken), `too_few_modalities` (fewer usable modalities than
`min_modalities`, default 1), `missing_required_modality`
(`required_modalities`), `duplicate_sample_id` (second and later rows),
`exact_duplicate_sample` (second and later copies with the same label),
`cross_label_duplicate` (identical samples with different labels).

A sample that only LACKS a modality (no value) is not a candidate: that
is normal for multimodal data. A sample whose value points to a broken
file is a candidate, so the user can decide whether to fix the path or
drop the modality.

`quarantine_multimodal_samples(report, out_dir, reasons=None)` COPIES
every existing file of each candidate sample to
`out_dir/files/<relative_path>`, writes `out_dir/samples/<id>.json`
(reasons, inline text column names, tabular values) and
`out_dir/quarantine_manifest.csv`. Originals are never modified, moved,
or deleted. For folder datasets the quarantine folder must be outside the
dataset root.

### Usage

```python
from src.multimodal import (
    MultimodalProfiler, load_multimodal_dataset,
    quarantine_multimodal_samples, save_multimodal_profile,
)

dataset = load_multimodal_dataset(
    "data/train.csv",
    modality_columns={"text": "caption", "image": "image_path",
                      "tabular": ["age", "city"]},
)
report = MultimodalProfiler(required_modalities=["image"]).profile(dataset)
save_multimodal_profile(report, "reports/multimodal_profile")
quarantine_multimodal_samples(report, "reports/multimodal_quarantine")
```

CLI (Windows):

```powershell
.\.venv\Scripts\python.exe -m src.multimodal.multimodal_profiler data\train.csv `
    --output reports\multimodal_profile `
    --modality text=caption --modality image=image_path `
    --modality tabular=age,city --required image `
    --quarantine-dir reports\multimodal_quarantine
```

Options: `--id-column`, `--label-column`, `--split-column`,
`--data-root`, `--modality MODALITY=COL[,COL]` (repeatable; default:
inferred), `--required`, `--min-modalities`, `--max-missing-rate`,
`--no-hash` (skip SHA-256; only text duplicates are then found),
`--quarantine-dir`.

### Tests

`tests/test_multimodal_loader.py` and `tests/test_multimodal_profiler.py`
(37 tests). All data is synthetic and created in temporary folders: PNG
images (Pillow), WAV (Stage 7 `write_wav`), AVI/MP4 (Stage 8
`video_synthetic`), text files, JSON metadata. The missing audio backend
case is simulated with a mock.

### Known limitations

- Exact duplicates only: byte-identical files and identical normalised
  texts. No perceptual image hash, near-duplicate audio/video, or fuzzy
  text matching across samples yet.
- Tabular values take part in whole-sample duplicate checks but are not
  used for leakage checks on their own (for example an id-like tabular
  column shared across splits).
- Column inference is a heuristic; check `modality_inference`.
- Text files must be UTF-8; other encodings are reported as `corrupt`.
- Only the folder layout described above is supported (no
  `<modality>/<sample_id>.<ext>` parallel-folder layout yet).
- Video assets are inspected from container metadata only; frames are
  not decoded. Audio signal statistics are not computed.
- Every image is fully decoded (Pillow `load`), which can be slow on very
  large datasets.
- Synthetic tests validate code paths, not real-dataset behaviour.
- Not wired into the orchestrator or agent tools.

## Phase 9.2 - Preprocessing and Modality Alignment

Module: `src/multimodal/multimodal_preprocessor.py`
Tests: `tests/test_multimodal_preprocessor.py` (15 synthetic tests)

Phase 9.2 turns a Phase 9.1 dataset into model-ready per-sample arrays.
It reuses the existing components: Stage 6 `clean_text`, Stage 5/8
`resize_frame`, Stage 7 `AudioPreprocessor`, `decode_audio`,
`resample_audio`, `split_audio_train_valid`, and the audit log, and the
Stage 8 `decode_clip` frame sampler. No new required dependency.

### Sample-ID alignment

`align_modality_tables({"text": "text.csv", "audio": audio_df}, id_column=...)`
joins per-modality tables on one sample id.

- `id_column` is one name or a dict per source.
- `id_normalization`: `none`, `strip` (default), `casefold`, or `stem`
  (drops folders and the extension, e.g. `clips/a_01.wav` -> `a_01`).
- `how="outer"` keeps every id (a source without the id becomes a
  missing modality); `how="inner"` keeps ids found in every source.
- The report lists blank ids, duplicate ids (first row kept),
  normalisation collisions, ids missing per source, renamed columns
  (`<source>__<column>` on a clash), and label/split conflicts.
- `write_aligned_manifest(aligned, path)` writes a NEW CSV (never
  overwrites) that `load_multimodal_dataset` can read.

### Preprocessing

```python
from src.multimodal import (MultimodalPreprocessingConfig,
                            prepare_multimodal_dataset)

config = MultimodalPreprocessingConfig(
    missing_policy={"text": "impute", "image": "mask", "audio": "drop"},
    broken_asset_policy="quarantine",   # or "as_missing"
    required_modalities=("image",),
    image_size=64, video_num_frames=8, video_frame_size=64,
)
prepared = prepare_multimodal_dataset(
    "data/manifest.csv", "outputs/mm_prep", config,
    modality_columns={"image": "image", "audio": "audio",
                      "text": "caption", "tabular": ["age"]},
    id_column="id", label_column="label", split_column="split")
```

CLI:

```
python -m src.multimodal.multimodal_preprocessor data\manifest.csv --output outputs\mm_prep --modality image=image --modality audio=audio --modality text=caption --modality tabular=age --id-column id --label-column label --split-column split --missing audio=drop
```

Order of work:

1. Profile with the Phase 9.1 profiler (saved to `<output>/profile`).
   Quarantine candidates are copied to `<output>/quarantine`; the
   originals are never moved or changed.
2. Broken assets: `quarantine` drops the sample, `as_missing` keeps it
   and treats the broken asset as a missing modality.
3. Missing-modality policy per modality:
   - `drop`: drop the sample.
   - `mask`: zero array (image, audio, video) or empty value, with
     `column_mask_<col> = 0` and `modality_mask_<modality> = 0`.
   - `impute`: text gets the placeholder `[NO_TEXT]`; tabular numbers get
     the TRAIN median, categories the TRAIN mode. Not allowed for media.
   Defaults: text and tabular `impute`, image, audio, video `mask`.
   `required_modalities` and `min_modalities` drop samples too.
4. TEST rows are never dropped (a submission needs every row): a drop
   is turned into a mask and written in `flags` as `test_kept:<reason>`.
   Test labels are blanked in the output.
5. Splits: train/valid/test names are canonicalised (`validation`,
   `dev` -> valid). Without a valid split, one is carved from TRAIN only
   (stratified when possible). Samples that share any file or
   normalised text form one group and always land in the same split;
   content shared across predefined splits is reported as a leakage
   warning.
6. Fit on TRAIN only: audio length/rate (`AudioPreprocessor`), tabular
   median/mean/std or mode/categories, image and video channel
   statistics (recorded in the state, not applied). Labels are not used
   for fitting.
7. Transform every kept sample to fixed shapes: image `(H, W, 3)` uint8,
   audio `(frames,)` float32, video `(T, H, W, 3)` uint8 plus
   `<col>__timestamps`, text cleaned, tabular imputed; unseen categories
   become `__unseen__`. A file that fails to decode follows the broken
   asset policy; a missing video decoder (`VideoDecoderMissingError`) is
   treated as a missing video and flagged `decoder_missing`.

### Audio-video temporal sync

For the first audio column and first video column, one audio window of
`av_window_seconds` is cut around each sampled frame timestamp (plus
`av_offset_seconds`, or a per-row value from `av_offset_column`), from
the untrimmed, mono, resampled signal. Result: array
`av__<audio>__<video>` with shape `(T, window_frames)`, zero-padded
outside the signal, plus `av_coverage` (share of window samples inside
the signal) and `av_duration_gap_seconds` (|audio duration - video
duration|). A gap above `av_tolerance_seconds` is flagged
`av_duration_mismatch`; with `av_mismatch_policy="drop"` the sample is
dropped (never for TEST rows). `av_sync=False` turns this off.

### Outputs

```
<output>/samples.csv           one row per kept sample (masks, text, tabular, flags, arrays_path)
<output>/arrays/<row>_<id>.npz per-sample arrays (load with load_sample_arrays, no pickle)
<output>/dropped.csv           dropped samples and reasons
<output>/split_manifest.csv    every sample: original split, final split, group, kept
<output>/preprocess_state.json config, TRAIN-fitted state, split summary, counts, warnings
<output>/audit_log.jsonl       every decision
<output>/profile/              Phase 9.1 profile
<output>/quarantine/           copies of quarantined files (only if any)
```

The output folder must be new or empty and, for folder datasets,
outside the dataset root. Original files are fingerprinted (size and
mtime) before and after; `originals_unchanged` reports the result.

### Phase 9.2 known limitations

- Audio embedded inside a video file is not extracted; A/V sync needs a
  separate audio column. Only the first audio and first video column are
  synced. The sync window uses the untrimmed signal, so it is not the
  same signal as the fixed-length audio array.
- Image/video channel statistics and tabular mean/std are recorded, not
  applied; normalisation is left to the model stage.
- A TRAIN sample dropped late (decode failure or A/V mismatch) was
  already part of the audio fit and the image/video channel statistics.
- Text cleaning uses the Stage 6 `TextCleaningConfig` defaults; no
  tokenisation here.
- Exact-content grouping only (same as 9.1); near duplicates can still
  cross splits.
- Not wired into the orchestrator or agent tools. Synthetic tests only;
  Stage 9 is NOT READY.

## Phase 9.3 - Classic Feature Extraction

Module: `src/multimodal/multimodal_features.py`
Tests: `tests/test_multimodal_features.py` (9 synthetic tests)

Phase 9.3 reads a Phase 9.2 output folder (read-only) and writes ONE
feature table with uniform column names. It reuses the existing
feature code: Stage 8 `compute_frame_features` / `compute_clip_features`
/ `LocalBackboneEmbedder`, Stage 7 `AudioFeatureExtractor`, the Stage 6
TF-IDF approach (scikit-learn `TfidfVectorizer`), and the Stage 7/8
train-only `fit_feature_scaler`. No new required dependency.

### Column names

```
sample_id, split, label, group_id            id columns (test labels blank)
<modality>__<column>__<feature>              features
mask__<modality>                             1 if any column of the modality is present
mask__<modality>__<column>                   1 if that source column is present
```

`<modality>` is `text`, `image`, `audio`, `video`, `tab` (tabular) or
`av` (audio-video pair, `<column>` is `<audio>__<video>`). Names are
lower case with `[0-9a-z_]` only.

| Modality | Features (per source column) | Learned on TRAIN |
|---|---|---|
| text | `tfidf_0000..` (word 1-2 grams, optional char 2-4) or `svd_000..`; `char_count`, `word_count`, `mean_word_length`, `upper_ratio`, `digit_ratio`, `punct_ratio`, `space_ratio` | vocabulary, IDF, SVD |
| image | Stage 8 frame features (`rgb_mean_r`, `luma_hist_0`, `laplacian_var`, `grid_luma_0`, ...); optional `emb_0000..` | - |
| audio | Stage 7 summary (`mfcc_00_mean`, `mfcc_delta_00_std`, `zcr_mean`, `rms_std`, `spectral_centroid_mean`, `duration_seconds`, `n_frames`) | - |
| video | Stage 8 clip features (`frame_<f>_<stat>`, `motion_<f>_<stat>`, `clip_scene_cuts`, `clip_duration_seconds`, ...); optional `emb_0000_<stat>` | - |
| av | `rms_mean`, `rms_std`, `rms_max`, `silent_window_ratio`, `rms_motion_corr` from the 9.2 sync windows | - |
| tab | numeric `value`; categorical `is_<category>` + `is_other` | categories (top 50) |

Standardisation (mean/std per feature) is fitted on TRAIN and stored in
`feature_state.json` under `state.scaler`; it is not applied. Columns
that are constant in TRAIN are listed under `state.constant_in_train`.
Labels are never used.

### Usage

```python
from src.multimodal import (MultimodalFeatureConfig,
                            extract_multimodal_features,
                            load_multimodal_features, select_feature_columns)

result = extract_multimodal_features(
    "outputs/mm_prep", "outputs/mm_features",
    MultimodalFeatureConfig(text_svd_components=64, missing_fill="zero"))
frame, manifest, state = load_multimodal_features("outputs/mm_features")
audio_cols = select_feature_columns(manifest, modality="audio")
```

CLI:

```
python -m src.multimodal.multimodal_features outputs\mm_prep --output outputs\mm_features --text-svd 64
```

Options: `--modalities text,image,...`, `--missing-fill zero|nan`,
`--text-max-features`, `--text-svd`, `--char-ngrams`, `--n-mfcc`,
`--backbone NAME --backbone-weights LOCAL_FILE` (PyTorch, local weights
only, never downloaded), `--no-av`.

### Outputs

```
<output>/features.csv           id columns + all features
<output>/feature_manifest.json  one entry per feature: name, modality, column, kind
<output>/feature_state.json     config, TRAIN-fitted state, scaler, counts, warnings
<output>/audit_log.jsonl        decisions
```

The output folder must be new or empty and outside the Phase 9.2
folder. The 9.2 files are fingerprinted before and after
(`inputs_unchanged`).

### Missing modalities

A masked or missing modality gets `missing_fill` (0.0 by default, or
NaN) in all of its feature columns and 0 in its mask columns, so the
table always has the same columns. With `zero`, a model can only tell
"missing" from "zero" through the mask columns.

### Phase 9.3 known limitations

- Hand-crafted features only by default; backbone embeddings need
  PyTorch, torchvision, and a local weights file, and were only tested
  with a fake embedder.
- TF-IDF is dense in `features.csv` (`text_max_features`, default 256,
  per text column); use `text_svd_components` for compact text features.
- Audio features are computed on the fixed-length 9.2 audio array (after
  trim, crop/pad, and peak normalisation), so loudness features are
  relative.
- The A/V correlation uses the clip motion series; it is 0.0 when either
  series is constant (for example with a single frame).
- Feature selection and model training are out of scope (Phase 9.4+).
- Synthetic tests only; not wired into the orchestrator or agent tools.
  Stage 9 is NOT READY.

## Phase 9.4 - Classic Fusion Baselines

Module: `src/multimodal/multimodal_fusion.py`
Tests: `tests/test_multimodal_fusion.py` (8 synthetic tests)

Phase 9.4 reads a Phase 9.3 feature folder (read-only) and compares
classic fusion strategies. Every model is the Stage 7
`AudioBaselineClassifier` (StandardScaler + logistic regression, linear
SVC, random forest, or LightGBM when it is installed) and every metric
comes from the Stage 7 `evaluate_audio_predictions`. No new required
dependency; LightGBM stays optional (skipped with a warning).

### Rules

- Fit on TRAIN only; evaluate on VALID only; TEST rows are only
  predicted (no labels needed).
- Valid labels are never used for fitting, weighting, or stacking.
  Out-of-fold scores come from grouped, stratified folds on TRAIN
  (`group_id` from Phase 9.2 keeps shared content in one fold).
- Non-finite feature values are filled with the TRAIN median.
- The best experiment is picked on VALID, so its score is optimistic
  (`best_is_optimistic: true` in the report).

### Experiments (`fusion_results.csv`)

| experiment | what it is |
|---|---|
| `majority` | TRAIN class prior (reference) |
| `early:<model>` | all modality features + `mask__` columns in one model, per configured model |
| `only_model:<modality>` | the per-modality model used by late fusion, on its own |
| `late_mean` | mean of per-modality probabilities over the modalities present in the row |
| `late_weighted` | same, weighted by each modality's out-of-fold TRAIN score |
| `late_stacking` | logistic-regression meta-model on out-of-fold TRAIN probabilities + presence flags |
| `only:<modality>` / `drop:<modality>` | early-fusion ablation: one modality alone / one modality removed |
| `missing:<modality>` | early model on VALID with that modality blanked (fill value, masks 0): robustness |

### Missing modalities

- Early fusion sees the `mask__` columns as features (`include_masks`).
- Each late-fusion model is fitted only on TRAIN rows where its
  modality is present. At prediction time a modality that is missing in
  a row is left out of the average; a row with no modality at all gets
  the TRAIN class prior. Stacking replaces a missing modality's
  probabilities with the prior and also sees the presence flags.
- The `av` group counts as present only when audio and video are both
  present.

### Usage

```python
from src.multimodal import MultimodalFusionConfig, run_multimodal_fusion

result = run_multimodal_fusion(
    "outputs/mm_features", "outputs/mm_fusion",
    MultimodalFusionConfig(models=("logistic_regression", "lightgbm")))
print(result.report["best_experiment"], result.report["drop_modality_delta"])
```

CLI:

```
python -m src.multimodal.multimodal_fusion outputs\mm_features --output outputs\mm_fusion --models logistic_regression,lightgbm
```

Options: `--late-model`, `--late-methods mean,weighted,stacking`,
`--no-ablation`, `--no-missing-check`, `--no-masks`, `--folds`,
`--metric`, `--class-weight balanced`, `--seed`.

### Outputs

```
<output>/fusion_results.csv     one row per experiment with VALID metrics
<output>/fusion_report.json     config, rows, presence per split, OOF weights, best experiment,
                                drop-modality deltas, best evaluation (per class, confusion matrix),
                                feature importance, warnings, disclaimer
<output>/valid_predictions.csv  best experiment on VALID (label, prediction, prob_<class>)
<output>/test_predictions.csv   best experiment on TEST (prediction, prob_<class>), not a submission file
```

### Phase 9.4 known limitations

- Classification only (no regression or multi-label targets).
- No hyperparameter search; the defaults are the Stage 7 defaults.
- Stacking and OOF weights need at least 2 TRAIN rows per class in
  each fold; they are skipped with a warning otherwise.
- `linear_svc` decision scores are turned into pseudo-probabilities with
  a softmax for fusion.
- Best-experiment selection on VALID is optimistic; no separate holdout.
- `test_predictions.csv` is not a competition submission (no format
  mapping); not wired into the orchestrator or agent tools.
- Synthetic tests only. Stage 9 is NOT READY.

## Phase 9.5 - Neural Fusion

Module: `src/multimodal/multimodal_neural.py`
Tests: `tests/test_multimodal_neural_core.py` (10 tests, no PyTorch
needed) and `tests/test_multimodal_neural_training.py` (3 tests, skipped
when PyTorch is not installed)

Phase 9.5 trains small neural fusion models on the Phase 9.3 feature
table and compares them with the Phase 9.4 classical baselines.
PyTorch is imported lazily, like the Stage 7/8 neural phases; nothing is
installed or downloaded. Without PyTorch the module still imports, and
`run_neural_fusion` stops with `MultimodalNeuralDependencyError` before
it writes any output. The model runs on CPU or a local CUDA GPU
(`device="auto"`, `cpu`, `cuda`, `cuda:N`; optional AMP on CUDA).

### Model

- Inputs: one block per modality group (`text`, `image`, `audio`,
  `video`, `tabular`, `av`) from the Phase 9.3 manifest, plus the
  modality's `mask__` columns (`include_masks`). Each block is
  standardised with TRAIN statistics from rows where that modality is
  present; missing rows are zeros.
- Encoders: one MLP per modality (`encoder_layers` x
  [Linear, LayerNorm, ReLU, Dropout] -> `embed_dim`). A missing modality
  is replaced by a learned "missing" embedding.
- Fusion (`fusions`, all three by default):
  - `concat`: all modality embeddings + presence flags -> MLP head.
  - `gated`: a learned gate score per modality, softmax over the PRESENT
    modalities only, weighted sum -> head.
  - `attention`: one multi-head self-attention layer over modality tokens
    (plus a learned modality embedding); missing modalities are masked out
    as keys; masked mean pooling -> head.
- Modality dropout (`modality_dropout`, default 0.2): during training,
  present modalities are hidden at random; every row keeps at least one
  modality it actually has.

### Training and selection

- Fit on TRAIN only. Early stopping on a grouped (by Phase 9.2
  `group_id`), stratified holdout carved from TRAIN (`holdout_fraction`,
  monitor `loss` or `macro_f1`).
- VALID is used only to compare the variants and to pick the best one
  (optimistic, reported). TEST rows are only predicted.
- `missing:<modality>:<fusion>` rows in the results: each variant scored
  on VALID with that modality removed (robustness check).
- `baseline_dir` (a Phase 9.4 output folder) adds
  `comparison_with_9_4.csv` and `baseline_comparison` in the report.

### Usage

```python
from src.multimodal import NeuralFusionConfig, run_neural_fusion

result = run_neural_fusion(
    "outputs/mm_features", "outputs/mm_neural",
    NeuralFusionConfig(device="auto", epochs=60, modality_dropout=0.2),
    baseline_dir="outputs/mm_fusion")
```

CLI:

```
python -m src.multimodal.multimodal_neural outputs\mm_features --output outputs\mm_neural --baseline-dir outputs\mm_fusion --device auto
```

Options: `--fusions concat,gated,attention`, `--epochs`, `--batch-size`,
`--hidden-dim`, `--embed-dim`, `--modality-dropout`, `--dropout`,
`--learning-rate`, `--class-weight balanced`, `--amp`, `--seed`. The CLI
returns exit code 2 with a clear message when PyTorch is missing.

### Outputs

```
<output>/neural_fusion_results.csv   VALID metrics per variant + missing-modality checks + majority
<output>/neural_fusion_report.json   config, rows, best variant, training history, resources, versions
<output>/valid_predictions.csv       best variant on VALID
<output>/test_predictions.csv        best variant on TEST (not a submission file)
<output>/comparison_with_9_4.csv     only with baseline_dir
<output>/models/<fusion>/            neural_fusion_weights.pt + neural_fusion_model.json (incl. TRAIN normaliser)
```

`load_neural_fusion_classifier(folder, device)` reloads a saved variant
(weights loaded with `weights_only=True`).

### Phase 9.5 known limitations

- The PyTorch training tests were NOT run in the build container (no
  PyTorch there); only the NumPy parts (config, inputs, masks, modality
  dropout, holdout, baseline comparison, missing-PyTorch path) were run.
  The training tests run on a machine with PyTorch.
- Encoders are MLPs on the pooled Phase 9.3 features; Phase 9.3 does not
  store per-frame or per-window sequences, so no temporal (GRU/TCN)
  encoder from Stage 7/8 is used here.
- No hyperparameter search; small datasets often favour Phase 9.4.
- Classification only; best variant chosen on VALID (optimistic).
- Not wired into the orchestrator or agent tools. Stage 9 is NOT READY.

## Phase 9.6 - End-to-End Pipeline, Submission and Integration

Module: `src/multimodal/multimodal_pipeline.py`; agent tools:
`src/agent/multimodal_tools.py`.
Tests: `tests/test_multimodal_pipeline.py` (10 tests, 1 of them needs
PyTorch) and `tests/test_multimodal_integration.py` (4 tests).

One command goes from data to a submission file; every artifact is
written to a NEW or empty folder and the inputs are only read.

1. Source detection: CSV manifest or per-sample folder (runs Phase 9.2,
   then 9.3), Phase 9.2 output folder (runs 9.3), or Phase 9.3 feature
   folder (used as is).
2. Phase 9.4 classical fusion (early/late fusion, ablations,
   missing-modality checks).
3. Phase 9.5 neural fusion: `--neural auto` (only when PyTorch is
   installed), `on` (required; stops before writing anything when
   PyTorch is missing) or `off`.
4. Strategy selection on VALID with the Stage 7.6 rule: candidates are
   the 9.4 early/late strategies (family `baseline`) and the best 9.5
   variant (family `neural`); the neural model must beat the best
   classical strategy by `--min-improvement` (default 0.01); cautions
   when the choice does not beat the majority reference or valid has
   fewer than 30 samples.
5. Evaluation of the chosen strategy on VALID: metrics, per-class
   report, confusion matrix, top confusions, misclassified samples,
   per-modality scores (single-modality model, early fusion with only /
   without the modality, modality blanked on VALID), and metrics per
   combination of available modalities (for example `text+image` vs.
   `image`).
6. Test predictions from the chosen strategy (fitted on TRAIN only; no
   refit in this phase). Test samples listed by Phase 9.2 but without
   features get the most frequent TRAIN label with `fallback=True`
   (`--missing-test majority`) or stop the run (`--missing-test error`).
7. Submission with the Stage 7.6 submission code, the same layout as the
   Stage 7/8 pipelines: id from the sample id (`--id-source auto`
   matches a sample submission by id, stem, or row), sample-submission
   row and column order, optional `--label-mapping`, validation and
   read-back. Test labels are never used.

Outputs: `pipeline_report.json`, `summary.txt`, `evaluation.json`,
`confusion_matrix.csv`, `per_class_metrics.csv`,
`per_modality_metrics.csv`, `missing_combination_errors.csv`,
`valid_predictions.csv` (with `available_modalities`, `correct`),
`valid_errors.csv`, `test_predictions.csv`, `submission.csv`,
`submission_report.json`, and the stage folders `prepared/`,
`features/`, `fusion/`, `neural/` (when it ran).

```powershell
# CSV manifest with text, image and audio columns
.\.venv\Scripts\python.exe -m src.multimodal.multimodal_pipeline D:\data\train.csv --output D:\work\mm_run `
    --modality text=caption --modality image=image_path --modality audio=audio_path `
    --id-column id --label-column label --split-column split `
    --sample-submission D:\data\sample_submission.csv --neural auto
# reuse an existing Phase 9.3 feature folder, neural fusion on GPU
.\.venv\Scripts\python.exe -m src.multimodal.multimodal_pipeline D:\work\mm_features --output D:\work\mm_run2 `
    --neural on --device auto
```

### Integration

- Orchestrator: new command `/multimodal SOURCE --output FOLDER [options]`
  (same options as the CLI) and a `/help` entry. It runs the pipeline in
  the foreground and prints the summary.
- Agent tools (read-only, opt-in through
  `create_default_tool_registry(include_multimodal=True)`, which the
  orchestrator's agent now uses): `detect_multimodal_dataset` (which
  modalities a manifest/folder has and which stage pipeline fits) and
  `summarize_multimodal_run` (chosen strategy, metrics, per-modality
  scores, errors per missing-modality combination, submission). The
  agent cannot start a pipeline run; runs that write files stay a user
  command. The default registry still has the three original tools.
- `route_multimodal_dataset` is the dataset router: one modality points
  to the Stage 4-8 pipeline, two or more to Stage 9. `src/router` (LLM
  provider routing) is unchanged; it has nothing modality-specific.

### Phase 9.6 known limitations

- Classification only (one label per sample); one validation split, no
  cross-validation or hyperparameter search.
- No refit on train + valid: VALID scores describe the submitted
  models, but the models never saw VALID labels.
- The neural path of the pipeline needs PyTorch and is covered by a
  test that is skipped without PyTorch.
- The agent tools are read-only; the pipeline is started by the user.
- Tests use synthetic data; no claim about real-world or leaderboard
  accuracy.

Stage 9 status: NOT READY until the full regression passes on the
project machine; then run `mark_stage9_ready.ps1` (separate script).
