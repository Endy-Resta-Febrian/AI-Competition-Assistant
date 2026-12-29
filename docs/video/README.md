# Video Intelligence (Stage 8)

Status: Phase 8.1 to 8.6 are implemented: dataset loader, inspector and
profiler (8.1), frame decoding and leakage-safe frame cache (8.2), clip
features (8.3), classical baseline (8.4), optional temporal model (8.5),
and the end-to-end pipeline with submission files (8.6).
Stage 8 is READY (2026-12-10, full regression 1791 tests, skipped: 9).

## Phase 8.1 - Loader, Inspector, Profiler

Modules in `src/video/`:

| Module | Purpose |
|---|---|
| `video_inspector.py` | Read-only inspection of one file: status, container, video/audio codec, width, height, rotation, display size, frame rate (constant/variable), frame count, duration, bit rate, SHA-256. No frame is decoded. |
| `video_loader.py` | `load_video_dataset`: index a folder (labels from class sub-folders, optional `train/`, `valid/`, `test/` split folders) or a CSV manifest (path column + optional label/split columns, `video_root`). |
| `video_profiler.py` | `VideoProfiler`: dataset report, frame-sampling hint, quarantine candidates, readiness; `quarantine_video_files` (copy only); CLI. |
| `video_synthetic.py` | Tiny valid test files without an encoder: uncompressed RGB AVI (decodable), MP4/MOV and MKV/WebM with valid metadata and dummy samples. Used by the tests. |

### Formats and dependencies

- MP4 / MOV / M4V / 3GP (ISO base media): `moov` box parsed with the
  Python standard library (mvhd, tkhd rotation matrix, mdhd, hdlr, stsd,
  stts, stsz). Fragmented MP4 (`moof`/`trun`) frame counts are summed.
  The file is `corrupt` when `moov` is missing (for example an incomplete
  download where `moov` would come at the end).
- AVI: RIFF `hdrl` list (avih, strh, strf, OpenDML dmlh) parsed with the
  standard library. Missing `idx1` index and truncated RIFF are flagged.
- MKV / WebM: EBML header, Segment Info (duration, timecode scale) and
  Tracks (codec, pixel size, default frame duration, projection roll)
  parsed with the standard library; clusters are not read, so the frame
  count is an estimate (`frame_count_estimated`) and live recordings
  without a duration get `duration_unknown`.
- MPEG-PS/TS, WMV/ASF, FLV, OGV: need an optional backend. `ffprobe`
  (FFmpeg on PATH), `cv2` (opencv-python), and `av` (PyAV) are tried in
  that order with lazy imports. Without any of them the file gets status
  `dependency_missing`; it is NOT treated as corrupt and NOT quarantined.
  `--use-backend` also routes MP4/MOV/AVI/MKV/WebM to the backend.
- Other video extensions (`.gif`, `.rmvb`, `.vob`, ...) are indexed and
  reported as `unsupported_format`.

No new required dependency was added.

Rotation is reported in clockwise degrees (0, 90, 180, 270; same
convention as the legacy `rotate` tag). `display_width` and
`display_height` are swapped for 90/270.

### File status and flags

Status: `ok`, `missing`, `empty` (0 bytes or no frames), `corrupt`,
`unsupported_format`, `dependency_missing`, `no_video_stream` (for
example an audio-only MP4).

Inspector flags: `truncated_data`, `extension_mismatch`, `rotated`,
`variable_frame_rate`, `fragmented`, `moov_at_end`, `no_media_data`,
`no_index`, `multiple_video_streams`, `encrypted`,
`unknown_segment_size`, `duration_unknown`, `frame_count_estimated`,
`frame_count_unknown`.

Profiler flags: `too_short`, `too_long`, `too_few_frames`,
`low_resolution`, `low_fps`, `duplicate`, `exact_duplicate`,
`cross_label_duplicate`, `cross_split_duplicate`.

### Report contents

`video_profile.json` (plus `video_files.csv` and
`quarantine_candidates.csv`):

- status and flag counts; containers, video/audio codecs, audio track
  presence, resolutions and display resolutions, orientation, frame
  rates, frame-rate mode, rotations, backends used;
- duration and frame-count statistics overall and per label, frame
  rate and display width/height statistics;
- label distribution, imbalance ratio, per-split distribution;
- exact duplicates by SHA-256 (cross-label and cross-split groups);
- `sampling_hint`: minimum/median frame count of usable files, share of
  files with at least 8/16/32 frames, and the suggested frames per clip
  for Phase 8.2;
- quarantine candidates and readiness (`ready`, `needs_review`,
  `not_ready`) with blocking reasons and warnings.

### Quarantine policy

Quarantine reasons: `missing`, `empty`, `corrupt`, `unsupported_format`,
`no_video_stream`, `too_short`, `too_few_frames`, `truncated_data`,
`exact_duplicate` (later copies only; the first copy stays usable),
`cross_label_duplicate` (all copies). `low_resolution`, `low_fps`,
`rotated` and `variable_frame_rate` are warnings only.
`quarantine_video_files` COPIES files to a separate folder outside the
dataset root and writes `quarantine_manifest.csv`. Originals are never
modified, moved, or deleted.

### Usage

```powershell
.\.venv\Scripts\python.exe -m src.video.video_profiler D:\data\videos --output D:\reports\video_profile
.\.venv\Scripts\python.exe -m src.video.video_profiler D:\data\train.csv --path-column file --label-column label --split-column fold --output D:\reports\video_profile
.\.venv\Scripts\python.exe -m src.video.video_profiler D:\data\videos --output D:\reports\video_profile --min-duration 1 --max-duration 60 --min-frames 16 --quarantine-dir D:\reports\video_quarantine
```

Python:

```python
from src.video import VideoProfiler, profile_video_dataset, save_video_profile
report = profile_video_dataset("D:/data/videos", profiler=VideoProfiler(min_frames=16))
save_video_profile(report, "D:/reports/video_profile")
```

### Known limitations

- The profiler reads metadata only; black/frozen frames and decode
  errors are detected by Phase 8.2 when frames are extracted.
- Exact (byte-identical) duplicates only; no near-duplicate video check.
- MKV/WebM frame counts are estimates from duration x frame rate.
- MPEG-TS/PS, WMV, FLV, OGV need FFmpeg/OpenCV/PyAV; the backend paths are
  covered by tests with mocks, not with real backends.
- Folders of pre-extracted frames (one folder of images per video) are
  not indexed as videos yet.
- Synthetic tests validate code paths, not real-dataset behaviour.
- Not wired into the orchestrator or agent tools.

## Phase 8.2 - Frame Extraction and Preprocessing

Modules in `src/video/`:

| Module | Purpose |
|---|---|
| `video_frames.py` | `decode_clip`: decode one video into N RGB frames (time-based sampling, rotation, resize, black/frozen statistics); decoder detection; frame transforms. |
| `video_preprocessor.py` | `prepare_video_frames`: profile (8.1) -> quarantine by copy -> train/valid split -> decode every clip -> `.npz` frame cache + manifests + state + audit log; `load_frame_manifest`, `load_clip_frames`; CLI. |

### Decoders

Decoding compressed video (H.264, HEVC, VP9, AV1, MPEG-2...) needs ONE
optional decoder in the virtual environment. Nothing is installed
automatically and nothing is downloaded at run time.

| Decoder | How to get it | Notes |
|---|---|---|
| `av` (PyAV) - recommended | `.\.venv\Scripts\python.exe -m pip install av` | Bundles FFmpeg, no other dependency, exact frame timestamps (variable frame rate is sampled by time). |
| `cv2` (OpenCV) | `.\.venv\Scripts\python.exe -m pip install opencv-python-headless` | Depends on NumPy (pip may upgrade it). Timestamps from OpenCV. |
| `ffmpeg` | FFmpeg executable on PATH | Raw RGB through a pipe; timestamps from the frame rate (flag `vfr_sampled_by_index` for VFR files). |
| `builtin` | always available | AVI with uncompressed RGB (24/32-bit, top-down or bottom-up) or MJPEG frames only (NumPy + Pillow). |

`decoder="auto"` uses `builtin` first for AVI files and then `av`,
`cv2`, `ffmpeg` in that order. All decoders were cross-checked during
development: they return identical frames for the same sample times on
real H.264/VP9/MJPEG/MPEG-2 files (MP4, MOV, MKV, WebM, AVI, MPG,
rotated, fragmented). Without a decoder, files that need one are
quarantined with reason `decoder_missing` and the warning tells what to
install. Known issue: OpenCV can crash on bottom-up uncompressed AVI; the
built-in reader handles those files in `auto` mode.

### Sampling and transforms

- `num_frames`: an int, or `"auto"` = the largest of 8/16/32 frames that
  every TRAIN clip provides according to its metadata (valid/test never
  influence it).
- `sampling="uniform"`: one frame at the centre of each of N equal time
  segments; `"center"`: N consecutive frames around the middle. For each
  target time the frame on screen at that time is used; times are
  relative to the first decoded frame. Short clips repeat frames (flag
  `frames_repeated`).
- The container rotation (clockwise, Phase 8.1) is applied, then
  `resize_mode` `letterbox` (default, black padding), `center_crop`,
  `stretch`, or `none`; `frame_size` default 224.
- Clip flags: `black_video` (all sampled frames darker than
  `black_threshold`, quarantined by default), `black_frames`,
  `frozen_video` (no motion between sampled frames, flag only unless
  `quarantine_frozen`), `rotation_applied`, `frames_repeated`,
  `duration_from_decode`, `vfr_sampled_by_index`.

### Leakage safety

- Split names are mapped (`train`, `valid`/`val`/`dev`, `test`); test
  labels are dropped and never written.
- Train/valid split with a recorded seed, stratified by label when
  possible and grouped by SHA-256 so identical files never land on both
  sides (Phase 7.2 split helper). A predefined `valid` split is kept.
- Groups (persons, cameras, sessions): with `--group-from-folder` (folder
  dataset `class/subject_1/clip.mp4`) or `--group-column subject` (CSV
  manifest) every clip of a group goes to one side, also when the person
  appears in several classes. Identical files in two groups join those
  groups. Every train/valid clip needs a group value. A predefined split
  that has a group on both sides is kept with the warning
  `groups_cross_predefined_splits`. A folder dataset with such sub-folders
  and no group option still splits per clip, with the warning
  `possible_groups_ignored`. `frames_state.json` records the group counts.
- With few groups the valid share can differ from `--valid-size`; check
  the clip counts and the `classes_missing_in_*` warnings.
- Only TRAIN clips decide `num_frames="auto"` and the recorded
  per-channel mean/std (`train_channel_stats`, pixel values in [0, 1]).
- Originals are never modified; their size and modification time are
  checked after the run.

### Outputs

```
OUT/
  frames/<split>/<label>/<row>_<name>.npz   frames uint8 (N, H, W, 3), timestamps, source_indices, target_times
  frames_manifest.csv                        one row per cached clip (split, label, path, decoder, flags, brightness, motion)
  split_manifest.csv                         every usable file with its split
  quarantine_manifest.csv                    copied problem files and reasons
  quarantine/files/...                       copies (originals untouched)
  frames_state.json                          config, num_frames, frame shape, train-only channel stats, split info, counts
  audit_log.jsonl                            every decision
```

### Usage

```powershell
.\.venv\Scripts\python.exe -m pip install av
.\.venv\Scripts\python.exe -m src.video.video_preprocessor D:\data\videos --output D:\work\video_frames --num-frames auto --frame-size 224 --seed 42
.\.venv\Scripts\python.exe -m src.video.video_preprocessor D:\data\train.csv --path-column file --label-column label --output D:\work\video_frames_112 --frame-size 112 --num-frames 16 --decoder av
```

Python:

```python
from src.video import VideoFrameConfig, prepare_video_frames, load_frame_manifest, load_clip_frames
result = prepare_video_frames("D:/data/videos", "D:/work/video_frames", VideoFrameConfig(num_frames=16, frame_size=112))
manifest, state = load_frame_manifest("D:/work/video_frames")
clip = load_clip_frames("D:/work/video_frames", manifest["frames_path"][0])["frames"]
```

### Phase 8.2 limitations

- Decoding is sequential from the start of each clip up to the last
  sampled time (no seeking): long videos are slow. Fine for typical
  competition clips; very long videos should be cut first.
- Disk use: 16 frames x 224 x 224 x 3 bytes is about 2.4 MB per clip
  before compression; use `--frame-size 112` for large datasets.
- Black/frozen checks look at the sampled frames only.
- Backend decoders are tested only where installed (3 tests skip
  otherwise); the built-in AVI reader is always tested.
- No augmentation (that belongs to training in Phase 8.5).

## Phase 8.3 - Clip Features

Module: `src/video/video_features.py`. Reads a Phase 8.2 output folder
(`frames_manifest.csv`, `frames_state.json`, `frames/*.npz`) and turns
every cached clip into one fixed-length feature vector. The frame cache
and the original dataset are only read. No decoder is needed; PyTorch is
needed only for the optional backbone embeddings.

### Features

Per sampled frame (43 with the defaults), computed with NumPy:

- colour: RGB mean/std, luma mean/std, saturation mean/std,
  colourfulness (Hasler-Suesstrunk);
- histograms: luma (`hist_bins`, default 8) and per channel
  (`channel_hist_bins`, default 4), normalised;
- texture: Laplacian variance (sharpness), mean gradient magnitude,
  edge density (gradient above `edge_threshold`);
- layout: mean luma of a `grid` x `grid` grid (default 3x3).

Between consecutive sampled frames (13): mean/std absolute luma
difference, fraction of changed pixels (`change_threshold`), luma
histogram distance, and the mean difference per grid cell.

Temporal pooling: frame features use `mean, std, min, max, slope` (slope
of a least-squares line over normalised time), motion features use
`mean, std, max`. Clip-level values: number of scene cuts (histogram
distance above `scene_cut_threshold`), duration, display aspect ratio
(swapped for 90/270 rotation), number of frames. Default total: 258
features. Names: `frame_<feature>_<stat>`, `motion_<feature>_<stat>`,
`clip_*`, `emb_<index>_<stat>`.

### Optional local backbone embeddings

`--backbone` (resnet18/34/50, mobilenet_v3_small/large, efficientnet_b0)
with `--backbone-weights` pointing to a LOCAL file: a plain state dict or
a Stage 5 checkpoint (`model_state_dict`). The model is built by
torchvision with `weights=None`, the file is read with
`torch.load(weights_only=True)`, the classification head is dropped, and
missing backbone keys are an error. Nothing is downloaded. Input
normalisation is ImageNet (`imagenet`) or the Phase 8.2 train-only
channel statistics (`train`). Penultimate embeddings per frame are pooled
with `mean, std, max`. The weights SHA-256 is recorded. External or
pretrained weights may be restricted by competition rules: check before
using them.

### Leakage safety

- Features of one clip use only that clip's frames.
- `feature_scaler.json` (mean/std per feature) is fitted on TRAIN rows
  only and is not applied to the saved features.
- Test rows keep an empty label.
- Backbone normalisation `train` uses the 8.2 train-only statistics.

### Outputs

- `features.csv`: `row, segment (0), split, label, relative_path,
  frames_path, sha256, sequence_path` + features. Same layout as the
  Stage 7.3 audio features, so `src.audio.audio_baseline` reads it.
- `feature_names.json`, `feature_matrix.npz` (X, names, row, split).
- `sequences/<row>.npz`: per-frame matrix (frame features + motion to the
  previous frame, zeros for the first) and embeddings, for the 8.5
  temporal model (`--no-sequences` to skip).
- `feature_scaler.json`, `failures.csv`, `feature_state.json`
  (config, `config_id`, feature groups, backbone info, counts),
  `audit_log.jsonl`.

### Usage

```powershell
.\.venv\Scripts\python.exe -m src.video.video_features OUTPUT_8_2 --output OUTPUT_8_3
# optional local backbone (no downloads)
.\.venv\Scripts\python.exe -m src.video.video_features OUTPUT_8_2 --output OUTPUT_8_3b `
    --backbone mobilenet_v3_small --backbone-weights path\to\best_model.pt --device auto
# Stage 7.4 baselines already read this layout
.\.venv\Scripts\python.exe -m src.audio.audio_baseline OUTPUT_8_3 --output BASELINE_DIR
```

```python
from src.video import VideoFeatureConfig, extract_video_features
result = extract_video_features("out_frames", "out_features",
                                VideoFeatureConfig(grid=3))
```

### Phase 8.3 limitations

- Motion is frame differencing on sampled frames, not optical flow;
  camera motion and object motion are not separated.
- Features depend on the 8.2 sampling (frame count, size, resize mode);
  change those and re-run 8.3.
- Backbone embeddings run one frame at a time through a 2D image model;
  there is no temporal (video) backbone.

## Phase 8.4 - Classical Baseline

Module: `src/video/video_baseline.py`. Trains and ranks classical models
on a Phase 8.3 feature folder. The models, metrics, ranking rule and
per-model artifacts are the Stage 7.4 audio baseline
(`src.audio.audio_baseline`), reused unchanged because the 8.3 table has
the same layout (one row per clip).

- Models: majority-class reference, logistic regression, linear SVC,
  random forest, LightGBM (optional, skipped with a note when it is not
  installed). The StandardScaler is fitted inside each model on TRAIN
  rows only.
- Feature groups: `--feature-groups frame,motion,clip,embedding` (by
  column prefix; default all).
- Missing values (for example an unknown duration) are filled with the
  TRAIN median of the column; a column with no finite train value is
  dropped. Both are recorded in the summary.
- `--ablation`: one model (`--ablation-model`, default logistic
  regression) fitted on each feature group alone and on all groups,
  ranked on validation.
- Test labels are blanked before prediction and never read.
- Recommendation: the best model must beat the majority reference by more
  than 0.02 on the primary validation metric.

Outputs (new or empty folder): `comparison.json`, one folder per model
(`baseline_report.json`, `valid_predictions.csv`, `test_predictions.csv`),
`video_baseline_summary.json` (ranking, recommendation, imputation,
feature groups, 8.3 config_id/backbone, leakage guards),
`confusion_matrix.csv` and `per_class_report.csv` for the recommended
model, and `feature_group_ablation.json` with `--ablation`.

```powershell
.\.venv\Scripts\python.exe -m src.video.video_baseline OUTPUT_8_3 --output OUTPUT_8_4 --ablation
.\.venv\Scripts\python.exe -m src.video.video_baseline OUTPUT_8_3 --output OUTPUT_8_4b `
    --models logistic_regression,random_forest --feature-groups motion,clip --class-weight balanced
```

Limitations: one train/valid split (no cross-validation); validation
metrics on small datasets are noisy; no model is saved to disk (Phase 8.6
refits the selected model).

## Phase 8.5 - Optional Temporal Model

Module: `src/video/video_temporal.py`. Trains a small temporal network
FROM SCRATCH on the Phase 8.3 per-frame sequences (`sequences/*.npz`:
frame features + motion, plus backbone embeddings when 8.3 computed
them, `--embeddings auto|yes|no`).

- `gru` (default): linear projection -> GRU -> masked mean over time ->
  linear head. `tcn`: projection -> residual dilated 1-D convolutions ->
  masked mean -> linear head. Variable lengths use zero padding with a
  frame mask.
- Rows are exactly the rows of the 8.3 `features.csv`, so the
  comparison with Phase 8.4 is on the same validation split.
- Leakage safety: per-feature mean/std from the TRAIN fit part only;
  early stopping on a holdout taken from TRAIN (grouped by clip, or by
  the Phase 8.2 group when there is one; stratified when possible), never valid; augmentation (Gaussian noise,
  random frame dropout) on training batches only; test labels blanked.
- PyTorch is optional and imported lazily; CUDA is used with
  `--device auto` when available; `--amp` for mixed precision on CUDA.
  Only one temporal model is kept in memory. Nothing is downloaded;
  `--init-weights` accepts only a local `model_state.pt`.
- Outputs (new or empty folder): `temporal_report.json` (config, seed,
  history, resources, metrics, per-class report, confusion matrix,
  leakage guards), `training_history.csv`, `valid_predictions.csv`,
  `test_predictions.csv`, `comparison_with_baseline.json` with
  `--baseline`, and `model/` with `--save-model`.

```powershell
.\.venv\Scripts\python.exe -m src.video.video_temporal OUTPUT_8_3 --output OUTPUT_8_5 `
    --baseline OUTPUT_8_4 --model gru --epochs 40 --device auto
.\.venv\Scripts\python.exe -m src.video.video_temporal OUTPUT_8_3 --output OUTPUT_8_5_tcn `
    --baseline OUTPUT_8_4 --model tcn --noise-std 0.05 --frame-dropout 0.1 --save-model
```

Limitations: trained from scratch on small datasets it usually does not
beat the 8.4 baseline; one validation split; it sees only the 8.3
sampled frames (no end-to-end pixel model).

## Phase 8.6 - End-to-End Pipeline and Submission

`--folds 5` scores every labelled file instead of one split: see [K-fold scores](../pipeline_folds.md).

Module: `src/video/video_pipeline.py`. One command goes from data to a
submission file; every artifact is written to a NEW or empty folder and
the inputs are only read.

1. Source detection: raw video folder or CSV manifest (runs Phase 8.2,
   then 8.3), a Phase 8.2 output folder (runs 8.3), or a Phase 8.3
   output folder (used as is).
2. Phase 8.4 baselines (majority reference + `--models`), with
   `--feature-groups` and train-median imputation.
3. Phase 8.5 temporal model: `--temporal auto` (only when PyTorch and the
   8.3 sequences exist), `on` (required) or `off`.
4. Model selection on VALID with the Stage 7.6 rule: highest primary
   metric (`--primary-metric`, aliases such as `f1_macro`, `acc`,
   `uar`); the temporal model must beat the best baseline by
   `--min-improvement` (default 0.01), otherwise the simpler model wins.
   Cautions when the choice does not beat the majority reference or
   valid has fewer than 30 clips.
5. Refit of the chosen model on train + valid (`--refit train_valid`,
   default) or keep the train-only fit (`--refit train`), then
   clip-level test predictions with test labels blanked.
6. Test videos without features (quarantined in 8.2 or failed in 8.3)
   get the most frequent TRAIN label and `fallback=True`
   (`--missing-test majority`, default) or stop the run
   (`--missing-test error`), so the submission keeps one row per test
   video.
7. Submission with the Stage 7.6 submission code: id from file name,
   stem, relative path or row (`--id-source auto` matches a sample
   submission), sample-submission row and column order, optional
   `--label-mapping`, validation and read-back check.

Outputs: `pipeline_report.json`, `summary.txt`, `evaluation.json`,
`confusion_matrix.csv`, `per_class_metrics.csv`, `valid_predictions.csv`,
`valid_errors.csv`, `test_predictions.csv`, `submission.csv`,
`submission_report.json`, `baseline/`, `temporal/` (when it ran),
`frames/` and `features/` (raw source), `final_model/` with
`--save-model` (baseline: joblib file, load only your own files).

```powershell
# raw folder with train/<label>/*.mp4 and test/*.mp4
.\.venv\Scripts\python.exe -m src.video.video_pipeline D:\data\videos --output D:\work\video_run `
    --sample-submission D:\data\sample_submission.csv --primary-metric macro_f1 --frame-size 112
# CSV manifest
.\.venv\Scripts\python.exe -m src.video.video_pipeline D:\data\train.csv --path-column file `
    --label-column label --split-column split --output D:\work\video_run2
# folder train/<label>/<subject>/*.mp4: no person in both train and valid
.\.venv\Scripts\python.exe -m src.video.video_pipeline D:\data\videos --output D:\work\video_run4 `
    --group-from-folder
# reuse an existing Phase 8.3 folder, temporal model on GPU
.\.venv\Scripts\python.exe -m src.video.video_pipeline D:\work\features_8_3 --output D:\work\video_run3 `
    --temporal on --temporal-model tcn --device auto --save-model
```

Limitations: classification only (one label per video); one validation
split, no cross-validation or hyper-parameter search; validation metrics
describe the model fitted on train only (the refitted model has no
held-out score); tests use synthetic videos; not wired into the
orchestrator or agent tools.

## Out of Stage 8 scope

Object detection/tracking in video, temporal action localisation, and
fusion with the audio track (Stage 9 Multimodal).
