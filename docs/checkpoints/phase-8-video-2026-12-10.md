# Phase 8 - Video Intelligence Checkpoint

Date: 2026-12-10

Stage 8 status: READY. Phase 8.1 to Phase 8.6 are complete.

## Completed Capability - Video Loader, Inspector and Profiler (Phase 8.1)

### Implementation
- Added `src/video/__init__.py`.
- Added `src/video/video_inspector.py`: read-only single-file inspection
  (status, container, video/audio codec, width, height, rotation,
  display size, frame rate and constant/variable mode, frame count,
  duration, bit rate, SHA-256). MP4/MOV/M4V/3GP (`moov` box, including
  fragmented MP4), AVI (RIFF `hdrl`, OpenDML), and MKV/WebM (EBML Info
  and Tracks) metadata is parsed with the standard library; no frame is
  decoded. MPEG-PS/TS, WMV/ASF, FLV, OGV use an optional backend
  (`ffprobe`, `cv2`, `av`, lazy) or get status `dependency_missing`.
  New status `no_video_stream` for audio-only containers.
- Added `src/video/video_loader.py`: `VideoDataset` and
  `load_video_dataset` for folder datasets (labels from class folders,
  optional split folders) and CSV manifests (path, label, split columns,
  `video_root`, absolute paths), with the same issue reporting as the
  audio loader. Index/manifest columns are profiled with
  `UniversalSchemaProfiler`.
- Added `src/video/video_profiler.py`: `VideoProfiler` report with status
  and flag counts, metadata distributions (container, codecs, audio
  track, resolution, display resolution, orientation, frame rate, rate
  mode, rotation), duration and frame-count statistics overall and per
  label, label distribution and imbalance, per-split distribution, exact
  duplicates by SHA-256 (cross-label, cross-split), quality flags (too
  short/long, too few frames, low resolution, low frame rate), a
  frame-sampling hint for Phase 8.2, quarantine candidates, and
  readiness. `quarantine_video_files` copies candidates and writes a
  manifest; originals are never modified or deleted.
  CLI: `python -m src.video.video_profiler`.
- Added `src/video/video_synthetic.py`: tiny valid test videos without an
  encoder (uncompressed RGB AVI that any AVI reader decodes; MP4/MOV and
  MKV/WebM with valid metadata and dummy samples).
- Added `docs/video/README.md`.
- Added tests: `tests/test_video_inspector.py`,
  `tests/test_video_loader.py`, `tests/test_video_profiler.py`
  (57 tests; synthetic files in temporary folders; optional
  backends covered with mocks).
- Parser results were cross-checked during development against FFmpeg
  (ffprobe) on real H.264/VP9/MJPEG/MPEG-2 files (MP4, MOV, MKV, WebM,
  AVI, MPG, rotated, fragmented, truncated). Those files are not part of
  the test suite.
- No new required dependency.

### Regression Test Verification
- Command:
  `.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py"`
- Tests run: 1695
- Skipped: 6
- Result line: `OK (skipped=6)`
- Duration: 107.2 seconds.
- Optional video backends on this machine: ffprobe=no, cv2=no, av=no
- Phase 8.1 status: COMPLETE (full regression passed)

### Backup
- Backup directory: `D:\AI-Competition-Assistant-Backups\Phase8\phase8_1_video_profiler_20261210_085956`

### Known Limitations
- Metadata only: black, frozen, or blurry frames and decode errors inside
  the stream are not detected yet.
- Exact (byte-identical) duplicates only; no near-duplicate video check.
- MKV/WebM frame counts are estimates (duration x frame rate).
- Backend paths (ffprobe, OpenCV, PyAV) are tested with mocks only.
- Folders of pre-extracted frames are not indexed as videos yet.
- Synthetic tests validate code paths, not real-dataset behaviour.
- Not wired into the orchestrator or agent tools.

## Completed Capability - Video Frame Extraction and Preprocessing (Phase 8.2)

### Implementation
- Added `src/video/video_frames.py`: `decode_clip` decodes N RGB frames
  per video. Target times are the centres of N equal time segments
  (`uniform`) or N consecutive frames around the middle (`center`); for
  each target the frame on screen at that time is kept, with times taken
  from the decoder relative to the first frame (variable frame rate and
  non-zero start times handled). Decoding stops after the last target.
  The container rotation is applied, then letterbox/center-crop/stretch
  resize. Black/frozen statistics per clip.
- Decoders, all optional and lazy: PyAV (`av`), OpenCV (`cv2`), the
  `ffmpeg` executable, and a built-in reader for AVI with uncompressed
  RGB (top-down or bottom-up) or MJPEG frames (NumPy + Pillow). Missing
  decoders raise `VideoDecoderMissingError` with install instructions.
- Added `src/video/video_preprocessor.py`: `prepare_video_frames`
  (profile with Phase 8.1, quarantine by copy, test labels dropped,
  SHA-256-grouped stratified train/valid split with recorded seed via the
  Phase 7.2 helper or a predefined valid split, `num_frames="auto"` and
  per-channel mean/std from TRAIN clips only, compressed `.npz` cache per
  clip, frames/split/quarantine manifests, `frames_state.json`, JSONL
  audit log, originals-unchanged check), `load_frame_manifest`,
  `load_clip_frames`, CLI `python -m src.video.video_preprocessor`.
- Updated `src/video/video_synthetic.py` (MJPEG AVI, top-down raw AVI by
  default) and `src/video/__init__.py`; rewrote `docs/video/README.md`.
- Added tests: `tests/test_video_frames.py`,
  `tests/test_video_preprocessor.py` (25 tests). Decoder tests
  for PyAV, OpenCV and ffmpeg run only where those decoders exist.
- During development all four decoders returned identical frames for the
  same sample times on real H.264/VP9/MJPEG/MPEG-2 files (MP4, MOV, MKV,
  WebM, AVI, MPG; rotated and fragmented files included).
- No new required dependency. Optional decoder on this machine:
  av=no, cv2=no, ffmpeg=no, builtin=yes

### Regression Test Verification
- Command:
  `.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py"`
- Tests run: 1720
- Skipped: 9
- Result line: `OK (skipped=9)`
- Duration: 76.9 seconds.
- Phase 8.2 status: COMPLETE (full regression passed)

### Backup
- Backup directory: `D:\AI-Competition-Assistant-Backups\Phase8\phase8_2_video_frames_20261210_091750`

### Known Limitations
- Sequential decoding from the start of each clip (no seeking): long
  videos are slow.
- Black/frozen checks use the sampled frames only.
- Without PyAV/OpenCV/FFmpeg only uncompressed or MJPEG AVI can be
  decoded; other files are quarantined as `decoder_missing`.
- Synthetic tests validate code paths, not real-dataset behaviour.
- Not wired into the orchestrator or agent tools.

## Completed Capability - Video Clip Features (Phase 8.3)

### Implementation
- Added `src/video/video_features.py`: `extract_video_features` reads a
  Phase 8.2 frame cache (read only) and writes one fixed-length vector
  per clip. Per sampled frame (NumPy): RGB/luma/saturation mean and std,
  colourfulness, luma and per-channel histograms, Laplacian variance,
  gradient magnitude, edge density, grid luma layout. Between sampled
  frames: absolute-difference mean/std, changed-pixel fraction,
  histogram distance, per-cell difference. Temporal pooling: mean, std,
  min, max, slope (frames) and mean, std, max (motion); scene-cut count,
  duration, rotation-aware aspect ratio, frame count. 258 features with
  the defaults; `config_id` hash recorded.
- Optional `LocalBackboneEmbedder`: torchvision resnet18/34/50,
  mobilenet_v3_small/large, efficientnet_b0 built with `weights=None`,
  weights from a LOCAL file only (plain state dict or Stage 5
  `model_state_dict`, `torch.load(weights_only=True)`), head dropped,
  missing keys rejected, SHA-256 recorded, ImageNet or Phase 8.2
  train-only normalisation; per-frame embeddings pooled mean/std/max.
  PyTorch is imported lazily; nothing is downloaded.
- Leakage safety: features use only the clip's own frames; the
  `feature_scaler.json` statistics are fitted on TRAIN rows only and not
  applied; test labels stay empty.
- Outputs use the Stage 7.3 layout (`features.csv` with row, segment,
  split, label, relative_path, ... + `feature_names.json`,
  `feature_state.json`) so `src.audio.audio_baseline.load_feature_table`
  and the Stage 7.4 baselines read them unchanged (verified by a test).
  Also `feature_matrix.npz`, per-clip `sequences/*.npz` for the 8.5
  temporal model, `failures.csv`, JSONL audit log. CLI
  `python -m src.video.video_features`.
- Updated `src/video/__init__.py` and `docs/video/README.md`.
- Added tests: `tests/test_video_features_core.py`,
  `tests/test_video_features_extract.py` (29 tests). Backbone
  tests use a random-init mobilenet_v3_small saved to a temp folder and
  run only where torch and torchvision exist. Torch on this machine:
  torch=yes, torchvision=yes

### Regression Test Verification
- Command:
  `.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py"`
- Tests run: 1749
- Skipped: 9
- Result line: `OK (skipped=9)`
- Duration: 124.3 seconds.
- Phase 8.3 status: COMPLETE (full regression passed)

### Backup
- Backup directory: `D:\AI-Competition-Assistant-Backups\Phase8\phase8_3_video_features_20261210_094213`

### Known Limitations
- Motion is frame differencing on the sampled frames, not optical flow;
  camera and object motion are not separated.
- Features depend on the Phase 8.2 sampling settings.
- Backbone embeddings come from a 2D image model per frame; no video
  backbone. External/pretrained weights may be restricted by competition
  rules.
- Synthetic tests validate code paths, not real-dataset behaviour.
- Not wired into the orchestrator or agent tools.

## Completed Capability - Video Classical Baseline (Phase 8.4)

### Implementation
- Added `src/video/video_baseline.py`: `run_video_baselines` ranks the
  Stage 7.4 models (majority reference, logistic regression, linear SVC,
  random forest, optional LightGBM) on the Phase 8.3 clip features by a
  validation metric, reusing `src.audio.audio_baseline` unchanged
  (scaler and model fitted on TRAIN only, test labels blanked, majority
  reference margin 0.02 for the recommendation).
- Video-specific: feature-group selection (frame/motion/clip/embedding),
  train-median imputation of missing values (columns with no finite
  train value dropped; recorded), optional feature-group ablation,
  `video_baseline_summary.json`, `confusion_matrix.csv` and
  `per_class_report.csv` for the recommended model, phase 8.4 tags in
  every report; refuses feature folders of another phase.
- `run_video_baseline_folder` and CLI
  `python -m src.video.video_baseline FEATURES_8_3 --output OUT`
  (`--models`, `--metrics`, `--feature-groups`, `--ablation`,
  `--class-weight`).
- Updated `src/video/__init__.py` and `docs/video/README.md`.
- Added tests: `tests/test_video_baseline.py` (10 tests),
  including an 8.2 -> 8.3 -> 8.4 end-to-end run with the built-in AVI
  reader. LightGBM on this machine: lightgbm=yes

### Regression Test Verification
- Command:
  `.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py"`
- Tests run: 1759
- Skipped: 9
- Result line: `OK (skipped=9)`
- Duration: 120.5 seconds.
- Phase 8.4 status: COMPLETE (full regression passed)

### Backup
- Backup directory: `D:\AI-Competition-Assistant-Backups\Phase8\phase8_4_video_baseline_20261210_095958`

### Known Limitations
- One train/valid split, no cross-validation; validation metrics on
  small datasets are noisy.
- Models are not saved to disk; Phase 8.6 refits the selected model.
- Synthetic tests validate code paths, not real-dataset behaviour.
- Not wired into the orchestrator or agent tools.

## Completed Capability - Video Temporal Model (Phase 8.5)

### Implementation
- Added `src/video/video_temporal.py`: optional temporal classifier
  trained FROM SCRATCH on the Phase 8.3 per-frame sequences (frame
  features + motion, plus backbone embeddings when present): `gru`
  (projection -> GRU -> masked mean -> linear) or `tcn` (projection ->
  residual dilated 1-D convolutions -> masked mean -> linear); zero
  padding with a frame mask for variable lengths.
- Same rows as `features.csv` (the Phase 8.4 rows); evaluation with the
  Stage 7.4 metrics; `compare_with_video_baseline` against a Phase 8.4
  report with comparability checks (rows, labels, 8.3 config_id).
- Leakage safety: normalisation from the TRAIN fit part only, early
  stopping on a TRAIN holdout grouped by clip, augmentation (noise,
  frame dropout) on training batches only, test labels blanked.
- PyTorch lazy and optional (`VideoTemporalDependencyError` without it),
  CUDA with `--device auto`, optional AMP, one model in memory, save/load
  (`model_state.pt` + `model_metadata.json`, `weights_only`), local
  `--init-weights` only, no downloads. CLI
  `python -m src.video.video_temporal FEATURES_8_3 --output OUT --baseline OUT_8_4`.
- Reuses helpers from `src.audio.audio_neural` (device, seed, holdout
  split, comparison) and `src.audio.audio_baseline` (metrics,
  prediction tables).
- Updated `src/video/__init__.py` and `docs/video/README.md`.
- Added tests: `tests/test_video_temporal_core.py` (no torch),
  `tests/test_video_temporal_training.py` (CPU, skipped without torch);
  18 tests. PyTorch on this machine: torch 2.14.1+cu130, CUDA yes (NVIDIA GeForce RTX 3050 6GB Laptop GPU)

### Regression Test Verification
- Command:
  `.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py"`
- Tests run: 1777
- Skipped: 9
- Result line: `OK (skipped=9)`
- Duration: 121.3 seconds.
- Phase 8.5 status: COMPLETE (full regression passed)

### Backup
- Backup directory: `D:\AI-Competition-Assistant-Backups\Phase8\phase8_5_video_temporal_20261210_101641`

### Known Limitations
- Trained from scratch; on small datasets it usually does not beat the
  Phase 8.4 baseline. One validation split.
- Sees only the 8.3 sampled-frame features, not raw pixels.
- CUDA path exercised only where a GPU exists; tests use CPU.
- Not wired into the orchestrator or agent tools.

## Completed Capability - Video Pipeline, Evaluation and Submission (Phase 8.6)

### Implementation
- Added `src/video/video_pipeline.py`: `run_video_pipeline` goes from a
  raw video folder / CSV manifest (Phase 8.2 then 8.3), a Phase 8.2
  output (8.3) or a Phase 8.3 output to a submission file: Phase 8.4
  baselines (majority reference, train-median imputation, feature
  groups), optional Phase 8.5 temporal model (`auto`/`on`/`off`), model
  selection on VALID with the Stage 7.6 rule (`select_video_model`;
  temporal must beat the best baseline by `min_improvement`, cautions
  vs. the majority reference and small valid sets), refit on train +
  valid (or train only), clip-level test predictions with test labels
  blanked.
- Test videos without features (quarantined in 8.2, failed in 8.3) get
  the most frequent TRAIN label with `fallback=True`, or stop the run
  (`missing_test="error"`), so the submission keeps one row per test
  video.
- Submission through the Stage 7.6 submission code (id from file name,
  stem, relative path or row; sample-submission order; label mapping;
  validation and read-back). Evaluation outputs: all metrics,
  per-class report, confusion matrix, top confusions, misclassified
  clips, `pipeline_report.json`, `summary.txt`; optional
  `final_model/`. CLI `python -m src.video.video_pipeline`.
- Updated `src/video/__init__.py` and `docs/video/README.md`.
- Added tests: `tests/test_video_pipeline.py` (14 tests),
  including a raw-folder run with the built-in AVI reader and a broken
  test file. Temporal tests run only with PyTorch. PyTorch on this
  machine: torch 2.14.1+cu130, CUDA yes (NVIDIA GeForce RTX 3050 6GB Laptop GPU)

### Regression Test Verification
- Command:
  `.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py"`
- Tests run: 1791
- Skipped: 9
- Result line: `OK (skipped=9)`
- Duration: 108.5 seconds.
- Phase 8.6 status: COMPLETE (full regression passed)

### Backup
- Backup directory: `D:\AI-Competition-Assistant-Backups\Phase8\phase8_6_video_pipeline_20261210_104636`

### Known Limitations
- Classification only (one label per video); one validation split, no
  cross-validation or hyper-parameter search.
- Validation metrics describe the model fitted on train only; the
  refitted model has no held-out score. No claim about real-world or
  leaderboard accuracy. Tests use synthetic videos.
- Without PyAV/OpenCV/FFmpeg only uncompressed or MJPEG AVI can be
  decoded.
- Not wired into the orchestrator or agent tools.

## Current Decision

Stage 8 - Video Intelligence is READY as of 2026-12-10.

Evidence: Phase 8.1-8.6 capabilities above, and the full regression run
by the Phase 8.6 installer: 1791 tests, `OK (skipped=9)` (skipped:
9).

READY covers the scope listed above (video classification: loading,
profiling, frame extraction, clip features, classical baseline,
optional local temporal model, model choice on validation, refit,
submission). The known limitations still apply. Out of scope: object
detection/tracking, temporal action localisation, audio-video fusion.

Next official stage: Stage 9 - Multimodal Intelligence.
