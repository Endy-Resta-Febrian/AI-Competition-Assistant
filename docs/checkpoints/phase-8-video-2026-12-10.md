# Phase 8 - Video Intelligence Checkpoint

Date: 2026-12-10

Stage 8 status: IN PROGRESS. Phase 8.1 and Phase 8.2 are complete.
Stage 8 is NOT READY.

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

## Planned Next Sub-phases (not implemented)
- 8.3 Clip features from the Phase 8.2 cache: per-frame colour and
  brightness statistics, frame-difference motion statistics, optional
  embeddings from a local Stage 5 vision backbone (no downloads), pooled
  over time into a tabular feature matrix; train-only statistics.
- 8.4 Classical baseline on the 8.3 clip features (majority reference,
  logistic regression, linear SVC, random forest, optional LightGBM);
  validation metrics, per-class report, confusion matrix.
- 8.5 Optional local temporal model (PyTorch lazy import, trained from
  scratch): small temporal CNN/GRU on frame-feature sequences or a tiny
  3D CNN on cached frames; train-only augmentation; early stopping on a
  train holdout; comparison with 8.4.
- 8.6 End-to-end pipeline, competition metrics, submission, CLI,
  readiness. Stage 8 READY only after a passing full regression.

Out of Stage 8 scope: object detection/tracking in video, temporal action
localisation, fusion with the audio track (Stage 9 Multimodal).

## Current Decision
Phase 8.1 and Phase 8.2 are complete (full regression passed). Stage 8 - Video Intelligence is IN PROGRESS, not READY. Next: Phase 8.3 clip features.
