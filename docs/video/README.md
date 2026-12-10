# Video Intelligence (Stage 8)

Status: Phase 8.1 (dataset loader, file inspector, and dataset
profiler) is implemented. Stage 8 is IN PROGRESS and NOT READY.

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

- Metadata only: no frame is decoded, so black, frozen or blurry frames
  and decode errors inside the stream are not detected yet (Phase 8.2).
- Exact (byte-identical) duplicates only; no near-duplicate video check.
- MKV/WebM frame counts are estimates from duration x frame rate.
- MPEG-TS/PS, WMV, FLV, OGV need FFmpeg/OpenCV/PyAV; the backend paths are
  covered by tests with mocks, not with real backends.
- Folders of pre-extracted frames (one folder of images per video) are
  not indexed as videos yet.
- Synthetic tests validate code paths, not real-dataset behaviour.
- Not wired into the orchestrator or agent tools.

## Planned sub-phases (not implemented)

- 8.2 Frame extraction and preprocessing: decode with an optional backend
  (OpenCV, PyAV or FFmpeg) plus a built-in reader for uncompressed and
  MJPEG AVI; time-based uniform sampling of N frames per clip (handles
  variable frame rate and rotation), resize/letterbox, frame cache,
  black/frozen-frame checks, quarantine applied, SHA-256-grouped
  stratified train/valid split, JSONL audit log.
- 8.3 Clip features: per-frame features (colour/brightness statistics,
  frame-difference motion statistics, optional embeddings from a local
  Stage 5 vision backbone, no downloads) pooled over time (mean, std,
  max) into a tabular feature matrix; cache; train-only statistics.
- 8.4 Classical baseline on the 8.3 clip features (majority reference,
  logistic regression, linear SVC, random forest, optional LightGBM);
  validation metrics, per-class report, confusion matrix.
- 8.5 Optional local temporal model (PyTorch lazy import, trained from
  scratch, no downloads): small temporal CNN/GRU on frame-feature
  sequences or a tiny 3D CNN on sampled frames; early stopping on a
  train holdout; comparison with 8.4.
- 8.6 End-to-end pipeline, competition metrics, submission, CLI;
  Stage 8 READY only after a passing full regression.

Out of Stage 8 scope: object detection/tracking in video, temporal
action localisation, and fusion with the audio track (Stage 9
Multimodal).
