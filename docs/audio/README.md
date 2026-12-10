# Audio Intelligence (Stage 7)

Status: Stage 7 is IN PROGRESS. Phase 7.1 (dataset loader, file
inspector, and dataset profiler) and Phase 7.2 (audio preprocessing) are
implemented. Stage 7 is NOT READY.

## Phase 7.1 - Loader, Inspector, Profiler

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

## Planned sub-phases (not implemented)

- 7.3 Feature extraction: log-mel spectrogram and MFCC with NumPy/SciPy,
  feature cache on D:, statistics fitted on train only.
- 7.4 Classical baseline: MFCC summary statistics + scikit-learn /
  LightGBM, metrics and majority-class reference.
- 7.5 Local neural model: small CNN on log-mel (optional torch, scratch
  init, CPU/GPU), optional local pretrained folder, no downloads.
- 7.6 End-to-end pipeline, competition metrics, submission file, CLI,
  readiness; Stage 7 READY only after a passing full regression.
