# Phase 9 - Multimodal Intelligence Checkpoint

Date: 2026-12-10

Stage 9 status: IN PROGRESS. Phase 9.1 is implemented; Phase 9.2 and
later are not started. Stage 9 is NOT READY.

## Capability - Multimodal Loader and Profiler (Phase 9.1)

### Implementation
- Added `src/multimodal/__init__.py`.
- Added `src/multimodal/multimodal_loader.py`: `MultimodalDataset` and
  `load_multimodal_dataset` for
  - CSV manifests with one row per sample and one or more columns per
    modality (inline text or `.txt`/`.md` paths, image/audio/video
    paths, tabular columns), optional id, label, and split columns,
    `data_root`, absolute paths, `\` separators. The modality mapping is
    explicit (`modality_columns`) or inferred from file extensions,
    column names, and value lengths; the rule per column is recorded in
    `modality_inference`.
  - per-sample folders `root/[split/][label/]<sample>/` with modality
    files sorted by extension and flat `*.json` files as tabular
    features (a `label` key is used when no label folder exists).
  The loader returns a sample table and a long asset table, reports
  issues (missing files, unsupported extensions, duplicate/missing ids,
  missing labels, several files per modality, nested folders, JSON
  problems, label conflicts), and profiles the sample table with
  `UniversalSchemaProfiler`. Empty modality cells are treated as missing
  modalities, not errors.
- Added `src/multimodal/multimodal_profiler.py`: `MultimodalProfiler`
  inspects every asset with the existing inspectors (Stage 5
  `ImageInspector`, Stage 7 `inspect_audio_file`, Stage 8
  `inspect_video_file`, Stage 6 `normalize_text`/`tokenize_words`) and
  reports per-modality and per-column missing, broken, and availability
  rates (overall, per split, per label); broken paths; modality
  combination counts; identical files and normalised texts shared by
  several samples (cross-label, cross-split, cross-modality, within one
  sample); identical whole samples; leakage (cross-split assets, sample
  ids in several splits, label-dependent and split-dependent
  missingness); label distribution and imbalance; per-modality metadata;
  quarantine candidates; and readiness.
  `quarantine_multimodal_samples` copies the files of candidate samples
  and writes a manifest plus one JSON per sample; originals are never
  modified, moved, or deleted.
  CLI: `python -m src.multimodal.multimodal_profiler`.
- Added `docs/multimodal/README.md`.
- Added tests: `tests/test_multimodal_loader.py` (16 tests),
  `tests/test_multimodal_profiler.py` (21 tests); 37 tests, synthetic
  data in temporary folders; the missing optional audio backend is
  simulated with a mock.
- No new required dependency. Optional audio/video backends stay lazy.
- No existing file was modified.

### Test Verification (development environment, NOT the project machine)
- Environment: Linux container, Python 3.13, pandas/NumPy/Pillow/SciPy/
  scikit-learn/matplotlib/seaborn/catboost/LightGBM/XGBoost installed,
  no PyTorch (download host blocked), no optional audio/video backends.
- New tests:
  `python -m unittest tests.test_multimodal_loader tests.test_multimodal_profiler`
  -> 37 tests, `OK`.
- Full discovery on a copy of the project files in that container:
  1755 tests run, skipped: 51, errors: 7. All 7 errors are import
  failures of torch-based Stage 5 vision test modules
  (`ModuleNotFoundError: No module named 'torch'`); no test failed.
  This is NOT the official project regression.

### Regression Test Verification (to be filled in on the project machine)
- Command:
  `.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py"`
- Tests run: TODO
- Skipped: TODO
- Result line: TODO
- Duration: TODO
- Phase 9.1 status: TODO (COMPLETE only after the full regression
  passes on the project machine)

### Backup
- Backup directory: TODO

### Known Limitations
- Exact duplicates only (byte-identical files, identical normalised
  texts); no perceptual image hash, near-duplicate audio/video, or fuzzy
  text matching.
- Tabular columns are not checked for leakage on their own (for example
  an id-like column shared across splits); they only take part in
  whole-sample duplicate checks.
- Modality inference for manifests is a heuristic and must be checked.
- Text files must be UTF-8.
- Only the per-sample folder layout is supported; parallel
  `<modality>/<sample_id>.<ext>` folders are not.
- Video is inspected from container metadata only; audio signal
  statistics are not computed; images are fully decoded (slow on very
  large datasets).
- Optional backend paths are covered by mocks or the existing Stage 7/8
  tests only.
- Synthetic tests validate code paths, not real-dataset behaviour.
- Not wired into the orchestrator or agent tools.

## Phase 9.2 - Preprocessing and Modality Alignment (draft)

### Status
- Phase 9.2 status: DRAFT (COMPLETE only after the full regression
  passes on the project machine)
- Stage 9 status: NOT READY

### Files
- New: `src/multimodal/multimodal_preprocessor.py`
- New: `tests/test_multimodal_preprocessor.py` (15 tests)
- Changed: `src/multimodal/__init__.py` (Phase 9.2 exports)
- Changed: `docs/multimodal/README.md` (Phase 9.2 section appended)

### Scope delivered
- Sample-ID alignment of per-modality tables (outer/inner join, id
  normalisation, duplicate/collision/conflict report, new CSV manifest).
- Missing-modality policy per modality: drop / impute / mask, plus
  required modalities and minimum modality count.
- Broken assets: quarantine (copy only) or treat as missing.
- Grouped train/valid split from TRAIN only; leakage warning for content
  shared across predefined splits; TEST rows never dropped, test labels
  blanked.
- Fit on TRAIN only with existing Stage 5/6/7/8 components.
- Audio-video temporal sync: audio windows at video frame timestamps,
  offset per row, duration mismatch flag/drop.
- Outputs: samples.csv, per-sample npz arrays, dropped.csv,
  split_manifest.csv, preprocess_state.json, audit_log.jsonl.

### Container verification (not the project machine)
- `tests/test_multimodal_preprocessor.py`: 15 tests OK.
- Full discovery in the build container: 1770 tests, skipped 51,
  7 errors, all `No module named 'torch'` (vision modules; torch is not
  installed there). No failures.

### Project machine regression
- Command:
  `.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py"`
- Tests run: TODO
- Skipped: TODO
- Result line: TODO
- Duration: TODO

### Backup
- Backup directory: TODO

### Phase 9.2 known limitations
- Embedded audio in video files is not extracted; only the first audio
  and first video column are synced; sync uses the untrimmed signal.
- Channel statistics and tabular mean/std are recorded, not applied.
- TRAIN samples dropped late still took part in the audio fit and
  channel statistics.
- Exact-content grouping only; near duplicates may cross splits.
- Synthetic tests only; not wired into the orchestrator or agent tools.

## Phase 9.3 - Classic Feature Extraction (draft)

### Status
- Phase 9.3 status: DRAFT (COMPLETE only after the full regression
  passes on the project machine)
- Stage 9 status: NOT READY

### Files
- New: `src/multimodal/multimodal_features.py`
- New: `tests/test_multimodal_features.py` (9 tests)
- Changed: `src/multimodal/__init__.py` (Phase 9.3 exports)
- Changed: `docs/multimodal/README.md` (Phase 9.3 section appended)

### Scope delivered
- One feature table per Phase 9.2 folder, uniform names
  `<modality>__<column>__<feature>` plus `mask__` columns, and a feature
  manifest (name, modality, column, kind).
- Text: TF-IDF (vocabulary/IDF on TRAIN), optional SVD (TRAIN), text
  statistics.
- Image and video: Stage 8 hand-crafted features; optional local
  backbone embeddings (lazy PyTorch, local weights only).
- Audio: Stage 7 MFCC/delta/spectral summary features.
- Audio-video: RMS statistics of the sync windows and RMS-motion
  correlation.
- Tabular: numeric value; one-hot of TRAIN categories with `is_other`.
- Missing modalities: fill value (zero or NaN) plus masks.
- TRAIN-only standardisation statistics recorded (not applied); labels
  never used; Phase 9.2 folder read-only (fingerprint check).

### Container verification (not the project machine)
- `tests/test_multimodal_features.py`: 9 tests OK.
- Full discovery in the build container: 1779 tests, skipped 51,
  7 errors, all `No module named 'torch'` (vision modules; torch is not
  installed there). No failures.

### Project machine regression
- Command:
  `.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py"`
- Tests run: TODO
- Skipped: TODO
- Result line: TODO
- Duration: TODO

### Backup
- Backup directory: TODO

### Phase 9.3 known limitations
- Backbone embeddings only tested with a fake embedder.
- TF-IDF stored dense; use SVD for compact text features.
- Audio features use the normalised fixed-length 9.2 audio.
- No feature selection or model training yet (Phase 9.4+).
- Synthetic tests only; not wired into the orchestrator or agent tools.

## Phase 9.4 - Classic Fusion Baselines (draft)

### Status
- Phase 9.4 status: DRAFT (COMPLETE only after the full regression
  passes on the project machine)
- Stage 9 status: NOT READY

### Files
- New: `src/multimodal/multimodal_fusion.py`
- New: `tests/test_multimodal_fusion.py` (8 tests)
- Changed: `src/multimodal/__init__.py` (Phase 9.4 exports)
- Changed: `docs/multimodal/README.md` (Phase 9.4 section appended)

### Scope delivered
- Early fusion: all Phase 9.3 features plus mask columns in one model
  (logistic regression, linear SVC, random forest, LightGBM optional).
- Late fusion: one model per modality (fitted on TRAIN rows where the
  modality is present), combined by presence-aware mean, out-of-fold
  weighted mean, or stacking on out-of-fold TRAIN probabilities.
- Ablations per modality (only / drop) and missing-modality robustness
  (modality blanked on VALID).
- Fit on TRAIN only, evaluate on VALID, predict TEST; valid labels never
  used for fitting; grouped OOF folds; optimistic best-score flag.
- Outputs: fusion_results.csv, fusion_report.json,
  valid_predictions.csv, test_predictions.csv.

### Container verification (not the project machine)
- `tests/test_multimodal_fusion.py`: 8 tests OK (includes a Phase
  9.2 -> 9.3 -> 9.4 integration test).
- Full discovery in the build container: 1787 tests, skipped 51,
  7 errors, all `No module named 'torch'` (vision modules; torch is not
  installed there). No failures.

### Project machine regression
- Command:
  `.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py"`
- Tests run: TODO
- Skipped: TODO
- Result line: TODO
- Duration: TODO

### Backup
- Backup directory: TODO

### Phase 9.4 known limitations
- Classification only; no hyperparameter search.
- Stacking/OOF weights skipped when a class has too few TRAIN rows.
- Best experiment chosen on VALID (optimistic); no submission mapping.
- Synthetic tests only; not wired into the orchestrator or agent tools.

## Phase 9.5 - Neural Fusion (draft)

### Status
- Phase 9.5 status: DRAFT (COMPLETE only after the full regression,
  including the PyTorch training tests, passes on the project machine)
- Stage 9 status: NOT READY

### Files
- New: `src/multimodal/multimodal_neural.py`
- New: `tests/test_multimodal_neural_core.py` (10 tests, no PyTorch)
- New: `tests/test_multimodal_neural_training.py` (3 tests, PyTorch)
- Changed: `src/multimodal/__init__.py` (Phase 9.5 exports)
- Changed: `docs/multimodal/README.md` (Phase 9.5 section appended)

### Scope delivered
- Per-modality MLP encoders on Phase 9.3 feature groups with TRAIN-only
  standardisation and learned missing embeddings.
- Fusion variants: concat, gated (softmax over present modalities),
  light self-attention with key masking.
- Modality dropout (always keeps one real modality per row).
- TRAIN-only fitting, early stopping on a grouped TRAIN holdout,
  selection on VALID, TEST predictions, missing-modality robustness,
  comparison with Phase 9.4, saved weights and reload.
- Lazy PyTorch; clean error (exit code 2 in the CLI) and no output when
  PyTorch is missing; CPU and local CUDA (optional AMP).

### Container verification (not the project machine)
- `tests/test_multimodal_neural_core.py`: 10 tests OK.
- `tests/test_multimodal_neural_training.py`: 3 tests SKIPPED (PyTorch
  is not installed in the build container). The training code has NOT
  been executed yet.
- Full discovery in the build container: 1800 tests, skipped 54,
  7 errors, all `No module named 'torch'` (vision modules). No failures.

### Project machine regression
- Command:
  `.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py"`
- PyTorch training tests ran (not skipped): TODO
- Tests run: TODO
- Skipped: TODO
- Result line: TODO
- Duration: TODO

### Backup
- Backup directory: TODO

### Phase 9.5 known limitations
- Training path unverified until it runs with PyTorch on the project
  machine.
- MLP encoders on pooled features only (no temporal encoders).
- No hyperparameter search; classification only; VALID selection is
  optimistic.
- Not wired into the orchestrator or agent tools.

## Phase 9.6 - End-to-End Pipeline, Submission and Integration (draft)

### Status
- Phase 9.6 status: DRAFT (COMPLETE only after the full regression
  passes on the project machine)
- Stage 9 status: NOT READY. After the regression passes, run the
  separate `mark_stage9_ready.ps1` script; the installer does not
  change the ROADMAP.

### Files
- New: `src/multimodal/multimodal_pipeline.py`
- New: `src/agent/multimodal_tools.py`
- New: `tests/test_multimodal_pipeline.py` (10 tests, 1 needs PyTorch)
- New: `tests/test_multimodal_integration.py` (4 tests)
- Changed: `src/multimodal/__init__.py` (Phase 9.6 exports)
- Patched (exact anchors, each found exactly once):
  `src/agent/tools.py` (`include_multimodal=False` option),
  `src/orchestrator/app.py` (`/multimodal` command, help entry, agent
  registry with the multimodal tools)
- Changed: `docs/multimodal/README.md` (Phase 9.6 section appended)

### Scope delivered
- One entry point from a manifest / sample folder / 9.2 / 9.3 folder to
  a submission; Phase 9.4 and optional 9.5; Stage 7.6 selection rule on
  VALID; evaluation per class, per modality and per missing-modality
  combination; Stage 7.6 submission layout; test fallback.
- Read-only agent tools (opt-in) and an orchestrator command.

### Container verification (not the project machine)
- `tests/test_multimodal_pipeline.py` + `tests/test_multimodal_integration.py`:
  14 tests; 13 OK, 1 skipped (needs PyTorch).
- Existing agent/orchestrator tests pass with the patched files.
- Full discovery in the build container: 1814 tests, skipped 55,
  7 errors, all `No module named 'torch'` (vision modules). No failures.
- Not tested in the container: anything that needs PyTorch (Phase 9.5
  training and the neural path of the pipeline), and the PowerShell
  installer itself (no PowerShell there; its embedded files and patch
  logic were checked with Python).

### Project machine regression
- Command:
  `.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py"`
- Tests run: TODO
- Skipped: TODO
- Result line: TODO
- Duration: TODO

### Backup
- Backup directory: TODO

### Phase 9.6 known limitations
- Classification only; no refit on train + valid; no cross-validation.
- Agent tools are read-only; the pipeline is started by the user.
- Synthetic tests only.

## Current Decision - Stage 9

Stage 9 - Multimodal Intelligence is READY as of 2026-12-10.

Evidence: Phase 9.1-9.6 capabilities above, and the full regression run
on the project machine: 1887 tests, `OK (skipped=9)` (skipped:
9).

READY covers the scope listed above (multimodal classification: loading
and profiling, preprocessing and modality alignment, classic features,
classical and neural fusion, strategy choice on validation, evaluation
per modality and per missing-modality combination, submission). The
known limitations of each phase still apply.
