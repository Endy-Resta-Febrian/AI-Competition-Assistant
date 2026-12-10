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
