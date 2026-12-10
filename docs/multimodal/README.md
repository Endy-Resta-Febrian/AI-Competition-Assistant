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
