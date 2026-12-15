# AI Competition Assistant v3.0

A modular, local-first AI assistant for machine learning and data science competitions. The project supports competition workflows from rule and metric understanding through dataset inspection, analysis, model development, evaluation, and prediction/submission preparation.

## Core Principles

* Local-first AI inference. LM Studio is the current default provider; Ollama is supported when configured.
* No automatic cloud AI or paid API fallback.
* Competition rules and restrictions must be respected.
* Original datasets and labels must remain unchanged. Label corrections require explicit audit records.
* Validation and test data must remain separated; experiments should be reproducible.

## Project Status

| Stage | Name | Status |
|---:|---|---|
| 1 | Application Foundation | READY |
| 2 | Technical Evaluation Engine | READY |
| 3 | Universal Dataset Intelligence | READY |
| 4 | Tabular Intelligence | READY |
| 5 | Computer Vision Intelligence | READY |
| 6 | NLP / Text Intelligence | READY |
| 7 | Audio Intelligence | READY |
| 8 | Video Intelligence | READY |
| 9 | Multimodal Intelligence | READY |
| 10 | Hugging Face Model Discovery | READY |
| 11 | Model Intelligence & Recommendation | READY |
| 12 | Model Installation & Local Runtime | READY |
| 13 | Shared Training & Evaluation | READY |
| 14 | Prediction & Submission | READY |
| 15 | Notebook & Experiment Management | READY |
| 16 | Obsidian + Graphify Knowledge Management | READY |
| 17 | Cross-Dataset & Cross-Modality Testing | READY |
| 18 | User Interface | READY |
| 19 | Task Intelligence (multi-table data and task understanding) | IN PROGRESS (19.1 to 19.5 installed; 19.6 optional fix) |

See [Master Roadmap](docs/ROADMAP.md). Phase status is governed by the corresponding checkpoint and fresh regression evidence.

Stage 19 is first exercised on the ARKAVIDIA 11 Task 1 data (nine related tables, seven classes, Macro F1). Its last full regression on the maintainer's machine passed 2650 tests (Phase 19.5); the Phase 19.6 fix is optional and adds its own tests. The Task 1 validation result is a holdout inside the training data, not a public leaderboard score.

## Implemented Capabilities

### Application and Agent Infrastructure
* Terminal application entry point and local LLM communication.
* LM Studio integration and Ollama client support through the provider factory.
* Agent loop, tool registry, structured message contracts, and read-only default tools.
* Agent integration has been tested with LM Studio; do not assume every workflow is validated with every provider.

### Dataset Intelligence and EDA
* Dataset structure, schema, data-type, quality, missing-value, duplicate, and readiness inspection.
* Descriptive statistics, distribution and normality analysis, visualization, and report generation.

### Tabular Intelligence
* Classification and regression preprocessing, feature analysis, model training/comparison, evaluation, and model-selection components.
* Phase 04 is recorded READY in its official checkpoint.

### Computer Vision Intelligence
* Image inspection, dataset profiling, image quality indicators, and exact-file duplicate detection.
* YOLO, COCO, and Pascal VOC detection annotation validation.
* Supported segmentation polygon and mask validation.
* Task-specific readiness, model registry/factory, and model recommendation.
* Training, inference, evaluation, and JSON reporting for classification, detection, and semantic segmentation.

Important boundaries: the production dataset profiler does not construct PyTorch DataLoaders; the current factory uses scratch initialization and rejects pretrained loading; the recommender does not download models or install dependencies. Synthetic E2E tests validate execution paths, not real-world accuracy.

See [Vision Documentation](docs/vision/README.md).

### NLP / Text Intelligence
* Text loading, profiling, rule-based cleaning, quarantine, and duplicate-aware train/valid split (fit on train only).
* TF-IDF + linear model baseline and an optional local transformer (no downloads).
* End-to-end pipeline with selectable competition metrics, model recommendation, and validated submission files: `python -m src.nlp.text_pipeline`.

Important boundaries: classification only; single validation split; synthetic tests validate execution paths, not real-world accuracy; not wired into the interactive orchestrator or agent tools.

See [NLP Documentation](docs/nlp/README.md).

### Audio Intelligence (Stage 7)
* Phase 7.1: audio dataset loader (folder or CSV manifest), file inspector (WAV/FLAC built-in, MP3/OGG with optional backend), and read-only profiler with duration, sample-rate, label-imbalance, exact-duplicate, and quarantine (copy-only) reports: `python -m src.audio.audio_profiler`.
* Phase 7.2: leakage-safe audio preprocessing (decode, mono, resample, silence trim, peak/RMS normalisation, fixed length or chunks), SHA-256-grouped stratified train/valid split with recorded seed, quarantine by copy, processed WAV output to a separate folder, JSONL audit log: `python -m src.audio.audio_preprocessor`.
* Phase 7.3: audio feature extraction with NumPy/SciPy only (STFT, mel filterbank, log-mel, MFCC + deltas, ZCR, spectral centroid/rolloff, RMS) summarised into a tabular feature matrix with recorded parameters, optional .npz cache, train-only scaler statistics, quarantine of failed files: `python -m src.audio.audio_features`.
* Phase 7.4: classical audio baseline on the Phase 7.3 features (majority-class reference, LogisticRegression, LinearSVC, RandomForest, optional LightGBM) with train-only scaling, per-file score averaging, validation accuracy/macro F1/weighted F1, per-class report and confusion matrix, test predictions without test labels, model comparison and a simple recommendation: `python -m src.audio.audio_baseline`.
* Phase 7.5: optional local neural audio model (small CNN trained from scratch on log-mel spectrograms of the Phase 7.3 rows; PyTorch lazy import, no downloads) with train-only normalisation, early stopping on a holdout from train, optional train-only augmentation, VRAM/RAM estimate, one model in memory at a time, the Phase 7.4 validation metrics, and a comparison with the Phase 7.4 baseline: `python -m src.audio.audio_neural`.
* Phase 7.6: end-to-end audio pipeline (raw audio, Phase 7.2 or 7.3 output -> features -> classical baselines + optional CNN -> model choice on validation -> refit on train + valid -> file-level test predictions) with competition metric names, evaluation outputs (per-class report, confusion matrix, misclassified files), and validated submission files (sample-submission order, id from file name/stem/path): `python -m src.audio.audio_pipeline`.

Stage 7 is READY (2026-12-10, full regression 1638 tests, skipped: 6). Important boundaries: classification only; single validation split; synthetic tests validate execution paths, not real-world accuracy; not wired into the interactive orchestrator or agent tools.

See [Audio Documentation](docs/audio/README.md).

### Video Intelligence (Stage 8)
* Phase 8.1: video dataset loader (folder or CSV manifest), file inspector (MP4/MOV, AVI, MKV/WebM metadata built-in; MPEG-TS/PS, WMV, FLV, OGV with optional ffprobe/OpenCV/PyAV), and read-only profiler with resolution, frame-rate, rotation, duration, frame-count, label-imbalance, exact-duplicate, frame-sampling-hint, and quarantine (copy-only) reports: `python -m src.video.video_profiler`.
* Phase 8.2: video frame extraction (optional PyAV/OpenCV/FFmpeg decoders, built-in reader for uncompressed/MJPEG AVI), time-based frame sampling with rotation and resize, black/frozen checks, and a leakage-safe .npz frame cache (quarantine by copy, SHA-256-grouped split, train-only frame count and channel statistics, audit log): `python -m src.video.video_preprocessor`.
* Phase 8.3: video clip features from the 8.2 frame cache (colour, histogram, texture and layout statistics per frame, frame-difference motion, scene cuts, temporal pooling, optional embeddings from a LOCAL torchvision backbone file), written in the Stage 7.3 features.csv layout with a train-only scaler and per-clip sequences: `python -m src.video.video_features`.
* Phase 8.4: classical video baseline on the 8.3 clip features (Stage 7.4 models reused: majority reference, logistic regression, linear SVC, random forest, optional LightGBM), feature-group selection and ablation, train-median imputation, confusion matrix and per-class report: `python -m src.video.video_baseline`.
* Phase 8.5: optional temporal video model (GRU or dilated 1-D CNN, PyTorch lazy, trained from scratch, no downloads) on the 8.3 per-frame sequences, train-only normalisation, early stopping on a train holdout, comparison with the 8.4 baseline: `python -m src.video.video_temporal`.
* Phase 8.6: end-to-end video pipeline (raw videos, Phase 8.2 or 8.3 output -> clip features -> classical baselines + optional temporal model -> model choice on validation -> refit on train + valid -> clip-level test predictions, fallback label for unusable test videos) with competition metric names, evaluation outputs (per-class report, confusion matrix, misclassified clips), and validated submission files (sample-submission order, id from file name/stem/path): `python -m src.video.video_pipeline`.

Stage 8 is READY (2026-12-10, full regression 1791 tests, skipped: 9). Important boundaries: video classification only; single validation split; decoding of compressed formats needs PyAV/OpenCV/FFmpeg; synthetic tests validate execution paths, not real-world accuracy; not wired into the interactive orchestrator or agent tools.

See [Video Documentation](docs/video/README.md).

### Stages 9 to 18
Multimodal intelligence, model discovery, recommendation and installation, shared training, prediction and submission, experiment management, knowledge management, cross-testing and the user interface are recorded in their own documentation and checkpoints; see the links under Documentation below and the Master Roadmap.

### Task Intelligence (Stage 19)
Reads a competition made of several related tables and its task description, and trains a model on all of them. Code does the data work; the local model only reads text.

* Data map (no model): finds the main table, lookup tables and child tables, key columns and relations (value containment, including two-hop joins such as couriers -> hubs and sentinel values such as `TANPA_PROMO`), and a join plan.
* Task understanding (local Qwen via LM Studio, text only): five small JSON questions (task type, target and id, metric and direction, prediction kind, rules and policies), validated against the data with one retry and a data fallback. The model never sees data rows and nothing leaves the machine.
* Rules: LLM, AutoML and generative AI are marked PROHIBITED only with a quote proven in the text; pretrained models and manual labeling are checked with keyword and fuzzy rules. Conditional wording becomes RESTRICTED.
* Context files: text/markdown are read directly; screenshot PDFs use optional OCR (rapidocr + pypdfium2). The recognised text is saved as `context.md` so it can be corrected and passed back with `--context`.
* Training: one feature row per main id (lookups merged, child tables aggregated per id), out-of-fold target encoding, LightGBM multiclass, class weights, per-class multipliers tuned for Macro F1. Training uses no language model.
* Inference: `predict` and the generated notebook rebuild the same features from the saved model and encoders without retraining. Notebook bundle: `model.txt`, `encoders.joblib`, `model_meta.json`, `inference.ipynb`, `requirements.txt`, `README.txt`.

Commands (`python -m src.task_intelligence ...`):

```powershell
.\.venv\Scripts\python.exe -m src.task_intelligence map --data <data folder>
.\.venv\Scripts\python.exe -m src.task_intelligence understand --data <data folder> --context <context.md or PDF> --out <out folder>
.\.venv\Scripts\python.exe -m src.task_intelligence train --out <out folder> --threads 6 --max-bin 127 [--refit]
.\.venv\Scripts\python.exe -m src.task_intelligence report --run <out folder>\runs\<run>
.\.venv\Scripts\python.exe -m src.task_intelligence predict --run <run folder> --data <data folder> --out submission.csv
.\.venv\Scripts\python.exe -m src.task_intelligence notebook --run <run folder> --out <bundle folder> --execute
```

Also available: `context`, `build`, `show`, `check-llm`, and in the assistant `/task map|context|understand|build|show|train|predict|notebook|check-llm`. `report` and `--feature-set core-2` arrive with Phase 19.6.

Fixes since the first install: 19.1 rules and OCR quality, 19.2 robust policy extraction, 19.3 OCR text cleanup, 19.4 training, prediction and notebook, 19.5 rule window search for wrapped lines and OCR scale 4, 19.6 per-class report and the optional core-2 feature set.

Result on ARKAVIDIA 11 Task 1 (full training data, 20 percent holdout, 317 features, 6 threads, 817 s): Macro F1 0.5788 (argmax 0.5768), accuracy 0.678, log loss 0.914. F1 per class: normal 0.797, tertunda_operasional 0.730, konfirmasi_alamat 0.686, retur_pengirim 0.494, klaim_hilang 0.475, rusak_perjalanan 0.447, gagal_antar_awal 0.422. On samples of 50k and 150k shipments the score was 0.51 and 0.53, so data volume matters most; sequence features and pair keys (core-2) and a three-model ensemble changed the score by less than the holdout noise (about 0.005).

Important boundaries: tabular multi-table classification is the tested path; the holdout score is not a leaderboard score; class multipliers are tuned on the same holdout, so the score is slightly optimistic; the 7B model can misread OCR text, so check `competition_spec.json` and `context.md` before training; not every stage 19 feature is wired into the agent tools (only read-only `task_data_map` and `task_spec_show`).

See [Task Intelligence Documentation](docs/task_intelligence/README.md).

## Technology Stack

Core: Python 3.12, LM Studio, optional Ollama, NumPy, Pandas, SciPy, Matplotlib, Seaborn, Scikit-learn, LightGBM, CatBoost.

Vision: Pillow, optional PyTorch/TorchVision CUDA profile.

Task Intelligence: LightGBM, joblib, optional rapidocr_onnxruntime + pypdfium2 (OCR) and nbclient + ipykernel (execute the notebook).

## Installation

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Optional Computer Vision CUDA 13.0 profile:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-vision-cu130.txt --index-url https://download.pytorch.org/whl/cu130
```

The CUDA profile pins the project-tested PyTorch/TorchVision versions. Other platforms, CUDA versions, or CPU-only environments may need a different PyTorch installation command.

Check dependencies:

```powershell
.\.venv\Scripts\python.exe -m pip check
```

## Local LLM Setup

1. Open LM Studio and load a compatible local model.
2. Start the local inference server.
3. Verify endpoint and model in `config/app.json`.
4. Start the application.

Ollama may be configured as an additional local provider. Verify a specific workflow before assuming full provider compatibility. Cloud fallback is not enabled automatically.

## Run the Application

```powershell
.\.venv\Scripts\python.exe -m src.main
```

## Run Tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Focused Vision suite:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_vision*.py" -v
```

Focused Task Intelligence suite:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_task_intelligence*.py" -v
```

A fresh full regression is required for final Phase 05 closeout. Historical test counts are not fresh test results.

## Project Structure

```text
AI-Competition-Assistant/
|-- config/                 |-- data/
|-- docs/                   |-- experiments/
|-- artifacts/              |-- logs/
|-- reports/                |-- tests/
|-- src/
|   |-- agent/ cleaning/ competition/ core/ dataset/ eda/
|   |-- evaluation/ features/ label_audit/ models/ notebook/
|   |-- optimization/ orchestrator/ router/ submission/
|   |-- task_intelligence/ technical_evaluation/ tracking/
|   |-- training/ vision/
|-- AGENTS.md
|-- README.md
|-- requirements.txt
|-- requirements-vision-cu130.txt
```

`src/task_intelligence/` holds the Stage 19 package: `schema.py` (data map, relations, join plan), `context.py` and `textclean.py` (context files, OCR), `interpret.py` (task and rules questions to the local model), `pipeline.py` (understand), `pipeline_core.py` (features, encoders, LightGBM; also embedded in the notebook), `modeling.py` (train and predict), `notebook.py` (inference bundle) and `cli.py`.

## Data Integrity and Safety

* Never overwrite original datasets or silently modify original labels.
* Keep audit records for label changes; quarantine uncertain samples.
* Never use test labels for training or label correction.
* Prevent duplicate/near-duplicate leakage where applicable.
* Record seeds, dataset versions, model versions, and configurations.
* Respect competition restrictions on pretrained models and external data.
* Do not use an LLM, AutoML or generative AI to produce predictions when a competition forbids it; Task Intelligence uses the language model only to read text.
* Do not commit credentials, private datasets, raw competition data, trained models or feature caches.

## Documentation

* [Documentation Index](docs/README.md)
* [Master Roadmap](docs/ROADMAP.md)
* [Vision Architecture and Workflow](docs/vision/README.md)
* [NLP Documentation (Stage 6)](docs/nlp/README.md)
* [Audio Documentation (Stage 7)](docs/audio/README.md)
* [Video Documentation (Stage 8)](docs/video/README.md)
* [Multimodal Documentation (Stage 9)](docs/multimodal/README.md)
* [Task Intelligence Documentation (Stage 19)](docs/task_intelligence/README.md)
* [Task 1 result summary](docs/task_intelligence/ARKAVIDIA11_TASK1_HASIL.md)
* [Agent Architecture](docs/agent/ARCHITECTURE.md)
* [Agent Security](docs/agent/SECURITY.md)

## Project Goal

Build a modular, local-first competition assistant that understands competition constraints, inspects datasets, recommends appropriate methods, supports reproducible experiments, evaluates models, and prepares valid predictions and submissions.
