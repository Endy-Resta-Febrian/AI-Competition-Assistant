# AI Competition Assistant v3.0

A modular, local-first AI assistant for machine learning and data science competitions. The project supports competition workflows from rule and metric understanding through dataset inspection, analysis, model development, evaluation, and prediction/submission preparation.

## Core Principles

- Local-first AI inference. LM Studio is the current default provider; Ollama is supported when configured.
- No automatic cloud AI or paid API fallback.
- Competition rules and restrictions must be respected.
- Original datasets and labels must remain unchanged. Label corrections require explicit audit records.
- Validation and test data must remain separated; experiments should be reproducible.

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
| 18 | Future development | PENDING |

See [Master Roadmap](docs/ROADMAP.md). Phase status is governed by the corresponding checkpoint and fresh regression evidence.

## Implemented Capabilities

### Application and Agent Infrastructure
- Terminal application entry point and local LLM communication.
- LM Studio integration and Ollama client support through the provider factory.
- Agent loop, tool registry, structured message contracts, and read-only default tools.
- Agent integration has been tested with LM Studio; do not assume every workflow is validated with every provider.

### Dataset Intelligence and EDA
- Dataset structure, schema, data-type, quality, missing-value, duplicate, and readiness inspection.
- Descriptive statistics, distribution and normality analysis, visualization, and report generation.

### Tabular Intelligence
- Classification and regression preprocessing, feature analysis, model training/comparison, evaluation, and model-selection components.
- Phase 04 is recorded READY in its official checkpoint.

### Computer Vision Intelligence
- Image inspection, dataset profiling, image quality indicators, and exact-file duplicate detection.
- YOLO, COCO, and Pascal VOC detection annotation validation.
- Supported segmentation polygon and mask validation.
- Task-specific readiness, model registry/factory, and model recommendation.
- Training, inference, evaluation, and JSON reporting for classification, detection, and semantic segmentation.

Important boundaries: the production dataset profiler does not construct PyTorch DataLoaders; the current factory uses scratch initialization and rejects pretrained loading; the recommender does not download models or install dependencies. Synthetic E2E tests validate execution paths, not real-world accuracy.

See [Vision Documentation](docs/vision/README.md).

### NLP / Text Intelligence
- Text loading, profiling, rule-based cleaning, quarantine, and duplicate-aware train/valid split (fit on train only).
- TF-IDF + linear model baseline and an optional local transformer (no downloads).
- End-to-end pipeline with selectable competition metrics, model recommendation, and validated submission files: `python -m src.nlp.text_pipeline`.

Important boundaries: classification only; single validation split; synthetic tests validate execution paths, not real-world accuracy; not wired into the interactive orchestrator or agent tools.

See [NLP Documentation](docs/nlp/README.md).

### Audio Intelligence (Stage 7)
- Phase 7.1: audio dataset loader (folder or CSV manifest), file inspector (WAV/FLAC built-in, MP3/OGG with optional backend), and read-only profiler with duration, sample-rate, label-imbalance, exact-duplicate, and quarantine (copy-only) reports: `python -m src.audio.audio_profiler`.
- Phase 7.2: leakage-safe audio preprocessing (decode, mono, resample, silence trim, peak/RMS normalisation, fixed length or chunks), SHA-256-grouped stratified train/valid split with recorded seed, quarantine by copy, processed WAV output to a separate folder, JSONL audit log: `python -m src.audio.audio_preprocessor`.
- Phase 7.3: audio feature extraction with NumPy/SciPy only (STFT, mel filterbank, log-mel, MFCC + deltas, ZCR, spectral centroid/rolloff, RMS) summarised into a tabular feature matrix with recorded parameters, optional .npz cache, train-only scaler statistics, quarantine of failed files: `python -m src.audio.audio_features`.
- Phase 7.4: classical audio baseline on the Phase 7.3 features (majority-class reference, LogisticRegression, LinearSVC, RandomForest, optional LightGBM) with train-only scaling, per-file score averaging, validation accuracy/macro F1/weighted F1, per-class report and confusion matrix, test predictions without test labels, model comparison and a simple recommendation: `python -m src.audio.audio_baseline`.
- Phase 7.5: optional local neural audio model (small CNN trained from scratch on log-mel spectrograms of the Phase 7.3 rows; PyTorch lazy import, no downloads) with train-only normalisation, early stopping on a holdout from train, optional train-only augmentation, VRAM/RAM estimate, one model in memory at a time, the Phase 7.4 validation metrics, and a comparison with the Phase 7.4 baseline: `python -m src.audio.audio_neural`.
- Phase 7.6: end-to-end audio pipeline (raw audio, Phase 7.2 or 7.3 output -> features -> classical baselines + optional CNN -> model choice on validation -> refit on train + valid -> file-level test predictions) with competition metric names, evaluation outputs (per-class report, confusion matrix, misclassified files), and validated submission files (sample-submission order, id from file name/stem/path): `python -m src.audio.audio_pipeline`.

Stage 7 is READY (2026-12-10, full regression 1638 tests, skipped: 6). Important boundaries: classification only; single validation split; synthetic tests validate execution paths, not real-world accuracy; not wired into the interactive orchestrator or agent tools.

See [Audio Documentation](docs/audio/README.md).

### Video Intelligence (Stage 8)
- Phase 8.1: video dataset loader (folder or CSV manifest), file inspector (MP4/MOV, AVI, MKV/WebM metadata built-in; MPEG-TS/PS, WMV, FLV, OGV with optional ffprobe/OpenCV/PyAV), and read-only profiler with resolution, frame-rate, rotation, duration, frame-count, label-imbalance, exact-duplicate, frame-sampling-hint, and quarantine (copy-only) reports: `python -m src.video.video_profiler`.
- Phase 8.2: video frame extraction (optional PyAV/OpenCV/FFmpeg decoders, built-in reader for uncompressed/MJPEG AVI), time-based frame sampling with rotation and resize, black/frozen checks, and a leakage-safe .npz frame cache (quarantine by copy, SHA-256-grouped split, train-only frame count and channel statistics, audit log): `python -m src.video.video_preprocessor`.
- Phase 8.3: video clip features from the 8.2 frame cache (colour, histogram, texture and layout statistics per frame, frame-difference motion, scene cuts, temporal pooling, optional embeddings from a LOCAL torchvision backbone file), written in the Stage 7.3 features.csv layout with a train-only scaler and per-clip sequences: `python -m src.video.video_features`.
- Phase 8.4: classical video baseline on the 8.3 clip features (Stage 7.4 models reused: majority reference, logistic regression, linear SVC, random forest, optional LightGBM), feature-group selection and ablation, train-median imputation, confusion matrix and per-class report: `python -m src.video.video_baseline`.
- Phase 8.5: optional temporal video model (GRU or dilated 1-D CNN, PyTorch lazy, trained from scratch, no downloads) on the 8.3 per-frame sequences, train-only normalisation, early stopping on a train holdout, comparison with the 8.4 baseline: `python -m src.video.video_temporal`.
- Phase 8.6: end-to-end video pipeline (raw videos, Phase 8.2 or 8.3 output -> clip features -> classical baselines + optional temporal model -> model choice on validation -> refit on train + valid -> clip-level test predictions, fallback label for unusable test videos) with competition metric names, evaluation outputs (per-class report, confusion matrix, misclassified clips), and validated submission files (sample-submission order, id from file name/stem/path): `python -m src.video.video_pipeline`.

Stage 8 is READY (2026-12-10, full regression 1791 tests, skipped: 9). Important boundaries: video classification only; single validation split; decoding of compressed formats needs PyAV/OpenCV/FFmpeg; synthetic tests validate execution paths, not real-world accuracy; not wired into the interactive orchestrator or agent tools.

See [Video Documentation](docs/video/README.md).

## Technology Stack

Core: Python 3.12, LM Studio, optional Ollama, NumPy, Pandas, SciPy, Matplotlib, Seaborn, Scikit-learn, LightGBM, CatBoost.

Vision: Pillow, optional PyTorch/TorchVision CUDA profile.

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
|   |-- technical_evaluation/ tracking/ training/ vision/
|-- AGENTS.md
|-- README.md
|-- requirements.txt
|-- requirements-vision-cu130.txt
```

## Data Integrity and Safety

- Never overwrite original datasets or silently modify original labels.
- Keep audit records for label changes; quarantine uncertain samples.
- Never use test labels for training or label correction.
- Prevent duplicate/near-duplicate leakage where applicable.
- Record seeds, dataset versions, model versions, and configurations.
- Respect competition restrictions on pretrained models and external data.
- Do not commit credentials or private datasets.

## Documentation

- [Documentation Index](docs/README.md)
- [Master Roadmap](docs/ROADMAP.md)
- [Vision Architecture and Workflow](docs/vision/README.md)
- [Audio Documentation (Stage 7)](docs/audio/README.md)
- [Video Documentation (Stage 8)](docs/video/README.md)
- [Agent Architecture](docs/agent/ARCHITECTURE.md)
- [Agent Security](docs/agent/SECURITY.md)

## Project Goal

Build a modular, local-first competition assistant that understands competition constraints, inspects datasets, recommends appropriate methods, supports reproducible experiments, evaluates models, and prepares valid predictions and submissions.
