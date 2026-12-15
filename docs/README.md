# AI Competition Assistant v3.0 - Documentation

This directory contains technical documentation, architecture references, development checkpoints, and implementation guides.

## Documentation Structure

| Location | Purpose |
|---|---|
| `ROADMAP.md` | Official roadmap (19 stages) |
| `agent/` | Agent Core architecture and security |
| `vision/` | Computer Vision architecture and implementation |
| `nlp/`, `audio/`, `video/`, `multimodal/` | Stage 6 to 9 documentation |
| `model_recommendation/`, `model_installation/` | Stage 11 and 12 documentation |
| `shared_training/`, `prediction_submission/` | Stage 13 and 14 documentation |
| `experiment_management/`, `knowledge_management/` | Stage 15 and 16 documentation |
| `cross_testing/`, `ui/` | Stage 17 and 18 documentation |
| `task_intelligence/` | Stage 19: multi-table data map, task understanding, training, inference notebook |
| `checkpoints/` | Historical implementation checkpoints |

See the root [README](../README.md) for installation and basic usage.

## Current Development Status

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
| 19 | Task Intelligence | IN PROGRESS (19.1 to 19.5 installed; 19.6 optional fix) |

Each stage is recorded READY only with its checkpoint and fresh regression evidence. Earlier notes in this file that listed Stage 6 as NEXT and Stages 7 to 18 as PENDING were out of date and have been replaced.

Stage 19 evidence so far: the Phase 19 install passed a full regression of 2633 tests, and the 19.4 and 19.5 fixes passed 2639 and 2650 tests on the maintainer's machine. On ARKAVIDIA 11 Task 1 a full training run reached Macro F1 0.5788 on an internal 20 percent holdout (not a leaderboard score). The next work is the Task 1 submission and notebook for the organizers, and Tasks 2 to 4 when their context arrives.

Reference points from earlier stages: Phase 04 is recorded READY in `reports/checkpoints/PHASE_04_TABULAR_INTELLIGENCE.md`. Phase 05 is READY as of 2026-11-15 (236 Vision-specific tests; full regression 1,203 tests, zero failures or errors). Stage 7 is READY (2026-12-10, full regression 1638 tests, skipped: 6) and Stage 8 is READY (2026-12-10, full regression 1791 tests, skipped: 9).

## Task Intelligence (Stage 19)

* [Task Intelligence Documentation](task_intelligence/README.md): data map, join plan, context and OCR, rules, training, prediction, inference notebook, per-class report
* [Task 1 result summary](task_intelligence/ARKAVIDIA11_TASK1_HASIL.md)
* [Phase 19 Checkpoint](checkpoints/phase-19-task-intelligence-2026-12-13.md)

Fix history: 19.1 rules and OCR, 19.2 robust rules, 19.3 OCR text cleanup, 19.4 train, predict and notebook, 19.5 rule window search, 19.6 per-class report and optional core-2 features.

## Computer Vision

* [Vision Architecture and Workflow](vision/README.md)
* [Phase 05 Checkpoint](../reports/checkpoints/PHASE_05_COMPUTER_VISION.md)

## Agent Core

* [Agent Architecture](agent/ARCHITECTURE.md)
* [Agent Security](agent/SECURITY.md)
* [Agent Core Checkpoint](checkpoints/agent-core-orchestration-2026-11-09.md)

Agent Core is supporting infrastructure across stages, not a standalone official roadmap stage.

## Historical Checkpoints

* [Phase 03 - Dataset Intelligence](checkpoints/phase-3-dataset-intelligence-2026-11-10.md)
* [Phase 04 - Tabular Intelligence](../reports/checkpoints/PHASE_04_TABULAR_INTELLIGENCE.md)
* [Phase 05 - Computer Vision](../reports/checkpoints/PHASE_05_COMPUTER_VISION.md)
* [Phase 06 - NLP](checkpoints/phase-6-nlp-2026-11-15.md)
* [Phase 07 - Audio](checkpoints/phase-7-audio-2026-12-10.md)
* [Phase 08 - Video](checkpoints/phase-8-video-2026-12-10.md)
* [Phase 09 - Multimodal](checkpoints/phase-9-multimodal-2026-12-10.md)
* [Phase 19 - Task Intelligence](checkpoints/phase-19-task-intelligence-2026-12-13.md)

Historical checkpoints preserve the state and evidence recorded at their dates; they are not necessarily the current state of every module.

## Documentation Principles

* Documentation must match actual implementation.
* Distinguish implemented features from planned work.
* Distinguish synthetic tests from real-data performance.
* Record test scope, limitations, dependency versions, and runtime requirements.
* Preserve historical checkpoints and backups.
* Keep local-first and dataset-integrity principles.
