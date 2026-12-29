# AI Competition Assistant v3.0 — Master Roadmap

This document is the canonical index of the official 18 development stages. Detailed implementation evidence belongs in each phase checkpoint. All 18 stages have been READY since 2026-12-13; work after them is listed under [Work after the 18 stages](#work-after-the-18-stages).

## Official Roadmap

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

## Status Definitions

- `READY`: a phase has an official completion checkpoint.
- `IN PROGRESS`: implementation, integration, or closeout remains.
- `NEXT`: the next official stage after the current READY stage; implementation has not started.
- `PENDING`: the stage has not started as an official development priority.

A feature-level PASS does not automatically make its entire phase READY.

## Evidence per Stage

Tests passed in the full regression on the project machine when each stage was closed. Skipped tests are recorded in the checkpoints.

| Stage | Tests passed | Documentation | Evidence |
|---|---:|---|---|
| Stage 5 | 1,203 | [vision](vision/README.md) | [Checkpoint](../reports/checkpoints/PHASE_05_COMPUTER_VISION.md) |
| Stage 6 | 1,431 | [nlp](nlp/README.md) | [Checkpoint](checkpoints/phase-6-nlp-2026-11-15.md) |
| Stage 7 | 1,638 | [audio](audio/README.md) | [Checkpoint](checkpoints/phase-7-audio-2026-12-10.md) |
| Stage 8 | 1,791 | [video](video/README.md) | [Checkpoint](checkpoints/phase-8-video-2026-12-10.md) |
| Stage 9 | 1,887 | [multimodal](multimodal/README.md) | [Checkpoint](checkpoints/phase-9-multimodal-2026-12-10.md) |
| Stage 10 | 2,025 | [model_discovery](model_discovery/README.md) | [Checkpoint](checkpoints/phase-10-model-discovery-2026-12-10.md) |
| Stage 11 | 2,082 | [model_recommendation](model_recommendation/README.md) | [Checkpoint](checkpoints/phase-11-model-recommendation-2026-12-10.md) |
| Stage 12 | 2,125 | [model_installation](model_installation/README.md) | [Checkpoint](checkpoints/phase-12-model-installation-2026-12-11.md) |
| Stage 13 | 2,191 | [shared_training](shared_training/README.md) | [Checkpoint](checkpoints/phase-13-shared-training-2026-12-11.md) |
| Stage 14 | 2,286 | [prediction_submission](prediction_submission/README.md) | [Checkpoint](checkpoints/phase-14-prediction-submission-2026-12-11.md) |
| Stage 15 | 2,363 | [experiment_management](experiment_management/README.md) | [Checkpoint](checkpoints/phase-15-experiment-management-2026-12-11.md) |
| Stage 16 | 2,442 | [knowledge_management](knowledge_management/README.md) | [Checkpoint](checkpoints/phase-16-knowledge-management-2026-12-11.md) |
| Stage 17 | 2,519 | [cross_testing](cross_testing/README.md) | [Checkpoint](checkpoints/phase-17-cross-testing-2026-12-12.md) |
| Stage 18 | 2,595 | [ui](ui/README.md) | [Checkpoint](checkpoints/phase-18-user-interface-2026-12-12.md) |

Earlier evidence: [Stage 3 checkpoint](checkpoints/phase-3-dataset-intelligence-2026-11-10.md) and [Stage 4 checkpoint](../reports/checkpoints/PHASE_04_TABULAR_INTELLIGENCE.md). Stages 1 and 2 have no separate checkpoint file in this repository.

## Work after the 18 stages

These phases extend the finished stages. They are not official stages, so they do not appear in the table above.

| Work | What it added | State on 2026-12-27 |
|---|---|---|
| Phase 19 | [Task intelligence](task_intelligence/README.md) for multi-table competitions: relations, features, LightGBM, blending, inference notebook | Installed and used on one real competition task |
| Model switching | [Automatic choice of the local model](model_switching.md) per request, with vision and [reasoning](reason_command.md) profiles | Installed; 2,738 tests passed on 2026-12-18 |
| Phase 18.7 to 18.38 | [Chat page](ui/CHAT.md) with slash commands, file context, image labels and notebooks | Installed; 189 chat and UI tests passed on 2026-12-23 |
| Phase 20 | [Obsidian and Graphify integration](integrations/README.md) | Installed; 16 tests passed and both vaults written |
| Tests on GitHub (PR 6) | The full suite on Linux for every pull request, later also the run log, `/code` and terminal tests on Windows | 3,237 tests passed, 12 skipped on 2026-12-27 |
| Images (PR 7, 10 to 12, 14, 17, 18, 20) | Baseline that is compared with the largest class, [K-fold fine-tuning and blending](vision/README.md), picture pairs without labels, panoptic segmentation | Merged; no leaderboard score recorded here |
| Pretrained features (PR 13, 15) | [Frozen Hugging Face models](pretrained/README.md) for images and video, with fixed versions and offline use | Merged |
| Text (PR 16, 19) | [K-fold text classification](nlp/README.md) with IndoBERT, NusaBERT and TF-IDF; a few-shot cipher model | Merged |
| Competitions (PR 8, 9, 21, 22, 24) | [Exam cheating detection](exam_cheating/README.md) pipeline, multiclass targets in the [general workflow](competition/README.md), claim audit notebook | Merged |
| Run log (PR 26) | [Automatic table of runs and one error report](run_log/README.md) | Merged; tested on Windows |
| Terminal view (PR 28) | [Full-screen terminal](ui/TERMINAL.md) with a live graph | Merged; tested on Windows |
| `/code` (PR 27, 29, 30) | [Scripts written on the tested modules](code_command.md): repair loop, tuning and blending, validation by time, date and text columns, continuing earlier scripts | Merged; used with OmniCoder on three Kaggle practice competitions ([scores](real_data_tests/SIMULASI.md)) |

## Next Development Priority

The next work is testing on real competition data and fixing what it shows. The tests of Stages 17 and 18 use small synthetic data, so a system that passes them can still fail on a real dataset.

1. Record leaderboard scores for claim audits, damage images, exam cheating, disaster images, cipher machines and panoptic segmentation. Add them to the [simulation log](real_data_tests/SIMULASI.md).
2. Record a full-data `cv` score for shipment status prediction. Only a 40,000-row sample has been measured. See the [shipment status results](task_intelligence/STATUS_PENGIRIMAN_HASIL.md).
3. Try the assistant on more real tasks and data types, and enter the scores in the [run log](run_log/README.md). See [real data tests](real_data_tests/README.md).
4. Use the per-subject video split (`--group-from-folder` or `--group-column`) on real video data. See [Video](video/README.md).
5. Run the full regression on the project machine (Windows). GitHub runs the full suite on Linux only, and the last recorded full run on Windows is from 2026-12-18.

Finished from the earlier list: continuous integration (PR 6), and `/code` with OmniCoder on real competition tables.

## Competition Compliance

Restrictions on pretrained models and external data apply across stages. Policies distinguish `ALLOWED`, `PROHIBITED`, `RESTRICTED` and `UNKNOWN`, and UNKNOWN is never treated as permission.

The policy check was added in Phase 10.4 and is used by [model discovery](model_discovery/README.md), [recommendation](model_recommendation/README.md) and [installation](model_installation/README.md). [Shared training](shared_training/README.md) and [submission](prediction_submission/README.md) check the recorded decision for pretrained models. It does not replace reading the official rules, and enforcement in other workflows must not be claimed until verified.

## Governance

- Preserve official stage numbering.
- Do not create an official stage for supporting infrastructure without an explicit roadmap decision.
- Do not mark a stage READY based only on isolated tests.
- Preserve historical checkpoints and test evidence.