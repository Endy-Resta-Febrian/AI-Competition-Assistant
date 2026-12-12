# AI Competition Assistant v3.0 â€” Master Roadmap

This document is the canonical index of the official 18 development stages. Detailed implementation evidence belongs in each phase checkpoint.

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

## Next Development Priority - Testing on Real Datasets

Stage 18 - User Interface was marked READY on
2026-12-13 after the Phase 18.6 installer's full regression passed
(2595 tests, skipped: 11).

All 18 official stages are READY. There is no Stage 19. The next work is
not a new stage: it is testing the assistant on the datasets and objectives
you really use (the 'sweep' of Stage 17, a guarded run, and the interface:
python -m src.ui serve) and fixing what that shows. The tests of Stages 17
and 18 use small synthetic data; a system that works on them can still fail
on a real competition dataset.

Stage 18 references:

* [User Interface Documentation](ui/README.md)
* [Phase 18 Checkpoint](checkpoints/phase-18-user-interface-2026-12-12.md)

Stage 17 references:

* [Cross-Testing Documentation](cross_testing/README.md)
* [Phase 17 Checkpoint](checkpoints/phase-17-cross-testing-2026-12-12.md)

Stage 16 references:

* [Knowledge Management Documentation](knowledge_management/README.md)
* [Phase 16 Checkpoint](checkpoints/phase-16-knowledge-management-2026-12-11.md)

Stage 15 references:

* [Experiment Management Documentation](experiment_management/README.md)
* [Phase 15 Checkpoint](checkpoints/phase-15-experiment-management-2026-12-11.md)
Stage 14 references:

* [Prediction & Submission Documentation](prediction_submission/README.md)
* [Phase 14 Checkpoint](checkpoints/phase-14-prediction-submission-2026-12-11.md)
Stage 13 references:

* [Shared Training Documentation](shared_training/README.md)
* [Phase 13 Checkpoint](checkpoints/phase-13-shared-training-2026-12-11.md)
Stage 12 references:

* [Model Installation Documentation](model_installation/README.md)
* [Phase 12 Checkpoint](checkpoints/phase-12-model-installation-2026-12-11.md)
Stage 11 references:

- [Model Recommendation Documentation](model_recommendation/README.md)
- [Phase 11 Checkpoint](checkpoints/phase-11-model-recommendation-2026-12-10.md)
Stage 10 references:

* [Model Discovery Documentation](model_discovery/README.md)
* [Phase 10 Checkpoint](checkpoints/phase-10-model-discovery-2026-12-10.md)
Stage 9 references:

- [Multimodal Documentation](multimodal/README.md)
- [Phase 9 Checkpoint](checkpoints/phase-9-multimodal-2026-12-10.md)
Stage 8 references:

- [Video Documentation](video/README.md)
- [Phase 8 Checkpoint](checkpoints/phase-8-video-2026-12-10.md)

Stage 7 references:

- [Audio Documentation](audio/README.md)
- [Phase 7 Checkpoint](checkpoints/phase-7-audio-2026-12-10.md)

Stage 6 references:

- [NLP Documentation](nlp/README.md)
- [Phase 6 Checkpoint](checkpoints/phase-6-nlp-2026-11-15.md)

Stage 5 references:

- [Vision Documentation](vision/README.md)
- [Phase 05 Checkpoint](../reports/checkpoints/PHASE_05_COMPUTER_VISION.md)

## Future Stage Notes

### Stage 9 â€” Multimodal Intelligence

Workflows that combine multiple data modalities.

### Stage 10 â€” Hugging Face Model Discovery

Discover relevant models from Hugging Face and other permitted sources. Discovery should consider task relevance, architecture, metadata, license, hardware requirements, model revision, and competition restrictions.

### Competition Compliance

Pretrained-model and external-data restrictions are cross-stage concerns. Future discovery, recommendation, installation, and training workflows must enforce these policies.

At minimum, policies should distinguish `ALLOWED`, `PROHIBITED`, `RESTRICTED`, and `UNKNOWN`. UNKNOWN must not be treated as permission. This policy is a planned cross-stage capability and must not be represented as implemented until verified.

## Governance

- Preserve official stage numbering.
- Do not create an official stage for supporting infrastructure without an explicit roadmap decision.
- Do not mark a stage READY based only on isolated tests.
- Preserve historical checkpoints and test evidence.