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
| 8 | Video Intelligence | IN PROGRESS |
| 9 | Multimodal Intelligence | PENDING |
| 10 | Hugging Face Model Discovery | PENDING |
| 11 | Model Intelligence & Recommendation | PENDING |
| 12 | Model Installation & Local Runtime | PENDING |
| 13 | Shared Training & Evaluation | PENDING |
| 14 | Prediction & Submission | PENDING |
| 15 | Notebook & Experiment Management | PENDING |
| 16 | Obsidian + Graphify Knowledge Management | PENDING |
| 17 | Cross-Dataset & Cross-Modality Testing | PENDING |
| 18 | User Interface | PENDING |

## Status Definitions

- `READY`: a phase has an official completion checkpoint.
- `IN PROGRESS`: implementation, integration, or closeout remains.
- `NEXT`: the next official stage after the current READY stage; implementation has not started.
- `PENDING`: the stage has not started as an official development priority.

A feature-level PASS does not automatically make its entire phase READY.

## Next Development Priority - Stage 8

Stage 8 - Video Intelligence is IN PROGRESS. Phase 8.1 (video dataset
loader, file inspector, and profiler), Phase 8.2 (frame extraction
and preprocessing), and Phase 8.3 (clip features) are complete; Phase
8.3 was completed on 2026-12-10
with a passing full regression (1749 tests, skipped: 9).
Stage 8 is NOT READY.

Next: Phase 8.4 classical baseline on the clip features, then 8.5
optional temporal model, 8.6 end-to-end pipeline and submission.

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