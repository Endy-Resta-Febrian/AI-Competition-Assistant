# AI Competition Assistant v3.0 â€” Documentation

This directory contains technical documentation, architecture references, development checkpoints, and implementation guides.

## Documentation Structure

| Location | Purpose |
|---|---|
| `ROADMAP.md` | Official 18-stage roadmap |
| `agent/` | Agent Core architecture and security |
| `vision/` | Computer Vision architecture and implementation |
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
| 6 | NLP / Text Intelligence | NEXT |
| 7-18 | Future development | PENDING |

Phase 04 is recorded READY in `reports/checkpoints/PHASE_04_TABULAR_INTELLIGENCE.md`. Phase 05 is READY as of 2026-11-15. Evidence: 236 Vision-specific tests passed and the full project regression passed 1,203 tests with zero failures or errors. The next priority is Stage 6 - NLP / Text Intelligence.

## Computer Vision

- [Vision Architecture and Workflow](vision/README.md)
- [Phase 05 Checkpoint](../reports/checkpoints/PHASE_05_COMPUTER_VISION.md)

## Agent Core

- [Agent Architecture](agent/ARCHITECTURE.md)
- [Agent Security](agent/SECURITY.md)
- [Agent Core Checkpoint](checkpoints/agent-core-orchestration-2026-11-09.md)

Agent Core is supporting infrastructure across stages, not a standalone official roadmap stage.

## Historical Checkpoints

- [Phase 03 â€” Dataset Intelligence](checkpoints/phase-3-dataset-intelligence-2026-11-10.md)
- [Phase 04 â€” Tabular Intelligence](../reports/checkpoints/PHASE_04_TABULAR_INTELLIGENCE.md)
- [Phase 05 â€” Computer Vision](../reports/checkpoints/PHASE_05_COMPUTER_VISION.md)

Historical checkpoints preserve the state and evidence recorded at their dates; they are not necessarily the current state of every module.

## Documentation Principles

- Documentation must match actual implementation.
- Distinguish implemented features from planned work.
- Distinguish synthetic tests from real-data performance.
- Record test scope, limitations, dependency versions, and runtime requirements.
- Preserve historical checkpoints and backups.
- Keep local-first and dataset-integrity principles.
