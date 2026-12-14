# Phase 19 Checkpoint - Multi-Table Task Intelligence

Date: 2026-12-13
Status: DRAFT (becomes final when the full regression passes on the project machine)

## Delivered

- `src/task_intelligence`: schema (data map, relations, join plan), builder
  (one row per id), context (text/PDF/OCR + fact extraction), interpret
  (five small JSON steps for a 7B model with validation, one retry and data
  fallback), pipeline (CompetitionSpec output), CLI.
- `src/agent/task_tools.py`: `task_data_map`, `task_spec_show` (read-only).
- Orchestrator: `/task` command using the main model client.
- Tests: `tests/test_task_intelligence_schema.py`,
  `tests/test_task_intelligence_understanding.py` (38 tests, synthetic data,
  fake model; no network, no LM Studio needed).

## Evidence

- Container run: the 38 new tests pass; agent/orchestrator/UI tests that could
  be imported in the container pass.
- ARKAVIDIA 11 Task 1 data map and builder results: see
  `docs/task_intelligence/README.md`.

## Not yet verified

- Full regression on the project machine.
- Answers of the real Qwen2.5-Coder 7B in LM Studio (`/task check-llm`,
  `/task understand ...`).
