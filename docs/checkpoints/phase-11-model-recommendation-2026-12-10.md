# Phase 11 Checkpoint - Model Intelligence & Recommendation

Stage 11 status: IN PROGRESS (NOT READY). ROADMAP.md and README.md are
unchanged by the Phase 11.x installers. Stage 11 can only be marked READY
by a separate mark script after the last Stage 11 phase passes a full
regression on the project machine.

Prerequisite: Stage 10 Phase 10.6 installed (src/model_discovery with
discovery_report.py). Stage 10 READY is needed before Stage 11 can be
marked READY, not before Phase 11.1 is installed.

## Phase 11.1 - Recommendation Core

Status: DRAFT.

Delivered:

- `src/model_recommendation/__init__.py`, `__main__.py`, `cli.py`,
  `recommender.py` (new package, standard library only)
- `tests/test_model_recommendation_core.py` (18 tests)
- `docs/model_recommendation/README.md`

What it does:

- Reads a Phase 10.6 `model_discovery_report.json` (file or folder);
  refuses anything else.
- Re-derives each model's overall status from its competition status
  and hardware verdicts; a report that claims more than its checks
  support is downgraded with a warning.
- Recommends only ALLOWED / RESTRICTED models under a policy marked
  `verified_by_user` (RESTRICTED also needs a verified policy, stricter
  than Phase 10.6). UNKNOWN is never permission: not-cleared models
  appear only as PROVISIONAL when nothing is cleared.
- Scores eligible models with transparent weighted components and
  objective presets (balanced, accuracy, speed, low_risk); suggests a
  lighter mode when the target mode does not fit.
- Writes `model_recommendation.json` and `model_recommendation.md`
  into a new or empty folder; CLI `python -m src.model_recommendation`.

Verification in the delivery sandbox (Linux, Python 3.13, Stage 10
code rebuilt from the Phase 10.2-10.6 installers):

- `tests.test_model_recommendation_core`: 18 tests OK
- Stage 10 model discovery unit tests (card, client, ranking, license,
  policy, hardware, report): 133 tests OK

Still required on the project machine: the installer's targeted tests
and the full regression.

## Phase 11.2 - Knowledge Base and Non-Pretrained Baselines

Status: DRAFT. Needs Phase 11.1 installed.

Delivered:

- new `src/model_recommendation/knowledge_base.py` (architecture family
  profiles for every Stage 10 family, family matching, non-pretrained
  baselines per modality and task)
- changed `src/model_recommendation/recommender.py` (family annotation
  and data-size cautions, `pretrained_status`, `baselines`,
  `BASELINE_ONLY` status, result phase 11.2, reader accepts 11.1 and
  11.2), `cli.py` (`families`, `baselines`, `--baselines`),
  `__init__.py` (exports)
- changed `tests/test_model_recommendation_core.py` (only the expected
  result phase: 11.1 -> 11.2)
- new `tests/test_model_recommendation_knowledge.py` (9 tests)

Verification in the delivery sandbox (Linux, Python 3.12 and 3.13,
Stage 10 code rebuilt from the Phase 10.2-10.6 installers):

- `tests.test_model_recommendation_core` + `tests.test_model_recommendation_knowledge`: 27 tests OK
- Stage 10 model discovery unit tests: 133 tests OK

Still required on the project machine: the installer's targeted tests
and the full regression.

## Phase 11.3 - Training Strategy per Model

Status: DRAFT. Needs Phase 11.2 installed.

Delivered:

- new `src/model_recommendation/training_strategy.py` (training plan
  per model, time estimate, baseline hints)
- changed `recommender.py` (training plans, tflops settings, result
  phase 11.3), `cli.py` (`--no-training-plan`, `--gpu-tflops`,
  `--cpu-tflops`, baseline hints), `__init__.py` (exports)
- changed `tests/test_model_recommendation_core.py` and
  `tests/test_model_recommendation_knowledge.py` (expected phase now
  read from `RESULT_PHASE`)
- new `tests/test_model_recommendation_training.py` (8 tests)

Verification in the delivery sandbox (Linux, Python 3.12 and 3.13,
Stage 10 code rebuilt from the Phase 10.2-10.6 installers, Phase 11.1
and 11.2 installs simulated):

- model recommendation tests (core, knowledge, training): 35 tests OK
- Stage 10 model discovery unit tests: 133 tests OK

Still required on the project machine: the installer's targeted tests
and the full regression.

## Phase 11.4 - Local Evidence and Diverse Shortlist

Status: DRAFT. Needs Phase 11.3 installed.

Delivered:

- new `src/model_recommendation/evidence.py` (run-folder scan, evidence
  file reader, per-family evidence summary, diverse shortlist)
- changed `recommender.py` (optional `evidence` component,
  `weights_used`, `evidence` and `portfolio` in the result, result
  phase 11.4), `cli.py` (`evidence` subcommand; `--evidence-root`,
  `--evidence-file`, `--evidence-metric`, `--evidence-dataset`,
  `--allow-test-split`, `--evidence-weight`, `--portfolio`,
  `--time-budget-hours`), `__init__.py` (exports)
- changed `tests/test_model_recommendation_training.py` (expected
  result phase read from `RESULT_PHASE`)
- new `tests/test_model_recommendation_evidence.py` (7 tests)

The run-folder reader was checked against the real Stage 5 run
`artifacts/vision/datascape_classification/mobilenet_v3_small_baseline_20261115_112532`
(model mobilenet_v3_small, scratch, validation macro_f1 0.377).

Verification in the delivery sandbox (Linux, Python 3.12 and 3.13,
Stage 10 code rebuilt from the Phase 10.2-10.6 installers, Phase
11.1-11.3 installs simulated):

- model recommendation tests (core, knowledge, training, evidence): 42 tests OK
- Stage 10 model discovery unit tests: 133 tests OK

Still required on the project machine: the installer's targeted tests
and the full regression.

## Phase 11.5 - Decision Record and Stage 12 Hand-off

Status: DRAFT. Needs Phase 11.4 installed.

Delivered:

- new `src/model_recommendation/decision.py` (decision-time re-checks,
  decision record, Stage 12 install manifest, audit log, verification)
- changed `cli.py` (`decide`, `verify` subcommands) and `__init__.py`
  (exports); `recommender.py` and the other modules are unchanged
- new `tests/test_model_recommendation_decision.py` (5 tests)

Verification in the delivery sandbox (Linux, Python 3.12 and 3.13,
Stage 10 code rebuilt from the Phase 10.2-10.6 installers, Phase
11.1-11.4 installs simulated):

- model recommendation tests (core, knowledge, training, evidence,
  decision): 47 tests OK
- Stage 10 model discovery unit tests: 133 tests OK

Still required on the project machine: the installer's targeted tests
and the full regression.

## Phase 11.5.1 - Windows Newline Fix

Status: DRAFT (fix for Phase 11.5).

Problem found on the project machine (Windows): `verify_decision`
reported "install_manifest.json was changed after the decision" for a
fresh decision, and 3 tests in `tests.test_model_recommendation_decision`
failed. Cause: `Path.write_text` writes CRLF on Windows, while the
SHA-256 of the manifest was computed from the LF text.

Fix in `src/model_recommendation/decision.py`: the decision files and
the audit log are written as UTF-8 bytes with LF line endings on every
OS, the manifest hash is taken from the exact bytes written (and
re-checked right after writing), and the decision / manifest are read
back as bytes. A manifest re-saved later with CRLF (for example by an
editor) is still reported as changed, on purpose.

New test `test_windows_newlines_do_not_break_hashes` simulates a
Windows text-mode write (LF -> CRLF); it fails on the Phase 11.5 code
and passes with the fix.

## Phase 11.6 - One-Stop Run, Agent Tools and Orchestrator

Status: DRAFT. Needs Phase 11.5 and the 11.5.1 fix installed, and the
Phase 10.6 agent / orchestrator patches.

Delivered:

- new `src/model_recommendation/pipeline.py` (`run_pipeline`: Stage 10
  report or an existing one, Stage 11 recommendation, and
  `stage11_summary.md` with the exact `decide` command)
- changed `cli.py` (`report` subcommand; unknown options go to Stage
  10; `--target-mode`; recommend options shared) and `__init__.py`
  (exports); the other modules are unchanged
- new `src/agent/model_recommendation_tools.py` (4 read-only tools)
- patched `src/agent/tools.py` (`include_model_recommendation`) and
  `src/orchestrator/app.py` (`/model-recommend`, help line, agent
  registry); BOM and line endings are kept
- new `tests/test_model_recommendation_pipeline.py` (4 tests) and
  `tests/test_model_recommendation_integration.py` (5 tests)

Verification in the delivery sandbox (Linux; Stage 10 code rebuilt from
the Phase 10.2-10.6 installers, Phase 11.1-11.5.1 installs simulated):

- model recommendation tests (core, knowledge, training, evidence,
  decision, pipeline, integration): 57 tests OK
- Stage 10 model discovery tests including the agent / orchestrator
  integration test, and the agent / orchestrator regression tests: OK

Still required on the project machine: the installer's targeted tests
and the full regression. Then run `mark_stage11_ready` (separate paste
script) with the numbers of that full regression.

## Current Decision - Stage 11

Stage 11 - Model Intelligence & Recommendation is READY as of 2026-12-11.

Evidence: Phase 11.1-11.6 capabilities above (including the 11.5.1
Windows newline fix), and the full regression run on the project
machine: 2082 tests, `OK (skipped=9)` (skipped: 9).

READY covers the scope listed above (offline recommendation from a
Phase 10.6 report with transparent scores, knowledge base and
non-pretrained baselines, training-plan rules of thumb, local evidence
and a diverse shortlist, the decision record with the Stage 12 install
manifest, the one-stop report, read-only agent tools and the
/model-recommend command). UNKNOWN is never permission, PROVISIONAL
picks must not be used, the time estimates are orders of magnitude,
nothing is downloaded or trained in Stage 11, and the known limitations
of each phase still apply.
