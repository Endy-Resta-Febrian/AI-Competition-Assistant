# Phase 13 Checkpoint - Shared Training & Evaluation

Stage 13 status: IN PROGRESS (NOT READY). ROADMAP.md and README.md are
unchanged by the Phase 13.x installers. Stage 13 can only be marked READY
by a separate mark script after the last Stage 13 phase passes a full
regression on the project machine.

Design decision: shared layer with adapters over the existing modality
pipelines (no new generic trainer; Stages 4-9 are not rewritten).

Prerequisite: Stage 12 Phase 12.6 installed. Stage 12 READY
(`mark_stage12_ready`) is needed before Stage 13 can be marked READY, not
before Phase 13.1 is installed.

## Phase 13.1 - Run Contract

Status: DRAFT. Needs Phase 12.6 installed.

Delivered:

- new package `src/shared_training` (`contract.py`, `cli.py`,
  `__main__.py`, `__init__.py`): run spec, validation, run folder,
  status moves, folder check, spec from a Stage 11 decision
- new `tests/test_shared_training_contract.py` (6 tests)
- new docs `docs/shared_training/README.md`
- no existing file is changed

Decisions:

- a run is tied to the exact data: `manifest_sha256` is required
- pretrained weights need the Stage 11 decision folder that cleared that
  model (UNKNOWN is never permission)
- the test split needs an explicit acknowledgement and is for the final
  result only
- run metadata uses the key names that Stage 11 already reads, so
  finished runs become evidence without conversion

Still required on the project machine: the installer's targeted tests
and the full regression.

## Phase 13.2 - Deterministic Splits and Leakage Guard

Status: DRAFT. Needs Phase 13.1 installed.

Delivered:

- new `src/shared_training/splits.py`: `make_split` (random, stratified,
  group, time, manifest), `check_leakage`, `write_split`
- CLI `split` and `leakage` (exit code 2 on a leak)
- new `tests/test_shared_training_splits.py` (11 tests)

Phase status of Stage 13: 13.1 DRAFT, 13.2 DRAFT, 13.3 to 13.6 PLANNED.

Decisions:

- a split depends only on manifest, policy and seed (SHA-256 order), not
  on the order of the rows
- a split that leaks is never written
- an existing split column is never overwritten silently
- the test split is not touched by any check beyond leakage

Still required on the project machine: the installer's targeted tests
and the full regression.

## Phase 13.3 - Shared Evaluation and Prediction Files

Status: DRAFT. Needs Phase 13.2 installed.

Delivered:

- new `src/shared_training/evaluation.py`: prediction file format
  `aica-predictions/1`, summary format `aica-eval-summary/1`,
  `compute_metrics`, `evaluate_predictions`, `evaluate_run`,
  `write_predictions`
- CLI `evaluate` (standalone, or `--run` to write into a run folder)
- new `tests/test_shared_training_evaluation.py` (14 tests)

Phase status of Stage 13: 13.1 to 13.3 DRAFT, 13.4 to 13.6 PLANNED.

Decisions:

- scoring reuses the existing `src.evaluation` evaluators; metrics they
  lack are computed in `shared_training` and labelled as such
- detection, segmentation and ner are not scored from a CSV; their
  adapters (Phase 13.4) do it
- ids, splits and labels are checked against the split manifest, so a
  prediction file cannot change the truth or borrow another split
- the test split is scored once, only with the spec's explicit
  permission, and its summary is not Stage 11 evidence
- `validation_summary.json` is the file Stage 11 already reads

Still required on the project machine: the installer's targeted tests
and the full regression.

## Phase 13.4 - Training Adapters, Dry Run and Run Lifecycle

Status: DRAFT. Needs Phase 13.3 installed.

Delivered:

- new `src/shared_training/adapters.py`: an adapter per modality, the
  translation of a run spec into the pipeline's own config, and the dry
  run (`plan_run`) with memory and time estimate
- new `src/shared_training/lifecycle.py`: start, progress, cooperative
  stop, resume from a verified checkpoint, final status
- CLI `plan`, `run`, `resume`, `stop`, `status`
- new `tests/test_shared_training_adapters.py` (16 tests)

Phase status of Stage 13: 13.1 to 13.4 DRAFT, 13.5 and 13.6 PLANNED.

Decisions:

- the shared layer calls no pipeline: a runner does the training; the
  adapter only proves the spec fits the pipeline (its own config class
  accepts it) and that the machine can carry it
- only the primary metric goes to the pipeline; every other metric comes
  from the shared evaluation of the predictions
- resume is built on a checkpoint that is verified by SHA-256, because
  no existing pipeline resumes by itself
- a FAILED run is final; a repeat is a new run (Phase 13.5)
- the resource numbers are orders of magnitude, from the Stage 10 and
  Stage 11 formulas

Not verified: no real pipeline was run through a runner in this phase.
Still required on the project machine: the installer's targeted tests
and the full regression.

## Phase 13.5 - Run Comparison, Repeats and Best-Run Selection

Status: DRAFT. Needs Phase 13.4 installed.

Delivered:

- new `src/shared_training/comparison.py`: `collect_runs`,
  `compare_runs`, `select_best`, `plan_repeats`, `write_comparison`
- CLI `compare` and `repeat`
- new `tests/test_shared_training_comparison.py` (8 tests)

Phase status of Stage 13: 13.1 to 13.5 DRAFT, 13.6 PLANNED.

Decisions:

- runs are compared only on the same task, data (manifest SHA-256) and
  primary metric; a changed summary or an unfinished run is excluded
- a configuration is judged by its mean over seeds, never by its best
  seed; a gap inside the seed noise is reported as such
- selection uses the validation split only; a scored test split is a
  warning, not an input
- the comparison is written in the CSV format Stage 11 already reads

Still required on the project machine: the installer's targeted tests
and the full regression.

## Phase 13.6 - One-Stop Report, Agent Tools and Orchestrator

Status: DRAFT. Needs Phase 13.5 installed.

Delivered:

- new `src/shared_training/pipeline.py`: the one-stop report
  (`stage13_report.json`, `stage13_summary.md`, plus the comparison
  files) with a status and the next command
- new `src/agent/shared_training_tools.py`: five read-only agent tools
- the `/shared-training` orchestrator command
- patched `src/agent/tools.py` (`include_shared_training`) and
  `src/orchestrator/app.py` (command, help, tools on)
- new `tests/test_shared_training_pipeline.py` (5 tests) and
  `tests/test_shared_training_integration.py` (6 tests)

Phase status of Stage 13: 13.1 to 13.6 DRAFT. Stage 13 is NOT READY
until `mark_stage13_ready.ps1` is run after a passing full regression.

Decisions:

- the agent tools never train, never write, and refuse the test split
- the orchestrator command passes through to the CLI; training only
  happens in a runner the user names
- the report refuses to call a split fine when it leaks or when the
  runs were planned with another split manifest

Not verified: a real pipeline run through a runner, and the PowerShell
installer on the project machine. Still required: the installer's
targeted tests and the full regression.

## Current Decision - Stage 13

Stage 13 - Shared Training & Evaluation is READY as of 2026-12-11.

Evidence: Phase 13.1-13.6 capabilities above, and the full regression run
on the project machine: 2191 tests, `OK (skipped=10)` (skipped:
10).

READY covers the scope listed above (run contract, deterministic splits
and the leakage guard, shared prediction file and evaluation through the
existing evaluators, adapters and dry run with resource estimate, run
lifecycle with stop and resume from a verified checkpoint, run
comparison with repeats and best-run selection, the one-stop report,
read-only agent tools and the /shared-training command). Not covered by
the offline tests: a real training run of any existing pipeline through a
runner (the lifecycle is tested with fake runners and the adapters only
prove that the spec fits the pipeline's config class); detection,
segmentation and ner are not scored from a prediction CSV; the resource
estimates are orders of magnitude; the known limitations of each phase
still apply.
