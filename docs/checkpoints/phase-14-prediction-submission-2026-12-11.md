# Phase 14 Checkpoint - Prediction & Submission

Stage 14 status: IN PROGRESS (NOT READY). ROADMAP.md and README.md are
unchanged by the Phase 14.x installers. Stage 14 can only be marked READY
by a separate mark script after the last Stage 14 phase passes a full
regression on the project machine.

Scope decision: local files only, a submission ledger, and blending of
runs weighted by the validation split. No upload, no cloud service, no
use of test labels.

Prerequisite: Stage 13 Phase 13.6 installed. Stage 13 is READY.

## Phase 14.1 - Prediction Contract

Status: DRAFT. Needs Phase 13.6 installed.

Delivered:

- new package `src/prediction_submission`: prediction spec, validation,
  prediction folder, status moves, folder check, test prediction file
  format and its check, spec from a Stage 13 run or best_run.json
- new `tests/test_prediction_submission_contract.py` (11 tests)
- new docs `docs/prediction_submission/README.md`
- no existing file is changed

Decisions:

- a prediction is tied to the exact test file and to the exact run
- the source run is validated again at prediction time (model files,
  compliance decision, training data hash, checkpoint hash)
- a test id that is a train or validation row of the training data is a
  FAIL

Still required on the project machine: the installer's targeted tests
and the full regression.

## Phase 14.2 - Inference Adapters, Resume and Determinism

Status: DRAFT. Needs Phase 14.1 installed.

Delivered:

- new `src/prediction_submission/inference.py`: `plan_prediction`,
  `estimate_inference`, `execute_prediction`, `resume_prediction`,
  `request_stop`, `stop_prediction`, `prediction_status`,
  `check_determinism`, `read_test_rows`
- CLI `plan`, `run`, `resume`, `status`, `stop`, `determinism`
- new `tests/test_prediction_submission_inference.py` (19 tests)

Phase status of Stage 14: 14.1 and 14.2 DRAFT, 14.3 to 14.6 PLANNED.

Decisions:

- the shared layer never loads a model; the loader you name does, and
  gets the run's verified checkpoint
- label columns are removed from the rows a predictor sees
- a prediction resumes after its last whole batch; a partial file that
  does not match the test ids stops the resume instead of being trusted
- only a file that passes `check_test_predictions` becomes
  `test_predictions.csv`
- a predictor that is not repeatable or not batch-size invariant is
  reported as DIFFERENT, not hidden
- an unknown parameter count is a warning (UNKNOWN is never permission)

Still required on the project machine: the installer's targeted tests
and the full regression.

## Phase 14.3 - Mapping to the Submission Format

Status: DRAFT. Needs Phase 14.2 installed.

Delivered:

- new `src/prediction_submission/mapping.py`: `propose_map`,
  `check_submission_map`, `build_submission_file`,
  `check_submission_record`
- CLI `map-propose`, `map-check`, `map-build`
- new `tests/test_prediction_submission_mapping.py` (13 tests)

Phase status of Stage 14: 14.1 to 14.3 DRAFT, 14.4 to 14.6 PLANNED.

Decisions:

- the submission has the exact columns, ids and id order of the sample
  file; its SHA-256 is part of the mapping
- every target column needs an explicit rule; nothing is copied from the
  sample's placeholders
- a label mapping must cover every label the model knows
- the prediction is checked again before the file is written, and the
  written file is read back
- a local file only: no upload, no cloud service
- `SubmissionEngine` is not replaced; it stays the tabular pipeline's path

Still required on the project machine: the installer's targeted tests
and the full regression.

## Phase 14.4 - Submission Validation and Guard

Status: DRAFT. Needs Phase 14.3 installed.

Delivered:

- new `src/prediction_submission/validation.py`: `validate_submission`,
  `validate_file`, `validation_is_current`
- CLI `validate-submission`, `validate-file`
- new `tests/test_prediction_submission_validation.py` (11 tests)

Phase status of Stage 14: 14.1 to 14.4 DRAFT, 14.5 and 14.6 PLANNED.

Decisions:

- a submission is judged against everything it came from, and the
  decision is bound to the SHA-256 of the file
- a changed file, sample or prediction stops the validation at the first
  check
- a distribution shift against the validation split is a WARN, not a
  FAIL
- an empty, NaN or inf cell, a wrong id order or a probability outside
  [0, 1] is a FAIL
- a local report only: no upload, no cloud service

Still required on the project machine: the installer's targeted tests
and the full regression.

## Phase 14.5 - Submission Ledger and Blending

Status: DRAFT. Needs Phase 14.4 installed.

Delivered:

- new `src/prediction_submission/ledger.py`: `record_prepared`,
  `record_event`, `read_ledger`, `verify_ledger`, `ledger_summary`
- new `src/prediction_submission/blend.py`: `plan_blend`, `create_blend`,
  `compute_weights`, `check_blend_folder`
- CLI `blend-plan`, `blend-build`, `ledger-add`, `ledger-event`,
  `ledger-show`, `ledger-verify`
- new `tests/test_prediction_submission_ledger.py` (12 tests)

Phase status of Stage 14: 14.1 to 14.5 DRAFT, 14.6 PLANNED.

Decisions:

- the ledger is append-only and hash-chained; a broken chain blocks
  appending
- `submitted` and `scored` are what the person reports, marked as such;
  the tool uploads nothing
- a submission enters the ledger only with a current, ready validation
- blend weights come from the validation split only; a public score never
  feeds a weight
- a blend is a normal prediction folder, so mapping, validation and the
  ledger work on it unchanged
- a blend that cannot be scored on validation is refused unless explicitly
  allowed, and one that does not beat the best single run is a WARN

Still required on the project machine: the installer's targeted tests
and the full regression.

## Phase 14.6 - One-Stop Report, Agent Tools and Orchestrator (Stage 14 close-out)

Status: DRAFT until the Stage 14 mark script is run. Needs Phase 14.5
installed.

Delivered:

- new `src/prediction_submission/pipeline.py`: `build_report`,
  `render_summary`, `run_stage14_report` (CLI `report`)
- new `src/agent/prediction_submission_tools.py`: six read-only tools
- `src/agent/tools.py`: opt-in `include_prediction_submission`
- `src/orchestrator/app.py`: `/submission` command, help text, the agent
  registry includes the new tools
- new `tests/test_prediction_submission_pipeline.py` (6 tests) and
  `tests/test_prediction_submission_integration.py` (5 tests)

Phase status of Stage 14: 14.1 to 14.6 DRAFT. Stage 14 is READY only
after the full regression passes on the project machine and the separate
`mark_stage14_ready.ps1` has been run.

Decisions:

- the report decides one status and prints the exact next command; a
  record that no longer matches (folder, blend, submission, ledger) is a
  PROBLEM before anything else
- agent tools are read-only; running, building, blending and the ledger
  stay user commands
- nothing is uploaded; "submitted" and "scored" are what the person
  reports
- the public score is shown next to the validation score and never used
  to choose a model or a weight

Still required on the project machine: the installer's targeted tests
and the full regression, then the mark script.

## Current Decision - Stage 14

Stage 14 - Prediction & Submission is READY as of 2026-12-11.

Evidence: Phase 14.1-14.6 capabilities above, and the full regression run
on the project machine: 2286 tests, `OK (skipped=10)` (skipped:
10).

READY covers the scope listed above (the prediction contract with
source-run, checkpoint and test-file checks, the dry run with resource
estimate, batches with stop and resume and the determinism check around
a loader, mapping to the sample_submission shape, the submission guard,
the hash-chained submission ledger, validation-weighted blending, the
one-stop report, read-only agent tools and the /submission command).
Not covered by the offline tests: a real prediction through a loader of
an existing pipeline (the lifecycle is tested with fake loaders); nothing
is uploaded to Kaggle or any other service, and submitted and scored are
what the person reports; blending does not support multilabel, ASR or
detection; the resource estimates are orders of magnitude; the known
limitations of each phase still apply.
