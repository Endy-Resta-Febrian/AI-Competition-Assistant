# Phase 17 Checkpoint - Cross-Dataset & Cross-Modality Testing

Stage 17 status: IN PROGRESS (NOT READY). ROADMAP.md and README.md are
unchanged by the Phase 17.x installers. Stage 17 can only be marked READY
by a separate mark script after the last Stage 17 phase passes a full
regression on the project machine.

Scope decision: the roadmap names Stage 17 only ("test the system on many
datasets and task types"). The six-phase plan is in
`docs/cross_testing/README.md`. Everything is local: standard library, no
network, no AI model, and test answers are kept apart for scoring only.

Prerequisite: Stage 16 installed (Phase 16.6).

## Phase 17.1 - Scenario Catalog and Synthetic Fixtures

Status: DRAFT. Needs Stage 16 installed.

Delivered:

- new package `src/cross_testing`: `catalog.py` (12 scenarios, coverage),
  `fixtures.py` (deterministic synthetic datasets, manifest, check) and the
  CLI (`list`, `show`, `coverage`, `make`, `check`)
- new `tests/test_cross_testing_catalog.py` (7 tests) and
  `tests/test_cross_testing_fixtures.py` (12 tests)
- new docs `docs/cross_testing/README.md`
- no existing file is changed

Decisions:

- all six modalities and all three tasks are covered; edge cases are tags
- same seed, same bytes on every machine (`fixtures_sha256`); `check --deep`
  rebuilds in memory to prove it
- the test answers go to `scoring/test_truth.csv`, for a scorer only
- video is raw I420 AVI (the format OpenCV writes itself) so every reader
  can open it without a codec
- the tests never change the current folder and clean up with
  `ignore_errors`, so Windows temp folders are always removed

Still required on the project machine: the installer's targeted tests
and the full regression.

## Phase 17.2 - Scenario Runner

Status: DRAFT. Needs Phase 17.1 installed.

Delivered:

- new `src/cross_testing/runner.py`: `run_scenarios`, `read_run`,
  `render_run`, `score_predictions`, six steps
- changed `__init__.py` (exports) and `cli.py` (`run`, `results`)
- new `tests/test_cross_testing_runner.py` (8 tests)
- `catalog.py` and `fixtures.py` (Phase 17.1) are unchanged

Phase status of Stage 17: 17.1 and 17.2 DRAFT, 17.3 to 17.6 PLANNED.

Decisions:

- the existing stages are called through their public entry points
  (Stage 3 `DatasetIntelligencePipeline`, the Stage 5 to 9 profilers,
  Stage 14 `validate_file`); a stage error is a FAIL result, never a crash
- only the score step reads the test answers
- the run is written straight into the new folder with `run.json` last (no
  folder rename, which Windows can refuse while a file is still open)
- the full-run test asserts only the runner's own steps; a stage FAIL on a
  scenario is a finding for Phase 17.3 and later, not a broken install

Still required on the project machine: the installer's targeted tests,
the full regression, and one `run` on the full fixtures (report the table).

## Phase 17.3 - Cross-Test Guard

Status: DRAFT. Needs Phase 17.2 installed.

Delivered:

- new `src/cross_testing/guard.py`: `guarded_run`, `check_run`,
  `guard_status`, `render_guard`
- changed `__init__.py` (exports) and `cli.py` (`run --guard --repeat`, `guard`)
- new `tests/test_cross_testing_guard.py` (13 tests)
- `catalog.py`, `fixtures.py` and `runner.py` are unchanged

Phase status of Stage 17: 17.1 to 17.3 DRAFT, 17.4 to 17.6 PLANNED.

Decisions:

- a Python audit hook watches the stages during the steps of a guarded run
  and is idle otherwise; it never breaks the code it watches
- the test answers may be opened by the score step only; a stage that
  reads them is a FAIL, not a note
- a write outside the run folder is a FAIL; temp and tool caches are a WARN
- the tests use simulated misbehaving steps, so no real stage has to
  misbehave for the guard to be proven

Still required on the project machine: the installer's targeted tests,
the full regression, and one `run --guard --repeat` on the full fixtures
(report the verdict and any FAIL or WARN lines).

## Phase 17.4 - Result Matrix, Run Comparison and Report

Status: DRAFT. Needs Phase 17.3 installed.

Delivered:

- new `src/cross_testing/matrix.py`: `build_matrix`, `compare_runs`,
  `render_report`, `write_report`
- changed `__init__.py` (exports) and `cli.py` (`matrix`, `compare`, `report`)
- new `tests/test_cross_testing_matrix.py` (12 tests)
- `catalog.py`, `fixtures.py`, `runner.py` and `guard.py` are unchanged

Phase status of Stage 17: 17.1 to 17.4 DRAFT, 17.5 and 17.6 PLANNED.

Decisions:

- `untested` is its own state, so a partial run never looks like full coverage
- a run is read only after its `result_sha256` verifies
- the direction of "better" comes from the metric, not from the sign of the change
- the tests build run records in memory and with the runner's cheap steps,
  so they stay fast and need no stage package

Still required on the project machine: the installer's targeted tests,
the full regression, and one `compare` and one `report` on your own runs.

## Phase 17.5 - Sweep of Your Own Datasets

Status: DRAFT. Needs Phase 17.4 installed.

Delivered:

- new `src/cross_testing/sweep.py`: `sweep_datasets`, `inspect_table`,
  `check_pair`, `load_spec`, `render_sweep`, `write_sweep_report`
- changed `__init__.py` (exports) and `cli.py` (`sweep`)
- new `tests/test_cross_testing_sweep.py` (11 tests)
- the other Stage 17 modules are unchanged

Phase status of Stage 17: 17.1 to 17.5 DRAFT, 17.6 PLANNED.

Decisions:

- read only: no pipeline that writes plots or reports is started; only
  profiling and target/task detection run, on a sample of rows
- no cell value, absolute path or secret reaches the screen or the report
- a numeric target is reported as ambiguous and the spec resolves it, as
  Stage 3 does, instead of guessing a task
- a file that cannot be read is a FAIL record, so one bad file never
  stops the sweep

Still required on the project machine: the installer's targeted tests,
the full regression, and one `sweep` on `data\raw` (report the output).

## Phase 17.6 - One-Stop Status, Agent Tools and Orchestrator (Stage 17 close-out)

Status: DRAFT. Needs Phase 17.5 installed.

Delivered:

- new `src/cross_testing/pipeline.py`: `crosstest_status`, `render_status`
- new `src/agent/cross_testing_tools.py`: 5 read-only tools
- changed `__init__.py` (exports) and `cli.py` (`status`)
- patched `src/agent/tools.py` (`include_crosstest`, opt-in) and
  `src/orchestrator/app.py` (`/crosstest`, help line, tools enabled)
- new `tests/test_cross_testing_pipeline.py` (8 tests) and
  `tests/test_cross_testing_integration.py` (6 tests)

Phase status of Stage 17: 17.1 to 17.6 DRAFT. Stage 17 becomes READY only
through `mark_stage17_ready.ps1` with a passing full regression.

Decisions:

- the status and the agent tools only read; every write stays a user command
- "ready" is a list of explicit criteria (full coverage, guarded run, passing
  repeat), not a single opinion
- the agent and orchestrator files are changed by anchored patches (each
  anchor exactly once), as in Phase 16.6

Still required on the project machine: the installer's targeted tests, the
full regression, one guarded run on the full fixtures that reaches
`ready: yes` in `status`, then `mark_stage17_ready.ps1`.

## Current Decision - Stage 17

Stage 17 - Cross-Dataset & Cross-Modality Testing is READY as of 2026-12-13.

Evidence: Phase 17.1-17.6 capabilities above, and the full regression run
on the project machine: 2519 tests, `OK (skipped=11)` (skipped:
11).

READY covers the scope listed above (the scenario catalog and the
deterministic synthetic datasets for every modality and task, the runner
that applies the existing stages to every scenario, the guard that checks
that the test answers are read only by the score step and that nothing is
written outside the run folder, the result matrix, the comparison of runs
and the report, the read-only sweep of your own CSV datasets, the one-stop
status, read-only agent tools and the /crosstest command).
Not covered by the offline tests: real competition datasets (the scenarios
are small and synthetic, and a PASS means the pipeline runs, not that a
model is good: the scores are those of a majority or mean baseline); the
guard sees what Python code does, not files opened by native code such as
OpenCV or ffmpeg; the sweep reads CSV files only (media folders without a
CSV are not swept); no model training is part of Stage 17; the known
limitations of each phase still apply.
