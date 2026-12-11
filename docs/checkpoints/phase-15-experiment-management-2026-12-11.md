# Phase 15 Checkpoint - Notebook & Experiment Management

Stage 15 status: IN PROGRESS (NOT READY). ROADMAP.md and README.md are
unchanged by the Phase 15.x installers. Stage 15 can only be marked READY
by a separate mark script after the last Stage 15 phase passes a full
regression on the project machine.

Scope decision: notebooks are only written, never executed by the tool;
everything is local, with no tracker service, no cloud and no use of test
labels.

Prerequisite: Stage 14 Phase 14.6 installed. Stage 14 is READY.

## Phase 15.1 - Experiment Registry

Status: DRAFT. Needs Phase 14.6 installed.

Delivered:

- new package `src/experiment_management`: environment capture
  (`environment.py`), the registry (`registry.py`: register, scan, sync,
  tags, notes, list, show, verify) and the CLI
- new `tests/test_experiment_management_registry.py` (16 tests)
- new docs `docs/experiment_management/README.md`
- no existing file is changed

Decisions:

- the registry is append-only and hash-chained; a registry that does not
  verify is never appended to
- an item's id comes from the hashes that identify it, not from its path
- the registry only reads the folders it indexes
- the environment is stored once per distinct environment, addressed by
  its hash, and never leaves the machine

Still required on the project machine: the installer's targeted tests
and the full regression.

## Phase 15.2 - Reproducibility Manifest and Verification

Status: DRAFT. Needs Phase 15.1 installed.

Delivered:

- new `src/experiment_management/reproducibility.py`: `build_manifest`,
  `write_manifest`, `read_manifest`, `verify_manifest`, `reproduce_steps`
- changed `__init__.py` (exports) and `cli.py` (`manifest`,
  `verify-manifest`, `reproduce-steps`)
- new `tests/test_experiment_management_reproducibility.py` (15 tests)

Phase status of Stage 15: 15.1 and 15.2 DRAFT, 15.3 to 15.6 PLANNED.

Decisions:

- a manifest is written to a new file only and never overwrites one
- verification never reports MATCH when a file is missing, changed or not
  recorded, or when a FAIL gap exists
- a different environment is reported, not hidden, and is its own verdict
- reproduction steps are text; the tool runs nothing

Still required on the project machine: the installer's targeted tests
and the full regression.

## Phase 15.3 - Notebooks from Records

Status: DRAFT. Needs Phase 15.2 installed.

Delivered:

- new `src/experiment_management/notebooks.py`: `build_notebook`,
  `write_notebook`, `read_notebook`, `generate_notebook`
- changed `__init__.py` (exports) and `cli.py` (`notebook`)
- new `tests/test_experiment_management_notebooks.py` (10 tests)

Phase status of Stage 15: 15.1 to 15.3 DRAFT, 15.4 to 15.6 PLANNED.

Decisions:

- notebooks are written, never executed, by the tool
- the notebook re-checks the files and the environment itself, with the
  hashes recorded at the time it was written
- relative paths only, so a notebook can be moved with its folder tree
- cells are read-only; label files are never opened

Still required on the project machine: the installer's targeted tests
and the full regression.

## Phase 15.4 - Notebook Validation and Guard

Status: DRAFT. Needs Phase 15.3 installed.

Delivered:

- new `src/experiment_management/notebook_guard.py`: `check_notebook`,
  `check_notebook_dict`, `write_guard_report`
- changed `notebooks.py` (`generate_notebook` runs the guard before it
  writes), `__init__.py` (exports) and `cli.py` (`notebook-check`)
- new `tests/test_experiment_management_notebook_guard.py` (20 tests)

Phase status of Stage 15: 15.1 to 15.4 DRAFT, 15.5 and 15.6 PLANNED.

Decisions:

- the guard reads a notebook as text and a syntax tree; nothing runs
- secret values are never printed or stored in a report
- secrets, absolute paths and test labels fail every notebook; writes,
  programs, the network and outputs fail the notebooks this tool makes and
  warn for others
- unreadable or empty is a FAIL, never a pass

Still required on the project machine: the installer's targeted tests
and the full regression.

## Phase 15.5 - Lineage, Tag Queries and Stale Records

Status: DRAFT. Needs Phase 15.4 installed.

Delivered:

- new `src/experiment_management/lineage.py`: `build_lineage`, `trace`,
  `render`, `query_items`, `stale_records`
- changed `__init__.py` (exports) and `cli.py` (`lineage`, `query`, `stale`)
- new `tests/test_experiment_management_lineage.py` (17 tests)

Phase status of Stage 15: 15.1 to 15.5 DRAFT, 15.6 PLANNED.

Decisions:

- links come from ids and hashes in the registry, not from folder names
- a missing parent is reported as unresolved and never guessed
- a stale or missing parent makes its children stale, down the chain
- nothing is written; the registry is changed only by `sync`, `tag`, `note`

Still required on the project machine: the installer's targeted tests
and the full regression.

## Phase 15.6 - One-Stop Report, Agent Tools and Orchestrator (Stage 15 close-out)

Status: DRAFT. Needs Phase 15.5 installed.

Delivered:

- new `src/experiment_management/pipeline.py`: `build_report`,
  `render_summary`, `run_stage15_report`; CLI `report`
- new `src/agent/experiment_management_tools.py`: six read-only tools,
  opt-in with `create_default_tool_registry(include_experiments=True)`
- `/experiments` in the orchestrator (help text, dispatch, handler);
  the orchestrator enables the tools
- changed `src/agent/tools.py` and `src/orchestrator/app.py` (6 patches,
  each anchor found exactly once)
- changed `__init__.py` and `cli.py`
- new `tests/test_experiment_management_pipeline.py` (11 tests) and
  `tests/test_experiment_management_integration.py` (6 tests)

Phase status of Stage 15: 15.1 to 15.6 DRAFT. Stage 15 is NOT READY until
the full regression passes on the project machine and
`mark_stage15_ready.ps1` has been run.

Decisions:

- the report decides one status in a fixed order and prints the next command
- the tools are read-only and opt-in; writing stays a user command
- no Stage 14 or earlier file is changed except the two integration points

Still required on the project machine: the installer's targeted tests
and the full regression; then `mark_stage15_ready.ps1`.

## Current Decision - Stage 15

Stage 15 - Notebook & Experiment Management is READY as of 2026-12-11.

Evidence: Phase 15.1-15.6 capabilities above, and the full regression run
on the project machine: 2363 tests, `OK (skipped=10)` (skipped:
10).

READY covers the scope listed above (the hash-chained experiment registry
of runs, predictions and submissions with environment, tags and notes,
reproducibility manifests with verification against files and
environment, notebooks written from the records and never executed, the
static notebook guard, lineage, tag queries and stale-record detection,
the one-stop report, read-only agent tools and the /experiments command).
Not covered by the offline tests: use on a real competition with real runs
and a real GPU environment (the tests use small fake runs and fake
environments); a manifest pins files and versions, not the behaviour of the
machine, so GPU and library nondeterminism can still change a result; the
notebook guard is a static check with patterns and does not prove a
notebook is safe; the registry records what a folder says and does not
prove how the folder was produced; nothing is sent to a tracker or any
cloud service; the known limitations of each phase still apply.
