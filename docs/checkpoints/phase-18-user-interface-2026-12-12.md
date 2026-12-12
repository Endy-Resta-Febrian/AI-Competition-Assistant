# Phase 18 Checkpoint - User Interface

Stage 18 status: IN PROGRESS (NOT READY). ROADMAP.md and README.md are
unchanged by the Phase 18.x installers. Stage 18 can only be marked READY
by a separate mark script after the last Stage 18 phase passes a full
regression on the project machine.

Scope decision: the roadmap names Stage 18 only ("a unified interface to run
the whole workflow"). The six-phase plan is in `docs/ui/README.md`: a local
web interface, standard library, read-only first, writes only in later
phases and only into new folders.

Prerequisite: Stage 17 installed (Phase 17.6).

## Phase 18.1 - Local Read-Only Web Interface

Status: DRAFT. Needs Stage 17 installed.

Delivered:

- new package `src/ui`: `state.py` (roadmap table and installed packages),
  `pages.py` (escaped HTML), `server.py` (127.0.0.1, GET/HEAD only) and the
  CLI (`serve`, `overview`, `render`, `check`)
- new `tests/test_ui_state.py` and `tests/test_ui_server.py`
- new docs `docs/ui/README.md`
- no existing file is changed

Decisions:

- the server serves no file from disk, so there is no path traversal surface
- the tests start the server on a free port in a thread, never change the
  current folder and remove their temp folders with `ignore_errors`

Still required on the project machine: the installer's targeted tests and
the full regression, then report "Ran N tests".

## Phase 18.2 - Dataset and Competition Pages

Status: DRAFT. Needs Phase 18.1 installed.

Delivered:

- new `src/ui/datasets.py` (list, inspect, sweep, competitions)
- replaced by their 18.2 version: `src/ui/pages.py`, `src/ui/server.py`,
  `src/ui/cli.py`, `src/ui/__init__.py` (installer refuses if a 18.1 file was changed)
- new `tests/test_ui_datasets.py`
- docs sections appended; no other file is changed

Decisions:

- the only way to name a dataset is to pick one the Phase 17.5 discovery
  returned, so path traversal cannot happen by construction
- the page reuses the Stage 17 read-only inspection; no training, no EDA, no
  file is written
- the tests never change the current folder and remove temp folders with
  `ignore_errors`

Still required on the project machine: the installer's targeted tests and
the full regression, then report "Ran N tests".

## Phase 18.3 - Model Pages

Status: DRAFT. Needs Phase 18.2 installed.

Delivered:

- new `src/ui/models.py` (families and baselines, installed models, one-model check, hardware)
- replaced by their 18.3 version: `src/ui/pages.py`, `src/ui/server.py`,
  `src/ui/cli.py`, `src/ui/__init__.py` (installer refuses if a 18.2 file was changed)
- new `tests/test_ui_models.py`
- docs sections appended; no other file is changed

Decisions:

- Stage 10 online discovery is NOT offered in the UI; only local, read-only views
- a full re-hash of every model would block the page, so it is per model and on request
- the hardware test uses a fake detector, so the tests never run nvidia-smi
- the tests never change the current folder and remove temp folders with `ignore_errors`

Still required on the project machine: the installer's targeted tests and
the full regression, then report "Ran N tests".

## Phase 18.4 - Run Workflows from the UI

Status: DRAFT. Needs Phase 18.3 installed.

Delivered:

- new `src/ui/jobs.py` (job manager: fixed command list, one job at a time, own new folder per job)
- replaced by their 18.4 version: `src/ui/pages.py`, `src/ui/server.py`,
  `src/ui/cli.py`, `src/ui/__init__.py` (installer refuses if a 18.3 file was changed)
- new `tests/test_ui_jobs.py`
- docs sections appended; no other file is changed

Decisions:

- writing is opt-in (`--allow-run`), so the default server stays read-only
- the only commands are the Stage 17 `make`, `run` and `sweep`; parameters are validated
  (scenario ids against the catalog, fixtures must be a finished make job, job ids by pattern)
- POST is protected by Host/Origin/Sec-Fetch-Site checks, form content type only and a
  per-server random token; the token is never shown on a read-only server
- the tests use fake commands (`python -c`) for process handling and one real `make` job;
  they never change the current folder and clean up with `ignore_errors` after waiting for the job

Still required on the project machine: the installer's targeted tests and
the full regression, then report "Ran N tests".

## Phase 18.5 - Experiment, Knowledge and Cross-Test Pages

Status: DRAFT. Needs Phase 18.4 installed.

Delivered:

- new `src/ui/records.py` (Stage 15 registry, Stage 16 graph/vault, Stage 17 matrix and compare views)
- replaced by their 18.5 version: `src/ui/pages.py`, `src/ui/server.py`,
  `src/ui/cli.py`, `src/ui/__init__.py` (installer refuses if a 18.4 file was changed)
- new `tests/test_ui_records.py`
- docs sections appended; no other file is changed

Decisions:

- folders come from the server options, never from the request
- the server turns an unexpected exception into "internal error (Type)" so no traceback or path reaches the browser
- the cross-test tests run the real Stage 17 `make` and `run` for one scenario twice (a few seconds) through the job manager
- the tests reuse the Stage 15/16 test worlds (`NotesBase`), never change the current folder and close every file they open

Still required on the project machine: the installer's targeted tests and
the full regression, then report "Ran N tests".

## Phase 18.6 - One-Stop Status, Agent Tools and Orchestrator (Stage 18 close-out)

Status: DRAFT until the Stage 18 mark script has run. Needs Phase 18.5 installed.

Delivered:

- new `src/ui/status.py` (`status`, `selftest`), `src/agent/ui_tools.py` (3 read-only tools)
- replaced by their 18.6 version: `src/ui/cli.py`, `src/ui/__init__.py` (installer refuses if a 18.5 file was changed)
- anchored patches (every anchor must be found exactly once) in `src/agent/tools.py`
  (`include_ui`) and `src/orchestrator/app.py` (tools enabled, `/ui` command and help)
- new `tests/test_ui_status.py` and `tests/test_ui_integration.py`
- docs sections appended

Decisions:

- the self-test is the Stage 18 evidence for READY: every page, every refusal, nothing written
- the web chat page of the plan was dropped (see the README); the agent gets read-only tools instead
- `/ui serve` is the way to open the interface from the assistant; Ctrl+C returns to the prompt

Still required on the project machine: the installer's targeted tests and the
full regression, then run `python -m src.ui selftest` with your real folders
(`--data`, `--models`, `--registry`, `--graph`, `--vault`) and report PASS, then
`mark_stage18_ready.ps1` with the values of the full regression.

## Current Decision - Stage 18

Stage 18 - User Interface is READY as of 2026-12-13.

Evidence: Phase 18.1-18.6 capabilities above, and the full regression run
on the project machine: 2595 tests, `OK (skipped=11)` (skipped:
11). The Phase 18.6 installer asks for `python -m src.ui selftest`
with your own folders to print PASS before this mark.

READY covers the scope listed above (the local web interface on 127.0.0.1
only: the dashboard of stages, the dataset and competition pages, the model
pages, the experiment, knowledge and cross-test pages, jobs for the three
Stage 17 commands that can only be started with --allow-run, in a new
folder per job and with a per-server token, the one-stop status and the
self-test, read-only agent tools and the /ui command).
Not covered by the offline tests: real competition datasets and large model
folders (the tests use small synthetic data; a PASS means the pages and the
refusals work, not that a model is good); the hardware page runs nvidia-smi
when present and is not part of the self-test; the web chat page of the
original plan was dropped on purpose (the agent has /agent and read-only
tools); training, prediction and submission are not started from the page
(only the three Stage 17 commands are); there is no login because the
server only listens on this machine; the known limitations of each phase
still apply.
