# Phase 12 Checkpoint - Model Installation & Local Runtime

Stage 12 status: IN PROGRESS (NOT READY). ROADMAP.md and README.md are
unchanged by the Phase 12.x installers. Stage 12 can only be marked
READY by a separate mark script after the last Stage 12 phase passes a
full regression on the project machine.

Prerequisite: Stage 11 Phase 11.6 installed (with the 11.5.1 fix).
Stage 11 READY (`mark_stage11_ready`) is needed before Stage 12 can be
marked READY, not before Phase 12.1 is installed.

## Phase 12.1 - Install Pre-flight

Status: DRAFT. Needs Phase 11.6 installed.

Delivered:

- new package `src/model_installation` (`preflight.py`, `cli.py`,
  `__main__.py`, `__init__.py`)
- new `tests/test_model_installation_preflight.py` (9 tests)
- new docs `docs/model_installation/README.md`
- no existing file is changed

Decisions:

- downloads will use the `huggingface_hub` library (Phase 12.3); 12.1
  only reports whether it is installed
- a decision folder that does not verify is BLOCKED, never repaired
- a token value is never read into a report; only its presence is checked

Verification in the delivery sandbox (Linux, Python 3.12 and 3.13):
see the delivery message. Still required on the project machine: the
installer's targeted tests and the full regression.

## Phase 12.2 - Local Model Registry and Reuse of Weights

Status: DRAFT. Needs Phase 12.1 installed.

Delivered:

- new `src/model_installation/registry.py` (`register_local`,
  `check_registry`, `list_models`, atomic `registry.json`)
- changed `cli.py` (`register`, `list`, `check`) and `__init__.py`
  (exports); `preflight.py` is unchanged
- new `tests/test_model_installation_registry.py` (6 tests)

Decisions:

- registering reuses weights in place: nothing is copied, so a later
  change of that folder is caught by `check`, not hidden
- pickle-only weights need an explicit `--allow-pickle`
- a decision must pass the 12.1 pre-flight as `REUSE_LOCAL`

Still required on the project machine: the installer's targeted tests
and the full regression.

## Phase 12.3 - Controlled Download with huggingface_hub

Status: DRAFT. Needs Phase 12.2 installed.

Delivered:

- new `src/model_installation/download.py` (`install_model`,
  `select_files`, verification by size / SHA-256 / git blob id)
- changed `registry.py` (`add_entry`, `build_entry(source=...)`),
  `cli.py` (`download`) and `__init__.py`; `preflight.py` unchanged
- new `tests/test_model_installation_download.py` (8 tests, fake Hub
  API and downloader)

Decisions:

- default is a plan without network; `--online` lists the pinned
  revision's files; `--execute` downloads (it needs `--online`)
- every downloaded file is verified before it is moved into place; a
  failure removes the partial folder and registers nothing
- the real `huggingface_hub` calls were not run in the delivery sandbox
  (library not installed there); first real use should be a small model

Still required on the project machine: the installer's targeted tests
and the full regression.

## Phase 12.4 - Integrity Check and Smoke Test

Status: DRAFT. Needs Phase 12.3 installed.

Delivered:

- new `src/model_installation/verify.py` (`verify_model`,
  `read_safetensors_header`, report writer)
- changed `registry.py` (`update_entry`), `cli.py` (`verify`) and
  `__init__.py`; `preflight.py` and `download.py` unchanged
- new `tests/test_model_installation_verify.py` (5 tests)

Decisions:

- the safetensors header is parsed with the standard library, so a
  truncated or corrupt file is found even without extra packages
- the smoke test only opens the weights with the `safetensors` library;
  building the model and inference are Stage 13
- Python files in a model folder are a warning, never run

Still required on the project machine: the installer's targeted tests
and the full regression.

## Phase 12.5 - Usage, Safe Removal and Clean-up

Status: DRAFT. Needs Phase 12.4 installed.

Delivered:

- new `src/model_installation/manage.py` (`disk_usage`, `remove_model`,
  `clean_leftovers`, removal log)
- changed `cli.py` (`usage`, `remove`, `clean`) and `__init__.py`; the
  other Stage 12 modules are unchanged
- new `tests/test_model_installation_manage.py` (7 tests)

Decisions:

- removal is a dry run unless `--execute` and the exact key as
  `--confirm`
- weights registered in place are never deleted, only unregistered
- unregistered folders are reported, never deleted by `clean`
- a tampered registry path (outside the models folder, wrong depth, a
  link) is refused

Still required on the project machine: the installer's targeted tests
and the full regression.

## Phase 12.6 - One-Stop Report, Agent Tools and Orchestrator

Status: DRAFT. Needs Phase 12.5 installed and the Phase 11.6 agent /
orchestrator patches.

Delivered:

- new `src/model_installation/pipeline.py` (`run_install_report`,
  CLI `report`)
- changed `cli.py` and `__init__.py`; the other Stage 12 modules are
  unchanged
- new `src/agent/model_installation_tools.py` (4 read-only tools)
- patched `src/agent/tools.py` (`include_model_installation`) and
  `src/orchestrator/app.py` (`/model-install`, help line, agent
  registry); BOM and line endings are kept
- new `tests/test_model_installation_pipeline.py` (4 tests) and
  `tests/test_model_installation_integration.py` (4 tests)

Verification in the delivery sandbox (Linux, Python 3.12 and 3.13,
Stage 10 / 11 code rebuilt from the installers, Phase 12.1-12.5 installs
simulated): Stage 12 tests, Stage 11 tests, the agent / orchestrator
integration tests and the full regression with only the vision modules
(torch missing in the sandbox) not loadable.

Not exercised in the sandbox: the real `huggingface_hub` download and
the real `safetensors` smoke load (fakes in the tests). First real use
should be a small model.

Still required on the project machine: the installer's targeted tests
and the full regression. Then run `mark_stage12_ready` (separate paste
script) with the numbers of that full regression.

## Current Decision - Stage 12

Stage 12 - Model Installation & Local Runtime is READY as of 2026-12-11.

Evidence: Phase 12.1-12.6 capabilities above, and the full regression run
on the project machine: 2125 tests, `OK (skipped=10)` (skipped:
10).

READY covers the scope listed above (pre-flight of a Stage 11 decision,
local model registry with SHA-256 per file, controlled download with
huggingface_hub only on --online --execute, integrity check and smoke
load, usage / safe removal / clean-up, the one-stop report, read-only
agent tools and the /model-install command). Not covered by the offline
tests: real huggingface_hub downloads and the real safetensors smoke
load (the tests use fakes); no inference or training is done in Stage
12; weights registered in place are never deleted; the known limitations
of each phase still apply.
