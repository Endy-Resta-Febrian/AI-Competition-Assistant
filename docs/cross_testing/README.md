# Cross-Dataset & Cross-Modality Testing (Stage 17)

Stage 17 tests the whole assistant on many kinds of competition data: every
modality (tabular, text, image, audio, video, multimodal), every task
(binary and multiclass classification, regression) and typical edge cases
(missing values, imbalance, constant columns, duplicate rows, unicode text,
media files). Everything is local: standard library, no network, no AI model.

Status: IN PROGRESS (NOT READY). `README.md` and `docs/ROADMAP.md` are not
changed by the Phase 17.x installers; Stage 17 can only be marked READY by a
separate mark script after the last phase passes a full regression.
Stage 16 must be installed.

## Stage 17 plan

| Phase | Content | Status |
|---|---|---|
| 17.1 | Scenario catalog and deterministic synthetic datasets for every scenario | DRAFT |
| 17.2 | Scenario runner: the existing stages run on each scenario, PASS/FAIL/SKIP per step | PLANNED |
| 17.3 | Cross-test guard: test answers never read, same seed same result, writes only in the run folder | PLANNED |
| 17.4 | Coverage matrix, run comparison and regression report | PLANNED |
| 17.5 | Your own local datasets as scenarios (read-only compatibility sweep) | PLANNED |
| 17.6 | One-stop status, read-only agent tools, `/crosstest` command, close-out | PLANNED |

## Phase 17.1 - Scenario Catalog and Synthetic Fixtures

Status: DRAFT. Needs Stage 16 installed. Package `src/cross_testing`
(`catalog.py`, `fixtures.py`, `cli.py`). Only `make` writes, and only into
a new folder.

```powershell
.\.venv\Scripts\python.exe -m src.cross_testing list
.\.venv\Scripts\python.exe -m src.cross_testing coverage
.\.venv\Scripts\python.exe -m src.cross_testing show --scenario tab-binary-missing
.\.venv\Scripts\python.exe -m src.cross_testing make --output-dir artifacts\cross_testing\fixtures1
.\.venv\Scripts\python.exe -m src.cross_testing check --fixtures artifacts\cross_testing\fixtures1 --deep
```

| Command | Reads | Writes |
|---|---|---|
| `list`, `show`, `coverage` | the catalog in the code | nothing |
| `make --output-dir NEW` | the catalog | a new folder (refused if it exists) |
| `check --fixtures DIR [--deep]` | the folder | nothing |

### Scenarios

12 scenarios: 6 tabular (binary, multiclass, regression, missing values and
categories, imbalanced classes, a messy regression table with a constant
column, repeated rows and an id-like column), 2 text (English sentiment,
Indonesian and accented text with very short rows), 1 image (16x16 PNG),
1 audio (8 kHz WAV tones), 1 video (tiny uncompressed AVI, a dot moving
across or down) and 1 multimodal (numeric, text and image columns).
`--modality`, `--task` and `--tag` filter `list`.

### What `make` writes

One folder per scenario with `train.csv` (id, features, target),
`test.csv` (no target), `sample_submission.csv`, `media/` for image, audio
and video files, `scenario.json`, and `scoring/test_truth.csv`. The truth
file holds the test answers for the scorer of a later phase only; never give
it to a model. Phase 17.3 checks that the system under test does not read it.
`cross_manifest.json` at the top lists every file with its SHA-256.

### Same seed, same bytes

The data comes only from integer and IEEE arithmetic and Python's random
generator with a fixed seed (`--seed`, default 17); PNG data is stored
uncompressed and no time goes into a file. So the same seed gives the same
`fixtures_sha256` on every machine. The default build (all scenarios,
seed 17) gives
`25853642101df1fed4b59ab8d42f26f2be503ce46e2de2993e58f56bda6111ec`;
a test checks this value. `check` verifies every file, finds
missing, changed and extra files; `--deep` also rebuilds all files in memory
and compares them. Exit code 3 when the check fails, 2 on an error.

## Phase 17.2 - Scenario Runner

Status: DRAFT. Needs Phase 17.1 installed. Module
`src/cross_testing/runner.py`, commands `run` and `results`.

```powershell
.\.venv\Scripts\python.exe -m src.cross_testing run --fixtures artifacts\cross_testing\fixtures1 --output-dir artifacts\cross_testing\run1
.\.venv\Scripts\python.exe -m src.cross_testing results --run artifacts\cross_testing\run1
```

| Command | Reads | Writes |
|---|---|---|
| `run --fixtures DIR --output-dir NEW` | the fixtures (the test answers only in the score step) | a new run folder (refused if it exists) |
| `results --run DIR [--failures] [--json]` | `run.json` | nothing |

`--scenario ID` and `--step NAME` (repeatable) run a part only.

### Steps per scenario

| Step | What runs | PASS when |
|---|---|---|
| `fixture_contract` | Phase 17.1 manifest | files unchanged, test has no target, sample ids = test ids |
| `dataset_intelligence` | Stage 3 pipeline (with EDA) on `train.csv` and `test.csv` | it finishes and reports every train row |
| `modality_profile` | schema profiler / Stage 6 text / Stage 5 vision / Stage 7 audio / Stage 8 video / Stage 9 multimodal | every row or file is usable |
| `reference_baseline` | majority class or mean | `submission.csv` written |
| `submission_validation` | Stage 14 file checks (`validate_file`) | not FAIL (a constant baseline WARNs, as expected) |
| `score` | the scenario metric | computed; the only step that reads `scoring/test_truth.csv` |

A step that raises is a FAIL with the error; a missing module or optional
package is a SKIP; a step whose input step did not pass is a SKIP. One
failing step never stops the run. The readiness verdict of Stage 3 is
recorded, not judged: BLOCKED is often right here (constant column,
duplicates, imbalance, path or text columns that need a declared role).
The baseline score is a floor that later model runs must beat.

### The run folder

`run.json` (every step with status, detail, observations and seconds;
`result_sha256` over everything except the seconds), `results.csv` (one row
per step) and one folder per scenario with the Stage 3 report and EDA and
`submission.csv`. Paths are written as `<fixtures>` and `<run>`. The same
fixtures give the same `result_sha256`; `results` refuses a `run.json` that
was edited. If the run itself crashes, the new folder is removed again.
Exit code 3 when a step failed, 2 on an error.

## Phase 17.3 - Cross-Test Guard

Status: DRAFT. Needs Phase 17.2 installed. Module
`src/cross_testing/guard.py`, option `run --guard [--repeat]` and command
`guard`.

```powershell
.\.venv\Scripts\python.exe -m src.cross_testing run --fixtures artifacts\cross_testing\fixtures1 --output-dir artifacts\cross_testing\run2 --guard --repeat
.\.venv\Scripts\python.exe -m src.cross_testing guard --run artifacts\cross_testing\run2 --fixtures artifacts\cross_testing\fixtures1
```

| Command | Reads | Writes |
|---|---|---|
| `run ... --guard` | as `run` (17.2) | the new run folder, plus `guard_report.json` in it |
| `run ... --guard --repeat` | as above, twice | also `repeat\` inside the new run folder (the second run) |
| `guard --run DIR [--fixtures DIR] [--json]` | the run folder (and the fixtures) | nothing |

### What is checked

| Check | FAIL when | WARN when |
|---|---|---|
| `truth_access` | a step other than `score` opens `scoring/test_truth.csv` (`fixture_contract` only hashes it) | |
| `network` | a socket connect or name lookup | |
| `programs` | | a program is started (for example ffprobe) |
| `writes_outside` | a file is written, created, renamed or deleted outside the run folder | only in the temp folder or a tool cache (matplotlib, `.cache`) |
| `determinism` (`--repeat`) | the second run gives another `result_sha256` | |
| `run_record` | `run.json` was edited after the run | |
| `record_paths` | an absolute path or a secret in `run.json` or `results.csv` | |
| `output_paths` | a secret in a stage output file | an absolute path in a stage output (Stage 3 reports write one) |
| `fixtures_unchanged` | the fixtures no longer verify or are not the ones the run used | |

The verdict is the worst check. A found secret value is never printed.

### Limits

The guard watches what Python code does (an audit hook, active only during
a guarded run). A file opened by native code (OpenCV, ffmpeg) is not seen.
It is a tripwire for mistakes, not a sandbox. Exit code 3 when a check
fails or a step failed.

## Phase 17.4 - Result Matrix, Run Comparison and Report

Status: DRAFT. Needs Phase 17.3 installed. Module
`src/cross_testing/matrix.py`, commands `matrix`, `compare` and `report`.

```powershell
.\.venv\Scripts\python.exe -m src.cross_testing matrix --run artifacts\cross_testing\run2
.\.venv\Scripts\python.exe -m src.cross_testing compare --base artifacts\cross_testing\run1 --other artifacts\cross_testing\run2
.\.venv\Scripts\python.exe -m src.cross_testing report --run artifacts\cross_testing\run2 --base artifacts\cross_testing\run1 --output artifacts\cross_testing\report2.md
```

| Command | Reads | Writes |
|---|---|---|
| `matrix --run DIR [--json]` | the run folder | nothing |
| `compare --base DIR --other DIR [--tolerance X] [--json]` | two run folders | nothing |
| `report --run DIR --output NEW_FILE [--base DIR]` | the run folder (and the guard report) | one new Markdown file (refused if it exists) |

Every run folder is checked first: a `run.json` edited after the run is
refused.

### Matrix

Modality by task, each cell the worst step status of its scenarios
(`PASS`, `SKIP`, `FAIL`). `-` means the catalog has no scenario there;
`untested` means it has one but this run did not include it. The edge
cases (missing values, imbalance, unicode, media files, ...) are listed the
same way, so a partial run cannot look complete.

### Comparison

`compare` lines up two runs step by step. A step that gets worse (PASS to
SKIP or FAIL, or a scenario that disappears) is a regression; a baseline
score that moves the wrong way for its metric is one too (higher is better
for accuracy, f1 and r2; lower for rmse and mae). Verdicts: `SAME`,
`IMPROVED`, `REGRESSION`, and `DIFFERENT_FIXTURES` (the runs used other
data, so only statuses are compared). Exit code 3 on `REGRESSION`.
`--tolerance` (default 1e-6) ignores tiny score moves.

### Report

Markdown with the verdict, the matrix, edge cases, a step table, the
baseline scores (floors a real model must beat), the findings (failed or
skipped steps, and which Stage 3 readiness checks blocked how many
scenarios) and, with `--base`, the comparison. The text is checked before
writing: an absolute path or a secret stops it and nothing is written.

## Phase 17.5 - Sweep of Your Own Datasets

Status: DRAFT. Needs Phase 17.4 installed. Module
`src/cross_testing/sweep.py`, command `sweep`.

```powershell
.\.venv\Scripts\python.exe -m src.cross_testing sweep --data data\raw
.\.venv\Scripts\python.exe -m src.cross_testing sweep --data data\raw --spec sweep_spec.json --report artifacts\cross_testing\sweep1.json
```

| Command | Reads | Writes |
|---|---|---|
| `sweep --data DIR [--spec FILE] [--json]` | the CSV files under `DIR` (and the spec) | nothing |
| `sweep ... --report NEW_FILE` | as above | one new JSON file (refused if it exists) |

The sweep answers one question per file: can the assistant work with this
dataset? It runs no training, no EDA and no pipeline (those write plots and
reports); it uses the Stage 3 schema profiler and the Stage 3 target and task
detection on at most 50000 rows of a file.

### Checks per file

| Check | Meaning |
|---|---|
| `readable` | delimiter (comma, semicolon, tab, pipe) and encoding; rows and columns. A file that does not read is a FAIL, never a crash |
| `shape` | at least 2 rows and 2 columns, no duplicate column names |
| `schema_profile` | the Stage 3 profiler runs |
| `target` | a target and its task are found; WARN when it must be named in the spec (a numeric target is ambiguous, a test file has none) |
| `missing`, `duplicates`, `constant` | WARN with counts and column names |
| `media_files` | image, audio and video paths in a column exist under the CSV folder or `DIR`; `..` and absolute paths are never followed (FAIL) |
| `label_names` | WARN when a file or column name looks like test answers |

The modality is guessed from the columns: tabular, text, image, audio,
video or multimodal. A `train` file and a `test` file in the same folder are
also checked as a pair: the test file has the train features, does not hold
the target, and shares no id.

### The spec (optional)

```json
{"datasets": {"raw/winequality-red.csv": {"target": "quality", "task": "regression", "sep": ";"}}}
```

Keys per file: `target`, `task` (`classification` or `regression`),
`id_column`, `sep`, `encoding`. Anything else is refused.

### Safety

The sweep opens only files inside `DIR`; a link that leaves it is skipped
and listed. It never prints a cell value: only column names, counts and
relative paths. The report is checked for absolute paths and secrets before
it is written. Exit code 3 when a file or pair fails, 2 on an error.

## Phase 17.6 - One-Stop Status, Agent Tools and Orchestrator (Stage 17 close-out)

Status: DRAFT until the Stage 17 mark script has run. Needs Phase 17.5
installed. Module `src/cross_testing/pipeline.py`, agent tools
`src/agent/cross_testing_tools.py`, and the `/crosstest` command.

```powershell
.\.venv\Scripts\python.exe -m src.cross_testing status --fixtures artifacts\cross_testing\fixtures1 --run artifacts\cross_testing\run2 --base artifacts\cross_testing\run1
```

In the orchestrator: `/crosstest status --fixtures artifacts\cross_testing\fixtures1 --run artifacts\cross_testing\run2`
(every command of `python -m src.cross_testing` works after `/crosstest`).

### One-stop status

`status` reads only. It shows the catalog, a fixtures folder (`--deep`
rebuilds it in memory), a run with its matrix, its guard, and an optional
comparison with an earlier run (`--base`). It ends with the evidence
criteria and the next steps. `ready` is yes only when all of these hold:

| Criterion | Meaning |
|---|---|
| `catalog_valid` | valid catalog; every modality and task has a scenario |
| `fixtures_verify` | the fixtures folder verifies |
| `run_covers_all` | the run has every scenario and every step |
| `run_has_no_fail` | no FAIL step |
| `guard_watched` | the run was made with `--guard` |
| `guard_no_fail` | no guard FAIL (WARN is allowed) |
| `repeat_same_result` | `--repeat` gave the same result |

Counts, statuses and relative names only. Exit code 3 on FAIL.

### Agent tools (read-only)

`create_default_tool_registry(include_crosstest=True)` adds
`crosstest_catalog`, `crosstest_status`, `crosstest_matrix`,
`crosstest_compare` and `crosstest_sweep`. They read paths inside the
allowed roots only; they never make fixtures, run a scenario, write a
report or train anything, and return no cell value. The orchestrator turns
them on.

### Stage 17 summary

| Phase | Content | Writes |
|---|---|---|
| 17.1 | scenario catalog and synthetic fixtures (`list`, `show`, `coverage`, `make`, `check`) | `make`: a new folder |
| 17.2 | scenario runner (`run`, `results`) | `run`: a new run folder |
| 17.3 | guard (`run --guard --repeat`, `guard`) | `guard_report.json` in the new run folder |
| 17.4 | matrix, comparison, report (`matrix`, `compare`, `report`) | `report`: a new file |
| 17.5 | sweep of your own datasets (`sweep`) | `--report`: a new file |
| 17.6 | one-stop `status`, agent tools, `/crosstest` | nothing |

Stage 17 is marked READY only by `mark_stage17_ready.ps1` after this
installer's full regression passed.
