# User Interface (Stage 18)

Stage 18 gives the assistant one local interface for the whole workflow.
Everything is local: standard library, bound to 127.0.0.1, no network, no
AI model. The chat page was added later and is the exception: it talks to the
local models in LM Studio.

Status: READY since 2026-12-13. The full regression on the project machine
passed 2,595 tests with 11 skipped. Evidence: [Stage 18 checkpoint](../checkpoints/phase-18-user-interface-2026-12-12.md).

## Stage 18 plan

| Phase | Content | Status |
|---|---|---|
| 18.1 | Local read-only web server, dashboard (stages, installed packages), `overview`/`render`/`check` CLI | READY |
| 18.2 | Dataset and competition pages (dataset intelligence, modality and task detection), read only | READY |
| 18.3 | Model pages: discovery, recommendation, installation status, read only | READY |
| 18.4 | Run workflow: the three Stage 17 commands from the UI, guarded, new run folders only | READY |
| 18.5 | Experiments, knowledge and cross-testing pages (matrix, sweep of your datasets) | READY |
| 18.6 | One-stop status, self-test, read-only agent tools, `/ui` command, close-out | READY |
| 18.7 to 18.38 | [Chat page](CHAT.md), added after Stage 18 was closed: slash commands, context files, image classification, notebooks | Installed |

To use the web pages together with the chat page:

```powershell
.\.venv\Scripts\python.exe -m src.ui.chat --root "D:\my-data"
```

Then open http://127.0.0.1:8765/chat. The Phase 18.7 to 18.38 tests passed on the
project machine (189 chat and UI tests, 2 skipped, 2026-12-23).

## Phase 18.1 - Local Read-Only Web Interface

Status: READY. Needs Stage 17 installed. Package `src/ui`
(`state.py`, `pages.py`, `server.py`, `cli.py`).

```
python -m src.ui overview [--json]      # reads only
python -m src.ui check                  # reads only
python -m src.ui serve [--port 8765]    # reads only; open http://127.0.0.1:8765/
python -m src.ui render --output NEW.html   # writes ONE new file (refused if it exists)
```

Safety: the server listens on 127.0.0.1 only, answers GET/HEAD only (POST,
PUT, DELETE, PATCH return 405), serves no files from disk (only the
dashboard, `/api/overview` and `/api/health`), rejects other Host names,
escapes all text and sends a Content-Security-Policy without scripts.

## Phase 18.2 - Dataset and Competition Pages

Status: READY. Needs Phase 18.1 installed. New `src/ui/datasets.py`; `pages.py`,
`server.py`, `cli.py` and `__init__.py` are replaced by their 18.2 versions.

```
python -m src.ui datasets [--data DIR] [--json]           # reads only
python -m src.ui dataset --path REL.csv [--data DIR]      # reads only
python -m src.ui competitions [--json]                    # reads only
python -m src.ui serve --data DIR                         # adds /datasets, /datasets/view?path=, /datasets/sweep, /competitions and /api/... twins
```

The data folder is `<repo>\data` unless `--data` is given. A dataset can only
be named if the Phase 17.5 discovery found it under that folder, so `..`,
absolute and drive paths simply return 404. The pages show column names,
counts, modality, detected target and task, and the PASS/WARN/FAIL checks,
never a cell value. Competition files are read from `config\competitions`
(backup files are skipped; a broken file shows an error line). Nothing is
written.

## Phase 18.3 - Model Pages

Status: READY. Needs Phase 18.2 installed. New `src/ui/models.py`; `pages.py`,
`server.py`, `cli.py` and `__init__.py` are replaced by their 18.3 versions.

```
python -m src.ui families [--modality M] [--task T] [--data-size S] [--json]   # reads only
python -m src.ui installed [--models DIR] [--json]                             # reads only
python -m src.ui check-model --key KEY [--models DIR]                          # reads only; re-hashes ONE model
python -m src.ui hardware [--json]                                             # reads only; may run nvidia-smi
python -m src.ui serve --models DIR      # adds /models, /models/families, /models/installed, /models/check?key=, /models/hardware, /api/models/...
```

The models folder is `<repo>\models` unless `--models` is given. The family
list and baselines come from the Stage 11 knowledge base (static data). The
installed view reads the Stage 12 registry file and folder sizes; it hashes
nothing. `check` re-hashes the files of the ONE model you name, which can
take a while for a large model. The hardware view uses the Stage 10 local
detector (CPU, RAM, free disk, NVIDIA GPUs through `nvidia-smi` if present).
Nothing goes online and nothing is downloaded, installed, registered or removed.

## Phase 18.4 - Run Workflows from the UI

Status: READY. Needs Phase 18.3 installed. New `src/ui/jobs.py`; `pages.py`,
`server.py`, `cli.py` and `__init__.py` are replaced by their 18.4 versions.
This is the FIRST phase of Stage 18 that can write, and only when you ask.

```
python -m src.ui serve                       # still read-only (starting jobs is refused with 403)
python -m src.ui serve --allow-run [--runs DIR]   # the page can start jobs; WRITES into <repo>\runs\ui (or --runs)
python -m src.ui runs [--runs DIR] [--json]        # reads only
python -m src.ui run-status --id JOB [--json]      # reads only
```

Jobs are a fixed list of the Stage 17 commands, no free-form command line:
`crosstest-make` (write the synthetic datasets), `crosstest-run` (run the
scenarios on a finished make job, with optional guard and repeat) and
`sweep` (read-only compatibility check of your data folder, report written
to the job folder). Each job gets its own NEW folder `<runs>\<date-time>-<kind>-NNN\`
with `job.json`, `log.txt` and what the command writes (`out\` or
`report.json`); the existing Stage 17 commands themselves refuse a folder
that exists. The UI never writes anywhere else. One job at a time; a job
that runs too long (30 minutes) is stopped; "Cancel" stops it.

Safety of starting a job: it needs `--allow-run`, a POST from this same
server (Origin and Host checked, forms only), and the random token that this
server prints only inside its own pages. Anything else gets 403. The server
still listens on 127.0.0.1 only and nothing goes online. After a restart a
job that was running is shown as `interrupted`. Windows note: the commands
run with the same Python that runs the UI.

## Phase 18.5 - Experiment, Knowledge and Cross-Test Pages

Status: READY. Needs Phase 18.4 installed. New `src/ui/records.py`; `pages.py`,
`server.py`, `cli.py` and `__init__.py` are replaced by their 18.5 versions.
Everything in this phase only reads.

```
python -m src.ui experiments --registry DIR [--json]                  # Stage 15 registry: items, chain check
python -m src.ui knowledge --graph DIR [--vault DIR] [--json]         # Stage 16 graph and vault status
python -m src.ui crosstest [--runs DIR] [--run JOB] [--compare BASE OTHER] [--json]   # Stage 17 runs started from the UI
python -m src.ui serve --registry DIR --graph DIR --vault DIR   # adds /experiments, /experiments/view?id=, /knowledge, /knowledge/find, /crosstest, /crosstest/matrix?job=, /crosstest/compare?base=&other=
```

Folders are given once when the server starts; a page never takes a folder
from the request, so a link cannot point it at another place. Without
`--registry` or `--graph` the page says it is not set. Experiment items are
shown without the text of your notes (only how many there are), and the
knowledge pages show what Stage 16 already shows (counts, vault status,
search), never the "My notes" text. The cross-test pages read the finished
`crosstest-run` jobs of the runs folder by job id: the catalog coverage, the
modality x task result matrix with edge cases, and the comparison of two runs
(SAME, IMPROVED, REGRESSION or DIFFERENT_FIXTURES). Nothing is written, run,
trained or uploaded; an unexpected error shows only its type, never a path.

## Phase 18.6 - One-Stop Status, Agent Tools and Orchestrator (Stage 18 close-out)

Status: READY. Needs Phase 18.5
installed. New `src/ui/status.py`, agent tools `src/agent/ui_tools.py` and the
`/ui` command of the orchestrator; `src/ui/cli.py` and `src/ui/__init__.py`
are replaced by their 18.6 versions; `src/agent/tools.py` and
`src/orchestrator/app.py` get anchored patches.

```
python -m src.ui status [--repo DIR] [--data DIR] [--models DIR] [--runs DIR] [--registry DIR] [--graph DIR] [--vault DIR] [--json]   # reads only
python -m src.ui selftest [same folder options] [--json]    # exit code 1 on FAIL
```

`status` shows the stage count, the data, models and runs folders, the
competitions and whether the experiment registry and knowledge graph are
set, with next steps. `selftest` starts the server on a free loopback port
with a temporary runs folder and checks that every read-only page answers,
that starting a job is refused while jobs are off, that writes, foreign Host
names and path traversal are refused, that the token is not shown, and that
nothing was written to the runs folder. It starts no job, runs no model and
no program (the hardware page is not requested) and removes its temporary
folder. Pages that need a folder you did not give are skipped.

Agent tools (read-only, opt-in with `include_ui=True`, paths inside the
allowed roots only): `ui_overview`, `ui_status`, `ui_datasets`. The
orchestrator enables them and adds `/ui <command> [options]`, which runs the
same CLI (`/ui status`, `/ui selftest`, `/ui serve`, ...). `/ui serve`
opens http://127.0.0.1:8765/ and stops with Ctrl+C; without `--allow-run` it
only reads.

A chat page was left out of Stage 18 at its close-out and added later as
Phase 18.7 (see [CHAT.md](CHAT.md)). The reasons at that time: the agent already has its own command (`/agent`) with the LLM settings
of `config\app.json`; a web page that talks to the model would add a second
way to reach it, with its own token handling and model errors, and it
cannot be tested offline. The read-only agent tools above let that agent
answer questions about the interface instead.

Stage 18 limits: the pages were tested with synthetic and small data; the
hardware page runs `nvidia-smi` when present and is not part of the
self-test; jobs are limited to the three Stage 17 commands (training,
prediction and submission still run from their own commands and the agent);
there is no login because the server only listens on 127.0.0.1 and writing
needs `--allow-run` plus a per-server token.
