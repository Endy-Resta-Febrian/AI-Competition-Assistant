# Model Installation & Local Runtime (Stage 12)

Stage 12 takes the decision recorded in Stage 11 (`model_decision.json` +
`install_manifest.json`) and makes the model usable on this machine. It
is the first stage that may download files, so every step is explicit,
checked first, and limited to what the manifest names.

Status: IN PROGRESS (NOT READY). `README.md` and `docs/ROADMAP.md` are
not changed by the Phase 12.x installers; Stage 12 can only be marked
READY by a separate mark script after the last phase passes a full
regression. Stage 11 should be READY first (`mark_stage11_ready`).

## Stage 12 plan

| Phase | Content | Status |
|---|---|---|
| 12.1 | Pre-flight: verify the decision folder, check disk, destination, gated token, local weights, downloader (no download) | DRAFT |
| 12.2 | Local model registry and reuse of weights already on disk | PLANNED |
| 12.3 | Controlled download with `huggingface_hub` (dry-run first, manifest file patterns only, pinned revision, hash check) | PLANNED |
| 12.4 | Integrity check and smoke test of the installed model | PLANNED |
| 12.5 | List, safe removal and cache clean-up | PLANNED |
| 12.6 | Combined report, agent tools, `/model-install`, Stage 12 close-out | PLANNED |

## Phase 12.1 - Install Pre-flight

Module `src/model_installation/preflight.py` (`preflight`, `evaluate`,
`safe_destination`, `write_preflight`, `render_preflight`). No network;
nothing is downloaded or written into the models folder.

`preflight` first runs Stage 11's `verify_decision` (manifest,
recommendation and report hashes). A folder that does not verify is
BLOCKED. Then:

| Check | Passes when |
|---|---|
| `manifest_matches` | the manifest has a known schema and status (`PENDING_STAGE_12` or `NOTHING_TO_DOWNLOAD`) and names the same model and revision as the decision |
| `revision_pinned` | Hub model: 40-character commit sha (FAIL otherwise); local model: not applicable |
| `repo_id_safe` | the repo id is a plain `owner/name`; the target `<models-dir>/<owner>--<name>/<revision>` stays inside the models folder |
| `destination` | the target folder is new or empty |
| `disk_space` | free space is at least the estimated download times `--disk-margin` (default 1.25); an unknown estimate is a WARN |
| `gated_access` | not gated, or `HF_TOKEN` / `HUGGING_FACE_HUB_TOKEN` is set (only its presence is checked; the value is never stored); unknown gating is a WARN |
| `local_weights` | local model: the folder has `.safetensors` files (only `.bin` / `.pt` is a WARN: pickle files can run code) |
| `downloader` | `huggingface_hub` can be imported (WARN if missing; needed from Phase 12.3) |
| `dependencies` | baseline: its Python packages can be imported (WARN if not) |

Overall result: `READY_TO_DOWNLOAD`, `REUSE_LOCAL`, `NOTHING_TO_INSTALL`
(baseline) or `BLOCKED` (any FAIL). Output with `--output-dir` (new or
empty folder): `install_preflight.json` and `install_preflight.md`,
written with LF line endings.

```powershell
.\.venv\Scripts\python.exe -m src.model_installation preflight --decision reports\model_decisions\image_cls --models-dir models
.\.venv\Scripts\python.exe -m src.model_installation preflight --decision reports\model_decisions\image_cls --models-dir models --output-dir reports\model_install\image_cls_preflight
```

Exit code 2 means BLOCKED or an error. A passing pre-flight is not a
download: Phase 12.3 will download only after an explicit command.

## Phase 12.2 - Local Model Registry and Reuse of Weights

Status: DRAFT. Needs Phase 12.1 installed.

Module `src/model_installation/registry.py`. No network; nothing is
copied or downloaded.

`register` records weights that already exist on disk in
`<models-dir>/registry.json` (`aica-model-registry/1`). The entry points
at the existing folder and fixes its content: every file with size and
SHA-256, the format, the license recorded at decision time, and the hash
of the install manifest of the decision.

Rules:

- only a decision whose pre-flight (12.1) is `REUSE_LOCAL` can be
  registered (a decision folder that does not verify, or a model that
  still has to be downloaded, is refused);
- a folder with only pickle weights (`.bin` / `.pt`) is refused unless
  `--allow-pickle` is given: pickle files can run code when loaded;
- the same `repo_id@revision` cannot be registered twice;
- `registry.json` is replaced atomically and written with LF line endings;
- `--dry-run` hashes and checks but writes nothing.

`check` re-hashes the registered files and reports a missing folder,
missing files, extra files, a changed size, or changed content (exit
code 2). Run it before a model is used.

```powershell
.\.venv\Scripts\python.exe -m src.model_installation register --decision reports\model_decisions\image_cls --models-dir models --dry-run
.\.venv\Scripts\python.exe -m src.model_installation register --decision reports\model_decisions\image_cls --models-dir models
.\.venv\Scripts\python.exe -m src.model_installation list --models-dir models
.\.venv\Scripts\python.exe -m src.model_installation check --models-dir models --model facebook/convnext-tiny-224
```

### Stage 12 phase status

| Phase | Content | Status |
|---|---|---|
| 12.1 | Install pre-flight | DRAFT |
| 12.2 | Local model registry and reuse of weights | DRAFT |
| 12.3 | Controlled download with `huggingface_hub` | PLANNED |
| 12.4 | Integrity check and smoke test | PLANNED |
| 12.5 | List, safe removal, cache clean-up | PLANNED |
| 12.6 | Combined report, agent tools, `/model-install`, close-out | PLANNED |

## Phase 12.3 - Controlled Download with huggingface_hub

Status: DRAFT. Needs Phase 12.2 installed. The only phase of Stage 12
that can use the network, and only with `--online`.

Module `src/model_installation/download.py` (`install_model`). The
library `huggingface_hub` is imported only when the network is used
(`pip install huggingface_hub` into the project environment first).

Three levels, each explicit:

| Command | Network | Writes |
|---|---|---|
| `download --decision DIR` | none | nothing (plan from the manifest) |
| `download --decision DIR --online` | Hub API: file list of the pinned revision (metadata only) | nothing |
| `download --decision DIR --online --execute` | downloads exactly the listed files | `<models-dir>/<owner>--<name>/<revision>` and `registry.json` |

Rules:

- the Phase 12.1 pre-flight must be `READY_TO_DOWNLOAD` (decision
  verified, pinned revision, empty destination, disk space, token for a
  gated model);
- the Hub must report the same commit sha as the pinned revision;
- files are chosen from the manifest patterns; `.safetensors` first.
  Pickle weights (`.bin` / `.pt`) only when the revision has no
  safetensors and `--allow-pickle` is given;
- unsafe file names (`..`, absolute, backslash, drive) are refused;
- the real total size is checked against free disk space (times
  `--disk-margin`) and `--max-gb`;
- `HF_HUB_OFFLINE=1` makes `--online` refuse;
- the download goes to `<revision>.partial`; every file is checked (size;
  SHA-256 for LFS files, git blob id for the others), unexpected files
  are an error, then the folder is moved into place and registered
  (Phase 12.2). On any failure the partial folder is removed and nothing
  is registered;
- a token (`HF_TOKEN` / `HUGGING_FACE_HUB_TOKEN`) goes to the Hub only;
  it is never written to a file and is removed from error messages.

```powershell
.\.venv\Scripts\python.exe -m pip install huggingface_hub
.\.venv\Scripts\python.exe -m src.model_installation download --decision reports\model_decisions\image_cls --models-dir models
.\.venv\Scripts\python.exe -m src.model_installation download --decision reports\model_decisions\image_cls --models-dir models --online
.\.venv\Scripts\python.exe -m src.model_installation download --decision reports\model_decisions\image_cls --models-dir models --online --execute --max-gb 5
```

The delivery tests use a fake Hub API and downloader; the real
`huggingface_hub` calls were not exercised in the delivery sandbox.

### Stage 12 phase status

| Phase | Content | Status |
|---|---|---|
| 12.1 | Install pre-flight | DRAFT |
| 12.2 | Local model registry and reuse of weights | DRAFT |
| 12.3 | Controlled download with `huggingface_hub` | DRAFT |
| 12.4 | Integrity check and smoke test | PLANNED |
| 12.5 | List, safe removal, cache clean-up | PLANNED |
| 12.6 | Combined report, agent tools, `/model-install`, close-out | PLANNED |

## Phase 12.4 - Integrity Check and Smoke Test

Status: DRAFT. Needs Phase 12.3 installed.

Module `src/model_installation/verify.py` (`verify_model`,
`read_safetensors_header`). Read-only: no network, no inference, no
model code is run.

`verify --models-dir models [--model KEY] [--smoke] [--record]
[--output-dir DIR]` checks one registered model (or all):

| Check | Passes when |
|---|---|
| `files_unchanged` | every registered file still has its size and SHA-256 |
| `safetensors_header` | each `.safetensors` file has a valid header: bounded length, JSON, every tensor's byte range inside the file and equal to shape x dtype size, no overlaps (a truncated download fails); unknown dtypes are a WARN; tensor and parameter counts are reported |
| `config` | `config.json` is a JSON object (`model_type`, `architectures` are reported); a missing file is a WARN |
| `code_files` | no `.py` files; otherwise WARN: never load with `trust_remote_code` unless reviewed |
| `pickle_weights` | no `.bin` / `.pt` files; otherwise WARN |
| `smoke_load` | only with `--smoke`: the `safetensors` library opens each file, its tensor names equal the header's, and the smallest tensor of each file loads. SKIP when `safetensors` is not installed or an earlier check failed |

Overall: `VERIFIED`, `VERIFIED_WITH_WARNINGS` or `FAILED` (exit code 2).
`--record` saves the result (`last_verified`) in the registry entry;
`--output-dir` writes `model_verification.json` / `.md` (LF).

The smoke test reads weights; it does not build the model or run an
inference. That belongs to Stage 13. The delivery tests use a fake
`safetensors` handle; the real library was not run in the sandbox.

```powershell
.\.venv\Scripts\python.exe -m src.model_installation verify --models-dir models
.\.venv\Scripts\python.exe -m src.model_installation verify --models-dir models --model facebook/convnext-tiny-224@<revision> --smoke --record
```

### Stage 12 phase status

| Phase | Content | Status |
|---|---|---|
| 12.1 | Install pre-flight | DRAFT |
| 12.2 | Local model registry and reuse of weights | DRAFT |
| 12.3 | Controlled download with `huggingface_hub` | DRAFT |
| 12.4 | Integrity check and smoke test | DRAFT |
| 12.5 | List, safe removal, cache clean-up | PLANNED |
| 12.6 | Combined report, agent tools, `/model-install`, close-out | PLANNED |

## Phase 12.5 - Usage, Safe Removal and Clean-up

Status: DRAFT. Needs Phase 12.4 installed.

Module `src/model_installation/manage.py` (`disk_usage`, `remove_model`,
`clean_leftovers`). No network. Nothing outside the models folder is
ever deleted.

| Command | What it does |
|---|---|
| `usage --models-dir models` | size of every registered model (and whether its folder is missing), interrupted downloads, and folders that are not in the registry |
| `remove --models-dir models --model KEY` | dry run: shows what would be deleted |
| `remove ... --execute --confirm KEY` | deletes; `--confirm` must be the exact registry key (`repo_id@revision`) |
| `clean --models-dir models` | lists leftovers; `--execute` removes interrupted downloads (`*.partial`) and a stale `registry.json.tmp` |

Rules for `remove`:

- a model that Stage 12 downloaded (`source: hub`) has its folder
  deleted, and only if the registered path is exactly
  `<models-dir>/<owner>--<name>/<revision>`, is not a link, and contains
  no file that is missing from the registry (`--allow-extra` overrides
  that last rule and deletes them too);
- weights that were only registered in place (`source: local`, Phase
  12.2) are NEVER deleted: only the registry entry is removed;
- the registry entry is removed after the files; every removal and clean
  is appended to `<models-dir>\removal_log.jsonl`.

`clean` never deletes folders that are not in the registry (orphans): they
may be your own files, so they are only reported.

```powershell
.\.venv\Scripts\python.exe -m src.model_installation usage --models-dir models
.\.venv\Scripts\python.exe -m src.model_installation remove --models-dir models --model facebook/convnext-tiny-224@<revision>
.\.venv\Scripts\python.exe -m src.model_installation remove --models-dir models --model facebook/convnext-tiny-224@<revision> --execute --confirm facebook/convnext-tiny-224@<revision>
.\.venv\Scripts\python.exe -m src.model_installation clean --models-dir models --execute
```

### Stage 12 phase status

| Phase | Content | Status |
|---|---|---|
| 12.1 | Install pre-flight | DRAFT |
| 12.2 | Local model registry and reuse of weights | DRAFT |
| 12.3 | Controlled download with `huggingface_hub` | DRAFT |
| 12.4 | Integrity check and smoke test | DRAFT |
| 12.5 | Usage, safe removal, clean-up | DRAFT |
| 12.6 | Combined report, agent tools, `/model-install`, close-out | PLANNED |

## Phase 12.6 - One-Stop Report, Agent Tools and Orchestrator

Status: DRAFT. Needs Phase 12.5 installed. Stage 12 becomes READY only
through the separate `mark_stage12_ready` script after a passing full
regression (and Stage 11 READY first).

### One-stop report

`python -m src.model_installation report` (module
`src/model_installation/pipeline.py`, `run_install_report`) takes a
Stage 11 decision folder and writes, into a new or empty folder,
`stage12_report.json` and `stage12_summary.md`:

1. the pre-flight (12.1);
2. a model that must be downloaded: the offline plan, with `--online` the
   exact file list (metadata only), with `--online --execute` the
   download (12.3), nothing else;
3. weights already on disk: registered only with `--register-local`
   (12.2; copies nothing);
4. when the model is in the registry afterwards: the integrity check and,
   with `--smoke`, the smoke test (12.4), read-only.

Status: `BLOCKED`, `READY_TO_DOWNLOAD`, `INSTALLED`, `REGISTERED_LOCAL`,
`REUSE_LOCAL`, `NOTHING_TO_INSTALL` or `INSTALLED_BUT_FAILED_VERIFICATION`
(exit code 2 for the blocked and failed ones). The summary names the exact
next command.

```powershell
.\.venv\Scripts\python.exe -m src.model_installation report --decision reports\model_decisions\image_cls --models-dir models --output-dir reports\stage12\image_cls
.\.venv\Scripts\python.exe -m src.model_installation report --decision reports\model_decisions\image_cls --models-dir models --online --execute --smoke --output-dir reports\stage12\image_cls_install
```

### Agent tools (read-only, opt-in)

`create_default_tool_registry(include_model_installation=True)` adds
(`src/agent/model_installation_tools.py`):

| Tool | What it does |
|---|---|
| `check_install_readiness` | the 12.1 pre-flight of a decision folder |
| `list_installed_models` | the registry of a models folder |
| `verify_installed_model` | integrity check (and optional smoke load); saves nothing |
| `model_disk_usage` | sizes, interrupted downloads, unregistered folders |

All paths must be inside the allowed roots (`PermissionError`
otherwise). No tool uses the network, downloads, deletes or registers.

### Orchestrator

`/model-install preflight|report|download|register|list|check|verify|usage|remove|clean [opsi]`
runs the Stage 12 CLI inside the assistant (exit code 2 is shown as
"berhenti (kode 2)"). A download still needs `--online --execute`.

### Stage 12 phase status

| Phase | Content | Status |
|---|---|---|
| 12.1 | Install pre-flight | DRAFT |
| 12.2 | Local model registry and reuse of weights | DRAFT |
| 12.3 | Controlled download with `huggingface_hub` | DRAFT |
| 12.4 | Integrity check and smoke test | DRAFT |
| 12.5 | Usage, safe removal, clean-up | DRAFT |
| 12.6 | One-stop report, agent tools, orchestrator | DRAFT |

All phases become READY together when `mark_stage12_ready` is run with a
passing full regression. Known limits: the real `huggingface_hub` and
`safetensors` calls were not exercised in the delivery sandbox (fake
Hub, downloader and tensor handle in the tests); the smoke test reads
weights but does not build the model or run inference (Stage 13).
