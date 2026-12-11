# Notebook & Experiment Management (Stage 15)

Stage 15 keeps track of what was done and why a result can be trusted,
and turns the records of Stages 13 and 14 into notebooks. Scope decision
(Stage 15 start): notebooks are only written, never executed by the tool;
you open and run them yourself. Everything is local: no tracker service,
no cloud, no network. Test labels are never used.

Status: IN PROGRESS (NOT READY). `README.md` and `docs/ROADMAP.md` are
not changed by the Phase 15.x installers; Stage 15 can only be marked
READY by a separate mark script after the last phase passes a full
regression. Stage 14 is READY.

## Stage 15 plan

| Phase | Content | Status |
|---|---|---|
| 15.1 | Experiment registry: runs, predictions, submissions, environment, tags, notes | DRAFT |
| 15.2 | Reproducibility manifest and verification | PLANNED |
| 15.3 | Notebook generation from records (run report, prediction and submission notebooks) | PLANNED |
| 15.4 | Notebook validation and guard (valid JSON, no secrets, no absolute paths, no test labels) | PLANNED |
| 15.5 | Lineage (data, split, run, prediction, submission, ledger), queries, stale records | PLANNED |
| 15.6 | Combined report, read-only agent tools, `/experiments` command, close-out | PLANNED |

## Phase 15.1 - Experiment Registry

Modules `src/experiment_management/registry.py` and `environment.py`.
Standard library only (the hardware part of the environment uses the local
Stage 10 detector). The registry reads the folders it indexes and changes
nothing there.

```powershell
.\.venv\Scripts\python.exe -m src.experiment_management env
.\.venv\Scripts\python.exe -m src.experiment_management sync --registry artifacts\experiments --runs-root artifacts\runs --predictions-root artifacts\predictions
.\.venv\Scripts\python.exe -m src.experiment_management scan --registry artifacts\experiments --runs-root artifacts\runs --predictions-root artifacts\predictions
.\.venv\Scripts\python.exe -m src.experiment_management register --registry artifacts\experiments --kind run --path artifacts\runs\tabular\demo\<run folder>
.\.venv\Scripts\python.exe -m src.experiment_management tag --registry artifacts\experiments --item run-0123456789ab --add baseline keep
.\.venv\Scripts\python.exe -m src.experiment_management note --registry artifacts\experiments --item run-0123456789ab --text "first honest baseline"
.\.venv\Scripts\python.exe -m src.experiment_management list --registry artifacts\experiments --tag baseline
.\.venv\Scripts\python.exe -m src.experiment_management show --registry artifacts\experiments --item run-0123456789ab
.\.venv\Scripts\python.exe -m src.experiment_management verify --registry artifacts\experiments
```

### What is stored

A registry folder holds `registry.jsonl` (one JSON line per event) and
`environments\<sha256>.json` (an environment record, kept once per distinct
environment). Events: `registered` (first time), `updated` (the item's state
changed: a run finished, a submission was validated), `tagged`, `noted`.

An item is a Stage 13 run folder (`run-...`), a Stage 14 prediction folder
(`prediction-...`) or a Stage 14 submission folder (`submission-...`). Its
id comes from the hashes that identify it, not from its path, so moving a
folder does not create a new item. For each item the registry keeps the facts
that matter (status, modality, task, dataset, model, seed, the spec,
manifest, validation summary, checkpoint and predictions hashes, validation
score, the guard's decision) and a `state_sha` of them. `scan` lists items that
are new, changed since the registry last saw them, invalid (the folder breaks
its own contract), or missing (registered under a scanned root, gone now). It
writes nothing; `sync` registers the new and changed ones with one environment
capture.

### Environment

`env` prints what a result depended on: Python and platform, the versions of
the libraries the project uses (`numpy`, `pandas`, `scikit-learn`, `torch`,
`transformers`, ...), the git commit, branch and whether the tree was dirty
(only when the folder is a git checkout and git is installed), and the
hardware (CPU cores, RAM, NVIDIA GPUs). The hash leaves out the capture time,
so the same machine gives the same hash. `diff_environments` lists the
differences that can change a result.

### Tamper evidence

Every line has `seq`, `prev_sha` and `entry_sha`. `verify` (and `list`)
report an edited, removed, reordered or malformed line, and nothing is
appended to a registry that does not verify.

### Known limits

The registry indexes what exists; it does not decide whether an experiment
is good. Phase 15.2 adds the reproducibility check, and nothing here runs a
notebook or a training.

Tests: `tests/test_experiment_management_registry.py` (16 tests).

## Phase 15.2 - Reproducibility Manifest and Verification

Status: DRAFT. Needs Phase 15.1 installed. Module
`src/experiment_management/reproducibility.py`. Nothing is trained,
predicted, uploaded or executed; no network is used. Test labels are never
used.

```powershell
.\.venv\Scripts\python.exe -m src.experiment_management manifest --kind run --path artifacts\runs\<run> --output artifacts\manifests\<run>.json
.\.venv\Scripts\python.exe -m src.experiment_management manifest --kind prediction --path <prediction folder> --output artifacts\manifests\<prediction>.json
.\.venv\Scripts\python.exe -m src.experiment_management manifest --kind submission --path <prediction folder>\submissions\sub1 --output artifacts\manifests\sub1.json
.\.venv\Scripts\python.exe -m src.experiment_management verify-manifest --manifest artifacts\manifests\<run>.json
.\.venv\Scripts\python.exe -m src.experiment_management reproduce-steps --manifest artifacts\manifests\<run>.json
```

### Manifest

One JSON file (`aica-repro-manifest/1`) per run, prediction or submission:
the files that went in and came out, each with its size and SHA-256
(`run_spec`, `dataset_manifest`, `checkpoint`, `test_predictions`,
`sample_submission`, ...), the seeds, the settings, the model, the embedded
spec, the environment (Python, packages, git commit, hardware) and its
hash, and the list of gaps. `manifest` writes a new file only; it refuses
to overwrite one.

### Gaps

A gap is something that makes reproduction weaker, stated instead of
hidden. Severities: INFO (GPU results can differ), WARN (git tree dirty or
missing, pretrained model files not hashed, no checkpoint, determinism never
checked, submission never validated, item not COMPLETED), FAIL (the
predictor gave different answers for the same rows).

### Verify

`verify-manifest` re-hashes every file and captures the current
environment. Verdicts:

- `MATCH`: every file is identical and the environment is the same
- `INPUTS_MATCH_ENVIRONMENT_DIFFERS`: files identical, environment differs
  (the differences are listed; the result may still change)
- `INPUTS_CHANGED`: a file is missing or has a different SHA-256
- `INCOMPLETE`: a FAIL gap exists, so a match cannot be claimed

A file that was missing when the manifest was made is `NOT_RECORDED`, never
OK. The command exits 0 for the first two verdicts and 2 otherwise.
`reproduce-steps` prints ordered text steps; it runs none of them.

## Phase 15.3 - Notebooks from Records

Status: DRAFT. Needs Phase 15.2 installed. Module
`src/experiment_management/notebooks.py`. A notebook is only WRITTEN: the
tool never executes it, starts no kernel and no process, and uses no
network. Test labels are never read.

```powershell
.\.venv\Scripts\python.exe -m src.experiment_management notebook --kind run --path artifacts\runs\<run> --output artifacts\notebooks\<run>.ipynb
.\.venv\Scripts\python.exe -m src.experiment_management notebook --kind prediction --path <prediction folder> --output artifacts\notebooks\<prediction>.ipynb
.\.venv\Scripts\python.exe -m src.experiment_management notebook --kind submission --path <prediction folder>\submissions\sub1 --output artifacts\notebooks\sub1.ipynb
```

Then open the file in Jupyter (started in the notebook's own folder) and
run the cells yourself.

### What a notebook contains

- a title with the registry item, the folder and the environment hash
- a setup cell that locates the folder relative to the notebook
- a file check: every file the record was made from, with the SHA-256
  recorded when the notebook was written, reported as OK, CHANGED, MISSING
  or NOT_RECORDED
- an environment check: recorded Python, package versions and git commit
  against the ones now
- the known gaps of the manifest (Phase 15.2), as text
- cells for the item itself: a run (metadata, validation summary,
  validation predictions), a prediction (metadata, determinism check,
  prediction table, class counts, probabilities) or a submission (record,
  validation status, the file head)

### Rules

- the notebook is a new file only; an existing file is never overwritten
- paths inside it are relative to its folder; no absolute path, no user
  name; the file is ASCII JSON with LF
- cells have no outputs and `executed` is false
- cells only read and print; none writes a file, calls a program or uses
  the network, and prediction and submission notebooks open only
  prediction files, never labels
- if the notebook and the folder are on different drives, it is refused

## Phase 15.4 - Notebook Validation and Guard

Status: DRAFT. Needs Phase 15.3 installed. Module
`src/experiment_management/notebook_guard.py`. A notebook is checked as
text: it is never executed, imported or started, and no network is used.

```powershell
.\.venv\Scripts\python.exe -m src.experiment_management notebook-check --notebook artifacts\notebooks\<run>.ipynb
.\.venv\Scripts\python.exe -m src.experiment_management notebook-check --notebook a.ipynb b.ipynb --report artifacts\notebooks\guard.json
```

Works on notebooks made by Phase 15.3 and on any other `.ipynb`.
`notebook` (Phase 15.3) now runs the guard before it writes: a notebook that
fails is not written.

### Checks

- structure: readable JSON, nbformat 4, at least one cell, known cell types,
  unique cell ids, size limits
- secrets: token and key shapes (GitHub, OpenAI/Anthropic style, Hugging
  Face, AWS, Google, Slack, bearer tokens, private key blocks, Kaggle
  credentials, `password = "..."` style assignments) in cells, outputs and
  metadata. The value is never printed or written to a report.
- absolute paths: drive letters, `/home`, `/Users`, UNC paths, in cells,
  outputs and metadata (they reveal user and machine names)
- test labels: code cells that use names or strings such as `y_true`,
  `y_test`, `test_labels`, `solution`, `ground_truth`, a label or answer
  file, or a `fit` call involving test data
- risky cells: writing a file, deleting, starting a program, the network,
  shell magics (`!`, `%`)
- outputs: cells that carry outputs or an execution count

### Verdicts

`PASS`, `PASS_WITH_WARNINGS` and `FAIL`. A notebook made by this tool is
held to the strict rules: a write, program, network or output finding is a
FAIL. Any other notebook gets a WARN for those, but a secret, an absolute
path or a test-label finding is a FAIL for every notebook. A notebook that
cannot be read, or has no cells, is a FAIL. The command exits 2 if any
notebook fails. `--report` writes the findings to a new JSON file; it never
overwrites one.

## Phase 15.5 - Lineage, Tag Queries and Stale Records

Status: DRAFT. Needs Phase 15.4 installed. Module
`src/experiment_management/lineage.py`. All three commands only read: the
registry, the folders it indexes and, if given, the submission ledger.
Nothing is written, run or sent, and no network is used.

```powershell
.\.venv\Scripts\python.exe -m src.experiment_management lineage --registry artifacts\registry
.\.venv\Scripts\python.exe -m src.experiment_management lineage --registry artifacts\registry --item <item> --ledger artifacts\ledger\ledger.jsonl
.\.venv\Scripts\python.exe -m src.experiment_management query --registry artifacts\registry --tag-all good --tag-not draft --kind run
.\.venv\Scripts\python.exe -m src.experiment_management query --registry artifacts\registry --descends-from <run item>
.\.venv\Scripts\python.exe -m src.experiment_management stale --registry artifacts\registry --ledger artifacts\ledger\ledger.jsonl
```

### Lineage

A graph made from ids and hashes recorded in the registry, never from folder
names: data (by manifest hash) to run (`trained_on`), test data to
prediction (`test_data`), run to prediction (`source_run`), blend component
to blend (`blend_component`), prediction to submission (`predictions`). A
submission also shows what the ledger says (prepared, submitted, scored and
the public scores). A parent that is not in the registry is listed as
unresolved, not guessed. A link is marked stale when the parent changed
after the child was made (the run's spec, or the prediction file).
`--json` prints the graph or the family of one item.

### Query

`query` finds items by `--tag-all`, `--tag-any`, `--tag-not`, `--kind`,
`--status`, `--text` (in the name, id or notes) and `--descends-from ITEM`.
Every given condition must match.

### Stale records

`stale` re-reads each registered folder and reports one status per item:

- `CURRENT`: the folder still matches its record and its parents
- `STALE`: the folder changed since it was registered (run `sync`), or a
  parent link is stale, or a parent is itself stale, missing or invalid
- `MISSING`: the folder is not there
- `INVALID`: the folder no longer passes its own checks
- `UNLINKED`: the folder is fine but a parent is not in the registry

It also lists ledger submissions that are not in the registry and
submissions the ledger calls submitted whose validation is not READY now.
The command exits 2 if any item is STALE, MISSING or INVALID, or if the
registry or ledger does not verify. An item whose folder cannot be read is
never reported CURRENT.

## Phase 15.6 - One-Stop Report, Agent Tools and Orchestrator (Stage 15 close-out)

Status: DRAFT. Needs Phase 15.5 installed. Modules
`src/experiment_management/pipeline.py` and
`src/agent/experiment_management_tools.py`, the `/experiments` command and
the opt-in `include_experiments=True` agent tools. Everything only reads
or writes new files; nothing is trained, predicted, executed or uploaded and
no network is used. Test labels are never used.

```powershell
.\.venv\Scripts\python.exe -m src.experiment_management report --registry artifacts\registry --output-dir artifacts\reports\stage15 --manifests artifacts\manifests --notebooks artifacts\notebooks --ledger artifacts\ledger\ledger.jsonl --runs-root artifacts\runs --predictions-root artifacts\predictions
```

In the orchestrator the same commands are `/experiments <command> [options]`
(for example `/experiments report --registry ...`).

### The report

`report` writes `stage15_report.json` and `stage15_summary.md` into a new or
empty folder and prints a status and the exact next command. It shows the
registry (items by kind, status and tag, chain check), what is on disk but
not registered, lineage (links, unresolved parents, stale links), stale,
missing and invalid records, every manifest verified against the files and
machine now, and every notebook checked by the guard. Statuses, in the
order they are decided:

- `PROBLEMS`: the registry or ledger chain does not verify, a notebook fails
  the guard, or a manifest is INCOMPLETE
- `NO_ITEMS`: nothing is registered yet
- `NEEDS_SYNC`: new or changed folders under `--runs-root` or
  `--predictions-root`
- `STALE_RECORDS`: a record no longer matches its folder, a link is stale,
  or a manifest says INPUTS_CHANGED
- `NEEDS_MANIFESTS` and `NEEDS_NOTEBOOKS`: only when `--manifests` or
  `--notebooks` is given and some item has none
- `UP_TO_DATE`: records, manifests and notebooks agree with the folders

### Agent tools (read-only, opt-in)

`experiment_registry_status`, `list_experiments`, `experiment_lineage`,
`stale_experiment_records`, `check_notebook_file`, `verify_repro_manifest`.
They read paths inside the registry's allowed roots only and write nothing.
Registering, tagging, writing manifests and notebooks stay user commands.

### Stage 15 scope and limits

- the registry records what a folder says; it does not prove the folder was
  produced the way its files claim
- a manifest pins files and versions, not the machine's behaviour: GPU
  results can differ and some libraries are not deterministic. The verdict
  `INPUTS_MATCH_ENVIRONMENT_DIFFERS` says exactly that
- notebooks are written and checked, never run by the tool; the guard is a
  static check with patterns, not a proof that a notebook is safe
- lineage is as good as the ids and hashes in the registry; a parent that
  was never registered is reported unresolved
- no cloud tracker, no network, no use of test labels

### Still required on the project machine

The installer's targeted tests and the full regression. After it passes,
`mark_stage15_ready.ps1` is the only thing that marks Stage 15 READY.
