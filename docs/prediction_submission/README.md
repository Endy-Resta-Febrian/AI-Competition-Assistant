# Prediction & Submission (Stage 14)

Stage 14 turns the best Stage 13 run into a validated submission file,
and records what was submitted. Scope decision (Stage 14 start): local
files only, a submission ledger, and blending of runs weighted by the
validation split. Nothing is uploaded and no cloud service is used; the
test labels are never used.

Status: IN PROGRESS (NOT READY). `README.md` and `docs/ROADMAP.md` are
not changed by the Phase 14.x installers; Stage 14 can only be marked
READY by a separate mark script after the last phase passes a full
regression. Stage 13 is READY.

## Stage 14 plan

| Phase | Content | Status |
|---|---|---|
| 14.1 | Prediction contract: spec, source-run checks, test data checks, test prediction file | DRAFT |
| 14.2 | Inference adapters per modality: dry run, resources, predictor, batch and resume, determinism check | PLANNED |
| 14.3 | Mapping to the `sample_submission` format (id and target columns, label mapping, per task) | PLANNED |
| 14.4 | Submission validation and guard (rows, NaN, label domain, distribution shift, duplicates) | PLANNED |
| 14.5 | Submission ledger and blending of runs (weights from validation only) | PLANNED |
| 14.6 | Combined report, agent tools, orchestrator command, close-out | PLANNED |

## Phase 14.1 - Prediction Contract

Module `src/prediction_submission/contract.py`. Nothing is predicted; no
model is loaded; no network.

```powershell
.\.venv\Scripts\python.exe -m src.prediction_submission template
.\.venv\Scripts\python.exe -m src.prediction_submission from-source --source reports\runs\comparison\v1\best_run.json --test-manifest data\test.csv --id-column id --output reports\predictions\specs\final1.json
.\.venv\Scripts\python.exe -m src.prediction_submission validate --spec reports\predictions\specs\final1.json --models-dir models
.\.venv\Scripts\python.exe -m src.prediction_submission init --spec reports\predictions\specs\final1.json --predictions-root artifacts\predictions --models-dir models
.\.venv\Scripts\python.exe -m src.prediction_submission check --prediction artifacts\predictions\tabular\demo\<prediction folder>
.\.venv\Scripts\python.exe -m src.prediction_submission check-predictions --predictions test_predictions.csv --test-manifest data\test.csv --id-column id --run <run folder>
```

### Prediction spec (`aica-predict-spec/1`)

`predict_name`; `source` (`{"kind": "run", "run": FOLDER}` for a Stage 13
run folder, or `{"kind": "best_run", "file": best_run.json}` for the
representative run of the best configuration); `test` (`name`,
`manifest`, `manifest_sha256` required, `id_column`); `options`
(`batch_size`, `device`, `probabilities`).

### Checks (PASS / WARN / FAIL)

| Check | What it tells |
|---|---|
| `schema` | names and sections are valid |
| `source` | the run folder passes the Stage 13 check, is COMPLETED, and its validation summary is the one that was scored (SHA-256 unchanged) |
| `training_spec` | the run's own spec is validated again now: the registered model and its files, the Stage 11 compliance decision (UNKNOWN is never permission), the training manifest hash |
| `checkpoint` | the weights the run recorded still match their size and SHA-256 (WARN when the run recorded none: the predictor loads its own model) |
| `test_data` | the test manifest exists, its SHA-256 matches, the id column exists and is unique (WARN: a label-like column is present, and the predictor must not read it) |
| `leakage` | no test id is a train or validation row of the training data (FAIL); rows marked `test` in the training manifest are allowed |
| `options` | batch size 1-4096, device auto / cpu / cuda |

### Prediction folder

`<predictions-root>/<modality>/<dataset>/<model>_<predict_name>_<stamp>/`
with `predict_spec.json` (spec, its SHA-256, the checks) and
`predict_metadata.json` (status `PLANNED`; the source run, its
validation result, the checkpoint, the test manifest SHA-256). Status
moves PLANNED -> RUNNING -> COMPLETED / FAILED / STOPPED
(`update_prediction` rejects other moves and any change of the hashes).
`check` reports a changed spec, a changed test hash, and a predictions
file that changed after it was recorded.

### Test prediction file (`aica-test-predictions/1`)

CSV, UTF-8, LF: `id`, `y_pred`, and optionally `prob_<label>`. It has no
`y_true` and no `split` column: a test set is predicted, not scored.
`check_test_predictions` demands exactly the ids of the test manifest
(each once), labels the model knows, probabilities in [0, 1] that add
up to 1 (not required for multilabel), and finite numbers for
regression. `write_test_predictions` writes the format for the Phase
14.2 predictors.

- new package `src/prediction_submission` (`contract.py`, `cli.py`,
  `__main__.py`, `__init__.py`)
- new `tests/test_prediction_submission_contract.py` (11 tests)
- new docs `docs/prediction_submission/README.md`
- no existing file is changed

Decisions:

- a prediction is tied to the exact test file (`manifest_sha256`) and to
  the exact run it comes from
- the source run is re-validated at prediction time, so a model or
  decision that changed since training stops the prediction
- a test id that is a train or validation row of the training data is a
  FAIL, not a warning

Still required on the project machine: the installer's targeted tests
and the full regression.

## Phase 14.2 - Inference Adapters, Resume and Determinism

Status: DRAFT. Needs Phase 14.1 installed. Module
`src/prediction_submission/inference.py`. Standard library only; no
network; no upload. The shared layer never loads a model: the *loader*
you name does, and the layer owns everything around it (dry run,
batches, partial file, stop, resume, checks, determinism).

```powershell
.\.venv\Scripts\python.exe -m src.prediction_submission plan --prediction artifacts\predictions\tabular\demo\<folder> --models-dir models --detect-hardware --write
.\.venv\Scripts\python.exe -m src.prediction_submission determinism --prediction artifacts\predictions\tabular\demo\<folder> --loader mypackage.predict:loader --sample 16
.\.venv\Scripts\python.exe -m src.prediction_submission run --prediction artifacts\predictions\tabular\demo\<folder> --loader mypackage.predict:loader
.\.venv\Scripts\python.exe -m src.prediction_submission stop --prediction artifacts\predictions\tabular\demo\<folder>
.\.venv\Scripts\python.exe -m src.prediction_submission resume --prediction artifacts\predictions\tabular\demo\<folder> --loader mypackage.predict:loader
.\.venv\Scripts\python.exe -m src.prediction_submission status --prediction artifacts\predictions\tabular\demo\<folder>
```

### The loader

```python
def loader(ctx):
    model = load_my_model(ctx.checkpoint, ctx.labels)     # the run's own checkpoint
    def predict_batch(rows):                              # list of dicts of the test manifest
        return [{"id": r["id"], "y_pred": "1", "probs": {"0": 0.2, "1": 0.8}} for r in rows]
    return predict_batch
```

`ctx` has `checkpoint` (`path`, `sha256`, `epoch`, or `None`),
`run_folder`, `run_spec`, `task_type`, `modality`, `labels`, `options`,
`device` and `should_stop()`. The rows never contain `y_true`, `split`,
`label`, `target` or the target column of the training spec, so a test
label cannot reach a prediction. A batch must return the same ids in the
same order with a `y_pred` for each; with `options.probabilities` every
row needs a probability for every label.

### Dry run (`plan`)

Checks: `spec` (the 14.1 validation again, now), `adapter` (modality and
task are supported), `libraries` (those the training adapter of Stage
13 uses), `test_rows`, `checkpoint`, `resources`, `output` (no
`test_predictions.csv` yet). The estimate is the weights in fp32 plus the
runtime overhead, with the time of one forward pass over the test rows
(Stage 10 / 11 formulas). The size of a batch is not modelled: lower
`options.batch_size` if memory runs out. Unknown parameter count means
verdict UNKNOWN (a warning, never permission). `--write` stores
`prediction_plan.json`.

### Running, stopping, resuming

`run` starts a PLANNED prediction: batches of `options.batch_size`, each
appended to `partial_predictions.jsonl` and flushed, progress in
`predict_state.json`. A batch with other ids, another order, a missing
value or missing probabilities fails the prediction (FAILED, the partial
file is kept). `stop` creates `STOP_REQUESTED`; the prediction stops after
the current batch (STOPPED). A crashed run is marked STOPPED with `stop
--force` (without it only after 10 minutes without progress).
`resume` continues after the last whole batch: the partial file must be a
prefix of the test ids (a torn last line is dropped, anything else stops
the resume), and the loader is called only for the rows that are left.
When all rows are predicted, `check_test_predictions` runs (ids, labels
the model knows, probabilities); only an accepted file becomes
`test_predictions.csv` and the prediction COMPLETED. A rejected file leaves
the prediction STOPPED with the reason.

### Determinism (`determinism`)

Predicts the first N test rows three ways: a fresh load in one batch, a
second fresh load in one batch (`repeatable`), and one row at a time
(`batch_invariant`). Result IDENTICAL, WITHIN_TOLERANCE (differences up to
`--tolerance`, default 1e-6) or DIFFERENT, written to
`determinism_check.json`. It changes no status. A DIFFERENT predictor
cannot be reproduced: fix seeds, eval mode and padding first.

Tests: `tests/test_prediction_submission_inference.py` (19 tests).

## Phase 14.3 - Mapping to the Submission Format

Status: DRAFT. Needs Phase 14.2 installed. Module
`src/prediction_submission/mapping.py`. Standard library only; the result
is a local file, nothing is uploaded.

```powershell
.\.venv\Scripts\python.exe -m src.prediction_submission map-propose --prediction artifacts\predictions\tabular\demo\<folder> --sample data\sample_submission.csv --id-column id --output reports\predictions\maps\sub1.json
.\.venv\Scripts\python.exe -m src.prediction_submission map-check --prediction artifacts\predictions\tabular\demo\<folder> --map reports\predictions\maps\sub1.json
.\.venv\Scripts\python.exe -m src.prediction_submission map-build --prediction artifacts\predictions\tabular\demo\<folder> --map reports\predictions\maps\sub1.json
```

A competition states its format with a sample file: the columns, their
order, the ids and their order. `map-build` turns the
`test_predictions.csv` of a COMPLETED prediction into a file of exactly
that shape: `<prediction folder>\submissions\<name>\<sample file name>`
(UTF-8, LF, must not exist) and `submission_record.json` next to it.

### Mapping file (`aica-submission-map/1`)

```json
{"schema": "aica-submission-map/1", "name": "sub1",
 "sample": {"file": "data\\sample_submission.csv", "sha256": "...", "id_column": "id"},
 "columns": {
   "Survived": {"from": "y_pred", "label_map": {"0": "no", "1": "yes"}},
   "Score":    {"from": "prob", "label": "1", "decimals": 6},
   "Price":    {"from": "y_pred", "decimals": 2},
   "Tags":     {"from": "y_pred", "separator": " "}}}
```

Every column of the sample except the id column needs one rule, and a rule
may only name such a column. A column is never copied from the sample,
because a sample holds placeholders. `y_pred` is written as the model
predicted it, or through `label_map` (which must cover every label the model
knows). `prob` writes `prob_<label>` of the predictions. `decimals` rounds
numbers; a multilabel `a|b` is joined with `separator` (default a space).
`map-propose` guesses a mapping from the task, the labels and the sample
(one column of fractions becomes a probability, columns named like the
labels become one probability per class, a regression or ASR task becomes
`y_pred`) and prints notes about what to check; it writes nothing else.

### Checks (`map-check`, repeated by `map-build`)

`schema`; `prediction` (COMPLETED, the folder still valid, and
`test_predictions.csv` passes `check_test_predictions` again); `sample`
(SHA-256 unchanged, no duplicate columns, ids present, unique, not
empty); `ids` (the sample ids are exactly the test ids; the sample's order
is used and mentioned when it differs from the test file); `columns` (a
valid rule for each target column, none for an unknown column, labels
covered, probability labels exist). The file is read back after writing:
same columns, same ids in the same order, or it is removed.

`check_submission_record` reports a submission file or a mapping that
changed after it was recorded. The existing `src.submission.SubmissionEngine`
stays the tabular pipeline's own path (one numeric column, pandas); this
module covers class labels, one probability column per class, multilabel,
ASR text and several target columns, with the engine's id rules.

Tests: `tests/test_prediction_submission_mapping.py` (13 tests).

## Phase 14.4 - Submission Validation and Guard

Status: DRAFT. Needs Phase 14.3 installed. Module
`src/prediction_submission/validation.py`. Standard library only; nothing
is uploaded; the only file written is `submission_validation.json`.

```powershell
.\.venv\Scripts\python.exe -m src.prediction_submission validate-submission --dir artifacts\predictions\tabular\demo\<folder>\submissions\sub1
.\.venv\Scripts\python.exe -m src.prediction_submission validate-file --submission my_submission.csv --sample data\sample_submission.csv --id-column id
```

`validate-submission` decides whether a submission built in 14.3 may be
handed in. Checks (PASS / WARN / FAIL):

| Check | What it looks at |
|---|---|
| `record` | the file, the mapping, the sample and the predictions are exactly those recorded in `submission_record.json`; on a FAIL nothing else is judged |
| `shape` | the same columns as the sample in the same order, one row per sample row, the same ids in the same order, as many rows as the test file |
| `cells` | no empty cell and no NaN, inf, None, null or NA in a target column |
| `ids` | the ids are unique |
| `numbers` | numeric columns are finite; probabilities are in [0, 1]; when the columns are all the classes, each row adds up to 1 (tolerance from `decimals`) |
| `labels` | a label column holds only labels the mapping or the model knows (multilabel: every part) |
| `constant` | WARN when a column has the same value in every row |
| `distribution` | classes against the validation split of the source run (total variation above 0.25, a class that is 5 percent or more of validation but never predicted, a mean probability 0.25 away from the validation share); numbers against the validation targets (the mean moved more than 1 standard deviation, more than 10 percent of the values outside the validation range) |

A distribution shift is a WARN, never a FAIL: a test set may truly
differ, but the person submitting should know. `ready` is false on any
FAIL. The report stores the SHA-256 of the file it judged;
`validation_is_current` says whether the decision still fits the file
(the ledger of Phase 14.5 asks it).

`validate-file` runs only the checks that need a file and its sample
(`shape`, `cells`, `ids`, `numbers`, `constant`), for a submission made
elsewhere. It writes nothing.

Tests: `tests/test_prediction_submission_validation.py` (11 tests).

## Phase 14.5 - Submission Ledger and Blending

Status: DRAFT. Needs Phase 14.4 installed. Modules
`src/prediction_submission/ledger.py` and `blend.py`. Nothing is
uploaded and no cloud service is used. Test labels are never used.

```powershell
.\.venv\Scripts\python.exe -m src.prediction_submission blend-plan --predictions artifacts\predictions\tabular\demo\<a> artifacts\predictions\tabular\demo\<b> --method score
.\.venv\Scripts\python.exe -m src.prediction_submission blend-build --predictions <a> <b> --name blend1 --predictions-root artifacts\predictions --method score
.\.venv\Scripts\python.exe -m src.prediction_submission ledger-add --ledger artifacts\ledger\ledger.jsonl --dir <prediction folder>\submissions\sub1
.\.venv\Scripts\python.exe -m src.prediction_submission ledger-event --ledger artifacts\ledger\ledger.jsonl --event submitted --dir <prediction folder>\submissions\sub1 --note "competition X"
.\.venv\Scripts\python.exe -m src.prediction_submission ledger-event --ledger artifacts\ledger\ledger.jsonl --event scored --dir <prediction folder>\submissions\sub1 --public-score 0.81 --metric f1
.\.venv\Scripts\python.exe -m src.prediction_submission ledger-show --ledger artifacts\ledger\ledger.jsonl
.\.venv\Scripts\python.exe -m src.prediction_submission ledger-verify --ledger artifacts\ledger\ledger.jsonl
```

### Ledger

An append-only file, one JSON line per event (`aica-ledger-entry/1`).
Events: `prepared` (written from a submission folder whose Phase 14.4
validation is current and ready: the submission SHA-256, the prediction, the
run, the model, the validation score of the run), `submitted` and `scored`
(reported by you: the tool never uploads and cannot know; the entry says
`source: user_reported`), and `note`. `submitted` needs `prepared` and happens
once per file; `scored` needs `submitted` and may repeat. A public score is
a number to look at: it is never an input of training or of a weight.

Every line carries `prev_sha` and `entry_sha`, so an edited, removed,
reordered or malformed line is reported by `ledger-verify` and `ledger-show`,
and nothing is appended to a ledger that does not verify.

### Blending

`blend-plan` checks and scores a blend and writes nothing; `blend-build`
creates it as a normal prediction folder (`model_id` is `blend`, with
`blend.json` and a `blend` entry in the metadata), made through the same
lifecycle as Phase 14.2 with a loader that reads the component files. So
`map-build`, `validate-submission` and `ledger-add` work on a blend as on
any prediction.

- Components: two or more COMPLETED predictions with the same task,
  modality, dataset, test manifest SHA-256, labels, test ids and primary
  metric. Tasks: binary classification, multiclass classification, regression.
- Weights come from the validation split only: `equal`, `score`
  (proportional to the validation score of the run, or its inverse when lower
  is better) or `explicit` (your numbers, normalised).
- Classification averages the probabilities (every component needs
  `prob_<label>` for every label); binary uses 0.5 on the positive label,
  multiclass the largest probability. Regression averages the values.
- The blend is scored on the validation split with the shared evaluation
  (Phase 13.3), from the validation predictions the runs kept. The report says
  whether it beats the best single run; it may not (a WARN). A blend that
  cannot be scored is refused unless `--allow-unscored`.
- `check_blend_folder` reports a blend record that changed and a component
  whose predictions changed after the blend was made.

Tests: `tests/test_prediction_submission_ledger.py` (12 tests).

## Phase 14.6 - One-Stop Report, Agent Tools and Orchestrator (Stage 14 close-out)

Status: DRAFT until the Stage 14 mark script is run (see
`mark_stage14_ready.ps1` and the Stage 14 decision in the Phase 14
checkpoint). Needs Phase 14.5 installed. Standard library only; nothing
is predicted, uploaded or changed by the report, the agent tools or the
command.

### One-stop report

```powershell
.\.venv\Scripts\python.exe -m src.prediction_submission report --predictions-root artifacts\predictions --output-dir reports\predictions\stage14_v1 --ledger artifacts\ledger\ledger.jsonl
```

`src/prediction_submission/pipeline.py` reads every prediction folder
under a root (and the ledger, when given) and writes `stage14_report.json`
and `stage14_summary.md` into a new or empty folder: predictions by status,
modality and task; contract problems (14.1); blends and whether their
components still match (14.5); determinism results (14.2); the submissions
built from each prediction with the guard's decision (14.4: READY, NOT_VALIDATED,
STALE, FAILED, CHANGED); the ledger and its chain (14.5); and the public score
next to the validation score of the same metric (a gap above 0.1 is flagged:
look for overfitting to validation or a shift in the test data). The status and
the exact next command:

| Status | Meaning | Next |
|---|---|---|
| `NO_PREDICTIONS` | no prediction folder | from-source, validate, init |
| `PROBLEMS` | a folder, a blend, a submission or the ledger no longer matches its record | fix what is listed |
| `NO_COMPLETED_PREDICTIONS` | predictions exist, none COMPLETED | plan, run |
| `NEEDS_SUBMISSION` | a COMPLETED prediction has no submission file | map-propose, map-check, map-build |
| `NEEDS_VALIDATION` | submissions exist, none validated and ready | validate-submission |
| `READY_TO_SUBMIT` | a ready submission is not yet in the ledger, or not yet handed in | ledger-add; hand it in yourself, then ledger-event submitted |
| `WAITING_FOR_SCORE` | submitted, no public score reported | ledger-event scored |
| `SCORED` | public scores are recorded | compare, do not tune on the public score |

### Agent tools (read-only, opt-in)

`create_default_tool_registry(include_prediction_submission=True)` adds six
tools: `check_prediction_spec`, `plan_prediction_run`,
`check_submission_mapping`, `validate_submission_file`,
`plan_prediction_blend`, `submission_ledger_status`. They read paths inside
the allowed roots only and write nothing in them. Running a prediction,
building a submission, the ledger and blending stay user commands.

### Orchestrator command

`/submission <command> [options]` runs the same commands as
`python -m src.prediction_submission` (template, from-source, validate, init,
check, plan, run, resume, status, stop, determinism, map-propose, map-check,
map-build, validate-submission, validate-file, blend-plan, blend-build,
ledger-add, ledger-event, ledger-show, ledger-verify, report). The command never
predicts by itself and never uploads: a loader you name predicts, and what you
hand in is handed in by you. The orchestrator's agent registry now includes the
new tools.

### Stage 14 scope and limits

Covered: the prediction contract with source-run, checkpoint and test-file
checks (14.1); a dry run with resource estimate, batches with stop and resume,
and a determinism check around a loader you provide (14.2); mapping to the
`sample_submission` shape with label maps, probabilities, multilabel and text
(14.3); the submission guard (14.4); an append-only hash-chained ledger and
validation-weighted blending of binary, multiclass and regression predictions
(14.5); this report, the tools and the command (14.6).

Not covered, by design or not yet: nothing is uploaded to Kaggle or any other
service; the loaders for the existing pipelines are not written (the shared layer
tests use fake loaders, so a first real prediction through a loader is the best
test of Stage 14); `SubmissionEngine` stays the tabular pipeline's own path;
blending does not support multilabel, ASR or detection; a public score is only
what the person reports; the resource estimates are orders of magnitude.

Tests: `tests/test_prediction_submission_pipeline.py` (6 tests) and
`tests/test_prediction_submission_integration.py` (5 tests).
