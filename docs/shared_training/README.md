# Shared Training & Evaluation (Stage 13)

Stage 13 gives every modality the same way to describe, run, and judge a
training run. Design decision (Stage 13 start): a shared layer with
adapters. The shared layer defines the run contract, the splits, the
evaluation, and the comparison; training itself is still done by the
existing modality pipelines (vision, NLP, audio, video, tabular,
multimodal) through adapters. Stages 4 to 9 are not rewritten.

Status: IN PROGRESS (NOT READY). `README.md` and `docs/ROADMAP.md` are
not changed by the Phase 13.x installers; Stage 13 can only be marked
READY by a separate mark script after the last phase passes a full
regression. Stage 12 should be READY first (`mark_stage12_ready`).

## Stage 13 plan

| Phase | Content | Status |
|---|---|---|
| 13.1 | Run contract: spec, validation, run folder (no training) | DRAFT |
| 13.2 | Deterministic splits and leakage guard | PLANNED |
| 13.3 | Shared evaluation and prediction files | PLANNED |
| 13.4 | Training adapters per modality (dry-run, resources, resume) | PLANNED |
| 13.5 | Run comparison, repeat with other seeds, best-run selection | PLANNED |
| 13.6 | Combined report, agent tools, orchestrator command, close-out | PLANNED |

## Phase 13.1 - Run Contract

Module `src/shared_training/contract.py`. Nothing is trained; no
network.

### Run spec (`aica-run-spec/1`, JSON)

```powershell
.\.venv\Scripts\python.exe -m src.shared_training template --task multiclass_classification --modality image
.\.venv\Scripts\python.exe -m src.shared_training from-decision --decision reports\model_decisions\image_cls --task multiclass_classification --modality image --dataset-name datascape --manifest reports\checkpoints\split_manifest.csv --output reports\runs\specs\run1.json
```

`from-decision` fills the model (the Stage 12 registry key, with the
decision folder) and the training section (batch size, learning rate,
epochs, precision, device) from the decision's Stage 11 training plan;
it computes the SHA-256 of the manifest file.

### Validation (`validate`, writes nothing)

| Check | Passes when |
|---|---|
| `schema` | run name, modality and all sections are valid |
| `task_metric` | the task is known and every metric fits it (direction is derived: `rmse`, `mae`, `log_loss`, `wer` ... lower is better) |
| `model_source` | registered model: it is in the registry, its files still match their SHA-256, its last verification did not FAIL (WARN if never verified); baseline / scratch: named |
| `compliance` | scratch / baseline: no pretrained weights. Pretrained: a Stage 11 decision folder that verifies and names the same model and revision. UNKNOWN is never permission |
| `dataset` | `manifest_sha256` is given (required), the manifest exists and its SHA-256 matches |
| `splits` | policy is known, seed is an integer; the test split needs `use_test: true` AND `final_test_acknowledged: true` (WARN: final result only) |
| `training` | epochs, batch size, learning rate, weight decay, patience within bounds; precision / device known |

```powershell
.\.venv\Scripts\python.exe -m src.shared_training validate --spec reports\runs\specs\run1.json --models-dir models
.\.venv\Scripts\python.exe -m src.shared_training init --spec reports\runs\specs\run1.json --runs-root artifacts\runs --models-dir models
.\.venv\Scripts\python.exe -m src.shared_training check --run artifacts\runs\image\datascape\<run folder>
```

### Run folder

`<runs-root>/<modality>/<dataset>/<model>_<run_name>_<stamp>/` with
`run_spec.json` (the spec, its SHA-256, the checks) and
`run_metadata.json` (status `PLANNED`; key names follow the vision runs
that Stage 11 reads as evidence: `model_id`, `task_type`, `pretrained`,
`seed`, `manifest_sha256`, `test_split_used`, ...). Status moves
PLANNED -> RUNNING -> COMPLETED / FAILED / STOPPED
(`update_run` rejects other moves and any change of the spec hash, the
manifest hash, or the test-split flag). `check` reports a changed spec,
mismatching metadata, or a test split that was used without permission.
A run folder only counts as Stage 11 evidence once it has metrics.

Files are written as UTF-8 with LF; `run_metadata.json` is replaced
atomically.

## Phase 13.2 - Deterministic Splits and Leakage Guard

Status: DRAFT. Needs Phase 13.1 installed. Standard library only; no
network; nothing is trained.

Module `src/shared_training/splits.py`. A split is a function of the
manifest, the policy and the seed, and nothing else: the same inputs give
the same split on any machine, whatever the row order of the file.

```powershell
.\.venv\Scripts\python.exe -m src.shared_training split --manifest data\manifest.csv --id-column image_id --policy stratified --label-column label --seed 42 --ratios 0.8,0.1,0.1 --output-dir reports\splits\v1
.\.venv\Scripts\python.exe -m src.shared_training leakage --manifest datascape_classification_split_manifest_v2.csv --id-column image_id --group-column patient_id --label-column label
```

### Policies

| Policy | What it does |
|---|---|
| `random` | rows ordered by SHA-256(seed, id), cut by the ratios |
| `stratified` | the same inside every label (needs `--label-column`) |
| `group` | all rows of a group go to one split (needs `--group-column`: same patient, video, source file) |
| `time` | sorted by `--time-column` (numbers or ISO dates): oldest train, newest test; equal times stay together |
| `manifest` | takes over the `split` column the file already has (`val`, `valid`, `dev` are accepted names) |

A file that already has a `split` column is an error for every policy
except `manifest` (or give `--split-column` a new name). Ids must be
unique (`--id-column`; without it the row number is the id). Train and
validation ratios must be above 0 and all three must add up to 1.

### Leakage checks (PASS / WARN / FAIL)

| Check | FAIL when |
|---|---|
| `splits_present` | train or validation is empty (test too with `--require-test`) |
| `id_overlap` | an id is in two splits |
| `group_overlap` | a group is in two splits |
| `duplicate_content` | the same content is in two splits: a `--content-column` (text or hash), or the SHA-256 of the files (`--hash-files-root` with `--path-column`; unreadable files are a WARN `duplicate_files_missing`) |
| `time_order` | later rows are in an earlier split |
| `label_coverage` | a label is in validation / test but never in train (WARN: a class with under 5 rows) |
| `label_drift` | WARN only: a label's share differs by more than 0.10 between splits |

`leakage` checks any manifest that already has a split column and exits
with code 2 on a FAIL, so it can also check an existing vision split.

### Output

`split` writes two files into a new or empty folder:
`split_manifest.csv` (the original columns plus `split`, UTF-8, LF) and
`split_report.json` (`aica-split-report/1`: policy, seed, ratios, counts,
label counts, groups, `assignments_sha256`, the SHA-256 of the source and
of the new manifest, and the leakage result). If a leakage check FAILs,
nothing is written. The SHA-256 of the new manifest is what a run spec
(Phase 13.1) takes as `manifest_sha256`.

- new `src/shared_training/splits.py`
- changed `src/shared_training/cli.py` (`split`, `leakage`) and
  `__init__.py` (exports)
- new `tests/test_shared_training_splits.py` (11 tests)
- no other file is changed

Still required on the project machine: the installer's targeted tests and
the full regression.

## Phase 13.3 - Shared Evaluation and Prediction Files

Status: DRAFT. Needs Phase 13.2 installed. Needs numpy and scikit-learn
(already used by Stages 3 to 5). No network; nothing is trained.

Module `src/shared_training/evaluation.py`. Every modality hands over
its predictions in one file format and gets one summary format back. The
scoring is done by the evaluators that the project already has
(`src.evaluation`: `ClassificationMetrics`, `MulticlassMetrics`,
`RegressionMetrics`); each metric in the summary says where it came from
(`metric_sources`). Metrics the registry does not have (`f1`,
`precision`, `recall`, `balanced_accuracy`, `wer`, `cer`, multilabel
scores) are computed in `shared_training` and marked so. No existing
evaluator or registry file is changed.

```powershell
.\.venv\Scripts\python.exe -m src.shared_training evaluate --predictions preds.csv --run artifacts\runs\image\demo\<run folder> --split validation --split-manifest reports\splits\v1\split_manifest.csv --id-column image_id --label-column label
.\.venv\Scripts\python.exe -m src.shared_training evaluate --predictions preds.csv --task regression --metric rmse --output reports\eval\rmse.json
```

### Prediction file (`aica-predictions/1`)

CSV, UTF-8, LF. Columns: `id` (the id of the split manifest), `split`
(train / validation / test; val, valid, dev are accepted), `y_true`,
`y_pred`, and optionally `prob_<label>` (one column per class).
Multilabel values are written `a|b`; asr values are the reference and
the hypothesis text. `write_predictions(path, rows)` writes this format
for the Phase 13.4 adapters.

| Task | Metrics |
|---|---|
| binary_classification | accuracy, balanced_accuracy, macro / micro / weighted f1, macro precision / recall, f1 / precision / recall of the positive label (default `1`, else `true`, else the last label; `--positive-label`). With probabilities also roc_auc, pr_auc, average_precision, brier_score, log_loss (registry evaluator) |
| multiclass_classification | the label metrics above; with probabilities also log_loss (registry evaluator). roc_auc is not computed for more than 2 classes |
| multilabel_classification | macro_f1, micro_f1, accuracy (exact match of the whole set) |
| regression | mae, mse, rmse, r2, mape (registry evaluator) |
| asr | wer, cer (corpus level: total edits / total reference words or characters; whitespace collapsed, case and punctuation kept) |
| detection, segmentation, ner | not from a CSV: they need boxes, masks or spans and are scored by their modality adapter (Phase 13.4) |

A requested metric that cannot be computed (for example `roc_auc` with
no probability columns) is listed under `unavailable` with the reason;
if it is the primary metric, the evaluation stops.

### Checks (FAIL stops the evaluation)

`split_rows` and `split_names` (the split has rows, names are known),
`id_unique`, `values_present` (no empty `y_true` / `y_pred`). With
`--split-manifest`: `manifest_ids` (no id from another split, no id
unknown, every id of that split predicted) and, with `--label-column`,
`labels_match` (`y_true` equals the manifest label, so labels cannot be
changed in the prediction file).

### Test split

Never scored for a plain file. For a run, only when its spec has
`use_test` and `final_test_acknowledged`, and only once
(`test_evaluated` is recorded in `run_metadata.json`); the test summary
is never overwritten. The train split is never scored as a result.

### Run folder

`evaluate --run` needs a valid run folder (Phase 13.1 check) that is
RUNNING, COMPLETED or STOPPED, and writes:

- `predictions_<split>.csv`: that split's rows, normalised (LF);
- `<split>_summary.json` (`aica-eval-summary/1`): task, split, rows,
  `primary` (name, value, direction), `metrics`, `metric_sources`,
  `unavailable`, `labels`, `positive_label`, `extras` (confusion matrix,
  per-class scores), `warnings`, `checks`, the SHA-256 of the prediction
  file and of the split manifest, and the run identity (`model_id`,
  `dataset`, `pretrained`, `spec_sha256`, `manifest_sha256`, `seed`);
- `run_metadata.json` gets an `evaluations` record (file names and
  SHA-256); its status is not changed.

`validation_summary.json` is a file that Stage 11 already reads as
evidence, so a scored run counts as evidence without conversion;
`test_summary.json` is not read by Stage 11, so the test split cannot
drive a model choice. A validation summary is replaced only with
`--overwrite`. With `--split-manifest`, its SHA-256 must equal the
run's `manifest_sha256`.

- new `src/shared_training/evaluation.py`
- changed `src/shared_training/cli.py` (`evaluate`) and `__init__.py`
- new `tests/test_shared_training_evaluation.py` (14 tests)
- no other file is changed

Still required on the project machine: the installer's targeted tests
and the full regression.

## Phase 13.4 - Training Adapters, Dry Run and Run Lifecycle

Status: DRAFT. Needs Phase 13.3 installed. No network. **This phase
trains nothing and calls no pipeline**: it checks, plans, and manages
the life of a run. The training itself happens in a *runner* that you
(or a later phase) give it, using the pipelines that Stages 4 to 9
already have.

Modules `src/shared_training/adapters.py` and `lifecycle.py`.

```powershell
.\.venv\Scripts\python.exe -m src.shared_training plan --run artifacts\runs\image\demo\<run folder> --detect-hardware --write
.\.venv\Scripts\python.exe -m src.shared_training run --run artifacts\runs\image\demo\<run folder> --runner my_package.my_runner:train
.\.venv\Scripts\python.exe -m src.shared_training stop --run <run folder>
.\.venv\Scripts\python.exe -m src.shared_training resume --run <run folder> --runner my_package.my_runner:train
.\.venv\Scripts\python.exe -m src.shared_training status --run <run folder>
```

### Adapters (dry run)

One adapter per modality, naming the existing entry point and config:

| Modality | Entry point | Config class | Tasks |
|---|---|---|---|
| tabular | `src.training` trainers | none | binary, multiclass, regression |
| image | `src.vision.training_pipeline.VisionTrainingPipeline` | `VisionTrainingConfig` | binary, multiclass, detection, segmentation |
| text | `src.nlp.text_pipeline.run_text_pipeline` | `TextPipelineConfig` | binary, multiclass |
| audio | `src.audio.audio_pipeline.run_audio_pipeline` | `AudioPipelineConfig` | binary, multiclass |
| video | `src.video.video_pipeline.run_video_pipeline` | `VideoPipelineConfig` | binary, multiclass |
| multimodal | `src.multimodal.multimodal_pipeline.run_multimodal_pipeline` | `MultimodalPipelineConfig` | binary, multiclass |

`plan` (the dry run) checks, and stops with exit code 2 on any FAIL:

| Check | What it tells |
|---|---|
| `spec` | the Phase 13.1 validation (hashes, Stage 11 decision, bounds) |
| `adapter` | the modality has an adapter and it runs this task |
| `libraries` | required libraries are installed (WARN for optional ones such as torch for the neural parts) |
| `config` | the pipeline's OWN config class is built from the spec, so its own validation answers (metric names, ranges). `needs` lists what the spec still lacks (for text: `dataset.target_column`) |
| `data` | the dataset manifest has train and validation rows (WARN without a split column: run the split of 13.2 first) |
| `resources` | memory verdict FIT / TIGHT / NO_FIT / UNKNOWN (NO_FIT is a FAIL) |
| `run_folder` | with `--run`: the folder passes the 13.1 check |

Settings that a pipeline config has no field for are listed under
`ignored` with the reason (for example `batch_size` for vision, which is
set on the data loaders); only the primary metric is passed on, and the
other metrics are scored from the predictions by the shared evaluation
(13.3). Extra optional spec fields read here: `dataset.target_column`,
`text_columns`, `id_column`, `num_samples`, `model.parameters`,
`training.mode` (`finetune_full`, `finetune_head`, `classical`).

Resource estimate: the same formulas as Stage 10 (memory: weights,
gradients, AdamW states, activations, runtime overhead) and Stage 11
(time: 6 x parameters x input units x samples per epoch, divided by an
assumed device speed). The parameter count comes from
`model.parameters`, or from the safetensors headers of a registered
model. The time is an order of magnitude only (confidence low). Pass
`--hardware FILE` (ram_gb, gpu_vram_gb, disk_free_gb) or
`--detect-hardware` for a verdict. `--write` saves `training_plan.json`
in the run folder.

### Lifecycle and runner

`run` needs a PLANNED run whose dry run is ready; `resume` needs a
STOPPED run. The runner is `package.module:function` and receives a
context (`ctx.spec`, `ctx.config` = the adapter's config arguments,
`ctx.resume`, `ctx.checkpoint_dir`, `ctx.report_epoch(epoch, metrics,
checkpoint=path)`, `ctx.should_stop()`). It returns
`{"predictions": path}` in the file format of 13.3 (optionally
`split_manifest`, `id_column`, `label_column`, `training_seconds`).

| What happens | Final status |
|---|---|
| the runner returns predictions that pass the shared evaluation | COMPLETED (`validation_summary.json` written) |
| the runner raises an error | FAILED (the error is recorded; a FAILED run is never reused) |
| `stop` was asked, the runner raised `StopRequested`, or Ctrl+C | STOPPED |
| no predictions, or the predictions are not accepted | STOPPED with the reason (fix and `evaluate --run`, or resume) |

`train_state.json` keeps epochs done, history, the best epoch (by the
primary metric and its direction), the last checkpoint with its SHA-256
and size, and a heartbeat. `stop` writes a `STOP_REQUESTED` file that the
runner reads (cooperative); `stop --now` marks a RUNNING run STOPPED
directly, and refuses when the run reported progress in the last 10
minutes unless `--force` (a run that died leaves RUNNING behind).

Resume: `resume` is possible only for a STOPPED run with a recorded
checkpoint inside the run folder whose file still matches its size and
SHA-256, with epochs left. None of the existing pipelines resumes by
itself, so the runner gets `ctx.resume` (`checkpoint`, `epochs_done`,
`epochs_left`) and loads those weights and trains the rest. Optimiser
state is not restored unless the runner saves and loads it in its own
checkpoint.

- new `src/shared_training/adapters.py` and `lifecycle.py`
- changed `src/shared_training/cli.py` (`plan`, `run`, `resume`, `stop`,
  `status`) and `__init__.py`
- new `tests/test_shared_training_adapters.py` (16 tests)
- no other file is changed

Still required on the project machine: the installer's targeted tests
and the full regression. No real training run was made in this phase.

## Phase 13.5 - Run Comparison, Repeats and Best-Run Selection

Status: DRAFT. Needs Phase 13.4 installed. Standard library only; no
network; nothing is trained. It reads run folders only
(`run_spec.json`, `run_metadata.json`, `validation_summary.json`).

Module `src/shared_training/comparison.py`.

```powershell
.\.venv\Scripts\python.exe -m src.shared_training repeat --run artifacts\runs\image\demo\<run folder> --seeds 2,3,4 --output-dir reports\runs\specs\repeat --runs-root artifacts\runs
.\.venv\Scripts\python.exe -m src.shared_training compare --runs-root artifacts\runs --dataset demo --output-dir reports\runs\comparison\v1
```

### Which runs are compared

Only COMPLETED runs whose validation summary is still the one that was
scored (its SHA-256 matches `run_metadata.json`) and whose run folder
passes the 13.1 check. Everything else is listed under `excluded` with
the reason. Runs are compared only when the task, modality, dataset
manifest SHA-256 and primary metric are the same; if several such
groups exist, the largest is compared and the rest are reported
(`--dataset`, `--modality`, `--task`, `--metric` choose).

Runs whose spec differs only in `run_name` and the seed are *repeats of
one configuration*. A configuration is scored by the mean of its primary
metric over its seeds, with the standard deviation (n-1), min and max,
and ranked by the metric's direction (`rmse`, `mae`, `log_loss`, `wer`
... lower is better). The mean of every other metric that all its runs
have is kept too.

### Best run

`best_run.json` (`aica-best-run/1`) names the best configuration, the
mean, the std, the number of runs, why, and how sure it is:

| confidence | meaning |
|---|---|
| `separated` | the gap to the next configuration is larger than the two seed stds together |
| `within_noise` | the gap is not larger: the order may change with other seeds |
| `single_run` | a configuration has one run, so the noise is unknown: repeat it first |
| `only_one_configuration` | nothing to compare against |

The representative run is the median seed of the best configuration, not
the luckiest one. Selection uses the validation split only. If a
compared run already has a scored test split, that is a warning (a test
result must not decide the choice). The next step it names is to score
the test split once for the representative run (13.3 rules).

### Repeats

`repeat` writes one spec per seed (`<name>_s<seed>`, same model, data and
settings, only `splits.seed` changes) after validating each, and with
`--runs-root` also creates the PLANNED run folders. Seeds already used by
that configuration, duplicate seeds, and a non-empty output folder are
refused. With a fixed split manifest the seed changes the training
randomness only, not the data split.

### Output (`compare --output-dir`, new or empty folder)

- `comparison.json` (`aica-run-comparison/1`) and `comparison.md`;
- `best_run.json`;
- `comparison_evidence.csv`: one row per configuration and metric (the
  mean over its seeds; columns model, metric, value, split, dataset,
  pretrained, training_seconds). It is the file format that Stage 11
  reads with its evidence option, so the comparison feeds the next model
  recommendation. The run folders themselves are already evidence
  through `validation_summary.json` (13.3).

- new `src/shared_training/comparison.py`
- changed `src/shared_training/cli.py` (`compare`, `repeat`) and
  `__init__.py`
- new `tests/test_shared_training_comparison.py` (8 tests)
- no other file is changed

Still required on the project machine: the installer's targeted tests
and the full regression.

## Phase 13.6 - One-Stop Report, Agent Tools and Orchestrator

Status: DRAFT. Needs Phase 13.5 installed. Reads only; nothing is
trained; no network.

### Report

```powershell
.\.venv\Scripts\python.exe -m src.shared_training report --runs-root artifacts\runs --split-report reports\splits\v1\split_report.json --output-dir reports\stage13\v1
```

Module `src/shared_training/pipeline.py`. One new folder with
`stage13_report.json` (`aica-stage13-report/1`), `stage13_summary.md`,
and, when runs can be compared, the four files of Phase 13.5
(`comparison.json`, `best_run.json`, `comparison.md`,
`comparison_evidence.csv`). It reports the runs by status, modality and
task; run folders that break the 13.1 contract; the split (policy, seed,
counts, leakage result, and whether every run was planned with that
split manifest); the runs that scored the test split; the comparison;
the best configuration; and the next command.

| Status | Meaning | Exit code |
|---|---|---|
| `NO_RUNS` | no run folder found | 2 |
| `PROBLEMS` | a run folder breaks the contract, or the split leaks, or the runs do not use the split manifest | 2 |
| `NO_COMPARABLE_RUNS` | runs exist but none is COMPLETED with an unchanged validation summary | 2 |
| `NEEDS_MORE_SEEDS` | the best configuration is not separated from the next one, or has a single run | 0 |
| `READY_FOR_FINAL_TEST` | the best configuration is separated by more than the seed noise (or is the only one, with 3 or more runs): score the test split once for its representative run | 0 |
| `FINAL_TEST_DONE` | a test split was scored: report it, do not choose a model with it | 0 |

### Agent tools (read-only, opt-in)

`create_default_tool_registry(include_shared_training=True)` adds, from
`src/agent/shared_training_tools.py`: `validate_run_spec`,
`plan_training_run` (dry run, optional declared `ram_gb` and
`gpu_vram_gb`), `check_split_leakage`, `score_predictions` (validation
only; the test split is refused) and `compare_training_runs`. They
read paths inside the allowed roots only and write nothing. Starting,
resuming and stopping runs, splitting data, and scoring into a run
folder stay user commands. The orchestrator turns the tools on.

### Orchestrator command

`/shared-training template|validate|init|plan|split|leakage|evaluate|run|resume|stop|status|repeat|compare|report [options]`
passes the options to `python -m src.shared_training`. The command does
not train by itself: `run` and `resume` call the runner you name with
`--runner package.module:function`. Two existing files are patched
(`src/agent/tools.py` and `src/orchestrator/app.py`); the installer
checks that every anchor is found exactly once, keeps BOM and line
endings, and rolls back on any mismatch.

### What Stage 13 delivers

| Phase | Delivered |
|---|---|
| 13.1 | run contract: spec, validation, run folder, status moves |
| 13.2 | deterministic splits (5 policies) and the leakage guard |
| 13.3 | shared prediction file, shared evaluation, Stage 11 evidence |
| 13.4 | adapters per modality, dry run with resource estimate, lifecycle (stop, resume) |
| 13.5 | run comparison, repeats with other seeds, best-run selection |
| 13.6 | one-stop report, agent tools, `/shared-training` |

### Known limits of Stage 13

- No existing pipeline was run through a runner in the tests: the
  lifecycle is tested with fake runners, and the adapters only prove the
  spec fits the pipeline's own config class. The first real run is the
  real test of a runner.
- No pipeline resumes by itself: a resume gives the runner the verified
  checkpoint and the epochs left, and the runner loads the weights.
  Optimiser state is restored only if the runner saves it.
- Detection, segmentation and ner are not scored from a prediction CSV.
- Time and memory estimates are orders of magnitude.
- The comparison uses the mean over seeds; with few seeds the noise
  estimate is rough.

Stage 13 is marked READY only by the separate script
`mark_stage13_ready.ps1`, after the full regression passes on the
project machine.

- new `src/shared_training/pipeline.py` and
  `src/agent/shared_training_tools.py`
- changed `src/shared_training/cli.py` (`report`) and `__init__.py`
- patched `src/agent/tools.py` and `src/orchestrator/app.py`
- new `tests/test_shared_training_pipeline.py` (5 tests) and
  `tests/test_shared_training_integration.py` (6 tests)

Still required on the project machine: the installer's targeted tests
and the full regression.
