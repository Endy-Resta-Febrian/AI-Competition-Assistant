# Multi-Table Task Intelligence (Phase 19)

Status: DRAFT until the full regression has passed after installing Phase 19.
Needs Phase 18.6. New package `src/task_intelligence`, agent tools
`src/agent/task_tools.py` and the `/task` command of the orchestrator;
`src/agent/tools.py` and `src/orchestrator/app.py` get anchored patches.

## Why

The assistant used to read one table at a time. Competitions such as
ARKAVIDIA 11 Task 1 ship nine related CSV tables and a description (often a
screenshot PDF) that says what to predict and how it is scored. Phase 19 lets
the assistant read both, with a strict split of work that suits a small local
model (Qwen2.5-Coder 7B):

| Job | Done by |
|---|---|
| tables, primary keys, foreign keys, roles, join plan | code (value containment on samples) |
| one row per id: lookup merges, child aggregates | code (chunked, bounded memory) |
| reading the description (text, PDF, OCR) | code |
| task type, target, id, metric, submission kind, rules | the main model, one small JSON question at a time |
| checking every model answer against the data | code |

The model never sees data rows and never produces predictions.

## Commands

```
python -m src.task_intelligence map --data DIR [--out DIR] [--refresh] [--json]
python -m src.task_intelligence context FILE [FILE ...] [--out context.md] [--no-ocr]
python -m src.task_intelligence understand --data DIR --context FILE [FILE ...] --out DIR [--name TEXT] [--no-llm] [--no-ocr] [--refresh] [--json]
python -m src.task_intelligence build --data DIR --out DIR [--sample-rows N] [--format pkl|csv|parquet]
python -m src.task_intelligence show --out DIR [--json]
python -m src.task_intelligence check-llm
```

In the orchestrator the same commands run as `/task ...` and use the main
model client of `config\app.json` (section `llm`).

`DIR` is a competition folder with `train\` and `test\` sub-folders (or one flat
folder) and optionally `sample_submission.csv`.

## Data map (code only)

* every CSV is profiled from at most 50 000 rows; row counts are optional;
* a primary key is the first key-like column (`*_id`, `id`, or a value prefix
  such as `SHP-`) that is unique and complete in the sample;
* a relation `child.col -> parent.pk` is accepted when at least 90% of the
  sampled values exist in the parent key (read with `usecols` only); a column
  with the same name as the parent key also passes with a few sentinel values
  (`TANPA_PROMO`), which are reported as a warning;
* the main table owns the id column of `sample_submission.csv`; target
  candidates are columns present in train but not in test;
* lookups are tables reached by many-to-one keys from the main table (up to two
  hops, e.g. `couriers.hub_id -> hubs` gives `courier_hub_*` columns); children
  hold a key to the main id;
* lookup files that are byte-identical in train and test are marked.

## Feature builder

`build` writes `features_train` and `features_test` with exactly one row per
main id in the main table's order. Lookups are left-merged (never adds rows).
Children are read in chunks of 500 000 rows, filtered to the ids in use, and
aggregated per id: row count, numeric mean/sum/max/min/std/last, number of
distinct ids, counts of the 40 most frequent categories, first/last category.
Category levels come from train and are reused for test.

## Task understanding (model)

Five steps, each a short prompt with only the relevant context sections
(ranked by keywords, max 2 400 characters) and the allowed answers:

1. task type, 2. target and id column (chosen from the candidates found by
code), 3. metric and direction, 4. prediction kind (label, probability, value,
rank), 5. rule policies (`ALLOWED`, `PROHIBITED`, `RESTRICTED`, `UNKNOWN`) and at
most six short rules.

Every reply must be one JSON object. It is validated (allowed values, metric
direction, target differs from id); an invalid reply gets one retry with the
error message. Each field records its source:

| Source | Meaning |
|---|---|
| agree | model and data agree |
| data | data or keyword evidence only (no model, or model not asked) |
| model | model only (data has no opinion) |
| conflict | model disagrees with strong data evidence; the data value is kept |
| fallback | the model failed twice; the data value is kept |

Fields with `conflict`, `fallback` or `model` are listed under "Perlu dicek"
and as issues in the spec. UNKNOWN never means permission.

## Context files and OCR

`.md`, `.txt`, text PDFs (needs `pypdf`) and, when OCR is installed,
screenshot PDFs and images:

```
.venv\Scripts\python.exe -m pip install pypdf pypdfium2 rapidocr_onnxruntime
```

OCR loses spaces on dark screenshots; matching is done on a space-free copy,
so identifiers such as `shipment_id` and class names are still found. The text
is saved as `context.md` in the output folder: correct it and run `understand`
again with `--context context.md`. Without OCR, pages without text are listed
and the user is asked to paste the text into a `.md` file.

## Output folder

| File | Content |
|---|---|
| data_map.json | tables, keys, relations, roles (reused; `--refresh` rescans) |
| join_plan.json | ordered merge / aggregate steps |
| context.md | text read from the context files |
| task_interpretation.json | each field with value, source, evidence, errors |
| competition_spec.json | `CompetitionSpec` (validated) with the plan in `metadata.multi_table` |
| task_report.md | short summary in Indonesian |
| features_train / features_test, build_report.json | from `build` |

## Agent tools

Read-only, opt-in with `include_task=True` (the orchestrator enables them):
`task_data_map` (data folder inside the allowed roots; names and counts only)
and `task_spec_show` (a saved `understand` result).

## Checked against ARKAVIDIA 11 Task 1

* data map: main `shipments` (id `shipment_id`, target `status_penanganan`),
  lookups `customers`, `couriers`, `hubs`, `service_packages`, `promotions`,
  children `scan_events`, `route_segments`, `invoices`, 12 relations, including
  `route_segments.segmen_hub_id -> hubs` found by value although the names
  differ; `TANPA_PROMO` reported;
* builder on 20 000 shipments: all 206 columns of
  `deliveries\arkavidia11\task1\task1_baseline.py` reproduced with identical
  values (other prefixes), plus 16 `courier_hub_*` columns;
* OCR of the 5-page screenshot PDF: id, target, all 7 classes and Macro F1
  found by code alone.

Rules and OCR (Phase 19.1): the first real run with Qwen answered
`manual_labeling: ALLOWED`, but the PDF bans manual labels and hardcoding; the
OCR at scale 3 had also dropped that line. Fixes: OCR now renders at scale 4
with a white border (keeps the first lines and the spaces); each policy other
than UNKNOWN needs a quote that exists in the text, otherwise it becomes
UNKNOWN; a sentence with a policy keyword and a ban word (`dilarang`, `tidak
boleh`, `prohibited`, `must not`) forces PROHIBITED; rules not found in the
text are dropped; a changed policy sets the source to `conflict` and the field
is listed under "Perlu dicek". The spec `description` is now filled from the
Description section. `feature_columns` stays empty on purpose: the columns
exist only after `build`, and the plan is in `metadata.multi_table.join_plan`.

Phase 19.2: the first real run after 19.1 showed that one unusable value
(`pretrained_models`) made the whole rule step fall back, which also dropped
the bans found in the text. Now every policy is read on its own: model answers
are normalised (`not allowed`, `dilarang`, `disallowed` -> PROHIBITED; `terbatas`
-> RESTRICTED; lists, empty or unclear answers -> UNKNOWN), a failing key
becomes UNKNOWN and nothing else is lost, and the ban sentences of the text are
enforced even when the model gives no usable JSON at all (the rules are then the
ban sentences themselves). Lines that end without punctuation before a capital
start a new sentence, so OCR line wraps do not glue two rules together.

Phase 19.3: the OCR on the project machine lost the spaces and some lines, so
the 19.2 checks missed the bans (a quote or ban word was compared as plain
text). Now:

* all comparisons use `norm()` (lower case, letters and digits only) and
  tolerate one or two OCR typos in ban words and keywords (`approx_contains`);
* a model quote counts as proof when 70% of its 5-letter groups occur in the
  normalised text, so a paraphrase with spaces and punctuation still matches a
  space-less OCR line;
* OCR reads each page whole and in overlapping horizontal bands and merges the
  lines (a line lost in one pass is usually found in the other); long tokens
  are re-spaced with a word list (`respace`, Indonesian and English rule
  words); a warning says when the result still has almost no spaces;
* a rule is only shown when it is a clean sentence (starts with a capital,
  mostly letters, mostly known words, no stray symbols); fragments such as
  `model tanpapelatihanulang.` are dropped;
* to replace the OCR text, correct `context.md` (saved in the output folder) or
  paste the text of the PDF into any `.md`/`.txt` file and pass it as
  `--context`: OCR is never used for those files.

## Training, prediction and the competition notebook (Phase 19.4)

After `understand` the folder holds the spec, the data map and the join plan.
`train` links them to a model; the language model is not involved.

```
python -m src.task_intelligence train --out DIR [--data DIR] [--sample-rows N] [--threads N] [--max-bin 127] [--pause SEC] [--refit] [--rebuild]
python -m src.task_intelligence predict --run DIR\runs\run_... --data DATA_DIR --out submission.csv
python -m src.task_intelligence notebook --run DIR\runs\run_... --out BUNDLE_DIR [--data DATA_DIR] [--execute]
```

`train` (all code in `pipeline_core.py`):

1. builds one row per main id from every table with the join plan (train and test);
2. frequency of every foreign key over train and test, out-of-fold (5 folds)
   target encoding of the foreign keys and of up to 12 text columns, text
   columns as categoricals; text columns with more than 1000 levels (such as
   `customer_id`) are encoded but not used raw;
3. LightGBM multiclass with sqrt-balanced class weights, a stratified holdout
   and early stopping; for Macro F1 the per-class probability multipliers are
   tuned on the holdout (slightly optimistic, about +0.005 to +0.01);
4. writes `runs\run_*`: `model.txt` (LightGBM text format), `encoders.joblib`,
   `model_meta.json`, `submission.csv` (sample submission order),
   `valid_report.json`, `feature_importance.csv`. Features are cached in
   `cache\` (`--rebuild` ignores the cache).

`predict` loads the saved model and encoders and builds the test features
again from the data folder; it never trains. Its output equals the
`submission.csv` written by `train` (checked in the tests and on Task 1).

`notebook` writes a bundle folder: `model.txt`, `encoders.joblib`,
`model_meta.json`, `inference.ipynb`, `requirements.txt`, `README.txt`. The
notebook explains the task, the tables and joins, contains the full code of
`pipeline_core.py` in one cell, and by default (`RETRAIN = False`) only runs
inference with the saved model. With `RETRAIN = True` it trains again with the
same code. Set `DATA_DIR` in the second cell. `--execute` (needs `pip install
nbclient ipykernel`) runs it once so the saved notebook keeps its outputs;
otherwise open it in Jupyter and choose Run All before handing it in.

Checked on ARKAVIDIA 11 Task 1 with 50 000 shipments (holdout 10 000, the same
size as the earlier quick runs of the hand-written baseline): Macro F1 0.4989
(argmax) and 0.5119 (class multipliers) against 0.4996 and 0.5073 for baseline
v2, with 317 features, 12 encoded keys and 177 iterations; a second run of
`predict` on the saved model gave identical labels. The baseline additionally
uses pair keys (for example `hub_id + package_id`) and a few ratio features;
they are not generic and are not part of this pipeline. The full-data run is
not part of this check.

Competition rules (Task 1): the predictions must come from a model that the
team trained, and the notebook must run inference without training again
and ship the model files; `.txt` (LightGBM) and `.joblib` are accepted
formats. The bundle follows that, but read the current rules yourself before
submitting.

Phase 19.5: after 19.3 the real run still gave `manual_labeling: UNKNOWN` and
`pretrained_models: UNKNOWN`. Causes and fixes: a wrapped OCR line such as
`Model dilarang` was taken for a heading and dropped from the text used for the
keyword check (titles are now kept); the ban word could be separated from
`manual` by a bad line break (manual labeling is now also searched in a window
of about 240 letters after phrases such as `hardcod` or `secara manual`); a
sentence with a policy keyword and a condition word (`hanya ... jika`, `only`,
`unless`, `kecuali`) now gives RESTRICTED, so the Tabular Foundation Model rule
is read as restricted; when the model puts sentence text into a value field the
value is read by the same synonym rules and the keyword evidence decides. The
sentences behind each decision are added to the rule list. Notes about a
re-read value or a decision filled in from the text are shown as evidence and do
not trigger "Perlu dicek"; only contradictions do.

Limits: tested here with a scripted fake model, not with Qwen itself; run
`check-llm` and `understand` with LM Studio running to see the real answers.
Relations are found on samples; a key whose first 50 000 rows are not
representative can be missed (re-run `map` with `--sample-rows`). Composite
keys and many-to-many tables are not handled. Only CSV files are read.

## Per-class report and the core-2 feature set (Phase 19.6)

`report --run <run> [--compare <other run>]` prints precision, recall and F1 per class and the confusion matrix from
`valid_report.json`; `train` prints it at the end. With `--compare` the F1 of a second run and the difference are added.

`train --feature-set core-2` is optional (default `core-1`, the feature set of earlier runs). It reads child tables in
file order unless a column really orders the rows (urutan, seq, timestamp: a random `event_id` does not), and adds per
child table: first value and last-minus-first of numeric columns, ratios of sums, pair counts of consecutive values of
small text columns (a -> b), position of the first occurrence of each value, elapsed time up to it, the last two values,
and target encoding of the best column pairs (chosen on a held-out half). The feature set is stored in
`model_meta.json`, so `predict` and the notebook rebuild exactly the features the model was trained on.

Measured on the same ARKAVIDIA 11 Task 1 sample (same seed, 20 percent holdout), Macro F1 argmax / with class weights:

| Sample | core-1 | core-2 | core-1, 127 leaves |
|---|---|---|---|
| 50k shipments | 0.4989 / 0.5119 | 0.4979 / 0.5076 | - |
| 150k shipments | 0.5269 / 0.5299 | 0.5280 / 0.5300 | 0.5280 / 0.5286 |

The differences are inside the noise of the holdout (about 0.005), so core-2 is not the default: it has 611 instead of
317 columns and needs more RAM and time. Data volume matters more (full data: 0.5788).
