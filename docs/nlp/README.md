# NLP / Text Intelligence (Stage 6)

Local-first text classification tools for competition datasets. Every
module lives in `src/nlp/` and is covered by `tests/test_nlp_*.py`.

## Modules

| Phase | Module | Purpose |
|---|---|---|
| 6.2 | `text_loader.py` | Load CSV/XLSX/XLS/Parquet, detect or select text and target columns (`TextDataset`). |
| 6.3 | `text_profiler.py` | Read-only profile: lengths, duplicates, conflicting labels, noise, vocabulary, heuristic language, label balance. |
| 6.4 | `text_preprocessor.py` | Rule-based cleaning, quarantine of empty texts, seeded duplicate-aware train/valid split, fit on train only, audit log. |
| 6.5 | `text_baseline.py` | TF-IDF + logistic regression / linear SVC baseline, validation metrics, test predictions. |
| 6.6 | `text_transformer.py` | Optional local transformer (`scratch_tiny`, or `local_pretrained` from a local folder). No downloads. |
| 6.7 | `text_evaluation.py` | Competition metrics with aliases, majority-class reference, model recommendation, submission build/validate/save. |
| 6.7 | `text_pipeline.py` | End-to-end orchestration, JSON report, text summary, command line. |
| | `fold_finetune.py` | K-fold training of TF-IDF, IndoBERT or NusaBERT, blending, submission. |
| | `few_shot_cipher.py` | Learns the rules of a cipher machine from a few example sentences. |

## Cipher machines from a few examples

Notebook: [`notebooks/cipher_machines.ipynb`](../../notebooks/cipher_machines.ipynb). The same from the terminal:

```powershell
python -m src.nlp.few_shot_cipher train --train train.csv --output runs\cipher
python -m src.nlp.few_shot_cipher predict --run runs\cipher --train train.csv --test test.csv --sample sample_submission.csv --output submission.csv
```

- Every `task_id` has its own rules and all words are invented, so classification and pretrained language models do
  not fit. A small Transformer over letters is trained from scratch to continue the examples of a machine.
- The ciphers of all words of a query are generated in turn, because the machine remembers earlier words. The two most
  probable ciphers of the last word become `pred_1` and `pred_2`.
- `report.json` has Accuracy@2 on machines that were kept out of the training, once with 6 examples (`T` machines) and
  once with 12 (`TR` machines), next to a baseline without a model.
- An interrupted training continues when the same command is started again. If the GPU memory is full, lower
  `--batch-size`.
- Validation copies the shape of `test.csv`: the queries are the last five, shorter sentences of a machine, and only
  those whose last word is absent from the examples. In the real test file that holds for all 4,700 queries, so a
  random split would give a score that is too high.
- `--relabel 0.5` swaps letters to invent more machines. Whether that helps depends on how the organizers made the
  machines, so compare the validation scores of two runs.

## K-fold training with IndoBERT and NusaBERT

```powershell
python -m src.pretrained fetch --model nusabert --execute
python -m src.nlp.fold_finetune train --train train.csv --text-columns text --target label --model tfidf --output runs\tfidf
python -m src.nlp.fold_finetune train --train train.csv --text-columns text --target label --model nusabert --output runs\nusabert --same-folds-as runs\tfidf --pretrained-policy allowed
python -m src.nlp.fold_finetune blend --runs runs\tfidf runs\nusabert --output runs\blend
python -m src.nlp.fold_finetune predict --run runs\blend --test test.csv --id-column id --sample sample_submission.csv --output submission.csv
```

| `--model` | Model | License | Download |
|---|---|---|---|
| `tfidf` | words and pieces of words with logistic regression | none needed | none |
| `indobert` | indobenchmark/indobert-base-p1 | MIT | 0.5 GB |
| `indolem` | indolem/indobert-base-uncased | MIT | 0.4 GB |
| `nusabert` | LazarusNLP/NusaBERT-base, IndoBERT continued on regional languages | Apache 2.0 | 0.4 GB |
| `indobert-large`, `nusabert-large` | the large versions | MIT, Apache 2.0 | 1.3 GB |

- Start with `tfidf`: it takes minutes at most and shows what a large model has to beat.
- Check the competition rules before using a pretrained model; `--policy policy.json` can do it, see
  [docs/pretrained](../pretrained/README.md).
- Rows with the same text stay in one fold. Same text with different labels is listed in
  `copies_with_other_labels.csv`; `label_suspects.csv` lists the rows whose label looks wrong to a model that never saw them.
- Training tells how many texts are cut at `--max-length` (default 128) and how many tokens the model does not know.
  These models do not know emoji; TF-IDF does.
- If the graphics memory is full, use `--batch-size 8`.
- `--no-class-weights` at `predict` is for competitions scored by accuracy. The weights are tuned for macro F1.
- A run of a base model takes about 1.3 GB: five folds in half precision.
- One label per row only. The pretrained models have not been scored on a real competition in this repository.

## End-to-end pipeline (Phase 6.7)

```
load -> profile -> readiness -> preprocess -> TF-IDF baselines
     -> optional local transformer -> comparison -> recommendation
     -> refit of the recommended model on train + valid -> optional submission -> pipeline_report.json + summary.txt
```

Command line, from the repository root:

```powershell
.\.venv\Scripts\python.exe -m src.nlp.text_pipeline `
    --train D:/data/train.csv --target label `
    --test D:/data/test.csv --id-column id `
    --text-columns text --metric macro_f1 accuracy `
    --submission-target-column label `
    --sample-submission D:/data/sample_submission.csv `
    --output-dir D:/AI-Competition-Assistant-Artifacts/nlp
```

Add `--transformer` to also train the local `scratch_tiny` transformer
(needs `torch` in the `.venv`), or
`--transformer --transformer-model local_pretrained --transformer-path D:/models/my-model`
for a model folder that is already on disk. Exit code is `0` when the run
completed and `1` when readiness blocked it.

Python:

```python
from src.nlp import TextPipelineConfig, TextSubmissionConfig, run_text_pipeline, save_text_pipeline_artifacts

config = TextPipelineConfig(
    target_column="label",
    text_columns=("text",),
    id_column="id",
    metrics=("macro_f1", "accuracy"),
    submission=TextSubmissionConfig(id_column="id", target_column="label"),
)
result = run_text_pipeline("train.csv", config, test="test.csv")
paths = save_text_pipeline_artifacts(result, "reports/nlp")
```

`TextPipelineConfig.from_competition_spec(spec, ...)` reads the target,
ID column, evaluation metric and prediction column from a
`CompetitionSpec`. Minimized metrics are rejected.

### Metrics

`accuracy`, `balanced_accuracy`, `macro_f1`, `weighted_f1`,
`macro_precision`, `macro_recall`, `mcc`, `cohen_kappa`,
`quadratic_weighted_kappa` (numeric ordinal labels only). Aliases such as
`f1_macro`, `F1-Macro`, `qwk`, `kappa` are accepted. The first metric is
the primary metric used for ranking. All of them are "higher is better".
Binary F1 with a positive label, ROC AUC and log loss are not supported
yet.

`--folds 5` scores every labelled file instead of one split: see [K-fold scores](../pipeline_folds.md).

With a test file the recommended model is fitted again on every labelled row
(train and valid) before it predicts, so no label is left unused. The scores
still describe the model that did not see the scored rows. `--refit train`
keeps the train-only model. The refit costs one more training of that model;
if it fails, the train-only predictions are used and a warning says so.

Macro F1 on 1,260 held-out reviews (IndoNLU SmSA sentiment, TF-IDF models, mean
of 8 random training samples per size):

| Labelled rows | Train only (80%) | Refit on all |
|---|---|---|
| 500 | 0.598 | 0.629 |
| 2,000 | 0.749 | 0.770 |
| 8,000 | 0.837 | 0.845 |

### Recommendation rule

1. Rank candidates by the primary validation metric.
2. Ties go to the simpler model (TF-IDF before transformer).
3. A transformer must beat the best TF-IDF model by at least
   `min_improvement` (default `0.01`); otherwise the TF-IDF model is
   recommended.
4. Cautions are added when the recommended model does not beat the
   majority-class reference or the validation split has fewer than 50
   rows.

### Submission

`TextSubmissionConfig` sets the ID column in the test file, the target
column name in the submission, an optional output ID column name, an
optional label mapping (for example `{"neg": 0, "pos": 1}`), optional
allowed labels, separator and encoding. When a sample submission is
given, its column order and row order are used and its IDs must match
the test IDs. Row count, unique and non-missing IDs, the ID set and
missing predictions are checked before writing; the file is re-read
after writing; existing files are never overwritten.

### Output folder

```
<output-dir>/nlp_pipeline_<timestamp>/
  pipeline_report.json      every step, config, metrics, recommendation
  summary.txt               short text summary
  preprocessing/            Phase 6.4 report, audit log, quarantine, split manifest
  models/<name>/            per-model report and prediction CSVs
  test_predictions.csv      predictions of the final (refitted) model
  submission.csv            when a submission was requested
```

## Safety rules

- No downloads, no cloud service, no automatic dependency install.
- Test labels are never used. A target column in the test file is
  dropped and reported.
- The validation split is used for evaluation and model choice only.
- Original files are not modified; output files are never overwritten.
- One transformer model in memory at a time; it is released after use.

## Known limitations

- Classification only. Regression, multi-label and sequence labelling
  (NER) are not supported.
- One train/valid split; no cross-validation, ensembling or
  hyperparameter search.
- Tests use small synthetic data. Their scores say nothing about
  real-world, competition or leaderboard accuracy. No real competition
  dataset has been run through the pipeline yet.
- Not integrated into the interactive orchestrator (`src/orchestrator/app.py`)
  or the agent tool registry. The agent tools are read-only by design
  (`docs/agent/SECURITY.md`), and this pipeline trains models and writes
  files, so it is run through the command line above instead.
- `local_pretrained` needs a model folder that the user downloads
  manually after checking the competition rules on pretrained models.
