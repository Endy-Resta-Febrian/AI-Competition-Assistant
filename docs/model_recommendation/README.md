# Model Recommendation (Stage 11)

Stage 11 turns the Stage 10 model discovery report into a model
recommendation that you can check line by line. It reads the Phase 10.6
report (relevance, license review, competition policy, hardware fit) and
says which model to start with, which alternatives to keep, and why every
other model was not recommended. It does not download or install a model
(Stage 12) and does not train one (Stage 13). It never goes online.

Stage 11 status: IN PROGRESS. Phase 11.1 is DRAFT. Stage 11 stays NOT
READY until a separate mark script is run after a passing full
regression of the last Stage 11 phase.

## Stage 11 plan

| Phase | Scope | Status |
|---|---|---|
| 11.1 | Recommendation core: read the Phase 10.6 report, eligibility gate (UNKNOWN is never permission), re-derived overall status, weighted components with objective presets, primary / alternatives / provisional / rejected with reasons, JSON + Markdown, CLI | DRAFT (this delivery) |
| 11.2 | Model knowledge base: offline architecture-family profiles (typical input size, parameter range, speed tier, data-size fit, strengths and weaknesses) per modality and task, and non-pretrained baselines (for example gradient boosting for tabular, TF-IDF + linear for text) for competitions that prohibit pretrained models | PLANNED |
| 11.3 | Training strategy per recommended model: fine-tuning mode, dtype, batch size, learning-rate range, epochs, input size, augmentation hints, rough time estimate, from data size and hardware fit | PLANNED |
| 11.4 | Evidence from local experiments: read Stage 5-9 run results (validation metrics, training history) to re-rank families, and pick a diverse shortlist / ensemble portfolio within a time budget | PLANNED |
| 11.5 | Decision record and Stage 12 hand-off: user confirmation file, pinned revision, policy re-check at decision time, install manifest (what Stage 12 may download), audit trail | PLANNED |
| 11.6 | Combined recommendation report, one-stop CLI, read-only agent tools, orchestrator command, end-to-end tests, Stage 11 closeout | PLANNED |

## Phase 11.1 - Recommendation Core

### Package

`src/model_recommendation/`

| Module | What |
|---|---|
| `__main__.py` | CLI entry point (`python -m src.model_recommendation`) |
| `cli.py` | `recommend` and `objectives` subcommands |
| `recommender.py` | `RecommendationConfig`, `recommend_from_report`, `recommend_from_file`, `derive_overall`, `score_model`, `RecommendationResult`, `ModelRecommendation`, `write_recommendation`, `render_recommendation`, `load_recommendation`, `load_discovery_report` |

Standard library only. It imports nothing from Stage 10 at run time; it
reads the Phase 10.6 JSON report.

### Eligibility (safety rules)

| Phase 10.6 overall | Stage 11.1 |
|---|---|
| `candidate` (policy ALLOWED) | can be recommended |
| `candidate_with_conditions` (policy RESTRICTED) | can be recommended; conditions listed (`--no-conditions` refuses them) |
| `not_cleared` (policy UNKNOWN) | never recommended; the best ones are shown as PROVISIONAL only when nothing is cleared |
| `does_not_fit` | rejected |
| `blocked` (policy PROHIBITED) | rejected |

- UNKNOWN is never permission.
- ALLOWED and RESTRICTED both need a policy marked `verified_by_user`
  in the report. This is stricter than Phase 10.6, where an unverified
  policy can still give RESTRICTED.
- The overall status is re-derived from each model's own competition
  status and hardware verdicts. If the stored status claims more (for
  example a hand-edited `candidate` whose policy status is UNKNOWN), the
  re-derived status is used and a warning says so. A stricter stored
  status is kept.
- User filters, each with a rejection reason: `--exclude REPO`,
  `--max-parameters N`, `--require-local`, `--commercial-use-required`
  (rejects licenses whose commercial-use hint is `not_allowed`).

### Hardware and mode

Target mode (default `finetune_full`; `--mode`). FIT scores 1.0, TIGHT
0.5, UNKNOWN 0.25, not checked 0.5 (with a caution). If the target mode
is NO_FIT, the lighter checked mode that fits is suggested
(`finetune_full` -> `finetune_head` -> `inference`) at half the score,
with a caution. A model that fits in no checked mode is rejected.

### Score

Weighted mean of components in 0..1:

| Component | From |
|---|---|
| `relevance` | Stage 10 relevance score (0.5 when the report has no task profile) |
| `hardware` | verdict for the suggested mode (above) |
| `compliance` | ALLOWED 1.0, RESTRICTED 0.6 |
| `license` | permissive 1.0, weak_copyleft 0.8, copyleft 0.6, use_restricted 0.5, non_commercial 0.4, custom 0.3, unknown 0.1 |
| `metadata` | model-card completeness (Phase 10.3) |
| `efficiency` | parameters: <= 25M 1.0, <= 100M 0.8, <= 350M 0.6, <= 1B 0.4, larger 0.2, unknown 0.3 |
| `local` | 1.0 when the weights are already on this machine |

Objective presets (`python -m src.model_recommendation objectives`):

| Objective | relevance | hardware | compliance | license | metadata | efficiency | local |
|---|---|---|---|---|---|---|---|
| `balanced` (default) | 0.40 | 0.15 | 0.10 | 0.10 | 0.10 | 0.10 | 0.05 |
| `accuracy` | 0.60 | 0.10 | 0.10 | 0.05 | 0.05 | 0.05 | 0.05 |
| `speed` | 0.30 | 0.20 | 0.05 | 0.05 | 0.05 | 0.30 | 0.05 |
| `low_risk` | 0.30 | 0.05 | 0.20 | 0.25 | 0.15 | 0.05 | 0.00 |

`--weights-json FILE` overrides single weights (unknown names are
refused). Ties: Stage 10 rank, then repo id.

### Result

Status: `RECOMMENDED`, `RECOMMENDED_WITH_CONDITIONS`,
`PROVISIONAL_ONLY` (nothing cleared; provisional picks must not be
used), or `NO_ELIGIBLE_MODEL`.

Per model: role (primary / alternative / provisional), score,
components, suggested mode, hardware verdict, competition status,
license category, parameters, revision, reasons, cautions, conditions,
and next steps (meet conditions, pin a revision, accept gated terms,
read the license, Stage 12 download or reuse of local weights).
Every model that is not shown has a reason in `rejected`. The source
report path and SHA-256, the policy summary, and the resolved weights
are recorded.

Output (new or empty folder): `model_recommendation.json` and
`model_recommendation.md`.

### CLI

```powershell
# 1. Stage 10 report (needs a verified policy file to clear any model)
.\.venv\Scripts\python.exe -m src.model_discovery report --modality image --task classification --num-samples 1200 --policy config\competitions\dac_2026.model_policy.json --output-dir reports\model_discovery\image_cls
# 2. recommendation (offline)
.\.venv\Scripts\python.exe -m src.model_recommendation recommend --report reports\model_discovery\image_cls
.\.venv\Scripts\python.exe -m src.model_recommendation recommend --report reports\model_discovery\image_cls --objective speed --mode finetune_head --output-dir reports\model_recommendation\image_cls
.\.venv\Scripts\python.exe -m src.model_recommendation objectives
```

Exit code 2 means a recommendation error (for example the report is
not a Phase 10.6 report).

### Python

```python
from src.model_recommendation import RecommendationConfig, recommend_from_file, write_recommendation

result = recommend_from_file(r"reports\model_discovery\image_cls",
                             RecommendationConfig(objective="balanced", target_mode="finetune_full"))
print(result.status, result.headline())
write_recommendation(result, r"reports\model_recommendation\image_cls")
```

### Not in Phase 11.1

Architecture knowledge base and non-pretrained baselines (11.2),
training hyperparameters (11.3), evidence from earlier experiments and
ensembles (11.4), decision record and Stage 12 hand-off (11.5), agent
tools and orchestrator command (11.6).

## Phase 11.2 - Knowledge Base and Non-Pretrained Baselines

Status: DRAFT (Stage 11 is NOT READY; Phase 11.3 and later are not started).

### Module

`src/model_recommendation/knowledge_base.py`: `FAMILY_PROFILES`,
`FamilyProfile`, `match_family`, `family_notes`, `knowledge_for`,
`list_families`, `BASELINES`, `Baseline`, `recommend_baselines`,
`baseline_dicts`. Offline tables, standard library only. They are rules
of thumb written at delivery time (December 2026), not benchmark
results; evidence from your own experiments (Phase 11.4) will outrank
them.

### Architecture family profiles

One profile for every family that Stage 10 can search for (image,
text, audio, video, tabular, multimodal), with: modality, usual tasks,
typical parameter range (millions), typical input, speed tier
(fast / medium / slow), the data sizes it usually suits (small < 2,000
samples, medium < 20,000, large), strengths, weaknesses, and notes.

`match_family(repo_id, architectures)` finds the family: the
architecture class name decides first; the repo id wins when it names a
specialisation (`indobert` over `bert`, `mdeberta` over `deberta`) or
when the class is a generic text encoder (`BertModel` used by E5 or
MiniLM checkpoints). Short names must start a word (`fastvit` is not
`ast`), and the family named first wins (`detr-resnet-50` is DETR).

### Non-pretrained baselines

Methods that need no pretrained weights, per modality and task, each
with data-size fit, speed, dependencies, and the project module that
already implements it where one exists:

| Modality | Baselines (first = suggested first) |
|---|---|
| tabular | gradient boosting (LightGBM / CatBoost, `src/training`), random forest, logistic / ridge |
| text | TF-IDF + logistic regression / linear SVM (`src/nlp/text_baseline.py`), TF-IDF + ridge (regression), token-feature tagger (NER) |
| image | small CNN from scratch, hand-crafted features + gradient boosting, U-Net from scratch (segmentation), detector from scratch (detection) |
| audio | MFCC / spectral statistics + LightGBM (`src/audio/audio_baseline.py`), log-mel CNN (`src/audio/audio_neural.py`) |
| video | frame / temporal statistics + gradient boosting (`src/video/video_baseline.py`) |
| multimodal | per-modality baselines + late fusion (`src/multimodal/multimodal_fusion.py`) |

Baselines that fit the data size come first; the others carry a note.

### Changes to the recommendation

- Each recommended / alternative / provisional model has `family` and
  `knowledge` (family profile summary), and a caution when the family
  does not suit the task's modality, task, or data size (for example
  ViT on a small dataset).
- The result has `pretrained_status` (from the `pretrained_models`
  checks in the Stage 10 report: PROHIBITED > UNKNOWN > RESTRICTED >
  ALLOWED; UNKNOWN without a policy) and `baselines` (default 3;
  `--baselines 0` turns them off). They need the task profile in the
  Stage 10 report; without one, a warning says so.
- New status `BASELINE_ONLY`: the policy PROHIBITS pretrained models and
  no model is eligible; the headline names the first baseline.
- Scores, eligibility rules, and the other statuses are unchanged from
  Phase 11.1. The result `phase` is now `11.2`; `load_recommendation`
  reads Phase 11.1 and 11.2 files.

### CLI

```powershell
# architecture family profiles (offline)
.\.venv\Scripts\python.exe -m src.model_recommendation families --modality image --task classification
# non-pretrained baselines for a task
.\.venv\Scripts\python.exe -m src.model_recommendation baselines --modality text --task classification --data-size small
# recommendation without the baseline list
.\.venv\Scripts\python.exe -m src.model_recommendation recommend --report reports\model_discovery\image_cls --baselines 0
```

## Phase 11.3 - Training Strategy per Model

Status: DRAFT (Stage 11 is NOT READY; Phase 11.4 and later are not started).

### Module

`src/model_recommendation/training_strategy.py`: `plan_training`,
`TrainingPlan`, `estimate_time`, `BASELINE_HINTS`, `baseline_hint`.
Rules of thumb to start from, not tuned values. Nothing is trained
(Stage 13).

### Training plan (per primary, alternative, and provisional model)

| Field | Rule |
|---|---|
| `approach` | suggested mode `finetune_full` or `finetune_head`; when only `inference` fits: `features_plus_classical` (frozen embeddings + logistic regression / gradient boosting) |
| `device`, `precision` | device from the Stage 10 fit entry; GPU: bf16 if supported, else fp16 mixed precision; CPU: fp32; DeBERTa fp16 warning |
| `batch_size`, `gradient_accumulation` | target effective batch per modality (image 32, text 16, audio 8, video 4, multimodal 16, tabular 256); halved when GPU memory / requirement < 3, quartered when < 1.5 or TIGHT; CPU at most 8 |
| `optimizer`, `learning_rate` | transformer full fine-tune AdamW 1e-5..5e-5; CNN full fine-tune 1e-4..1e-3; head only 1e-3..1e-2 |
| `schedule`, `warmup`, `weight_decay` | transformers: linear / cosine, 6-10% warm-up, 0.01; CNNs: cosine, 1-3 warm-up epochs (ConvNeXt 0.05, else 1e-4) |
| `epochs` | by data size: small 15-40 (head 30-60), medium 8-20 (15-30), large 3-8 (5-15); transformers full fine-tune use a third |
| `input`, `augmentation` | family typical input; augmentation per modality and task (for example SpecAugment for audio, box-aware crops for detection) |
| `validation`, `imbalance` | small data: (stratified) 5-fold; large: hold-out 10-20%; class-weight / threshold hints |
| `time_estimate` | factor x parameters x input units x samples / device speed, per epoch, times upper epochs and folds; factor 6 (full fine-tune) or 2 (forward only); default 8 TFLOPS GPU, 0.2 TFLOPS CPU; confidence low |

Notes in the plan explain the choice (gradual unfreezing on small
data, tight memory, CPU speed, more than 24 h estimated, ...).
Every non-pretrained baseline gets a `training_hint` (starting
settings).

### Changes to the recommendation

- `training_plan` on every listed model; `RecommendationConfig`
  gets `training_plans`, `gpu_tflops`, `cpu_tflops`.
- Result phase `11.3`; `load_recommendation` reads Phase 11.1 to 11.3.
- Scores, eligibility, and statuses are unchanged.

### CLI

```powershell
.\.venv\Scripts\python.exe -m src.model_recommendation recommend --report reports\model_discovery\image_cls --gpu-tflops 15 --output-dir reports\model_recommendation\image_cls
.\.venv\Scripts\python.exe -m src.model_recommendation recommend --report reports\model_discovery\image_cls --no-training-plan
```

## Phase 11.4 - Local Evidence and Diverse Shortlist

Status: DRAFT (Stage 11 is NOT READY; Phase 11.5 and later are not started).

### Module

`src/model_recommendation/evidence.py`: `scan_run_folders`,
`read_evidence_file`, `collect_evidence`, `summarize_evidence`,
`EvidenceRun`, `EvidenceSummary`, `build_portfolio`. Read-only,
standard library only.

### Local evidence

Sources (both optional, both read-only):

- **Run folders** under `--evidence-root` (for example `artifacts`):
  every folder with `run_metadata.json`, `validation_summary.json`,
  `metrics.json`, `summary.json`, `result(s).json` or
  `evaluation_summary.json` is one run; the files are merged. This is
  the layout of the Stage 5 vision baseline runs
  (`artifacts\vision\<dataset>\<run>\`). Model name from `model_id`,
  `model_name`, `model`, `repo_id`, `architecture`, `backbone`, ...;
  metrics from top-level keys (`accuracy`, `macro_f1`,
  `balanced_accuracy`, `rmse`, ...), a `metrics` object, or
  `primary_metric {name, value}`; split from `evaluation_split`;
  dataset from `dataset`, `dataset_name`, `manifest_sha256`, or the
  parent folder; `pretrained` / `initialization`. Limits: depth 8, 3,000
  files, 5 MB per file.
- **Evidence file** `--evidence-file` (CSV with a header, or a JSON
  list): `model`, `metric`, `value`, optional `split`, `dataset`,
  `pretrained`, `training_seconds`. Use it for Stage 6-9 results that
  are not in run folders.

Summary: one metric (`--evidence-metric`, default the first available
of macro_f1, f1, balanced_accuracy, accuracy, roc_auc, map, miou, dice,
r2, rmse, mae, mse, log_loss, wer, cer) and one dataset
(`--evidence-dataset`, default the one with the most runs; a warning
when there are several). Best run per architecture family (Phase 11.2
matching), scaled 0 (worst) to 1 (best); lower-is-better metrics are
inverted; a single family gets the neutral 0.5. Runs on a `test` split
are skipped unless `--allow-test-split` (choosing on the test split
leaks it). Runs whose model is not a known family (for example
LightGBM baselines) are listed for reference.

### Evidence in the score

Only when evidence is given: an `evidence` component with weight
`--evidence-weight` (default 0.2, added to the objective's weights;
the weighted mean is re-normalised). Families without a local run get
0.5 and a caution. Each model shows its family's best local result.
Without evidence every score is the same as in Phase 11.3. The weights
actually used are saved as `weights_used`.

### Diverse shortlist (portfolio)

`--portfolio N` (default 3, 0 = none) picks from the cleared
(eligible) models only, greedy by score with a 0.15 penalty per model
of the same family already picked, within `--time-budget-hours`
(Phase 11.3 estimates; unknown times are not counted and are noted).
It names an ensembling method for the task (soft voting / stacking for
classification, mean / ridge stacker for regression, weighted boxes
fusion for detection, probability averaging for segmentation).
Provisional (not cleared) models are never in the shortlist.

Result phase `11.4`; `load_recommendation` reads Phase 11.1 to 11.4.

### CLI

```powershell
# what the local experiments say (read-only)
.\.venv\Scripts\python.exe -m src.model_recommendation evidence --evidence-root artifacts
# recommendation with evidence and a 3-model shortlist within 12 hours
.\.venv\Scripts\python.exe -m src.model_recommendation recommend --report reports\model_discovery\image_cls --evidence-root artifacts --evidence-file reports\my_results.csv --portfolio 3 --time-budget-hours 12 --output-dir reports\model_recommendation\image_cls_v2
```

## Phase 11.5 - Decision Record and Stage 12 Hand-off

Status: DRAFT (Stage 11 is NOT READY; Phase 11.6 is not started).

### Module

`src/model_recommendation/decision.py`: `decide`, `check_decision`,
`verify_decision`, `load_decision`, `render_decision`,
`DecisionError`. No network; nothing is downloaded or installed.

### Decision-time checks

A recommendation is advice; `decide` records YOUR choice, only when
every check passes. If one fails, nothing is written and every failed
check is listed.

| Check | Passes when |
|---|---|
| `recommendation` | the model is the primary or an alternative of the recommendation (PROVISIONAL and rejected models are refused); or `--baseline ID` names one of its non-pretrained baselines |
| `report_unchanged` | the Stage 10 report still has the SHA-256 recorded in the recommendation |
| `competition` | the status re-derived from the report is still ALLOWED / RESTRICTED under a `verified_by_user` policy |
| `policy_unchanged` | the policy file, re-read with the Stage 10 loader, still has the SHA-256 recorded in the report |
| `pinned_revision` | Hub model: a 40-character commit sha (not a branch such as `main`); local model: a local path |
| `conditions` | RESTRICTED: `--accept-conditions` (every condition is listed in the record) |
| `license` | a license that needs review: `--acknowledge-license` |
| `gated` | gated Hub access: `--acknowledge-gated` |

For a baseline the model checks are NOT_APPLICABLE (no weights).

### Output (new or empty folder)

- `model_decision.json` (`aica-model-decision/1`): who (`--decided-by`,
  optional, stays local), when, the choice, every check, accepted
  conditions, acknowledgements, the training plan, and SHA-256 of the
  recommendation, the Stage 10 report, the policy, and the manifest.
- `install_manifest.json` (`aica-install-manifest/1`, status
  `PENDING_STAGE_12`): source, repo id, pinned revision, URL, local
  path, whether a download is needed, file patterns (safetensors first;
  `.bin` / `.pt` only as fallback because pickle files can run code),
  estimated download size, gated status, license. For a baseline:
  status `NOTHING_TO_DOWNLOAD` with its dependencies.
- `model_decision.md`: readable summary.
- Optional `--audit-log FILE`: one JSON line per decision (append).

`verify_decision` / `verify` re-hashes the manifest and, unless
`--no-sources`, the recommendation and report files; Stage 12 should
refuse a folder that does not verify.

### CLI

```powershell
# checks only
.\.venv\Scripts\python.exe -m src.model_recommendation decide --recommendation reports\model_recommendation\image_cls --model facebook/convnext-tiny-224 --dry-run --output-dir reports\model_decisions\image_cls
# record the decision
.\.venv\Scripts\python.exe -m src.model_recommendation decide --recommendation reports\model_recommendation\image_cls --model facebook/convnext-tiny-224 --decided-by fatina --audit-log reports\model_decisions\audit_log.jsonl --output-dir reports\model_decisions\image_cls
# before Stage 12
.\.venv\Scripts\python.exe -m src.model_recommendation verify --decision reports\model_decisions\image_cls
```

Exit code 2 means the decision was refused or the folder does not
verify. The recommendation result itself is unchanged (phase 11.4).

## Phase 11.6 - One-Stop Run, Agent Tools and Orchestrator

Status: DRAFT. Stage 11 becomes READY only through the separate
`mark_stage11_ready` script after a passing full regression.

### One-stop run

`python -m src.model_recommendation report` (module
`src/model_recommendation/pipeline.py`, `run_pipeline`) runs, into ONE
new or empty folder:

1. the Stage 10 combined report (`discovery/`), with every option that
   Stage 11 does not know passed to Stage 10 unchanged (`--modality`,
   `--task`, `--num-samples`, `--policy`, `--online`, `--mode`,
   `--no-hardware`, ...); offline unless you pass `--online`. Or, with
   `--from-discovery-report`, an existing Phase 10.6 report (then no
   Stage 10 options are allowed);
2. the Stage 11 recommendation (`recommendation/`), with every
   `recommend` option except that the planned use is `--target-mode`
   (Stage 10 has its own `--mode`);
3. `stage11_summary.md`: the headline, the file paths, and the exact
   `decide` command for the primary (with `--accept-conditions` when it
   has conditions), the baseline command when pretrained models are
   prohibited, or a note that nothing can be chosen yet.

The decision stays your own explicit step (`decide`, Phase 11.5).
Nothing is chosen, downloaded, or installed by `report`.

```powershell
.\.venv\Scripts\python.exe -m src.model_recommendation report --modality image --task classification --num-samples 1200 --policy config\competitions\dac_2026.model_policy.json --target-mode finetune_full --evidence-root artifacts --output-dir reports\stage11\image_cls
# or from an existing Stage 10 report
.\.venv\Scripts\python.exe -m src.model_recommendation report --from-discovery-report reports\model_discovery\image_cls --output-dir reports\stage11\image_cls_2
```

### Agent tools (read-only, opt-in)

`create_default_tool_registry(include_model_recommendation=True)` adds
(`src/agent/model_recommendation_tools.py`):

| Tool | What it does |
|---|---|
| `summarize_model_recommendation` | status, primary, alternatives, conditions, rejected models of a `model_recommendation.json` inside the allowed roots |
| `list_architecture_families` | offline family profiles for a modality / task |
| `suggest_baselines` | non-pretrained baselines with a starting hint |
| `verify_model_decision` | re-checks a decision folder inside the allowed roots; writes nothing |

No tool uses the network or writes files; paths outside the allowed
roots raise `PermissionError`. Running a recommendation and recording a
decision stay user commands.

### Orchestrator

`/model-recommend report|recommend|decide|verify|evidence|families|baselines [opsi]`
runs the Stage 11 CLI inside the assistant (exit code 2 is shown as
"berhenti (kode 2)"). The orchestrator's agent registry now includes
the Stage 11 tools.

### Stage 11 phase status

| Phase | Content | Status |
|---|---|---|
| 11.1 | Recommendation core (scores, eligibility, PROVISIONAL, reasons) | DRAFT |
| 11.2 | Knowledge base and non-pretrained baselines | DRAFT |
| 11.3 | Training strategy per model | DRAFT |
| 11.4 | Local evidence and diverse shortlist | DRAFT |
| 11.5 / 11.5.1 | Decision record, Stage 12 install manifest, Windows newline fix | DRAFT |
| 11.6 | One-stop run, agent tools, orchestrator | DRAFT |

All phases become READY together when `mark_stage11_ready` is run with
a passing full regression.
