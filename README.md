# AI Competition Assistant v3.0

A modular, local-first assistant for machine learning and data science competitions. It reads the rules and the data, builds and compares models, validates predictions, and keeps a searchable record of what was done. Language models run on your own computer through LM Studio.

**Status (2026-12-30):** all 18 roadmap stages are READY. Later work added multi-table competitions, a chat page, a full-screen terminal, pretrained image, video, audio and text models, a run log, and `/code`, which writes and runs short scripts. The full test suite runs on GitHub for every pull request. The assistant is still being proven on real competition data: four competitions have a leaderboard score so far, three of them practice competitions.

[Quick start](#quick-start) · [What it can do](#what-it-can-do) · [Obsidian and Graphify](#obsidian-and-graphify) · [Results on real data](#results-on-real-data) · [Project status](#project-status) · [Documentation](#documentation)

## Principles

* **Local first.** LM Studio is the default provider and Ollama is supported when configured. There is no automatic cloud or paid API fallback.
* **Rules first.** Competition limits on pretrained models, external data, LLMs and AutoML are read and respected. UNKNOWN never counts as permission.
* **Original data stays unchanged.** Label corrections go to new files, and a person decides on each one.
* **No leakage.** Training, validation and test data stay separate, and test labels are never used.
* **Reproducible.** Seeds, configurations and results are recorded.

## What it can do

| Area | Capabilities | Documentation |
|---|---|---|
| Tabular data | Inspection, EDA, data quality and readiness checks, classification and regression baselines, model comparison | [Phase 04 checkpoint](reports/checkpoints/PHASE_04_TABULAR_INTELLIGENCE.md) |
| Scripts on request | `/code` writes a short script on the tested modules, runs it, repairs its errors, and saves a notebook with charts, scores and the submission, plus a copy that runs on Kaggle without this repository. Joins extra tables without using rows from the future, tunes, blends and averages models over several seeds, moves the decision threshold for F1 metrics, chooses features stepwise, validates by time, builds features from earlier values for forecasting, uses date and text columns, encodes categories with many values by their average answer, warns when the test data differs from the training data, and continues earlier scripts | [Code command](docs/code_command.md) |
| Multi-table competitions | Finds tables, keys and relations, reads the task description, summarises large tables with SQL (DuckDB), trains LightGBM and optional CatBoost or XGBoost, blends folds, and writes a self-contained inference notebook | [Task Intelligence](docs/task_intelligence/README.md) |
| Images | Dataset and annotation checks, classification, detection, semantic and panoptic segmentation, K-fold fine-tuning of pretrained models, picture pairs without labels, labels from class folders or a CSV file, label review with a local vision model | [Vision](docs/vision/README.md), [Pretrained features](docs/pretrained/README.md) |
| Text, audio, video | Profiling, preprocessing, classical baselines, optional neural models, K-fold fine-tuning of IndoBERT and NusaBERT, validated submissions (classification) | [NLP](docs/nlp/README.md), [Audio](docs/audio/README.md), [Video](docs/video/README.md) |
| Multimodal data | Feature extraction per modality, early and late fusion, optional neural fusion | [Multimodal](docs/multimodal/README.md) |
| Models | Hugging Face discovery, license and rule checks, recommendation, controlled installation | [Discovery](docs/model_discovery/README.md), [Recommendation](docs/model_recommendation/README.md), [Installation](docs/model_installation/README.md) |
| Training to submission | Shared run format, leakage guard, run comparison, prediction, submission validation, blending, ledger | [Training](docs/shared_training/README.md), [Submission](docs/prediction_submission/README.md) |
| Records and knowledge | Experiment registry, notebooks, lineage, knowledge graph, Obsidian vaults, Graphify code map | [Experiments](docs/experiment_management/README.md), [Knowledge](docs/knowledge_management/README.md), [Integrations](docs/integrations/README.md) |
| Run log | Every training and prediction command saves its score, settings and submission in one Excel table, and errors in one file to send | [Run log](docs/run_log/README.md) |
| Interface | Full-screen terminal with a live graph, plain terminal, local web pages, and a chat page with slash commands | [Terminal view](docs/ui/TERMINAL.md), [Web interface](docs/ui/README.md), [Chat page](docs/ui/CHAT.md) |

## Quick start

The project is developed on Windows with Python 3.12.

### 1. Install

```powershell
git clone https://github.com/Endy-Resta-Febrian/AI-Competition-Assistant.git
cd AI-Competition-Assistant
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

`requirements.txt` covers every feature except PyTorch, which depends on your GPU. For CUDA 13.0:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-vision-cu130.txt --index-url https://download.pytorch.org/whl/cu130
```

Other platforms, CUDA versions or CPU-only machines may need a different PyTorch command.

### 2. Set up the local models

1. Install [LM Studio](https://lmstudio.ai), download the models, and start its local server.
2. Check the server address in `config/app.json` (default `http://localhost:1235/v1`).
3. Check the model ids in `config/models.json` against the output of `lms ls`.

| Profile | Used for | Default model |
|---|---|---|
| `code` | Main chat, `/ask`, `/code`, reading task descriptions | `omnicoder-9b` (context 16384, gpu 0.6) |
| `agent` | `/agent` | `google/gemma-4-e2b` |
| `vision` | `/vision` and image label review | `qwen_qwen3-vl-8b-instruct` |
| `embedding` | Prepared, not used by the code yet | `text-embedding-nomic-embed-text-v1.5` |

The assistant loads the model a task needs and unloads the other large one, so it fits a 6 GB GPU. See [Model switching](docs/model_switching.md). All models of the project, including the pretrained ones for competitions, are listed with their licenses in [AI models](docs/MODELS.md).

### 3. Run

```powershell
# Choose a view from a menu
.\.venv\Scripts\python.exe -m src.main

# Full-screen terminal: chat on the left, a live graph on the right
.\.venv\Scripts\python.exe -m src.main terminal

# Web interface with chat, then open http://127.0.0.1:8765/chat
.\.venv\Scripts\python.exe -m src.main web --root "D:\my-data"

# Plain line-by-line terminal
.\.venv\Scripts\python.exe -m src.main klasik
```

If you installed the project before this view was added, run `pip install -r requirements.txt` again (it needs `textual`). See the [terminal guide](docs/ui/TERMINAL.md).

`--root` adds a folder that the chat page may read. The server listens only on 127.0.0.1.

### Main commands

Type `/help` in the terminal, or `/` in the chat page, for the full list.

| Command | Purpose |
|---|---|
| `/inspect`, `/eda`, `/dataset-intelligence` | Inspect and analyze a dataset; `/eda` also names related, repeated and interacting features |
| `/task map`, `understand`, `train`, `predict`, `notebook` | Multi-table competition workflow |
| `/agent`, `/ask`, `/reason`, `/vision` | Ask the agent, code, reasoning or vision model |
| `/code` | The code model writes a short script on the tested modules, runs it on your data and repairs its errors; `/code lanjutkan ...` changes the last script and compares the scores ([guide](docs/code_command.md)) |
| `/model`, `/auto` | Switch models, and route file paths to the right tool |
| `/model-discovery`, `/model-recommend`, `/model-install` | Find, choose and install models |
| `/shared-training`, `/submission`, `/experiments` | Train, submit and record runs |
| `/knowledge`, `/vault` | Knowledge graph and Obsidian vaults |
| `/log` | Check GPU, packages and data, and list the logged runs and errors ([guide](docs/run_log/README.md)) |
| `/crosstest`, `/ui` | Cross-dataset tests and the web interface |
| `/konteks`, `/classify`, `/relabel`, `/sortir`, `/notebook`, `/jupyter`, `/pip` | Chat page only: pinned context, image labels, notebooks and packages |

The `reasoning` profile for `/reason` is not in the default `config/models.json`; [its guide](docs/reason_command.md) shows how to add it.

## Obsidian and Graphify

The assistant works with two external projects. Neither is copied into this repository, and both are optional.

| Repository | What it is | How it is used here |
|---|---|---|
| [obsidianmd/obsidian-releases](https://github.com/obsidianmd/obsidian-releases) | Release manifest and plugin and theme registry of [Obsidian](https://obsidian.md). It has no app source code. | The assistant reads the latest version and searches plugins in a local copy. Vaults are Markdown folders that the separately installed Obsidian app opens. |
| [Graphify-Labs/graphify](https://github.com/Graphify-Labs/graphify) | Tool that turns a code folder into a knowledge graph (`graphifyy` on PyPI, Apache-2.0). Version 0.9.131 was used here. | The assistant calls its command line in code-only mode: parsing is local, without an LLM or API key. The graph can be exported to an Obsidian vault and queried. |

Together they produce three kinds of vault:

| Vault | Content | Updated |
|---|---|---|
| `aica-artifacts` | Your runs, metrics and submissions from `artifacts/`, linked by folder and date | On `/quit` or `/vault now` |
| `aica-knowledge` | Experiments, predictions and submissions in the Stage 15 registry. It stays empty until runs are registered. | On `/quit` or `/vault now` |
| Code maps | Functions and modules per source folder, from Graphify | Manually |

```powershell
.\.venv\Scripts\python.exe -m src.integrations status
.\.venv\Scripts\python.exe -m src.integrations graphify-build --scope src\orchestrator
.\.venv\Scripts\python.exe -m src.integrations graphify-vault --graph <graph.json> --vault-dir <new folder>
```

Text you write under `## My notes` in `aica-artifacts` and `aica-knowledge` is never overwritten. Setup steps are in the [integration guide](docs/integrations/README.md).

## Results on real data

**Shipment status prediction:** seven classes, nine related tables, 1.24 million training rows, scored by Macro F1.

| Model | Internal validation | Leaderboard (public / private) |
|---|---:|---:|
| `core-1`, LightGBM | 0.5788 | not recorded |
| `core-1` with derived columns, LightGBM and CatBoost | 0.5945 | 0.576 (split not recorded) |
| `core-3`, LightGBM | 0.6113 | **0.5869 / 0.5854** |

Internal validation is about 0.02 higher than the leaderboard, so treat the single holdout as optimistic. The `cv` command was added to give a more honest 5-fold estimate, but no full-data `cv` result has been recorded yet. The generated `core-3` notebook reproduced the original submission exactly (same SHA-256) without retraining.

**Practice competitions on Kaggle.** Validation is the internal score, and a dash means that it was not recorded.

| Goal | Task and metric | Validation | Leaderboard |
|---|---|---:|---:|
| House price prediction, with `/code` | Regression, RMSLE (lower is better) | 0.1284 | **0.12636** |
| Space passenger transport, with `/code` | Two classes, accuracy | - | **0.80547** |
| Ship passenger survival, with `/code` | Two classes, accuracy | 0.8417 | 0.77 |

The validation scores are 5-fold averages.

The [simulation log](docs/real_data_tests/SIMULASI.md) (in Indonesian) lists the recorded trials, including failed ones.

Details: [Shipment status results](docs/task_intelligence/STATUS_PENGIRIMAN_HASIL.md) and [real-data tests](docs/real_data_tests/README.md).

## Project status

All 18 stages are READY. The [roadmap](docs/ROADMAP.md) lists them with their test counts and checkpoints. READY does not promise accuracy on real data.

| Work after the 18 stages | State |
|---|---|
| Phase 19: Task Intelligence | Used on one real competition task. Next: a recorded full-data `cv` score. |
| Chat page, model switching, `/vision`, `/reason`, `/auto` | Installed |
| Phase 20: Obsidian and Graphify | Installed and checked on the project machine |
| Pretrained models for images, video, audio and text; notebooks for disaster images, cipher machines, panoptic segmentation and claim audits | Merged; no leaderboard score recorded yet |
| Run log, terminal view, `/code` | Merged; tested on Linux and Windows by GitHub |

The last full run on GitHub passed 3,387 tests with 12 skipped (Linux, 2026-12-30). The last recorded full run on the project machine (Windows) passed 2,738 with 10 skipped on 2026-12-18.

### Known limitations

* Text, audio, video and multimodal pipelines support classification only. The text, audio and video pipelines run from their own commands, not from the assistant.
* Video splits keep each person on one side only when you ask for it, with `--group-from-folder` or `--group-column` ([guide](docs/video/README.md)). Without these options, scores can be too high when one person appears in several clips.
* The panoptic segmentation pipeline was tested with synthetic images only, and it joins touching objects of one class.
* Image and text fine-tuning and `src.pretrained` use pretrained weights only after you state that the competition rules allow them (`--pretrained-policy allowed` or a policy file).
* `/code` joins extra tables on key columns and summarises them with all their rows, also rows that are later than the training row; use `/task` for very large tables. Its features from past values only cover the target, not other columns. The notebook for Kaggle has not been run on Kaggle itself yet. With OmniCoder it was used on three Kaggle practice competitions. The model can still write a wrong formula or skip part of a request, so read the script.
* Most tests use small synthetic data, so passing tests say little about scores on real data.
* Small local models can misread text and images. Check their output before you rely on it.

## Run the tests

```powershell
# Everything
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py"

# One area, for example Task Intelligence
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_task_intelligence*.py"
```

The full suite also needs PyTorch, because some test modules import it. GitHub runs it on Linux for every pull request and every push to `master`, and also on Windows ([workflow](.github/workflows/tests.yml)).

## Project structure

```text
AI-Competition-Assistant/
|-- config/                     app, model profiles, vision review, derived columns
|-- docs/                       documentation, roadmap, checkpoints
|-- experiments/                early regression experiments
|-- reports/checkpoints/        Phase 04 and 05 checkpoints
|-- scripts/shipment_status/    hand-written multi-table baseline
|-- src/
|   |-- main.py                 terminal entry point
|   |-- orchestrator/ router/ agent/ core/        assistant, model clients, tools
|   |-- dataset/ eda/ cleaning/ features/         data inspection and preparation
|   |-- training/ evaluation/ submission/         tabular models and metrics
|   |-- competition/ technical_evaluation/        competition specs and checks
|   |-- vision/ nlp/ audio/ video/ multimodal/    one package per modality
|   |-- pretrained/ media_common/                 Hugging Face features, shared media code
|   |-- exam_cheating/           exam video competition: features, training, submission
|   |-- model_discovery/ model_recommendation/ model_installation/
|   |-- shared_training/ prediction_submission/ experiment_management/ notebook/
|   |-- knowledge_management/ integrations/       vaults, Obsidian, Graphify
|   |-- run_log/                 automatic run table, checks, error report
|   |-- code_assistant/          /code: guard, tested functions, run and repair loop
|   |-- cross_testing/ ui/                        test matrix, web pages, chat
|   |-- tui/                     full-screen terminal view and its graph
|   `-- task_intelligence/                        multi-table competitions
|-- notebooks/                  standalone notebooks for disaster images, cipher machines, panoptic segmentation and claim audits
|-- tests/
|-- requirements.txt
`-- requirements-vision-cu130.txt
```

Datasets, models, `artifacts/`, `runs/` and generated reports stay on your machine and are not part of the repository. Do not commit credentials, competition data or personal configuration such as `config/chat.json` and `config/integrations.json`.

## Documentation

* [Documentation index](docs/README.md)
* [AI models used, with their licenses](docs/MODELS.md)
* [Roadmap and evidence](docs/ROADMAP.md)
* [Changes since Stage 19](docs/CHANGELOG_stage19.md)
* [Agent architecture](docs/agent/ARCHITECTURE.md) and [agent security](docs/agent/SECURITY.md)

## Credits

The full-screen terminal view is inspired by the design of [OpenCode](https://github.com/anomalyco/opencode) (MIT license). It is a separate implementation in Python with Textual and contains no OpenCode code. This project is not affiliated with OpenCode.

## License

[MIT](LICENSE)
