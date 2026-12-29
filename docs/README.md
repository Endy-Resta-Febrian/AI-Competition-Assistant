# Documentation

Technical documentation for AI Competition Assistant v3.0. Start with the [project README](../README.md) for installation and basic use.

**Status (2026-12-27):** all 18 roadmap stages are READY, and later work is merged. See the [roadmap](ROADMAP.md) for the evidence and next steps, and the [changelog](CHANGELOG_stage19.md) for recent work.

## Use the assistant

| Guide | Content |
|---|---|
| [Web interface](ui/README.md) | Local pages for datasets, models, runs, experiments and knowledge |
| [Terminal view](ui/TERMINAL.md) | Full-screen terminal with chat and a live graph (Indonesian) |
| [Chat page](ui/CHAT.md) | Slash commands, context files, image classification, notebooks (Indonesian) |
| [AI models](MODELS.md) | Every model the project uses, with purpose and license |
| [Model switching](model_switching.md) | One model per task on a 6 GB GPU (Indonesian) |
| [Frozen pretrained models: images and videos](pretrained/README.md) | Hugging Face features with a light classifier |
| [Ask about images: `/vision`](vision_chat.md) | Local vision model (Indonesian) |
| [Think and write: `/reason`](reason_command.md) | Local reasoning model (Indonesian) |
| [Write and run code: `/code`](code_command.md) | Short scripts on the tested modules, with automatic repair, tuning, a notebook of the result, and continuing earlier scripts (Indonesian) |
| [File detection: `/auto`](auto_routing.md) | Sends a file path to the right tool (Indonesian) |
| [CSV tools for `/agent`](agent_data_tools.md) | Read-only questions about a CSV (Indonesian) |
| [Run log and error report](run_log/README.md) | Automatic table of scores, settings and submissions; checks before a run; one error file to send (Indonesian) |
| [General competition workflow](competition/README.md) | Regression, binary and multiclass from one JSON specification (Indonesian) |
| [Exam cheating](exam_cheating/README.md) | Cheating detection from exam videos: features, training, submission |
| [Obsidian and Graphify](integrations/README.md) | Vaults, code maps, and setup |

## Stage documentation

| Stage | Documentation | Checkpoint |
|---:|---|---|
| 3 | Dataset Intelligence | [2026-11-10](checkpoints/phase-3-dataset-intelligence-2026-11-10.md) |
| 4 | Tabular Intelligence | [Phase 04](../reports/checkpoints/PHASE_04_TABULAR_INTELLIGENCE.md) |
| 5 | [Computer Vision](vision/README.md), [label review](vision/vlm_label_review.md) | [Phase 05](../reports/checkpoints/PHASE_05_COMPUTER_VISION.md) |
| 6 | [NLP / Text](nlp/README.md) | [2026-11-15](checkpoints/phase-6-nlp-2026-11-15.md) |
| 7 | [Audio](audio/README.md) | [2026-12-10](checkpoints/phase-7-audio-2026-12-10.md) |
| 8 | [Video](video/README.md) | [2026-12-10](checkpoints/phase-8-video-2026-12-10.md) |
| 9 | [Multimodal](multimodal/README.md) | [2026-12-10](checkpoints/phase-9-multimodal-2026-12-10.md) |
| 10 | [Model Discovery](model_discovery/README.md) | [2026-12-10](checkpoints/phase-10-model-discovery-2026-12-10.md) |
| 11 | [Model Recommendation](model_recommendation/README.md) | [2026-12-10](checkpoints/phase-11-model-recommendation-2026-12-10.md) |
| 12 | [Model Installation](model_installation/README.md) | [2026-12-11](checkpoints/phase-12-model-installation-2026-12-11.md) |
| 13 | [Shared Training](shared_training/README.md) | [2026-12-11](checkpoints/phase-13-shared-training-2026-12-11.md) |
| 14 | [Prediction and Submission](prediction_submission/README.md) | [2026-12-11](checkpoints/phase-14-prediction-submission-2026-12-11.md) |
| 15 | [Experiment Management](experiment_management/README.md) | [2026-12-11](checkpoints/phase-15-experiment-management-2026-12-11.md) |
| 16 | [Knowledge Management](knowledge_management/README.md) | [2026-12-11](checkpoints/phase-16-knowledge-management-2026-12-11.md) |
| 17 | [Cross-Testing](cross_testing/README.md) | [2026-12-12](checkpoints/phase-17-cross-testing-2026-12-12.md) |
| 18 | [User Interface](ui/README.md) | [2026-12-12](checkpoints/phase-18-user-interface-2026-12-12.md) |

Stages 1 and 2 (application foundation and technical evaluation) have no separate guide.

Work after the 18 stages:

| Phase | Documentation |
|---|---|
| 19 | [Task Intelligence](task_intelligence/README.md) and its [first checkpoint](checkpoints/phase-19-task-intelligence-2026-12-13.md) |
| 20 | [Integrations](integrations/README.md), [knowledge vault](integrations/AUTO_VAULT.md), [artifact vault](integrations/ARTIFACT_VAULT.md) |

## Real-data results

* [Simulation log](real_data_tests/SIMULASI.md): the recorded trials on datasets that have a Kaggle score, with validation and leaderboard scores (Indonesian)
* [Shipment status results](task_intelligence/STATUS_PENGIRIMAN_HASIL.md): scores and the inference notebook (Indonesian)
* [Tests on real competition data](real_data_tests/README.md) and the [hand-written shipment status baseline](real_data_tests/STATUS_PENGIRIMAN.md) (Indonesian)

## Agent

* [Architecture](agent/ARCHITECTURE.md) and [security](agent/SECURITY.md)
* [First agent checkpoint](checkpoints/agent-core-orchestration-2026-11-09.md)

The agent supports every stage; it is not a roadmap stage of its own.

## Rules for this documentation

* Describe what the code does today, and mark planned work as planned.
* Keep synthetic tests apart from real-data performance.
* Record test scope, limitations and required versions.
* Do not rewrite checkpoints. They describe the project on their own date, so their status can be older than the current one.
