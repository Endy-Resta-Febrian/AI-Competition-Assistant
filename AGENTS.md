# AI Competition Assistant - Project Instructions

## Core Principles

- Local-first AI architecture.
- LM Studio is the current default inference provider for the application.
- Ollama may be used as an additional local inference provider when explicitly configured.
- Never switch to cloud AI or paid APIs automatically.
- Ask for explicit permission before using any cloud AI service.
- Preserve existing global OpenCode and 9Router configurations.
- Do not expose credentials, API keys, or private data.

## Competition Workflow

1. Understand competition objectives and evaluation metrics.
2. Inspect dataset structure and data types.
3. Perform exploratory data analysis.
4. Identify data quality issues and leakage risks.
5. Build reproducible preprocessing pipelines.
6. Establish baseline models.
7. Train and evaluate candidate models.
8. Optimize using valid validation strategies.
9. Generate and validate submissions.

## Supported Data Types

- Numerical and tabular data
- Images and computer vision
- Audio and sound classification

Do not assume a model supports every modality.

## Dataset Integrity

- Never overwrite original datasets.
- Never silently modify original labels.
- Keep an audit log for label changes.
- Uncertain samples must be marked for review.
- Use quarantine rather than permanent deletion.
- Never use test labels for training or label correction.
- Prevent data leakage during preprocessing and validation.

## Machine Learning Standards

- Establish a baseline before complex modeling.
- Use appropriate validation strategies.
- Respect competition evaluation metrics.
- Track random seeds, configurations, and results.
- Separate training, validation, and test data.
- Keep experiments reproducible.

## Resource Management

- Prefer Python 3.12 project virtual environment.
- Store project data, caches, and artifacts on D:.
- Consider available RAM and GPU VRAM before loading models.
- Avoid loading multiple large models simultaneously.
- Do not install dependencies globally.

## Development Rules

- Inspect existing files before editing.
- Avoid unnecessary dependencies.
- Explain significant architectural decisions.
- Add tests for important functionality.
- Do not claim a feature works before testing it.
- Keep modules modular and maintainable.
