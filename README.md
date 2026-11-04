# AI Competition Assistant

A local-first AI assistant for machine learning competitions.

## Core Principles
- Local AI inference through LM Studio by default.
- No automatic cloud AI or paid API fallback.
- Original datasets and labels must remain unchanged.
- Experiments should be reproducible.

## Technology Stack
- Python 3.12
- LM Studio
- Pandas
- NumPy
- SciPy
- Matplotlib
- Seaborn

## Current Configuration
- Default provider: LM Studio
- API endpoint: http://localhost:1235/v1
- Configured model: qwen2.5-coder-7b-instruct
- Cloud fallback: Disabled
- Ollama client exists but is not integrated into the main orchestrator.

## Implemented Features
- Terminal application interface.
- Local LLM communication through LM Studio.
- CSV and directory inspection.
- Dataset structure and column analysis.
- Missing-value and duplicate detection.
- Dataset quality checks.
- Machine learning readiness assessment.
- Descriptive statistics and distribution analysis.
- Normality analysis.
- Data visualization.
- JSON and PNG EDA report generation.

## Development Status
### In Progress
- EDA integration into the main application workflow.
- Dataset intelligence improvements.

### Planned
- Tabular machine learning pipelines.
- Computer vision workflows.
- Audio classification workflows.
- Model evaluation and optimization.
- Competition submission generation.
- Graphical user interface.

## Installation
Create a virtual environment:
```powershell
py -3.12 -m venv .venv
```

Install dependencies:
```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## LM Studio Setup
1. Open LM Studio.
2. Load the configured local model.
3. Start the local inference server.
4. Confirm the endpoint is http://localhost:1235/v1.
5. Check config/app.json for the model configuration.

## Run the Application
```powershell
.\.venv\Scripts\python.exe -m src.main
```

## Run Tests
```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Latest recorded result: 47 tests passed.

## Project Structure
```text
AI-Competition-Assistant/
|-- config/
|-- data/
|-- experiments/
|-- artifacts/
|-- logs/
|-- reports/
|-- src/
|   |-- cleaning/
|   |-- core/
|   |-- dataset/
|   |-- eda/
|   |-- evaluation/
|   |-- features/
|   |-- label_audit/
|   |-- models/
|   |-- optimization/
|   |-- router/
|   |-- submission/
|   |-- tracking/
|   |-- training/
|-- tests/
|-- .gitignore
|-- AGENTS.md
|-- README.md
|-- requirements.txt
```

Some directories are reserved for future development.

## Data Integrity and Safety
- Never overwrite original datasets.
- Never silently modify original labels.
- Keep an audit log for label changes.
- Review uncertain samples manually.
- Prevent data leakage.
- Never use test labels for training.
- Do not commit credentials or private datasets.

## Project Goal
Build a modular, local-first assistant that supports machine learning competition workflows with data integrity, reproducibility, and transparent analysis.
