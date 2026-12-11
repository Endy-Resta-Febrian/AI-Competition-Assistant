"""Shared training and evaluation components (Stage 13).

Phase 13.1: the run contract (``contract.py``). ``validate_spec`` checks
a run spec (task and metric, the registered model and its hashes, the
Stage 11 decision that clears pretrained weights, the dataset manifest
SHA-256, split rules, training bounds); ``init_run`` creates the PLANNED
run folder (``run_spec.json`` + ``run_metadata.json``, the layout that
Stage 11 already reads as evidence); ``update_run`` moves its status;
``check_run_folder`` re-checks it. Nothing is trained.

Phase 13.2: deterministic splits and the leakage guard (``splits.py``).
``make_split`` (random, stratified, group, time, manifest) and
``check_leakage`` (id, group, duplicate content or files, time order,
label coverage and drift); ``write_split`` writes ``split_manifest.csv``
and ``split_report.json`` and refuses a split that leaks.

Phase 13.3: shared evaluation (``evaluation.py``). One prediction file
format (``aica-predictions/1``) and one summary format
(``aica-eval-summary/1``) for every modality, scored by the existing
``src.evaluation`` evaluators; ``evaluate_run`` writes
``validation_summary.json`` (read by Stage 11 as evidence) into a run.

Phase 13.4: training adapters and the run lifecycle (``adapters.py``,
``lifecycle.py``). ``plan_run`` is the dry run (checks, the pipeline's
own config, memory and time estimate); ``execute_run`` / ``resume_run``
call a runner you give and move the run to COMPLETED, FAILED or STOPPED;
state, checkpoints and a cooperative stop are kept in the run folder.
Nothing here calls a pipeline by itself.

Phase 13.5: run comparison (``comparison.py``). ``compare_runs`` compares
only runs with the same task, data and primary metric, groups repeats
(runs that differ only in the seed) and ranks configurations by their
mean; ``select_best`` says how sure the choice is; ``plan_repeats``
prepares more seeds; ``write_comparison`` writes ``best_run.json`` and an
evidence CSV that Stage 11 reads.

Phase 13.6: ``pipeline.py``, the one-stop report (``run_stage13_report``:
runs, split, leakage, test use, comparison, best run, next command), the
read-only agent tools (``src/agent/shared_training_tools.py``) and the
``/shared-training`` orchestrator command. Stage 13 closes here.
"""

from src.shared_training.contract import (
    MODALITIES,
    TASKS,
    ContractError,
    check_run_folder,
    direction,
    example_spec,
    init_run,
    load_spec,
    read_metadata,
    spec_from_decision,
    update_run,
    validate_spec,
)

from src.shared_training.pipeline import build_report, run_stage13_report
from src.shared_training.comparison import ComparisonError, collect_runs, compare_runs, plan_repeats, select_best
from src.shared_training.comparison import write_comparison
from src.shared_training.adapters import build_config, plan_run, translate_config
from src.shared_training.lifecycle import LifecycleError, execute_run, request_stop, resume_info, resume_run, stop_run
from src.shared_training.evaluation import (
    EvalError,
    compute_metrics,
    evaluate_predictions,
    evaluate_run,
    read_predictions,
    write_predictions,
)
from src.shared_training.splits import (
    POLICIES,
    SplitError,
    check_leakage,
    make_split,
    read_manifest,
    write_split,
)

__all__ = [
    "ComparisonError", "ContractError", "build_report", "run_stage13_report", "EvalError", "LifecycleError", "MODALITIES", "POLICIES", "SplitError", "TASKS",
    "build_config", "check_leakage", "check_run_folder", "collect_runs", "compare_runs", "compute_metrics",
    "direction", "evaluate_predictions", "evaluate_run", "example_spec", "execute_run", "init_run", "load_spec",
    "make_split", "plan_repeats", "plan_run", "read_manifest", "read_metadata", "read_predictions", "request_stop",
    "resume_info", "resume_run", "select_best", "spec_from_decision", "stop_run", "translate_config", "update_run",
    "validate_spec", "write_comparison", "write_predictions", "write_split",
]
