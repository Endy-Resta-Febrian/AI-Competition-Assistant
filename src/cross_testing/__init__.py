"""Cross-dataset and cross-modality testing (Stage 17).

Phase 17.6: the one-stop status (``pipeline.py``), read-only agent tools
(``src/agent/cross_testing_tools.py``) and the ``/crosstest`` command.

Phase 17.5: the compatibility sweep over your own CSV datasets (``sweep.py``), read only.

Phase 17.4: the result matrix, run comparison and Markdown report (``matrix.py``).

Phase 17.3: the cross-test guard (``guard.py``): test answers opened only by the
score step, no network, no write outside the run folder, same result when
repeated, no absolute path or secret in the records.

Phase 17.2: the scenario runner (``runner.py``): the existing stages
(dataset intelligence, the modality profilers, Stage 14 submission checks)
run on every scenario, PASS/FAIL/SKIP per step, written into a new run folder.

Phase 17.1: the scenario catalog (``catalog.py``: modality, task, metric and
edge cases of every scenario) and deterministic synthetic datasets for each
scenario (``fixtures.py``), written into a new folder with a SHA-256
manifest. Local only: standard library, no network, no AI model; the test
answers sit apart in ``scoring/`` for a later scorer and are never read by
the system under test.
"""

from src.cross_testing.catalog import (
    CATALOG_SCHEMA,
    EDGE_CASES,
    MODALITIES,
    PHASE_17_1,
    SCENARIOS,
    TASKS,
    CatalogError,
    coverage,
    get_scenario,
    list_scenarios,
    render_coverage,
    validate_catalog,
)

from src.cross_testing.fixtures import (
    FIXTURES_SCHEMA,
    MANIFEST_FILE,
    FixtureError,
    build_scenario_files,
    check_fixtures,
    make_fixtures,
    plan_fixtures,
    read_manifest,
    render_check,
)

from src.cross_testing.guard import (
    GUARD_SCHEMA,
    GuardError,
    check_run,
    guard_status,
    guarded_run,
    render_guard,
)

from src.cross_testing.matrix import (
    COMPARE_SCHEMA,
    MATRIX_SCHEMA,
    MatrixError,
    build_matrix,
    compare_runs,
    render_compare,
    render_matrix,
    render_report,
    write_report,
)

from src.cross_testing.pipeline import STATUS_SCHEMA, crosstest_status, render_status

from src.cross_testing.sweep import (
    SWEEP_SCHEMA,
    SweepError,
    load_spec,
    render_sweep,
    sweep_datasets,
    write_sweep_report,
)

from src.cross_testing.runner import (
    RUN_SCHEMA,
    STEP_NAMES,
    RunError,
    read_run,
    render_run,
    run_scenarios,
    score_predictions,
)

__all__ = [
    "STATUS_SCHEMA", "crosstest_status", "render_status",
    "SWEEP_SCHEMA", "SweepError", "load_spec", "render_sweep", "sweep_datasets", "write_sweep_report",
    "COMPARE_SCHEMA", "MATRIX_SCHEMA", "MatrixError", "build_matrix", "compare_runs", "render_compare",
    "render_matrix", "render_report", "write_report",
    "GUARD_SCHEMA", "GuardError", "check_run", "guard_status", "guarded_run", "render_guard",
    "RUN_SCHEMA", "STEP_NAMES", "RunError", "read_run", "render_run", "run_scenarios", "score_predictions",
    "CATALOG_SCHEMA", "EDGE_CASES", "MODALITIES", "PHASE_17_1", "SCENARIOS", "TASKS", "CatalogError",
    "coverage", "get_scenario", "list_scenarios", "render_coverage", "validate_catalog",
    "FIXTURES_SCHEMA", "MANIFEST_FILE", "FixtureError", "build_scenario_files", "check_fixtures",
    "make_fixtures", "plan_fixtures", "read_manifest", "render_check",
]
