"""User Interface (Stage 18).

Phase 18.6: one-stop ``status`` and ``selftest`` (``status.py``), read-only agent tools
(``src/agent/ui_tools.py``) and the ``/ui`` command of the orchestrator (Stage 18 close-out).

Phase 18.5: experiment, knowledge and cross-test views (``records.py``), read only.

Phase 18.4: jobs (``jobs.py``). With ``serve --allow-run`` the page can start the Stage 17
commands make, run and sweep, each in its own NEW folder under the runs folder.

Phase 18.3: model views (``models.py``), read only: model families and baselines,
registered models and disk use, detected hardware.

Phase 18.2: dataset and competition views (``datasets.py``), read only; the data
folder is the only place a dataset can be named from.

Phase 18.1: a local, read-only web interface. ``state.py`` reads the project
(roadmap stage table, which packages are installed), ``pages.py`` renders
escaped HTML, ``server.py`` serves it on 127.0.0.1 only (GET only, no write,
no network, standard library). ``cli.py`` offers ``serve``, ``overview``,
``render`` and ``check``.
"""

from src.ui.state import (
    UI_SCHEMA,
    PHASE_18_1,
    UiError,
    project_overview,
    render_overview_text,
)
from src.ui.datasets import dataset_detail, list_competitions, list_datasets, sweep_report
from src.ui.records import crosstest_compare, crosstest_matrix, crosstest_overview, experiment_item, experiments, knowledge, knowledge_find
from src.ui.status import selftest, ui_status
from src.ui.jobs import JobManager, KINDS
from src.ui.models import check_model, families, hardware, installed
from src.ui.pages import render_dashboard
from src.ui.server import make_server, serve
from src.ui.cli import main
