import json
from pathlib import Path

import pytest

pytest.importorskip("torch")
nbclient = pytest.importorskip("nbclient")
nbformat = pytest.importorskip("nbformat")

from tests.cipher_synthetic import write_files  # noqa: E402

REPO = Path(__file__).resolve().parents[1]


def test_the_notebook_runs_from_data_to_submission(tmp_path):
    truth = write_files(tmp_path)
    notebook = nbformat.read(REPO / "notebooks" / "arkavidia_task3.ipynb", as_version=4)
    settings = next(cell for cell in notebook.cells if "settings" in cell.metadata.get("tags", []))
    settings.source += f"\nREPO = {str(REPO)!r}\nSETTINGS.update(width=32, layers=2, heads=2, epochs=1, holdout=6)\nORDERS = 1"
    nbclient.NotebookClient(notebook, timeout=300, kernel_name="python3",
                            resources={"metadata": {"path": str(tmp_path)}}).execute()
    lines = (tmp_path / "submission.csv").read_text(encoding="utf-8").split()
    assert lines[0] == "row_id,pred_1,pred_2" and {line.split(",")[0] for line in lines[1:]} == set(truth)
    report = json.loads((tmp_path / "runs" / "arkavidia_task3" / "report.json").read_text(encoding="utf-8"))
    assert set(report["validation"]) == {"new_machine", "train_machine"}
