"""notebook_kaggle.ipynb must run in a clean folder without this repository and give the same submission."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

import nbformat
import pandas as pd
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError

from src.code_assistant import kaggle_notebook, notebook
from tests.test_code_command import GOOD, table

ROOT = Path(__file__).resolve().parents[1]


class KaggleNotebook(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temporary = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temporary.cleanup)
        cls.root = Path(temporary.name).resolve()
        cls.folder, cls.data = cls.root / "run", cls.root / "rahasia"
        cls.folder.mkdir()
        cls.data.mkdir()
        table().to_csv(cls.data / "train.csv", index=False)
        table(30, seed=1, target=False).to_csv(cls.data / "test.csv", index=False)
        settings = {"tables": {n: str(cls.data / f"{n}.csv") for n in ("train", "test")}, "target": "label",
                    "id_column": "id", "request": "pakai file di folder pribadiku"}
        (cls.folder / "run.json").write_text(json.dumps(settings), encoding="utf-8")
        (cls.folder / "script.py").write_text(GOOD, encoding="utf-8")
        done = subprocess.run([sys.executable, "-m", "src.code_assistant.run_script", str(cls.folder)], cwd=ROOT,
                              capture_output=True, text=True, encoding="utf-8", check=False,
                              env={**os.environ, "PYTHONIOENCODING": "utf-8"})
        assert done.returncode == 0, done.stderr
        (cls.folder / "output.txt").write_text(done.stdout, encoding="utf-8")
        notebook.write(cls.folder, run=False)
        cls.path = cls.folder / kaggle_notebook.NAME

    def run_in(self, place, change=lambda source: source):
        """Run All in ``place``, with nothing of the repository on the path."""
        opened = nbformat.read(self.path, as_version=4)
        for cell in opened.cells:
            cell.source = change(cell.source)
        environment = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
        NotebookClient(opened, timeout=300, kernel_name="python3",
                       resources={"metadata": {"path": str(place)}}).execute(env=environment)
        return opened

    def setup_cell(self, place, **changes):
        """Only the cells up to the data; returns the error text."""
        def change(source):
            for old, new in changes.get("replace", ()):
                source = source.replace(old, new)
            return source if source.startswith(("import sys", "%%modul", "import json")) else ""
        try:
            return self.run_in(place, change)
        except CellExecutionError as error:
            return str(error)

    def place(self, name):
        place = self.root / name
        place.mkdir()
        return place

    def test_runs_without_the_repository_with_the_same_submission(self):
        place = self.place("bersih")
        (place / "input" / "lomba").mkdir(parents=True)
        shutil.copy(self.data / "test.csv", place / "input" / "lomba")
        with zipfile.ZipFile(place / "input" / "lomba" / "train.csv.zip", "w") as archive:
            archive.write(self.data / "train.csv", "train.csv")
        opened = self.run_in(place)
        pd.testing.assert_frame_equal(pd.read_csv(place / "hasil_notebook" / "submission.csv"),
                                      pd.read_csv(self.folder / "submission.csv"))
        text = json.dumps(opened)
        self.assertGreaterEqual(text.count("image/png"), 4)
        self.assertNotIn(str(ROOT / "src"), text)               # no module came from the repository

    def test_holds_no_private_text_and_no_output(self):
        opened = nbformat.read(self.path, as_version=4)
        nbformat.validate(opened)
        text = self.path.read_text(encoding="utf-8")
        for private in (self.root.name, "rahasia", "pribadiku", str(Path.home())):
            self.assertNotIn(private, text)
        self.assertFalse([c for c in opened.cells if c.cell_type == "code" and (c.outputs or c.execution_count)])
        self.assertNotIn("Keluaran di bawah", text)
        self.assertLess(len(text), 900_000)                     # Kaggle refuses notebooks of more than 1 MB

    def test_missing_and_repeated_files_are_explained(self):
        place = self.place("kosong")
        self.assertIn("Add Input", self.setup_cell(place))
        for folder in ("a", "b"):
            shutil.copytree(self.data, place / folder)
        self.assertIn("ada di beberapa folder", self.setup_cell(place))
        self.assertNotIsInstance(self.setup_cell(place, replace=[('FOLDER_DATA = ""', 'FOLDER_DATA = "a"')]), str)
        (place / "b" / "test.csv").unlink()                     # now only one folder has every table
        self.assertNotIsInstance(self.setup_cell(place), str)

    def test_modules_are_copied_unchanged(self):
        found = kaggle_notebook.modules(["from src.code_assistant import kit"])
        self.assertIn("src/code_assistant/kit.py", found)
        self.assertIn("src/training/regression_trainer.py", found)
        self.assertNotIn("src/code_assistant/loop.py", found)
        for name, source in found.items():
            self.assertNotIn("\n" + kaggle_notebook.MARK, "\n" + source, name)
            self.assertNotIn("PROJECT_ROOT", source, name)      # a copied module has no project around it

    def test_equal_file_names_keep_one_folder(self):
        names = kaggle_notebook._file_names({"train": r"D:\lomba\train\data.csv", "test": "/x/test/data.csv", "extra": "/x/a.csv"})
        self.assertEqual(names, {"train": "train/data.csv", "test": "test/data.csv", "extra": "a.csv"})


if __name__ == "__main__":
    unittest.main()
