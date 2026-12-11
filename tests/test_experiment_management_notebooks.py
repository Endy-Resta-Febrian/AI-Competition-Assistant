import ast
import contextlib
import importlib.util
import io
import json
import os
import unittest
from pathlib import Path

from src.experiment_management import (
    NotebookError,
    build_notebook,
    generate_notebook,
    read_notebook,
    write_notebook,
)
from src.experiment_management.cli import main
from tests.test_experiment_management_registry import FAKE_ENV
from tests.test_prediction_submission_mapping import MapBase

HAVE_PANDAS = importlib.util.find_spec("pandas") is not None


class NbBase(MapBase):
    def submission_dir(self):
        from src.prediction_submission import build_submission_file
        return Path(build_submission_file(self.mspec(), self.folder, self.dir)["path"]).parent

    def cases(self):
        return (("run", self.run), ("prediction", self.folder), ("submission", self.submission_dir()))

    def make(self, kind, folder, name=None):
        out = self.dir / "notebooks" / (name or f"{kind}.ipynb")
        return out, generate_notebook(kind, folder, out, self.dir, env=FAKE_ENV)


def code_of(notebook):
    return ["".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"]


class BuildTests(NbBase):
    def test_every_kind_gives_a_valid_notebook(self):
        for kind, folder in self.cases():
            out, made = self.make(kind, folder)
            nb = read_notebook(out)
            self.assertEqual((nb["nbformat"], nb["nbformat_minor"]), (4, 5))
            self.assertEqual(nb["metadata"]["aica_notebook"]["kind"], kind)
            self.assertFalse(nb["metadata"]["aica_notebook"]["executed"])
            self.assertEqual(made["cells"], len(nb["cells"]))
            ids = [c["id"] for c in nb["cells"]]
            self.assertEqual(len(ids), len(set(ids)))
            for cell in nb["cells"]:
                self.assertIn(cell["cell_type"], ("markdown", "code"))
                if cell["cell_type"] == "code":
                    self.assertEqual((cell["outputs"], cell["execution_count"]), ([], None))
            for source in code_of(nb):
                ast.parse(source)

    def test_no_absolute_paths_and_ascii(self):
        for kind, folder in self.cases():
            out, _ = self.make(kind, folder)
            raw = out.read_bytes()
            raw.decode("ascii")
            self.assertNotIn(b"\r", raw)
            text = raw.decode()
            self.assertNotIn(str(self.dir), text)
            self.assertNotIn(str(self.dir).replace("\\", "/"), text)
            self.assertNotIn("\\\\", text.replace("\\n", ""))

    def test_hashes_and_gaps_are_recorded(self):
        out, made = self.make("prediction", self.folder)
        text = "\n".join(code_of(read_notebook(out)))
        self.assertIn("test_predictions", text)
        self.assertGreaterEqual(len([c for c in text.split('"') if len(c) == 64]), 3)
        self.assertIn("determinism", [g["gap"] for g in made["gaps"]])
        gaps = "\n".join("".join(c["source"]) for c in read_notebook(out)["cells"] if c["metadata"]["aica"] == "gaps")
        self.assertIn("determinism", gaps)

    def test_no_cell_writes_or_reads_labels(self):
        for kind, folder in self.cases():
            out, _ = self.make(kind, folder)
            joined = "\n".join(code_of(read_notebook(out)))
            for banned in ("write_text", "write_bytes", "to_csv", "open(path, \"w", "subprocess", "os.system",
                           "requests", "urllib", "y_true", "test_labels"):
                self.assertNotIn(banned, joined)

    def test_refusals(self):
        out, _ = self.make("run", self.run)
        before = out.read_bytes()
        with self.assertRaises(NotebookError):
            generate_notebook("run", self.run, out, self.dir, env=FAKE_ENV)
        self.assertEqual(out.read_bytes(), before)
        with self.assertRaises(NotebookError):
            generate_notebook("dataset", self.run, self.dir / "x.ipynb", self.dir, env=FAKE_ENV)
        with self.assertRaises(Exception):
            generate_notebook("run", self.dir, self.dir / "y.ipynb", self.dir, env=FAKE_ENV)
        self.assertFalse((self.dir / "y.ipynb").exists())
        bad = self.dir / "bad.ipynb"
        bad.write_text("{}", encoding="utf-8")
        with self.assertRaises(NotebookError):
            read_notebook(bad)
        with self.assertRaises(NotebookError):
            read_notebook(self.dir / "none.ipynb")

    def test_same_input_same_notebook_apart_from_the_time(self):
        a = build_notebook("run", self.run, self.dir / "n" / "a.ipynb", self.dir, env=FAKE_ENV)
        b = build_notebook("run", self.run, self.dir / "n" / "a.ipynb", self.dir, env=FAKE_ENV)
        a["metadata"]["aica_notebook"].pop("created_at")
        b["metadata"]["aica_notebook"].pop("created_at")
        self.assertEqual(a, b)
        write_notebook(a, self.dir / "w.ipynb")
        with self.assertRaises(NotebookError):
            write_notebook(a, self.dir / "w.ipynb")


@unittest.skipUnless(HAVE_PANDAS, "pandas is not installed")
class CellsRunTests(NbBase):
    def run_cells(self, nb_path):
        """Run the code cells of a notebook the way a person would, from the notebook folder. Test only."""
        notebook = read_notebook(nb_path)
        scope, out = {"__name__": "nb"}, io.StringIO()
        cwd = os.getcwd()
        os.chdir(nb_path.parent)
        try:
            with contextlib.redirect_stdout(out):
                for source in code_of(notebook):
                    exec(compile(source, "cell", "exec"), scope)
        finally:
            os.chdir(cwd)
        return out.getvalue()

    def test_cells_run_and_report_ok(self):
        for kind, folder in self.cases():
            out, _ = self.make(kind, folder)
            text = self.run_cells(out)
            self.assertIn("folder exists: True", text, kind)
            self.assertIn("OK ", text, kind)
            self.assertNotIn("CHANGED", text, kind)
            self.assertNotIn("MISSING", text, kind)

    def test_a_changed_file_is_reported(self):
        out, _ = self.make("prediction", self.folder)
        target = self.folder / "test_predictions.csv"
        target.write_bytes(target.read_bytes() + b"t99,0,0.9,0.1\n")
        self.assertIn("CHANGED", self.run_cells(out))

    def test_cells_write_nothing(self):
        out, _ = self.make("prediction", self.folder)
        before = sorted(str(p) for p in self.dir.rglob("*"))
        self.run_cells(out)
        self.assertEqual(sorted(str(p) for p in self.dir.rglob("*")), before)


class CliTests(NbBase):
    def cli(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        cwd = os.getcwd()
        os.chdir(self.dir)
        try:
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                code = main(list(argv))
        finally:
            os.chdir(cwd)
        return code, out.getvalue(), err.getvalue()

    def test_notebook_command(self):
        target = str(self.dir / "nbs" / "run.ipynb")
        code, out, err = self.cli("notebook", "--kind", "run", "--path", str(self.run), "--output", target)
        self.assertEqual(code, 0, err)
        self.assertIn("not executed", out)
        self.assertEqual(json.loads(Path(target).read_text(encoding="ascii"))["nbformat"], 4)
        code, _, err = self.cli("notebook", "--kind", "run", "--path", str(self.run), "--output", target)
        self.assertEqual(code, 2)
        self.assertIn("Experiment error", err)


if __name__ == "__main__":
    unittest.main()
