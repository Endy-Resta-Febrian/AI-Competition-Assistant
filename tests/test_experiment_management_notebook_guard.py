import contextlib
import copy
import io
import json
import os
import unittest
from pathlib import Path
from unittest import mock

from src.experiment_management import (
    NotebookError,
    check_notebook,
    check_notebook_dict,
    generate_notebook,
    read_notebook,
    write_guard_report,
)
from src.experiment_management import notebook_guard as ng
from src.experiment_management import notebooks as nbk
from src.experiment_management.cli import main
from tests.test_experiment_management_notebooks import NbBase

FAKE_TOKEN = "ghp_" + "a1B2" * 9
FAKE_SK = "sk-" + "Zy9x" * 8


def make_nb(*cells, generated=False, name="n"):
    out = []
    for index, cell in enumerate(cells):
        kind, text = cell if isinstance(cell, tuple) else ("code", cell)
        item = {"cell_type": kind, "id": f"c{index}", "metadata": {}, "source": text.splitlines(True)}
        if kind == "code":
            item.update({"execution_count": None, "outputs": []})
        out.append(item)
    meta = {}
    if generated:
        meta[nbk.AICA_KEY] = {"schema": nbk.AICA_SCHEMA, "executed": False}
    return {"nbformat": 4, "nbformat_minor": 5, "metadata": meta, "cells": out}


class GuardBase(NbBase):
    def check(self, notebook, name="t.ipynb"):
        path = self.dir / name
        path.write_text(json.dumps(notebook), encoding="utf-8")
        return check_notebook(path)

    def kinds(self, report, severity=None):
        return {f["check"] for f in report["findings"] if severity is None or f["severity"] == severity}


class GeneratedTests(GuardBase):
    def test_what_the_tool_writes_passes(self):
        for kind, folder in self.cases():
            out, made = self.make(kind, folder)
            report = check_notebook(out)
            self.assertEqual(report["verdict"], ng.VERDICT_PASS, report["findings"])
            self.assertTrue(report["generated_by_aica"])
            self.assertEqual(made["guard"], ng.VERDICT_PASS)

    def test_a_generated_notebook_that_fails_is_not_written(self):
        bad = [("evil", 'frame.to_csv("x.csv")')]
        with mock.patch.dict(nbk.KIND_CELLS, {"run": nbk.KIND_CELLS["run"] + bad}):
            with self.assertRaises(NotebookError):
                generate_notebook("run", self.run, self.dir / "w" / "r.ipynb", self.dir, env=copy.deepcopy(
                    __import__("tests.test_experiment_management_registry", fromlist=["FAKE_ENV"]).FAKE_ENV))
        self.assertFalse((self.dir / "w" / "r.ipynb").exists())

    def test_edits_to_a_generated_notebook_are_caught(self):
        out, _ = self.make("run", self.run)
        data = read_notebook(out)
        data["cells"][1]["source"].append('\nopen("out.txt", "w").write("x")\n')
        report = self.check(data)
        self.assertEqual(report["verdict"], ng.VERDICT_FAIL)
        self.assertIn("risky_cell", self.kinds(report, ng.FAIL))


class StructureTests(GuardBase):
    def test_unreadable_is_a_fail_never_a_pass(self):
        path = self.dir / "a.ipynb"
        self.assertEqual(check_notebook(path)["verdict"], ng.VERDICT_FAIL)
        path.write_text("not json", encoding="utf-8")
        self.assertEqual(check_notebook(path)["verdict"], ng.VERDICT_FAIL)
        path.write_text("[]", encoding="utf-8")
        self.assertEqual(check_notebook(path)["verdict"], ng.VERDICT_FAIL)
        path.write_bytes(b"\xff\xfe")
        self.assertEqual(check_notebook(path)["verdict"], ng.VERDICT_FAIL)

    def test_no_cells_wrong_format_unknown_cell_and_duplicate_ids(self):
        self.assertEqual(self.check(make_nb())["verdict"], ng.VERDICT_FAIL)
        wrong = make_nb("x = 1")
        wrong["nbformat"] = 3
        self.assertEqual(self.check(wrong)["verdict"], ng.VERDICT_FAIL)
        odd = make_nb("x = 1")
        odd["cells"][0]["cell_type"] = "weird"
        self.assertEqual(self.check(odd)["verdict"], ng.VERDICT_FAIL)
        dup = make_nb("x = 1", "y = 2")
        dup["cells"][1]["id"] = "c0"
        self.assertIn("duplicate cell id", [f["detail"] for f in self.check(dup)["findings"]])

    def test_marked_executed_is_a_fail(self):
        nb = make_nb("x = 1", generated=True)
        nb["metadata"][nbk.AICA_KEY]["executed"] = True
        self.assertEqual(self.check(nb)["verdict"], ng.VERDICT_FAIL)

    def test_a_plain_clean_notebook_passes(self):
        report = self.check(make_nb(("markdown", "# hi"), "import json\nprint(json.dumps({'a': 1}))"))
        self.assertEqual(report["verdict"], ng.VERDICT_PASS)
        self.assertFalse(report["generated_by_aica"])

    def test_syntax_error_is_a_warning(self):
        self.assertEqual(self.check(make_nb("def (:"))["verdict"], ng.VERDICT_WARN)


class SecretTests(GuardBase):
    def test_secrets_fail_and_are_never_printed(self):
        for text in (f'token = "{FAKE_TOKEN}"', f'key = "{FAKE_SK}"', "-----BEGIN RSA PRIVATE KEY-----",
                     'API_KEY = "abcdefghij123"', "AKIA" + "ABCDEFGHIJKLMNOP", "hf_" + "a" * 34):
            report = self.check(make_nb(("markdown", text)))
            self.assertEqual(report["verdict"], ng.VERDICT_FAIL, text)
            self.assertIn("secret", self.kinds(report))
            dump = json.dumps(report)
            for fragment in (FAKE_TOKEN, FAKE_SK, "abcdefghij123"):
                self.assertNotIn(fragment, dump)

    def test_secrets_in_outputs_and_metadata(self):
        nb = make_nb("print(1)")
        nb["cells"][0]["outputs"] = [{"output_type": "stream", "name": "stdout", "text": [f"{FAKE_TOKEN}\n"]}]
        nb["cells"][0]["execution_count"] = 3
        report = self.check(nb)
        self.assertIn("secret", self.kinds(report, ng.FAIL))
        nb = make_nb("x = 1")
        nb["metadata"]["note"] = f"password = '{FAKE_SK}'"
        self.assertEqual(self.check(nb)["verdict"], ng.VERDICT_FAIL)

    def test_ordinary_words_are_not_secrets(self):
        report = self.check(make_nb("token_count = 5\npassword_length = 12\nprint('a token is a word')"))
        self.assertEqual(report["verdict"], ng.VERDICT_PASS, report["findings"])


class PathTests(GuardBase):
    def test_absolute_paths_fail(self):
        for text in ('p = "C:\\\\Users\\\\x\\\\data.csv"', 'p = "D:/data/x.csv"', 'p = "/home/me/x.csv"',
                     'p = "/Users/me/x.csv"', 'p = "\\\\\\\\server\\\\share"'):
            report = self.check(make_nb(text))
            self.assertIn("absolute_path", self.kinds(report, ng.FAIL), text)

    def test_escaped_relative_windows_paths_are_fine(self):
        report = self.check(make_nb('p = "data\\\\raw\\\\x.csv"\nq = r"artifacts\\runs\\x"'))
        self.assertEqual(report["verdict"], ng.VERDICT_PASS, report["findings"])

    def test_relative_paths_and_urls_are_fine(self):
        report = self.check(make_nb('p = "../data/x.csv"\nq = "http://example.org/a"\nr = "a/home/b"'))
        self.assertEqual(report["verdict"], ng.VERDICT_PASS, report["findings"])


class LabelAndRiskTests(GuardBase):
    def test_test_labels_fail(self):
        for text in ("y_true = [1]", "import pandas as pd\nd = pd.read_csv('test_labels.csv')",
                     "solution = 1", "ground_truth = None", "model.fit(X_test, y_test)", "x = 'answers.csv'"):
            report = self.check(make_nb(text))
            self.assertIn("test_labels", self.kinds(report, ng.FAIL), text)

    def test_markdown_may_mention_labels(self):
        self.assertEqual(self.check(make_nb(("markdown", "never use y_true from the test split")))["verdict"], ng.VERDICT_PASS)

    def test_risky_cells_are_warnings_in_foreign_and_fails_in_generated(self):
        for text in ("df.to_csv('x.csv')", "import subprocess", "import requests", "open('a.txt', 'w')",
                     "import shutil", "path.write_text('x')", "!pip install x", "%%bash\nls"):
            foreign = self.check(make_nb(text))
            self.assertEqual(foreign["verdict"], ng.VERDICT_WARN, text)
            generated = self.check(make_nb(text, generated=True))
            self.assertEqual(generated["verdict"], ng.VERDICT_FAIL, text)

    def test_reading_is_fine(self):
        self.assertEqual(self.check(make_nb("open('a.txt').read()\nopen('b.bin', 'rb')"))["verdict"], ng.VERDICT_PASS)

    def test_outputs(self):
        nb = make_nb("print(1)")
        nb["cells"][0]["outputs"] = [{"output_type": "stream", "name": "stdout", "text": ["1\n"]}]
        nb["cells"][0]["execution_count"] = 1
        self.assertEqual(self.check(nb)["verdict"], ng.VERDICT_WARN)
        nb["cells"][0]["outputs"][0]["text"] = ["see C:\\Users\\me\\x\n"]
        self.assertEqual(self.check(nb)["verdict"], ng.VERDICT_FAIL)


class ReportAndCliTests(GuardBase):
    def test_report_is_new_file_only(self):
        report = check_notebook_dict(make_nb("x = 1"), "mem")
        self.assertEqual(report["file"], "mem")
        path = write_guard_report(report, self.dir / "r" / "g.json")
        self.assertEqual(json.loads(Path(path).read_text(encoding="ascii"))["schema"], ng.GUARD_SCHEMA)
        with self.assertRaises(NotebookError):
            write_guard_report(report, path)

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

    def test_command(self):
        good, _ = self.make("run", self.run)
        code, out, _ = self.cli("notebook-check", "--notebook", str(good), "--report", str(self.dir / "rep.json"))
        self.assertEqual(code, 0, out)
        self.assertIn("PASS", out)
        self.assertIn("Nothing was run.", out)
        bad = self.dir / "bad.ipynb"
        bad.write_text(json.dumps(make_nb(f'token = "{FAKE_TOKEN}"')), encoding="utf-8")
        code, out, _ = self.cli("notebook-check", "--notebook", str(good), str(bad))
        self.assertEqual(code, 2)
        self.assertIn("secret", out)
        self.assertNotIn(FAKE_TOKEN, out)
        self.assertEqual(self.cli("notebook-check", "--notebook", str(self.dir / "none.ipynb"))[0], 2)


if __name__ == "__main__":
    unittest.main()
