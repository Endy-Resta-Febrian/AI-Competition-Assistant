"""Phase 18.2: dataset and competition views (read only)."""

import contextlib
import http.client
import io
import json
import os
import shutil
import tempfile
import unittest

from src.ui import datasets as ds
from src.ui import server as sv
from src.ui.cli import main
from src.ui.state import UiError

TRAIN = "id,a,b,y\n" + "".join(f"{i},{i * 1.5},{'x' if i % 2 else 'z'},{i % 2}\n" for i in range(1, 41))
SECRET = "SECRETCELL"


def run_cli(*argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = main(list(argv))
    return code, out.getvalue(), err.getvalue()


def make_repo():
    root = tempfile.mkdtemp(prefix="aica_ui_ds_")
    os.makedirs(os.path.join(root, "docs"))
    os.makedirs(os.path.join(root, "data", "sub"))
    os.makedirs(os.path.join(root, "config", "competitions"))
    with open(os.path.join(root, "docs", "ROADMAP.md"), "w", encoding="utf-8") as fh:
        fh.write("| 1 | Application Foundation | READY |\n")
    with open(os.path.join(root, "data", "train.csv"), "w", encoding="utf-8", newline="") as fh:
        fh.write(TRAIN.replace("x", SECRET, 1))
    with open(os.path.join(root, "data", "sub", "other.csv"), "w", encoding="utf-8", newline="") as fh:
        fh.write(TRAIN)
    with open(os.path.join(root, "outside.csv"), "w", encoding="utf-8") as fh:
        fh.write(TRAIN)
    with open(os.path.join(root, "config", "competitions", "demo.json"), "w", encoding="utf-8") as fh:
        json.dump({"name": "Demo <b>", "description": "d", "task_type": "classification", "target_column": "y",
                   "evaluation_metric": "auc", "constraints": ["a", "b"], "issues": []}, fh)
    with open(os.path.join(root, "config", "competitions", "demo.backup-1.json"), "w", encoding="utf-8") as fh:
        fh.write("{}")
    with open(os.path.join(root, "config", "competitions", "bad.json"), "w", encoding="utf-8") as fh:
        fh.write("{not json")
    return root


class DatasetTests(unittest.TestCase):
    def setUp(self):
        self.root = make_repo()
        self.addCleanup(shutil.rmtree, self.root, True)
        self.data = os.path.join(self.root, "data")

    def test_list_and_detail(self):
        listing = ds.list_datasets(self.data)
        self.assertEqual([f["path"] for f in listing["files"]], ["sub/other.csv", "train.csv"])
        rec = ds.dataset_detail(self.data, "train.csv")
        self.assertEqual(rec["rows"], 40)
        self.assertIn("target", rec)
        self.assertNotIn(SECRET, json.dumps(rec))

    def test_only_discovered_files_can_be_named(self):
        for bad in ("../outside.csv", "/etc/passwd", "..\\outside.csv", "C:/x.csv", "nope.csv", "sub", ""):
            self.assertIsNone(ds.dataset_detail(self.data, bad), bad)

    def test_missing_data_folder(self):
        with self.assertRaises(UiError):
            ds.resolve_data_dir(self.root, os.path.join(self.root, "nope"))

    def test_competitions(self):
        data = ds.list_competitions(self.root)
        names = {c["file"]: c for c in data["competitions"]}
        self.assertEqual(sorted(names), ["bad.json", "demo.json"])
        self.assertIn("error", names["bad.json"])
        self.assertEqual(names["demo.json"]["constraints"], 2)
        self.assertEqual(ds.list_competitions(os.path.join(self.root, "none")), {"competitions": []})

    def test_sweep(self):
        report = ds.sweep_report(self.data)
        self.assertEqual(len(report["datasets"]), 2)


class ServerDatasetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = make_repo()
        cls.server, cls.thread = sv.start_in_thread(cls.root)
        cls.port = cls.server.server_address[1]

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(5)
        shutil.rmtree(cls.root, ignore_errors=True)

    def get(self, path):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        try:
            conn.request("GET", path)
            resp = conn.getresponse()
            return resp.status, resp.read().decode("utf-8")
        finally:
            conn.close()

    def test_pages(self):
        status, body = self.get("/datasets")
        self.assertEqual(status, 200)
        self.assertIn("train.csv", body)
        status, body = self.get("/datasets/view?path=train.csv")
        self.assertEqual(status, 200)
        self.assertNotIn(SECRET, body)
        status, body = self.get("/datasets/view?path=sub/other.csv")
        self.assertEqual(status, 200)
        self.assertEqual(self.get("/datasets/sweep")[0], 200)
        status, body = self.get("/competitions")
        self.assertEqual(status, 200)
        self.assertIn("Demo &lt;b&gt;", body)
        self.assertNotIn("Demo <b>", body)

    def test_api(self):
        self.assertEqual(len(json.loads(self.get("/api/datasets")[1])["files"]), 2)
        self.assertEqual(json.loads(self.get("/api/datasets/view?path=train.csv")[1])["rows"], 40)
        self.assertEqual(json.loads(self.get("/api/competitions")[1])["competitions"][1]["name"], "Demo <b>")
        self.assertIn(json.loads(self.get("/api/datasets/sweep")[1])["verdict"], ("PASS", "WARN", "FAIL"))

    def test_traversal_is_refused(self):
        for path in ("/datasets/view?path=../outside.csv", "/datasets/view?path=%2e%2e%2foutside.csv",
                     "/datasets/view?path=/etc/passwd", "/datasets/view", "/api/datasets/view?path=..%5Coutside.csv"):
            self.assertEqual(self.get(path)[0], 404, path)


class CliDatasetTests(unittest.TestCase):
    def setUp(self):
        self.root = make_repo()
        self.addCleanup(shutil.rmtree, self.root, True)

    def test_commands(self):
        code, out, _ = run_cli("datasets", "--repo", self.root)
        self.assertEqual(code, 0)
        self.assertIn("train.csv", out)
        code, out, _ = run_cli("dataset", "--repo", self.root, "--path", "train.csv", "--json")
        self.assertEqual(json.loads(out)["rows"], 40)
        self.assertEqual(run_cli("dataset", "--repo", self.root, "--path", "../outside.csv")[0], 2)
        code, out, _ = run_cli("competitions", "--repo", self.root)
        self.assertIn("evaluation_metric: auc", out)
        self.assertEqual(run_cli("datasets", "--repo", self.root, "--data", os.path.join(self.root, "nope"))[0], 2)

    def test_commands_do_not_write(self):
        def snapshot():
            return sorted(os.path.join(d, f) for d, _, fs in os.walk(self.root) for f in fs)
        before = snapshot()
        run_cli("datasets", "--repo", self.root)
        run_cli("dataset", "--repo", self.root, "--path", "train.csv")
        run_cli("competitions", "--repo", self.root)
        self.assertEqual(snapshot(), before)


if __name__ == "__main__":
    unittest.main()
