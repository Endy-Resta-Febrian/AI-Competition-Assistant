"""Phase 18.6: one-stop status and self-test."""

import contextlib
import io
import json
import os
import shutil
import tempfile
import unittest

from src.ui import status as stt
from src.ui.cli import main

TRAIN = "id,a,y\n" + "".join(f"{i},{i * 2},{i % 2}\n" for i in range(1, 31))


def run_cli(*argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = main(list(argv))
    return code, out.getvalue(), err.getvalue()


def snapshot(root):
    return sorted((os.path.join(d, f), os.path.getsize(os.path.join(d, f))) for d, _, fs in os.walk(root) for f in fs)


class StatusBase(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp(prefix="aica_ui_st_")
        self.addCleanup(shutil.rmtree, self.root, True)
        os.makedirs(os.path.join(self.root, "docs"))
        os.makedirs(os.path.join(self.root, "data"))
        os.makedirs(os.path.join(self.root, "src", "ui"))
        with open(os.path.join(self.root, "docs", "ROADMAP.md"), "w", encoding="utf-8") as fh:
            fh.write("| 17 | Cross-Dataset & Cross-Modality Testing | READY |\n| 18 | User Interface | IN PROGRESS |\n")
        with open(os.path.join(self.root, "data", "train.csv"), "w", encoding="utf-8", newline="") as fh:
            fh.write(TRAIN)


class StatusTests(StatusBase):
    def test_status(self):
        data = stt.ui_status(self.root)
        self.assertEqual(data["data"], {"found": True, "csv_files": 1})
        self.assertEqual(data["stages"]["ready"], 1)
        self.assertFalse(data["models"]["found"])
        self.assertEqual(data["experiments"], {"configured": False})
        self.assertIn("selftest", " ".join(data["next_steps"]))
        self.assertNotIn(self.root, json.dumps(data))

    def test_status_without_data_folder(self):
        shutil.rmtree(os.path.join(self.root, "data"))
        data = stt.ui_status(self.root)
        self.assertFalse(data["data"]["found"])
        self.assertIn("data", data["next_steps"][0])

    def test_status_writes_nothing(self):
        before = snapshot(self.root)
        stt.ui_status(self.root)
        run_cli("status", "--repo", self.root)
        self.assertEqual(snapshot(self.root), before)


class SelftestTests(StatusBase):
    def test_selftest_passes_and_writes_nothing(self):
        before = snapshot(self.root)
        result = stt.selftest(self.root)
        failed = [c for c in result["checks"] if c["status"] == stt.FAIL]
        self.assertEqual(failed, [])
        self.assertEqual(result["verdict"], stt.PASS)
        names = {c["check"] for c in result["checks"]}
        for wanted in ("GET /datasets", "path traversal refused", "starting a job is refused (jobs off)", "foreign Host refused",
                       "nothing written to the runs folder"):
            self.assertIn(wanted, names)
        self.assertEqual(snapshot(self.root), before)

    def test_selftest_without_data_folder_skips_data_checks(self):
        shutil.rmtree(os.path.join(self.root, "data"))
        result = stt.selftest(self.root)
        self.assertEqual(result["verdict"], stt.PASS)
        self.assertTrue(any(c["status"] == stt.SKIP for c in result["checks"]))

    def test_cli(self):
        code, out, _ = run_cli("selftest", "--repo", self.root)
        self.assertEqual(code, 0)
        self.assertIn("UI self-test: PASS", out)
        code, out, _ = run_cli("selftest", "--repo", self.root, "--json")
        self.assertEqual(json.loads(out)["verdict"], "PASS")
        code, out, _ = run_cli("status", "--repo", self.root, "--json")
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out)["data"]["csv_files"], 1)


if __name__ == "__main__":
    unittest.main()
