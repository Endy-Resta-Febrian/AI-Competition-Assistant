"""Phase 18.1: UI state, pages and CLI (read-only)."""

import contextlib
import io
import json
import os
import shutil
import tempfile
import unittest

from src.ui import pages, state as st
from src.ui.cli import main

ROADMAP = """| Stage | Name | Status |
|---:|---|---|
| 1 | Application Foundation | READY |
| 17 | Cross-Dataset & Cross-Modality Testing | READY |
| 18 | User Interface | IN PROGRESS |
"""


def run_cli(*argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = main(list(argv))
    return code, out.getvalue(), err.getvalue()


class TempRepo(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp(prefix="aica_ui_")
        self.addCleanup(shutil.rmtree, self.root, True)
        os.makedirs(os.path.join(self.root, "docs"))
        os.makedirs(os.path.join(self.root, "src", "core"))
        with open(os.path.join(self.root, "docs", "ROADMAP.md"), "w", encoding="utf-8", newline="") as fh:
            fh.write(ROADMAP.replace("\n", "\r\n"))


class StateTests(TempRepo):
    def test_parse_roadmap(self):
        rows = st.parse_roadmap(ROADMAP)
        self.assertEqual([r["stage"] for r in rows], [1, 17, 18])
        self.assertEqual(rows[2]["status"], "IN PROGRESS")
        self.assertEqual(st.parse_roadmap("garbage\n| x | y |"), [])

    def test_overview(self):
        ov = st.project_overview(self.root)
        self.assertTrue(ov["roadmap_found"])
        self.assertEqual(ov["ready_count"], 2)
        by = {s["stage"]: s for s in ov["stages"]}
        self.assertTrue(by[1]["installed"])
        self.assertFalse(by[17]["installed"])
        self.assertEqual(by[18]["status"], "IN PROGRESS")
        self.assertEqual(ov["next_stage"], 2)          # stage 2 is in the package table but has no roadmap row -> UNKNOWN

    def test_missing_roadmap_and_folder(self):
        os.remove(os.path.join(self.root, "docs", "ROADMAP.md"))
        self.assertFalse(st.project_overview(self.root)["roadmap_found"])
        with self.assertRaises(st.UiError):
            st.project_overview(os.path.join(self.root, "nope"))

    def test_real_repo_overview_reads(self):
        ov = st.project_overview()
        self.assertEqual(ov["schema"], st.UI_SCHEMA)
        self.assertGreaterEqual(ov["total"], 18)


class PageTests(TempRepo):
    def test_html_is_escaped(self):
        ov = st.project_overview(self.root)
        ov["stages"][0]["name"] = "<script>alert(1)</script>"
        text = pages.render_dashboard(ov)
        self.assertNotIn("<script>alert", text)
        self.assertIn("&lt;script&gt;", text)
        self.assertNotIn("http://", text.replace("http-equiv", ""))


class CliTests(TempRepo):
    def test_overview_and_check(self):
        code, out, _ = run_cli("overview", "--repo", self.root)
        self.assertEqual(code, 0)
        self.assertIn("READY", out)
        code, out, _ = run_cli("overview", "--repo", self.root, "--json")
        self.assertEqual(json.loads(out)["ready_count"], 2)
        self.assertEqual(run_cli("check", "--repo", self.root)[0], 0)

    def test_render_writes_one_new_file_only(self):
        target = os.path.join(self.root, "dash.html")
        before = sorted(os.listdir(self.root))
        self.assertEqual(run_cli("render", "--output", target, "--repo", self.root)[0], 0)
        self.assertEqual(sorted(os.listdir(self.root)), sorted(before + ["dash.html"]))
        code, _, err = run_cli("render", "--output", target, "--repo", self.root)
        self.assertEqual(code, 2)
        self.assertIn("refused", err)

    def test_bad_repo(self):
        self.assertEqual(run_cli("overview", "--repo", os.path.join(self.root, "nope"))[0], 2)

    def test_no_command_prints_help(self):
        self.assertEqual(run_cli()[0], 0)


if __name__ == "__main__":
    unittest.main()
