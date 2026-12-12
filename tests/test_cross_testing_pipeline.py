"""Phase 17.6: one-stop status of Stage 17.

Runs use only the runner's own cheap steps and temp folders are removed with
ignore_errors (Windows-safe); the current folder is never changed.
"""

import contextlib
import io
import json
import shutil
import tempfile
import unittest
from pathlib import Path

from src.cross_testing import catalog as cat
from src.cross_testing import fixtures as fx
from src.cross_testing import guard as gd
from src.cross_testing import pipeline as pl
from src.cross_testing import runner as rn
from src.cross_testing.cli import main

OWN = [("fixture_contract", rn.step_fixture_contract), ("reference_baseline", rn.step_reference_baseline),
       ("score", rn.step_score)]


def run_cli(*argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = main(list(argv))
    return code, out.getvalue(), err.getvalue()


class StatusTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.mkdtemp(prefix="aica_p176_")
        cls.fixtures = Path(cls._tmp) / "fixtures"
        fx.make_fixtures(cls.fixtures)          # every scenario, so coverage can be complete
        cls.guarded = Path(cls._tmp) / "guarded"
        gd.guarded_run(cls.fixtures, cls.guarded, steps=OWN, repeat=True, temp_dirs=[str(Path(cls._tmp) / "faketemp")])
        cls.plain = Path(cls._tmp) / "plain"
        rn.run_scenarios(cls.fixtures, cls.plain, steps=OWN)
        cls.partial = Path(cls._tmp) / "partial"
        rn.run_scenarios(cls.fixtures, cls.partial, ["tab-binary-basic"], steps=OWN)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls._tmp, ignore_errors=True)

    def test_catalog_only(self):
        status = pl.crosstest_status()
        self.assertEqual(status["verdict"], "PASS")
        self.assertFalse(status["ready"])
        self.assertEqual(status["catalog"]["scenarios"], len(cat.SCENARIOS))
        self.assertIsNone(status["run"])
        self.assertTrue(any("make fixtures" in s for s in status["next_steps"]))

    def test_complete_evidence_is_ready(self):
        # the runner's own steps are only a subset, so coverage of the six steps is not complete here
        status = pl.crosstest_status(self.fixtures, self.guarded, deep=True)
        self.assertEqual(status["fixtures"]["verdict"], "PASS")
        self.assertTrue(status["criteria"]["guard_watched"])
        self.assertTrue(status["criteria"]["repeat_same_result"])
        self.assertTrue(status["criteria"]["run_has_no_fail"])
        self.assertFalse(status["criteria"]["run_covers_all"])
        self.assertFalse(status["ready"])
        self.assertEqual(status["verdict"], "WARN")

    def test_ready_when_every_criterion_holds(self):
        record = rn.read_run(self.guarded)
        saved = rn.STEP_NAMES
        try:
            rn.STEP_NAMES = tuple(record["steps"])       # this run's own step set counts as "all steps"
            status = pl.crosstest_status(self.fixtures, self.guarded)
        finally:
            rn.STEP_NAMES = saved
        self.assertTrue(all(status["criteria"].values()), status["criteria"])
        self.assertTrue(status["ready"])
        self.assertIn("mark_stage17_ready", " ".join(status["next_steps"]))

    def test_unguarded_and_partial_runs_are_not_ready(self):
        status = pl.crosstest_status(self.fixtures, self.plain)
        self.assertFalse(status["criteria"]["guard_watched"])
        self.assertFalse(status["ready"])
        self.assertTrue(any("--guard" in s for s in status["next_steps"]))
        status = pl.crosstest_status(self.fixtures, self.partial)
        self.assertFalse(status["criteria"]["run_covers_all"])
        self.assertIn("text-binary-sentiment", status["matrix"]["untested_scenarios"])

    def test_bad_inputs_report_fail_not_crash(self):
        status = pl.crosstest_status(self.fixtures / "nope", self.plain / "nope")
        self.assertEqual(status["verdict"], "FAIL")
        self.assertEqual(status["fixtures"]["verdict"], "FAIL")
        self.assertIn("error", status["run"])
        copy = Path(self._tmp) / "edited"
        shutil.copytree(self.plain, copy)
        data = json.loads((copy / rn.RUN_FILE).read_text(encoding="utf-8"))
        data["scenarios"][0]["steps"][0]["status"] = "FAIL"
        (copy / rn.RUN_FILE).write_text(json.dumps(data), encoding="utf-8")
        self.addCleanup(shutil.rmtree, str(copy), True)
        self.assertEqual(pl.crosstest_status(None, copy)["verdict"], "FAIL")

    def test_compare_and_privacy(self):
        status = pl.crosstest_status(self.fixtures, self.plain, base_run_dir=self.partial)
        self.assertEqual(status["compare"]["verdict"], "IMPROVED")
        status = pl.crosstest_status(self.fixtures, self.partial, base_run_dir=self.plain)
        self.assertEqual(status["compare"]["verdict"], "REGRESSION")
        self.assertEqual(status["verdict"], "FAIL")
        text = json.dumps(status) + pl.render_status(status)
        self.assertNotIn(self._tmp, text)

    def test_status_cli(self):
        code, text, err = run_cli("status", "--fixtures", str(self.fixtures), "--run", str(self.guarded))
        self.assertEqual(code, 0, err)
        self.assertIn("Cross-testing status", text)
        self.assertIn("criteria", text)
        code, text, _ = run_cli("status", "--json")
        self.assertEqual(json.loads(text)["schema"], pl.STATUS_SCHEMA)
        code, _, err = run_cli("status", "--base", str(self.plain))
        self.assertEqual(code, 2)
        code, _, _ = run_cli("status", "--run", str(self.plain / "nope"))
        self.assertEqual(code, 3)

    def test_status_writes_nothing(self):
        def listing():
            return sorted((p.relative_to(self._tmp).as_posix(), p.stat().st_size) for p in Path(self._tmp).rglob("*") if p.is_file())
        before = listing()
        pl.crosstest_status(self.fixtures, self.guarded, self.plain, deep=True)
        self.assertEqual(listing(), before)


if __name__ == "__main__":
    unittest.main()
