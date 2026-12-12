"""Phase 17.1: scenario catalog for cross-dataset and cross-modality testing."""

import contextlib
import io
import json
import unittest

from src.cross_testing import catalog as cat
from src.cross_testing.cli import main


def run_cli(*argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = main(list(argv))
    return code, out.getvalue(), err.getvalue()


class CatalogTests(unittest.TestCase):
    def test_catalog_is_valid(self):
        self.assertEqual(cat.validate_catalog(), [])

    def test_ids_are_unique(self):
        ids = [s["id"] for s in cat.SCENARIOS]
        self.assertEqual(len(ids), len(set(ids)))

    def test_every_modality_and_task_is_covered(self):
        cov = cat.coverage()
        self.assertEqual(cov["modalities_missing"], [])
        self.assertEqual(cov["tasks_missing"], [])
        self.assertEqual(cov["scenarios"], len(cat.SCENARIOS))
        self.assertGreaterEqual(sum(cov["matrix"]["tabular"].values()), 6)

    def test_validate_reports_bad_scenarios(self):
        bad = [dict(cat.SCENARIOS[0], id="x", modality="smell"),
               dict(cat.SCENARIOS[0], id="x", metric="rmse", classes=["0"])]
        problems = cat.validate_catalog(bad)
        text = " ".join(problems)
        self.assertIn("unknown modality", text)
        self.assertIn("duplicate", text)
        self.assertIn("metric", text)
        self.assertIn("binary needs 2 classes", text)

    def test_filters(self):
        self.assertTrue(all(s["modality"] == "text" for s in cat.list_scenarios(modality="text")))
        self.assertEqual({s["task"] for s in cat.list_scenarios(task="regression")}, {"regression"})
        self.assertTrue(all("missing_values" in s["edge_cases"] for s in cat.list_scenarios(tag="missing_values")))
        with self.assertRaises(cat.CatalogError):
            cat.list_scenarios(modality="smell")

    def test_get_scenario_returns_a_copy(self):
        item = cat.get_scenario("tab-binary-basic")
        item["classes"].append("2")
        self.assertEqual(cat.get_scenario("tab-binary-basic")["classes"], ["0", "1"])
        with self.assertRaises(cat.CatalogError):
            cat.get_scenario("nope")

    def test_cli_list_show_coverage(self):
        code, out, _ = run_cli("list", "--modality", "tabular")
        self.assertEqual(code, 0)
        self.assertIn("tab-binary-missing", out)
        self.assertNotIn("text-binary-sentiment", out)
        code, out, _ = run_cli("list", "--json")
        self.assertEqual(len(json.loads(out)), len(cat.SCENARIOS))
        code, out, _ = run_cli("show", "--scenario", "audio-binary-tones")
        self.assertEqual(json.loads(out)["modality"], "audio")
        code, _, err = run_cli("show", "--scenario", "nope")
        self.assertEqual(code, 2)
        self.assertIn("unknown scenario", err)
        code, out, _ = run_cli("coverage")
        self.assertEqual(code, 0)
        self.assertIn("multimodal", out)


if __name__ == "__main__":
    unittest.main()
