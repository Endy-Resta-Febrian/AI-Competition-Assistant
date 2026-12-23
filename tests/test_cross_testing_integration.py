"""Phase 17.6: agent tools and the /crosstest command."""

import contextlib
import inspect
import io
import json
import shutil
import tempfile
import unittest
from unittest import mock
from pathlib import Path

from src.agent.cross_testing_tools import CROSSTEST_TOOL_NAMES, register_crosstest_tools
from src.agent.tools import ToolRegistry, create_default_tool_registry
from src.cross_testing import fixtures as fx
from src.cross_testing import runner as rn
from src.orchestrator.app import CompetitionAssistant
from src.orchestrator.help_text import HELP_TEXT

OWN = [("fixture_contract", rn.step_fixture_contract), ("reference_baseline", rn.step_reference_baseline),
       ("score", rn.step_score)]
SCENARIOS = ["tab-binary-basic", "tab-regression-basic"]


class ToolBase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.mkdtemp(prefix="aica_p176i_")
        cls.dir = Path(cls._tmp)
        cls.fixtures = cls.dir / "fixtures"
        fx.make_fixtures(cls.fixtures, SCENARIOS)
        cls.run_a = cls.dir / "run_a"
        rn.run_scenarios(cls.fixtures, cls.run_a, steps=OWN)
        cls.run_b = cls.dir / "run_b"
        rn.run_scenarios(cls.fixtures, cls.run_b, ["tab-binary-basic"], steps=OWN)
        cls.data = cls.dir / "data"
        cls.data.mkdir()
        (cls.data / "t.csv").write_text("a;b;y\n" + "".join(f"{i};{i * 2};{i % 2}\n" for i in range(30)), encoding="utf-8")

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls._tmp, ignore_errors=True)

    def setUp(self):
        self.registry = register_crosstest_tools(ToolRegistry(allowed_roots=[self.dir]))


class ToolsTests(ToolBase):
    def test_registry_opt_in_and_read_only(self):
        self.assertEqual(len(create_default_tool_registry(allowed_roots=[self.dir]).names), 3)
        extended = create_default_tool_registry(allowed_roots=[self.dir], include_crosstest=True)
        self.assertEqual(extended.names[3:], CROSSTEST_TOOL_NAMES)
        for item in extended.describe()[3:]:
            self.assertTrue(item["read_only"])
            self.assertFalse(item["requires_confirmation"])
        self.assertIn("include_crosstest", inspect.signature(create_default_tool_registry).parameters)

    def test_tools_answer_and_write_nothing(self):
        def listing():
            return sorted((str(p), p.stat().st_size) for p in self.dir.rglob("*") if p.is_file())
        before = listing()
        catalog = self.registry.execute("crosstest_catalog", {"modality": "tabular"})
        self.assertTrue(all(s["modality"] == "tabular" for s in catalog["scenarios"]))
        self.assertEqual(catalog["coverage"]["modalities_missing"], [])
        status = self.registry.execute("crosstest_status", {"run_dir": str(self.run_a), "fixtures_dir": str(self.fixtures)})
        self.assertEqual(status["fixtures"]["verdict"], "PASS")
        self.assertNotIn(str(self.dir), json.dumps(status))
        matrix = self.registry.execute("crosstest_matrix", {"run_dir": str(self.run_a)})
        self.assertEqual(matrix["cells"]["tabular"]["regression"], "PASS")
        compare = self.registry.execute("crosstest_compare", {"base_run_dir": str(self.run_a), "other_run_dir": str(self.run_b)})
        self.assertEqual(compare["verdict"], "REGRESSION")
        sweep = self.registry.execute("crosstest_sweep", {"data_dir": str(self.data)})
        self.assertEqual(sweep["datasets"][0]["delimiter"], "semicolon")
        self.assertNotIn(str(self.dir), json.dumps(sweep))
        self.assertEqual(listing(), before)

    def test_paths_are_checked(self):
        with tempfile.TemporaryDirectory() as outside:
            (Path(outside) / "s.json").write_text('{"datasets": {}}', encoding="utf-8")
            for name, args in (("crosstest_status", {"run_dir": outside}),
                               ("crosstest_status", {"fixtures_dir": outside}),
                               ("crosstest_matrix", {"run_dir": outside}),
                               ("crosstest_compare", {"base_run_dir": outside, "other_run_dir": str(self.run_a)}),
                               ("crosstest_sweep", {"data_dir": outside}),
                               ("crosstest_sweep", {"data_dir": str(self.data), "spec": str(Path(outside) / "s.json")})):
                with self.assertRaises(PermissionError, msg=name):
                    self.registry.execute(name, args)

    def test_bad_arguments(self):
        with self.assertRaises(Exception):
            self.registry.execute("crosstest_catalog", {"modality": "smell"})
        with self.assertRaises(Exception):
            self.registry.execute("crosstest_matrix", {})
        with self.assertRaises(Exception):
            self.registry.execute("crosstest_matrix", {"run_dir": str(self.dir / "nowhere")})


class OrchestratorCommandTest(ToolBase):
    def run_command(self, text):
        assistant = CompetitionAssistant.__new__(CompetitionAssistant)
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
            code = assistant.run_crosstest(text)
        return code, out.getvalue()

    def test_run_crosstest_command(self):
        code, out = self.run_command("")
        self.assertIsNone(code)
        self.assertIn("Gunakan: /crosstest", out)
        code, out = self.run_command("coverage")
        self.assertEqual(code, 0)
        self.assertIn("Coverage", out)
        code, out = self.run_command(f'status --fixtures "{self.fixtures}" --run "{self.run_a}"')
        self.assertEqual(code, 0)
        self.assertIn("Cross-testing status", out)
        code, out = self.run_command(f'matrix --run "{self.dir / "nowhere"}"')
        self.assertEqual(code, 2)
        self.assertIn("berhenti (kode 2)", out)

    def test_help_lists_command_and_tools_are_enabled(self):
        source = inspect.getsource(CompetitionAssistant)
        self.assertIn("/crosstest list|show|coverage|make|check|run|results|guard|matrix|compare|report|sweep|status", HELP_TEXT)
        with mock.patch.object(CompetitionAssistant, "run_crosstest") as handler:
            CompetitionAssistant.__new__(CompetitionAssistant)._run_command("/crosstest a b")
        handler.assert_called_once_with("a b")
        self.assertIn("include_crosstest=True", source)


if __name__ == "__main__":
    unittest.main()
