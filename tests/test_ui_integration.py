"""Phase 18.6: agent tools and the /ui command."""

import contextlib
import inspect
import io
import json
import shutil
import tempfile
import unittest
from unittest import mock
from pathlib import Path

from src.agent.tools import ToolRegistry, create_default_tool_registry
from src.agent.ui_tools import UI_TOOL_NAMES, register_ui_tools
from src.orchestrator.app import CompetitionAssistant
from src.orchestrator.help_text import HELP_TEXT

TRAIN = "id,a,y\n" + "".join(f"{i},{i * 2},{i % 2}\n" for i in range(1, 31))


class ToolBase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.mkdtemp(prefix="aica_p186i_")
        cls.dir = Path(cls._tmp)
        (cls.dir / "docs").mkdir()
        (cls.dir / "docs" / "ROADMAP.md").write_text("| 17 | Cross-Dataset & Cross-Modality Testing | READY |\n", encoding="utf-8")
        (cls.dir / "data").mkdir()
        (cls.dir / "data" / "train.csv").write_text(TRAIN, encoding="utf-8", newline="")

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls._tmp, ignore_errors=True)

    def setUp(self):
        self.registry = register_ui_tools(ToolRegistry(allowed_roots=[self.dir]))


class ToolsTests(ToolBase):
    def test_registry_opt_in_and_read_only(self):
        self.assertEqual(len(create_default_tool_registry(allowed_roots=[self.dir]).names), 3)
        extended = create_default_tool_registry(allowed_roots=[self.dir], include_ui=True)
        self.assertEqual(extended.names[3:], UI_TOOL_NAMES)
        for item in extended.describe()[3:]:
            self.assertTrue(item["read_only"])
            self.assertFalse(item["requires_confirmation"])
        self.assertIn("include_ui", inspect.signature(create_default_tool_registry).parameters)

    def test_tools_answer_and_write_nothing(self):
        def listing():
            return sorted((str(p), p.stat().st_size) for p in self.dir.rglob("*") if p.is_file())
        before = listing()
        overview = self.registry.execute("ui_overview", {"repo": str(self.dir)})
        self.assertEqual(overview["ready_count"], 1)
        status = self.registry.execute("ui_status", {"repo": str(self.dir)})
        self.assertEqual(status["data"]["csv_files"], 1)
        self.assertNotIn(str(self.dir), json.dumps(status))
        files = self.registry.execute("ui_datasets", {"data_dir": str(self.dir / "data")})
        self.assertEqual([f["path"] for f in files["files"]], ["train.csv"])
        record = self.registry.execute("ui_datasets", {"data_dir": str(self.dir / "data"), "path": "train.csv"})
        self.assertEqual(record["rows"], 30)
        self.assertEqual(listing(), before)

    def test_paths_are_checked(self):
        with tempfile.TemporaryDirectory() as outside:
            for name, args in (("ui_overview", {"repo": outside}), ("ui_status", {"repo": str(self.dir), "data_dir": outside}),
                               ("ui_status", {"repo": outside}), ("ui_datasets", {"data_dir": outside})):
                with self.assertRaises(PermissionError, msg=name):
                    self.registry.execute(name, args)

    def test_bad_arguments(self):
        with self.assertRaises(Exception):
            self.registry.execute("ui_datasets", {})
        with self.assertRaises(Exception):
            self.registry.execute("ui_datasets", {"data_dir": str(self.dir / "data"), "path": "../x.csv"})
        with self.assertRaises(Exception):
            self.registry.execute("ui_overview", {"nope": 1})


class OrchestratorCommandTest(ToolBase):
    def run_command(self, text):
        assistant = CompetitionAssistant.__new__(CompetitionAssistant)
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
            code = assistant.run_ui(text)
        return code, out.getvalue()

    def test_run_ui_command(self):
        code, out = self.run_command("")
        self.assertIsNone(code)
        self.assertIn("Gunakan: /ui", out)
        code, out = self.run_command(f'status --repo "{self.dir}"')
        self.assertEqual(code, 0)
        self.assertIn("UI status", out)
        code, out = self.run_command(f'dataset --repo "{self.dir}" --path nope.csv')
        self.assertEqual(code, 2)
        self.assertIn("berhenti (kode 2)", out)

    def test_help_lists_command_and_tools_are_enabled(self):
        source = inspect.getsource(CompetitionAssistant)
        self.assertIn("/ui status|selftest|overview", HELP_TEXT)
        with mock.patch.object(CompetitionAssistant, "run_ui") as handler:
            CompetitionAssistant.__new__(CompetitionAssistant)._run_command("/ui a b")
        handler.assert_called_once_with("a b")
        self.assertIn("include_ui=True", source)


if __name__ == "__main__":
    unittest.main()
