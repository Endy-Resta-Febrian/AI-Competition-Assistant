import contextlib
import inspect
import io
import tempfile
import unittest
from unittest import mock

from src.agent.experiment_management_tools import EXPERIMENT_TOOL_NAMES
from src.agent.knowledge_management_tools import KNOWLEDGE_TOOL_NAMES, register_knowledge_tools
from src.agent.tools import ToolRegistry, create_default_tool_registry
from src.knowledge_management import write_graph
from src.orchestrator.app import CompetitionAssistant
from src.orchestrator.help_text import HELP_TEXT
from tests.test_knowledge_management_notes import NotesBase

TOKEN = "gh" + "p_" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4"


class ToolsTests(NotesBase):
    def setUp(self):
        super().setUp()
        self.registry = register_knowledge_tools(ToolRegistry(allowed_roots=[self.dir]))
        self.graph_dir = str(self.dir / "kg")
        write_graph(self.g, self.graph_dir)

    def test_registry_opt_in_and_read_only(self):
        self.assertEqual(len(create_default_tool_registry(allowed_roots=[self.dir]).names), 3)
        extended = create_default_tool_registry(allowed_roots=[self.dir], include_knowledge=True)
        self.assertEqual(extended.names[3:], KNOWLEDGE_TOOL_NAMES)
        both = create_default_tool_registry(allowed_roots=[self.dir], include_experiments=True, include_knowledge=True)
        self.assertEqual(both.names[3:], EXPERIMENT_TOOL_NAMES + KNOWLEDGE_TOOL_NAMES)
        for item in extended.describe()[3:]:
            self.assertTrue(item["read_only"])
            self.assertFalse(item["requires_confirmation"])
        self.assertIn("include_knowledge", inspect.signature(create_default_tool_registry).parameters)

    def test_tools_answer_and_write_nothing(self):
        self.add_mine(self.run_note, "\nprivate idea\n")
        before = sorted((str(p), p.stat().st_size) for p in self.dir.rglob("*") if p.is_file())
        status = self.registry.execute("knowledge_status", {"graph_dir": self.graph_dir, "vault": str(self.vault)})
        self.assertEqual(status["vault"]["with_your_text"], 1)
        self.assertNotIn("private idea", str(status))
        found = self.registry.execute("knowledge_find", {"graph_dir": self.graph_dir, "tag": "final"})
        self.assertEqual([r["id"] for r in found["items"]], [self.sub_id])
        up = self.registry.execute("knowledge_lineage", {"graph_dir": self.graph_dir, "item": self.sub_id,
                                                         "direction": "up"})
        self.assertEqual(up["items"][0]["id"], self.pred_id)
        chain = self.registry.execute("knowledge_path", {"graph_dir": self.graph_dir, "start": self.run_id,
                                                         "goal": self.sub_id})
        self.assertTrue(chain["found"])
        guard = self.registry.execute("knowledge_vault_guard", {"vault": str(self.vault), "graph_dir": self.graph_dir})
        self.assertEqual(guard["verdict"], "PASS")
        after = sorted((str(p), p.stat().st_size) for p in self.dir.rglob("*") if p.is_file())
        self.assertEqual(after, before)

    def test_guard_tool_hides_secrets(self):
        self.add_mine(self.run_note, "\n" + TOKEN + "\n")
        guard = self.registry.execute("knowledge_vault_guard", {"vault": str(self.vault)})
        self.assertEqual(guard["verdict"], "FAIL")
        self.assertNotIn(TOKEN, str(guard))

    def test_paths_are_checked(self):
        with tempfile.TemporaryDirectory() as outside:
            for name, args in (("knowledge_status", {"graph_dir": outside}),
                               ("knowledge_status", {"graph_dir": self.graph_dir, "vault": outside}),
                               ("knowledge_find", {"graph_dir": outside}),
                               ("knowledge_lineage", {"graph_dir": outside, "item": "x"}),
                               ("knowledge_path", {"graph_dir": outside, "start": "a", "goal": "b"}),
                               ("knowledge_vault_guard", {"vault": outside})):
                with self.assertRaises(PermissionError, msg=name):
                    self.registry.execute(name, args)

    def test_unknown_item_and_bad_arguments(self):
        with self.assertRaises(Exception):
            self.registry.execute("knowledge_lineage", {"graph_dir": self.graph_dir, "item": "run-nope"})
        with self.assertRaises(Exception):
            self.registry.execute("knowledge_find", {"graph_dir": self.graph_dir, "kind": "dataset"})


class OrchestratorCommandTest(NotesBase):
    def run_command(self, text):
        assistant = CompetitionAssistant.__new__(CompetitionAssistant)
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
            code = assistant.run_knowledge(text)
        return code, out.getvalue()

    def test_run_knowledge_command(self):
        code, out = self.run_command("")
        self.assertIsNone(code)
        self.assertIn("Gunakan: /knowledge", out)
        graph_dir = self.dir / "kg"
        write_graph(self.g, graph_dir)
        code, out = self.run_command(f'status --graph "{graph_dir}" --vault "{self.vault}"')
        self.assertEqual(code, 0)
        self.assertIn("Knowledge status (Stage 16)", out)
        code, out = self.run_command("status --graph nowhere")
        self.assertEqual(code, 2)
        self.assertIn("berhenti (kode 2)", out)

    def test_help_lists_command_and_tools_are_enabled(self):
        source = inspect.getsource(CompetitionAssistant)
        self.assertIn("/knowledge build|check|show|vault|vault-verify|notes|sync|guard|find|lineage|path|report|"
                      "graphify-prepare|status", HELP_TEXT)
        with mock.patch.object(CompetitionAssistant, "run_knowledge") as handler:
            CompetitionAssistant.__new__(CompetitionAssistant)._run_command("/knowledge a b")
        handler.assert_called_once_with("a b")
        self.assertIn("include_knowledge=True", source)


if __name__ == "__main__":
    unittest.main()
