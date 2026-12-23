"""Phase 9.6 integration: agent tools and orchestrator command."""

import io
import tempfile
import unittest
from unittest import mock
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from src.agent.multimodal_tools import (
    MULTIMODAL_TOOL_NAMES,
    register_multimodal_tools,
)
from src.agent.tools import ToolRegistry, create_default_tool_registry
from src.orchestrator.app import CompetitionAssistant
from src.orchestrator.help_text import HELP_TEXT
from tests.test_multimodal_features import build_prepared
from tests.test_multimodal_fusion import write_feature_folder


class AgentToolsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_registry_opt_in(self):
        default = create_default_tool_registry(allowed_roots=[self.base])
        self.assertEqual(len(default.names), 3)
        extended = create_default_tool_registry(allowed_roots=[self.base],
                                                include_multimodal=True)
        self.assertEqual(extended.names[3:], MULTIMODAL_TOOL_NAMES)
        for item in extended.describe()[3:]:
            self.assertTrue(item["read_only"])
            self.assertFalse(item["requires_confirmation"])

    def test_tools_are_read_only_and_path_checked(self):
        prepared = build_prepared(self.base)
        registry = register_multimodal_tools(
            ToolRegistry(allowed_roots=[self.base]))
        manifest = self.base / "data" / "manifest.csv"
        before = sorted(p.name for p in (self.base / "data").rglob("*"))
        route = registry.execute("detect_multimodal_dataset", {
            "path": str(manifest), "id_column": "id",
            "label_column": "label", "split_column": "split"})
        self.assertTrue(route["multimodal"])
        self.assertEqual(sorted(p.name for p in
                                (self.base / "data").rglob("*")), before)
        self.assertEqual(registry.execute("detect_multimodal_dataset", {
            "path": str(prepared)})["source_kind"], "prepared")
        with tempfile.TemporaryDirectory() as outside:
            with self.assertRaises(PermissionError):
                registry.execute("detect_multimodal_dataset",
                                 {"path": outside})
        with self.assertRaises(ValueError):
            registry.execute("detect_multimodal_dataset",
                             {"path": str(manifest), "extra": 1})

        from src.multimodal.multimodal_pipeline import (
            MultimodalPipelineConfig,
            run_multimodal_pipeline,
        )

        features = write_feature_folder(self.base / "features")
        run_multimodal_pipeline(features, self.base / "run",
                                MultimodalPipelineConfig(
                                    fusion_models=("logistic_regression",),
                                    neural="off"))
        summary = registry.execute("summarize_multimodal_run",
                                   {"path": str(self.base / "run")})
        self.assertEqual(summary["phase"], "9.6")
        self.assertEqual(summary["submission_rows"], 12)
        self.assertIn("macro_f1", summary["valid_evaluation"])
        with self.assertRaises(FileNotFoundError):
            registry.execute("summarize_multimodal_run",
                             {"path": str(features)})


class OrchestratorCommandTest(unittest.TestCase):
    def test_run_multimodal_command(self):
        assistant = CompetitionAssistant.__new__(CompetitionAssistant)
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            self.assertIsNone(assistant.run_multimodal(""))
        self.assertIn("Gunakan: /multimodal", buffer.getvalue())
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            features = write_feature_folder(base / "features")
            buffer = io.StringIO()
            with redirect_stdout(buffer):
                code = assistant.run_multimodal(
                    f'"{features}" --output "{base / "out"}" '
                    "--models logistic_regression --neural off")
            self.assertEqual(code, 0)
            self.assertTrue((base / "out" / "submission.csv").is_file())
            buffer = io.StringIO()
            with redirect_stdout(buffer), redirect_stderr(io.StringIO()):
                code = assistant.run_multimodal(f'"{features}"')
            self.assertEqual(code, 2)

    def test_command_is_listed_and_dispatched(self):
        self.assertIn("/multimodal SOURCE --output FOLDER", HELP_TEXT)
        with mock.patch.object(CompetitionAssistant, "run_multimodal") as handler:
            CompetitionAssistant.__new__(CompetitionAssistant)._run_command("/multimodal a b")
        handler.assert_called_once_with("a b")


if __name__ == "__main__":
    unittest.main()
