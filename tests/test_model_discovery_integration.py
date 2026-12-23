import inspect
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

from src.agent.model_discovery_tools import (
    MODEL_DISCOVERY_TOOL_NAMES,
    register_model_discovery_tools,
)
from src.agent.tools import ToolRegistry, create_default_tool_registry
from src.model_discovery import compile_model_report, normalize_hub_model, write_model_report
from src.orchestrator.app import CompetitionAssistant
from src.orchestrator.help_text import HELP_TEXT


class ModelDiscoveryToolsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_registry_opt_in_and_read_only(self):
        default = create_default_tool_registry(allowed_roots=[self.base])
        self.assertEqual(len(default.names), 3)
        extended = create_default_tool_registry(allowed_roots=[self.base], include_model_discovery=True)
        self.assertEqual(extended.names[3:], MODEL_DISCOVERY_TOOL_NAMES)
        both = create_default_tool_registry(allowed_roots=[self.base], include_multimodal=True,
                                            include_model_discovery=True)
        self.assertEqual(both.names[-3:], MODEL_DISCOVERY_TOOL_NAMES)
        for item in extended.describe()[3:]:
            self.assertTrue(item["read_only"])
            self.assertFalse(item["requires_confirmation"])
        self.assertIn("include_model_discovery", inspect.signature(create_default_tool_registry).parameters)

    def test_plan_and_rank_never_use_network(self):
        registry = register_model_discovery_tools(ToolRegistry(allowed_roots=[self.base]),
                                                  cache_dir=self.base / "cache")
        with mock.patch("urllib.request.urlopen", side_effect=AssertionError("network used")):
            plan = registry.execute("plan_model_discovery", {"modality": "image", "task": "classification",
                                                             "num_samples": 500})
            self.assertEqual(plan["expected_pipeline_tags"], ["image-classification"])
            self.assertIn("nothing was sent", plan["note"])
            ranked = registry.execute("rank_cached_models", {"modality": "audio", "task": "classification"})
        self.assertTrue(ranked["offline"])
        self.assertEqual(ranked["models"], [])
        self.assertTrue(any("network is disabled" in w for w in ranked["warnings"]))
        with self.assertRaises(ValueError):
            registry.execute("plan_model_discovery", {"modality": "smell", "task": "classification"})

    def test_summarize_report_is_path_checked(self):
        record = normalize_hub_model({"id": "acme/efficientnet-b0", "pipeline_tag": "image-classification",
                                      "cardData": {"license": "mit"}})
        report = compile_model_report(records=[record])
        write_model_report(report, self.base / "reports" / "run1")
        registry = register_model_discovery_tools(ToolRegistry(allowed_roots=[self.base]))
        summary = registry.execute("summarize_model_discovery_report", {"path": str(self.base / "reports" / "run1")})
        self.assertEqual(summary["models"][0]["repo_id"], "acme/efficientnet-b0")
        self.assertEqual(summary["models"][0]["competition_status"], "UNKNOWN")
        self.assertEqual(summary["models"][0]["overall"], "not_cleared")
        with tempfile.TemporaryDirectory() as outside:
            write_model_report(report, Path(outside) / "r")
            with self.assertRaises(PermissionError):
                registry.execute("summarize_model_discovery_report", {"path": str(Path(outside) / "r")})


class OrchestratorCommandTest(unittest.TestCase):
    def test_run_model_discovery_command(self):
        assistant = CompetitionAssistant.__new__(CompetitionAssistant)
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            self.assertIsNone(assistant.run_model_discovery(""))
        self.assertIn("Gunakan: /model-discovery", buffer.getvalue())
        with tempfile.TemporaryDirectory() as tmp:
            buffer = io.StringIO()
            with redirect_stdout(buffer):
                code = assistant.run_model_discovery(
                    f'discover --modality image --task classification --plan-only')
            self.assertEqual(code, 0)
            self.assertEqual(json.loads(buffer.getvalue())["expected_pipeline_tags"], ["image-classification"])
            buffer = io.StringIO()
            with redirect_stdout(buffer):
                code = assistant.run_model_discovery(
                    f'report --modality image --task classification --no-hardware '
                    f'--cache-dir "{Path(tmp) / "c"}" --output-dir "{Path(tmp) / "out"}"')
            self.assertEqual(code, 0)
            self.assertTrue((Path(tmp) / "out" / "model_discovery_report.json").is_file())
            buffer = io.StringIO()
            with redirect_stdout(buffer), redirect_stderr(io.StringIO()):
                code = assistant.run_model_discovery("report --no-hardware")
            self.assertEqual(code, 2)

    def test_help_lists_command(self):
        self.assertIn("/model-discovery report|discover|assess|policy|hardware", HELP_TEXT)
        with mock.patch.object(CompetitionAssistant, "run_model_discovery") as handler:
            CompetitionAssistant.__new__(CompetitionAssistant)._run_command("/model-discovery a b")
        handler.assert_called_once_with("a b")


if __name__ == "__main__":
    unittest.main()
