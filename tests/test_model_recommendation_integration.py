import inspect
import io
import json
import tempfile
import unittest
from unittest import mock
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from src.agent.model_discovery_tools import MODEL_DISCOVERY_TOOL_NAMES
from src.agent.model_recommendation_tools import (
    MODEL_RECOMMENDATION_TOOL_NAMES,
    register_model_recommendation_tools,
)
from src.agent.tools import ToolRegistry, create_default_tool_registry
from src.model_recommendation import decide, run_pipeline
from src.orchestrator.app import CompetitionAssistant
from src.orchestrator.help_text import HELP_TEXT
from tests.test_model_recommendation_pipeline import fake_stage10, record, write_policy


def make_run(base):
    policy = write_policy(base / "policy.json")
    stage10, _ = fake_stage10([record("acme/efficientnet-b0"), record("other/resnet-18", "other")], policy)
    return run_pipeline(base / "run", stage10_main=stage10)


class ModelRecommendationToolsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name).resolve()

    def tearDown(self):
        self.tmp.cleanup()

    def test_registry_opt_in_and_read_only(self):
        default = create_default_tool_registry(allowed_roots=[self.base])
        self.assertEqual(len(default.names), 3)
        extended = create_default_tool_registry(allowed_roots=[self.base], include_model_recommendation=True)
        self.assertEqual(extended.names[3:], MODEL_RECOMMENDATION_TOOL_NAMES)
        every = create_default_tool_registry(allowed_roots=[self.base], include_multimodal=True,
                                             include_model_discovery=True, include_model_recommendation=True)
        self.assertEqual(every.names[-7:], MODEL_DISCOVERY_TOOL_NAMES + MODEL_RECOMMENDATION_TOOL_NAMES)
        for item in extended.describe()[3:]:
            self.assertTrue(item["read_only"])
            self.assertFalse(item["requires_confirmation"])
        self.assertIn("include_model_recommendation", inspect.signature(create_default_tool_registry).parameters)

    def test_summary_and_decision_tools_are_path_checked(self):
        run = make_run(self.base)
        registry = register_model_recommendation_tools(ToolRegistry(allowed_roots=[self.base]))
        summary = registry.execute("summarize_model_recommendation", {"path": str(self.base / "run" /
                                                                                  "recommendation")})
        self.assertEqual(summary["status"], "RECOMMENDED")
        self.assertEqual(summary["primary"]["repo_id"], "acme/efficientnet-b0")
        listed = [m["repo_id"] for m in summary["alternatives"]] + [r["repo_id"] for r in summary["rejected"]]
        self.assertIn("other/resnet-18", listed)
        decide(run["recommendation"], self.base / "decision", repo_id="acme/efficientnet-b0")
        checked = registry.execute("verify_model_decision", {"path": str(self.base / "decision")})
        self.assertTrue(checked["ok"])
        self.assertEqual(checked["choice"]["repo_id"], "acme/efficientnet-b0")
        manifest = self.base / "decision" / "install_manifest.json"
        manifest.write_bytes(manifest.read_bytes() + b" ")
        checked = registry.execute("verify_model_decision", {"path": str(self.base / "decision")})
        self.assertFalse(checked["ok"])
        self.assertIn("install_manifest.json was changed after the decision", checked["problems"])
        with tempfile.TemporaryDirectory() as outside:
            make_run(Path(outside))
            with self.assertRaises(PermissionError):
                registry.execute("summarize_model_recommendation",
                                 {"path": str(Path(outside) / "run" / "recommendation")})
            with self.assertRaises(PermissionError):
                registry.execute("verify_model_decision", {"path": str(Path(outside) / "run")})

    def test_knowledge_tools(self):
        registry = register_model_recommendation_tools(ToolRegistry(allowed_roots=[self.base]))
        families = registry.execute("list_architecture_families", {"modality": "image", "task": "classification"})
        self.assertTrue(families["families"])
        self.assertTrue(all(f["modality"] == "image" for f in families["families"]))
        baselines = registry.execute("suggest_baselines", {"modality": "tabular", "task": "classification",
                                                           "data_size": "small"})
        self.assertTrue(baselines["baselines"])
        self.assertTrue(all(b["requires_pretrained"] is False for b in baselines["baselines"]))
        with self.assertRaises(ValueError):
            registry.execute("suggest_baselines", {"modality": "smell", "task": "classification"})


class OrchestratorCommandTest(unittest.TestCase):
    def test_run_model_recommendation_command(self):
        assistant = CompetitionAssistant.__new__(CompetitionAssistant)
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            self.assertIsNone(assistant.run_model_recommendation(""))
        self.assertIn("Gunakan: /model-recommend", buffer.getvalue())
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            code = assistant.run_model_recommendation("baselines --modality tabular --task classification")
        self.assertEqual(code, 0)
        self.assertIn("needs", buffer.getvalue())
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            policy = write_policy(tmp / "policy.json")
            stage10, _ = fake_stage10([record("acme/efficientnet-b0")], policy)
            stage10(["--output-dir", str(tmp / "existing dir")])
            buffer = io.StringIO()
            with redirect_stdout(buffer):
                code = assistant.run_model_recommendation(
                    f'report --from-discovery-report "{tmp / "existing dir"}" --output-dir "{tmp / "out"}"')
            self.assertEqual(code, 0)
            self.assertIn("Recommended: acme/efficientnet-b0", buffer.getvalue())
            data = json.loads((tmp / "out" / "recommendation" / "model_recommendation.json").read_text("utf-8"))
            self.assertEqual(data["primary"]["repo_id"], "acme/efficientnet-b0")
            buffer = io.StringIO()
            with redirect_stdout(buffer), redirect_stderr(io.StringIO()):
                code = assistant.run_model_recommendation("report --target-mode inference")
            self.assertEqual(code, 2)
            self.assertIn("berhenti (kode 2)", buffer.getvalue())

    def test_help_lists_command(self):
        self.assertIn("/model-recommend report|recommend|decide|verify|evidence|families|baselines", HELP_TEXT)
        with mock.patch.object(CompetitionAssistant, "run_model_recommendation") as handler:
            CompetitionAssistant.__new__(CompetitionAssistant)._run_command("/model-recommend a b")
        handler.assert_called_once_with("a b")


if __name__ == "__main__":
    unittest.main()
