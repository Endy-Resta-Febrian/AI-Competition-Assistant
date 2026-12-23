import contextlib
import inspect
import io
import json
import tempfile
import unittest
from unittest import mock
from pathlib import Path

from src.agent.model_discovery_tools import MODEL_DISCOVERY_TOOL_NAMES
from src.agent.model_installation_tools import MODEL_INSTALLATION_TOOL_NAMES
from src.agent.model_recommendation_tools import MODEL_RECOMMENDATION_TOOL_NAMES
from src.agent.shared_training_tools import SHARED_TRAINING_TOOL_NAMES, register_shared_training_tools
from src.agent.tools import ToolRegistry, create_default_tool_registry
from src.orchestrator.app import CompetitionAssistant
from src.orchestrator.help_text import HELP_TEXT
from src.shared_training import example_spec, init_run, write_predictions
from src.shared_training.contract import file_sha256
from tests.test_shared_training_evaluation import binary_rows


class SharedTrainingToolsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name).resolve()
        manifest = self.base / "data.csv"
        manifest.write_text("id,label,split\n" + "".join(
            f"r{i},{i % 2},{'train' if i < 8 else 'validation'}\n" for i in range(10)), encoding="utf-8")
        self.manifest = manifest
        spec = example_spec("binary_classification", "tabular")
        spec["model"] = {"kind": "scratch", "name": "small_net", "initialization": "scratch"}
        spec["dataset"] = {"name": "demo", "manifest": str(manifest), "manifest_sha256": file_sha256(manifest)}
        self.spec = self.base / "spec.json"
        self.spec.write_text(json.dumps(spec), encoding="utf-8")
        self.registry = register_shared_training_tools(ToolRegistry(allowed_roots=[self.base]))

    def tearDown(self):
        self.tmp.cleanup()

    def test_registry_opt_in_and_read_only(self):
        self.assertEqual(len(create_default_tool_registry(allowed_roots=[self.base]).names), 3)
        extended = create_default_tool_registry(allowed_roots=[self.base], include_shared_training=True)
        self.assertEqual(extended.names[3:], SHARED_TRAINING_TOOL_NAMES)
        every = create_default_tool_registry(allowed_roots=[self.base], include_multimodal=True,
                                             include_model_discovery=True, include_model_recommendation=True,
                                             include_model_installation=True, include_shared_training=True)
        self.assertEqual(every.names[-16:], MODEL_DISCOVERY_TOOL_NAMES + MODEL_RECOMMENDATION_TOOL_NAMES
                         + MODEL_INSTALLATION_TOOL_NAMES + SHARED_TRAINING_TOOL_NAMES)
        for item in extended.describe()[3:]:
            self.assertTrue(item["read_only"])
            self.assertFalse(item["requires_confirmation"])
        self.assertIn("include_shared_training", inspect.signature(create_default_tool_registry).parameters)

    def test_tools_read_and_write_nothing(self):
        before = sorted(p.name for p in self.base.rglob("*"))
        valid = self.registry.execute("validate_run_spec", {"spec": str(self.spec)})
        self.assertTrue(valid["ok"])
        plan = self.registry.execute("plan_training_run", {"spec": str(self.spec), "ram_gb": 16})
        self.assertTrue(plan["ready"], plan)
        self.assertIn("Dry run", plan["note"])
        leak = self.registry.execute("check_split_leakage", {"manifest": str(self.manifest), "id_column": "id"})
        self.assertTrue(leak["ok"])
        write_predictions(self.base / "p.csv", binary_rows())
        before = sorted(p.name for p in self.base.rglob("*"))
        scored = self.registry.execute("score_predictions", {"predictions": str(self.base / "p.csv"),
                                                              "task": "binary_classification", "metric": "f1"})
        self.assertIn("roc_auc", scored["metrics"])
        self.assertEqual(scored["split"], "validation")
        with self.assertRaises(PermissionError):
            self.registry.execute("score_predictions", {"predictions": str(self.base / "p.csv"),
                                                        "task": "binary_classification", "split": "test"})
        compared = self.registry.execute("compare_training_runs", {"runs_root": str(self.base)})
        self.assertIsNone(compared["best"])
        self.assertEqual(sorted(p.name for p in self.base.rglob("*")), before)
        self.assertGreater(len(before), 0)

    def test_paths_are_checked(self):
        with tempfile.TemporaryDirectory() as outside:
            for name, args in (("validate_run_spec", {"spec": outside}),
                               ("plan_training_run", {"spec": outside}),
                               ("check_split_leakage", {"manifest": outside}),
                               ("score_predictions", {"predictions": outside, "task": "regression"}),
                               ("compare_training_runs", {"runs_root": outside})):
                with self.assertRaises(PermissionError, msg=name):
                    self.registry.execute(name, args)

    def test_compare_tool_sees_a_run(self):
        runs = self.base / "runs"
        spec = json.loads(self.spec.read_text(encoding="utf-8"))
        init_run(spec, runs, None, base_dir=self.base)
        compared = self.registry.execute("compare_training_runs", {"runs_root": str(runs)})
        self.assertEqual(compared["groups"], [])
        self.assertEqual(compared["excluded"][0]["reason"], "status is PLANNED, not COMPLETED")


class OrchestratorCommandTest(unittest.TestCase):
    def test_run_shared_training_command(self):
        assistant = CompetitionAssistant.__new__(CompetitionAssistant)
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            self.assertIsNone(assistant.run_shared_training(""))
        self.assertIn("Gunakan: /shared-training", buffer.getvalue())
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            code = assistant.run_shared_training("template --task regression --modality tabular")
        self.assertEqual(code, 0)
        self.assertIn('"aica-run-spec/1"', buffer.getvalue())
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer), contextlib.redirect_stderr(io.StringIO()):
            code = assistant.run_shared_training("status --run nowhere")
        self.assertEqual(code, 2)
        self.assertIn("berhenti (kode 2)", buffer.getvalue())

    def test_help_lists_command_and_tools_are_enabled(self):
        source = inspect.getsource(CompetitionAssistant)
        self.assertIn("/shared-training template|validate|init|plan|split|leakage|evaluate|run|resume|stop|status|"
                      "repeat|compare|report", HELP_TEXT)
        with mock.patch.object(CompetitionAssistant, "run_shared_training") as handler:
            CompetitionAssistant.__new__(CompetitionAssistant)._run_command("/shared-training a b")
        handler.assert_called_once_with("a b")
        self.assertIn("include_shared_training=True", source)


if __name__ == "__main__":
    unittest.main()
