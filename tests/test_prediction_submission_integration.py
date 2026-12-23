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
from src.agent.prediction_submission_tools import (
    PREDICTION_SUBMISSION_TOOL_NAMES,
    register_prediction_submission_tools,
)
from src.agent.shared_training_tools import SHARED_TRAINING_TOOL_NAMES
from src.agent.tools import ToolRegistry, create_default_tool_registry
from src.orchestrator.app import CompetitionAssistant
from src.orchestrator.help_text import HELP_TEXT
from src.prediction_submission import build_submission_file, record_event, record_prepared, validate_submission
from tests.test_prediction_submission_ledger import BlendBase


class ToolsTests(BlendBase):
    def setUp(self):
        super().setUp()
        self.registry = register_prediction_submission_tools(ToolRegistry(allowed_roots=[self.dir]))

    def snapshot(self):
        return sorted((str(p), p.stat().st_size) for p in self.dir.rglob("*") if p.is_file())

    def test_registry_opt_in_and_read_only(self):
        self.assertEqual(len(create_default_tool_registry(allowed_roots=[self.dir]).names), 3)
        extended = create_default_tool_registry(allowed_roots=[self.dir], include_prediction_submission=True)
        self.assertEqual(extended.names[3:], PREDICTION_SUBMISSION_TOOL_NAMES)
        every = create_default_tool_registry(allowed_roots=[self.dir], include_multimodal=True,
                                             include_model_discovery=True, include_model_recommendation=True,
                                             include_model_installation=True, include_shared_training=True,
                                             include_prediction_submission=True)
        self.assertEqual(every.names[-22:], MODEL_DISCOVERY_TOOL_NAMES + MODEL_RECOMMENDATION_TOOL_NAMES
                         + MODEL_INSTALLATION_TOOL_NAMES + SHARED_TRAINING_TOOL_NAMES + PREDICTION_SUBMISSION_TOOL_NAMES)
        for item in extended.describe()[3:]:
            self.assertTrue(item["read_only"])
            self.assertFalse(item["requires_confirmation"])
        self.assertIn("include_prediction_submission", inspect.signature(create_default_tool_registry).parameters)

    def test_tools_write_nothing(self):
        other = self.second()
        directory = Path(build_submission_file(self.mspec(), self.folder, self.dir)["path"]).parent
        validate_submission(directory, self.dir)
        ledger = self.dir / "ledger.jsonl"
        sha = record_prepared(ledger, directory, self.dir)["submission_sha256"]
        record_event(ledger, sha, "submitted")
        mapfile = self.dir / "map.json"
        mapfile.write_text(json.dumps(self.mspec(name="check")), encoding="utf-8")
        specfile = self.dir / "pspec.json"
        specfile.write_text((self.folder / "predict_spec.json").read_text(encoding="utf-8"), encoding="utf-8")
        spec = json.loads(specfile.read_text(encoding="utf-8"))["spec"]
        specfile.write_text(json.dumps(spec), encoding="utf-8")
        fresh = Path(self.new_prediction(name="fresh")["folder"])
        before = self.snapshot()
        checked = self.registry.execute("check_prediction_spec", {"spec": str(specfile)})
        self.assertTrue(checked["ok"], checked)
        self.assertEqual(checked["test_rows"], 20)
        planned = self.registry.execute("plan_prediction_run", {"prediction": str(fresh), "ram_gb": 16})
        self.assertTrue(planned["ready"], planned)
        mapping = self.registry.execute("check_submission_mapping", {"prediction": str(self.folder),
                                                                    "mapping": str(mapfile)})
        self.assertTrue(mapping["ok"], mapping)
        self.assertEqual(mapping["rows"], 20)
        file = self.registry.execute("validate_submission_file", {
            "submission": str(directory / "sample_submission.csv"), "sample": str(self.dir / "sample_submission.csv"),
            "id_column": "id"})
        self.assertTrue(file["ready"], file)
        blend = self.registry.execute("plan_prediction_blend", {"predictions": [str(self.folder), str(other)]})
        self.assertTrue(blend["ok"], blend)
        self.assertEqual(blend["weights"], [0.5, 0.5])
        status = self.registry.execute("submission_ledger_status", {"ledger": str(ledger)})
        self.assertEqual(status["submissions"][0]["state"], "submitted")
        self.assertTrue(status["ok"])
        self.assertEqual(self.snapshot(), before)

    def test_paths_are_checked(self):
        with tempfile.TemporaryDirectory() as outside:
            for name, args in (("check_prediction_spec", {"spec": outside}),
                               ("plan_prediction_run", {"prediction": outside}),
                               ("check_submission_mapping", {"prediction": outside, "mapping": outside}),
                               ("validate_submission_file", {"submission": outside, "sample": outside,
                                                             "id_column": "id"}),
                               ("plan_prediction_blend", {"predictions": [outside, outside]}),
                               ("submission_ledger_status", {"ledger": outside})):
                with self.assertRaises(PermissionError, msg=name):
                    self.registry.execute(name, args)


class OrchestratorCommandTest(unittest.TestCase):
    def test_run_prediction_submission_command(self):
        assistant = CompetitionAssistant.__new__(CompetitionAssistant)
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            self.assertIsNone(assistant.run_prediction_submission(""))
        self.assertIn("Gunakan: /submission", buffer.getvalue())
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            code = assistant.run_prediction_submission("template")
        self.assertEqual(code, 0)
        self.assertIn('"aica-predict-spec/1"', buffer.getvalue())
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer), contextlib.redirect_stderr(io.StringIO()):
            code = assistant.run_prediction_submission("status --prediction nowhere")
        self.assertEqual(code, 2)
        self.assertIn("berhenti (kode 2)", buffer.getvalue())

    def test_help_lists_command_and_tools_are_enabled(self):
        source = inspect.getsource(CompetitionAssistant)
        self.assertIn("/submission template|from-source|validate|init|check|plan|run|resume|status|stop|determinism|"
                      "map-propose|map-check|map-build|validate-submission|validate-file|blend-plan|blend-build|"
                      "ledger-add|ledger-event|ledger-show|ledger-verify|report", HELP_TEXT)
        with mock.patch.object(CompetitionAssistant, "run_prediction_submission") as handler:
            CompetitionAssistant.__new__(CompetitionAssistant)._run_command("/submission a b")
        handler.assert_called_once_with("a b")
        self.assertIn("include_prediction_submission=True", source)


if __name__ == "__main__":
    unittest.main()
