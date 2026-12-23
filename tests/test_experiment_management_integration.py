import contextlib
import inspect
import io
import json
import os
import tempfile
import unittest
from unittest import mock

from src.agent.experiment_management_tools import EXPERIMENT_TOOL_NAMES, register_experiment_tools
from src.agent.model_discovery_tools import MODEL_DISCOVERY_TOOL_NAMES
from src.agent.model_installation_tools import MODEL_INSTALLATION_TOOL_NAMES
from src.agent.model_recommendation_tools import MODEL_RECOMMENDATION_TOOL_NAMES
from src.agent.prediction_submission_tools import PREDICTION_SUBMISSION_TOOL_NAMES
from src.agent.shared_training_tools import SHARED_TRAINING_TOOL_NAMES
from src.agent.tools import ToolRegistry, create_default_tool_registry
from src.experiment_management import build_manifest, generate_notebook, tag_item, write_manifest
from src.orchestrator.app import CompetitionAssistant
from src.orchestrator.help_text import HELP_TEXT
from src.prediction_submission import record_event, record_prepared
from tests.test_experiment_management_lineage import World
from tests.test_experiment_management_registry import FAKE_ENV


class ToolsTests(World):
    def setUp(self):
        super().setUp()
        self.registry = register_experiment_tools(ToolRegistry(allowed_roots=[self.dir]))
        self.cwd = os.getcwd()
        os.chdir(self.dir)

    def tearDown(self):
        os.chdir(self.cwd)          # leave the temp folder first: Windows cannot delete the current folder
        super().tearDown()

    def snapshot(self):
        return sorted((str(p), p.stat().st_size) for p in self.dir.rglob("*") if p.is_file())

    def test_registry_opt_in_and_read_only(self):
        self.assertEqual(len(create_default_tool_registry(allowed_roots=[self.dir]).names), 3)
        extended = create_default_tool_registry(allowed_roots=[self.dir], include_experiments=True)
        self.assertEqual(extended.names[3:], EXPERIMENT_TOOL_NAMES)
        every = create_default_tool_registry(allowed_roots=[self.dir], include_multimodal=True,
                                             include_model_discovery=True, include_model_recommendation=True,
                                             include_model_installation=True, include_shared_training=True,
                                             include_prediction_submission=True, include_experiments=True)
        self.assertEqual(every.names[-28:], MODEL_DISCOVERY_TOOL_NAMES + MODEL_RECOMMENDATION_TOOL_NAMES
                         + MODEL_INSTALLATION_TOOL_NAMES + SHARED_TRAINING_TOOL_NAMES
                         + PREDICTION_SUBMISSION_TOOL_NAMES + EXPERIMENT_TOOL_NAMES)
        for item in extended.describe()[3:]:
            self.assertTrue(item["read_only"])
            self.assertFalse(item["requires_confirmation"])
        self.assertIn("include_experiments", inspect.signature(create_default_tool_registry).parameters)
        self.assertEqual(len(set(every.names)), len(every.names))

    def test_tools_answer_and_write_nothing(self):
        self.build()
        tag_item(self.reg, self.run_id, ["good"])
        ledger = self.dir / "ledger.jsonl"
        sha = record_prepared(ledger, self.sub_dir, self.dir)["submission_sha256"]
        record_event(ledger, sha, "submitted")
        manifest = self.dir / "m.json"
        write_manifest(build_manifest("run", self.run, self.dir, env=FAKE_ENV), manifest)
        notebook = self.dir / "nb" / "r.ipynb"
        generate_notebook("run", self.run, notebook, self.dir, env=FAKE_ENV)
        before = self.snapshot()
        reg = str(self.reg)
        status = self.registry.execute("experiment_registry_status", {"registry_dir": reg})
        self.assertTrue(status["ok"])
        self.assertEqual(status["by_kind"], {"prediction": 1, "run": 1, "submission": 1})
        found = self.registry.execute("list_experiments", {"registry_dir": reg, "tags_all": ["good"]})
        self.assertEqual([i["item"] for i in found["items"]], [self.run_id])
        down = self.registry.execute("list_experiments", {"registry_dir": reg, "descends_from": self.run_id})
        self.assertEqual(down["count"], 2)
        family = self.registry.execute("experiment_lineage", {"registry_dir": reg, "item": self.sub_id,
                                                              "ledger": str(ledger)})
        self.assertEqual(family["ancestors"][0], self.pred_id)
        self.assertIn(self.run_id, family["ancestors"])
        stale = self.registry.execute("stale_experiment_records", {"registry_dir": reg})
        self.assertEqual(stale["counts"]["CURRENT"], 3)
        self.assertEqual(stale["items"], [])
        guard = self.registry.execute("check_notebook_file", {"notebook": str(notebook)})
        self.assertEqual(guard["verdict"], "PASS")
        verdict = self.registry.execute("verify_repro_manifest", {"manifest": str(manifest)})
        self.assertIn(verdict["verdict"], ("MATCH", "INPUTS_MATCH_ENVIRONMENT_DIFFERS"))
        self.assertEqual(self.snapshot(), before)

    def test_paths_are_checked(self):
        with tempfile.TemporaryDirectory() as outside:
            for name, args in (("experiment_registry_status", {"registry_dir": outside}),
                               ("list_experiments", {"registry_dir": outside}),
                               ("experiment_lineage", {"registry_dir": outside, "item": "run-x"}),
                               ("stale_experiment_records", {"registry_dir": outside}),
                               ("check_notebook_file", {"notebook": outside}),
                               ("verify_repro_manifest", {"manifest": outside})):
                with self.assertRaises(PermissionError, msg=name):
                    self.registry.execute(name, args)

    def test_unknown_item_and_bad_arguments(self):
        self.build()
        with self.assertRaises(Exception):
            self.registry.execute("experiment_lineage", {"registry_dir": str(self.reg), "item": "run-nope"})
        with self.assertRaises(Exception):
            self.registry.execute("list_experiments", {"registry_dir": str(self.reg), "kind": "dataset"})


class OrchestratorCommandTest(unittest.TestCase):
    def test_run_experiments_command(self):
        assistant = CompetitionAssistant.__new__(CompetitionAssistant)
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            self.assertIsNone(assistant.run_experiments(""))
        self.assertIn("Gunakan: /experiments", buffer.getvalue())
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            code = assistant.run_experiments("env --no-hardware --no-git")
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(buffer.getvalue())["schema"], "aica-environment/1")
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer), contextlib.redirect_stderr(io.StringIO()):
            code = assistant.run_experiments("show --registry nowhere --item run-x")
        self.assertEqual(code, 2)
        self.assertIn("berhenti (kode 2)", buffer.getvalue())

    def test_help_lists_command_and_tools_are_enabled(self):
        source = inspect.getsource(CompetitionAssistant)
        self.assertIn("/experiments env|register|scan|sync|tag|note|list|show|verify|manifest|verify-manifest|"
                      "reproduce-steps|notebook|notebook-check|lineage|query|stale|report", HELP_TEXT)
        with mock.patch.object(CompetitionAssistant, "run_experiments") as handler:
            CompetitionAssistant.__new__(CompetitionAssistant)._run_command("/experiments a b")
        handler.assert_called_once_with("a b")
        self.assertIn("include_experiments=True", source)


if __name__ == "__main__":
    unittest.main()
