import inspect
import io
import tempfile
import unittest
from unittest import mock
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from src.agent.model_discovery_tools import MODEL_DISCOVERY_TOOL_NAMES
from src.agent.model_installation_tools import MODEL_INSTALLATION_TOOL_NAMES, register_model_installation_tools
from src.agent.model_recommendation_tools import MODEL_RECOMMENDATION_TOOL_NAMES
from src.agent.tools import ToolRegistry, create_default_tool_registry
from src.model_installation import install_model
from src.orchestrator.app import CompetitionAssistant
from src.orchestrator.help_text import HELP_TEXT
from tests.test_model_installation_download import FREE, PRESENT, SHA, FakeApi, FakeDownloader, make_decision, make_info
from tests.test_model_installation_pipeline import VALID


class ModelInstallationToolsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name).resolve()

    def tearDown(self):
        self.tmp.cleanup()

    def test_registry_opt_in_and_read_only(self):
        self.assertEqual(len(create_default_tool_registry(allowed_roots=[self.base]).names), 3)
        extended = create_default_tool_registry(allowed_roots=[self.base], include_model_installation=True)
        self.assertEqual(extended.names[3:], MODEL_INSTALLATION_TOOL_NAMES)
        every = create_default_tool_registry(allowed_roots=[self.base], include_multimodal=True,
                                             include_model_discovery=True, include_model_recommendation=True,
                                             include_model_installation=True)
        self.assertEqual(every.names[-11:], MODEL_DISCOVERY_TOOL_NAMES + MODEL_RECOMMENDATION_TOOL_NAMES
                         + MODEL_INSTALLATION_TOOL_NAMES)
        for item in extended.describe()[3:]:
            self.assertTrue(item["read_only"])
            self.assertFalse(item["requires_confirmation"])
        self.assertIn("include_model_installation", inspect.signature(create_default_tool_registry).parameters)

    def test_tools_read_and_are_path_checked(self):
        dec = make_decision(self.base)
        models = self.base / "models"
        install_model(dec, models, online=True, execute=True, api=FakeApi(make_info(VALID)), downloader=FakeDownloader(VALID),
                      environ={}, find_spec=PRESENT, free_bytes=FREE)
        registry = register_model_installation_tools(ToolRegistry(allowed_roots=[self.base]))
        listed = registry.execute("list_installed_models", {"models_dir": str(models)})
        self.assertEqual(listed["models"][0]["key"], "acme/efficientnet-b0@" + SHA)
        verified = registry.execute("verify_installed_model", {"models_dir": str(models),
                                                               "key": "acme/efficientnet-b0@" + SHA})
        self.assertEqual(verified["overall"], "VERIFIED")
        self.assertGreater(registry.execute("model_disk_usage", {"models_dir": str(models)})["registered_bytes"], 0)
        ready = registry.execute("check_install_readiness", {"decision": str(dec), "models_dir": str(models)})
        self.assertEqual(ready["overall"], "BLOCKED")                     # destination is no longer empty
        with tempfile.TemporaryDirectory() as outside:
            for name, args in (("list_installed_models", {"models_dir": outside}),
                               ("model_disk_usage", {"models_dir": outside}),
                               ("verify_installed_model", {"models_dir": outside, "key": "x"}),
                               ("check_install_readiness", {"decision": outside, "models_dir": str(models)})):
                with self.assertRaises(PermissionError, msg=name):
                    registry.execute(name, args)


class OrchestratorCommandTest(unittest.TestCase):
    def test_run_model_installation_command(self):
        assistant = CompetitionAssistant.__new__(CompetitionAssistant)
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            self.assertIsNone(assistant.run_model_installation(""))
        self.assertIn("Gunakan: /model-install", buffer.getvalue())
        with tempfile.TemporaryDirectory() as tmp:
            buffer = io.StringIO()
            with redirect_stdout(buffer):
                code = assistant.run_model_installation(f'usage --models-dir "{Path(tmp) / "m dir"}"')
            self.assertEqual(code, 0)
            self.assertIn("registered 0.000 GB", buffer.getvalue())
            buffer = io.StringIO()
            with redirect_stdout(buffer), redirect_stderr(io.StringIO()):
                code = assistant.run_model_installation("download --decision nowhere --execute")
            self.assertEqual(code, 2)
            self.assertIn("berhenti (kode 2)", buffer.getvalue())

    def test_help_lists_command(self):
        self.assertIn("/model-install preflight|report|download|register|list|check|verify|usage|remove|clean", HELP_TEXT)
        with mock.patch.object(CompetitionAssistant, "run_model_installation") as handler:
            CompetitionAssistant.__new__(CompetitionAssistant)._run_command("/model-install a b")
        handler.assert_called_once_with("a b")


if __name__ == "__main__":
    unittest.main()
