import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from urllib.error import HTTPError, URLError

from src.orchestrator.app import CompetitionAssistant
from src.orchestrator import model_commands
from src.router import model_manager
from src.router.model_manager import (
    LMStudioModelAPI,
    LoadedInstance,
    ModelSwitcher,
    RestApiUnavailable,
    apply_profiles_to_app_config,
    describe,
    format_status,
    management_root,
    validate_models_config,
)

RAW_CONFIG = {
    "provider": "lm_studio",
    "base_url": "http://localhost:1235/v1",
    "auto_switch": True,
    "profiles": {
        "agent": {"model": "google/gemma-4-e2b"},
        "code": {"model": "qwen2.5-coder-7b-instruct"},
        "vision": {"model": "qwen3-vl-8b-instruct", "context_length": 4096},
        "embedding": {"model": "text-embedding-nomic-embed-text-v1.5", "keep_loaded": True},
    },
}


def config(**changes):
    raw = json.loads(json.dumps(RAW_CONFIG))
    raw.update(changes)
    return validate_models_config(raw)


class FakeAPI:
    """In-memory LM Studio: downloaded models and loaded instances."""

    def __init__(self, loaded=(), downloaded=None, rest=True):
        self.downloaded = downloaded or {
            "google/gemma-4-e2b": "llm",
            "qwen2.5-coder-7b-instruct": "llm",
            "qwen3-vl-8b-instruct": "llm",
            "text-embedding-nomic-embed-text-v1.5": "embedding",
        }
        self.loaded = list(loaded)
        self.rest = rest
        self.use_cli_fallback = True
        self.calls = []

    def list_models(self):
        if not self.rest:
            raise RestApiUnavailable("no rest")
        return [{"key": key, "type": kind,
                 "loaded_instances": [{"id": key, "config": {}}] if key in self.loaded else []}
                for key, kind in self.downloaded.items()]

    def loaded_instances(self, models=None):
        models = self.list_models() if models is None else models
        return [LoadedInstance(m["key"], m["key"], m["type"]) for m in models if m["loaded_instances"]]

    def load(self, model, context_length=None):
        self.calls.append(("load", model, context_length))
        self.loaded.append(model)

    def unload(self, instance_id):
        self.calls.append(("unload", instance_id))
        self.loaded.remove(instance_id)

    def cli_switch(self, model, context_length=None, gpu=None):
        call = ("cli_switch", model, context_length)
        self.calls.append(call if gpu is None else call + (gpu,))

    def cli_load(self, model, context_length=None, gpu=None):
        self.calls.append(("cli_load", model, context_length, gpu))
        self.loaded.append(model)

    def cli_unload_all(self):
        self.calls.append(("cli_unload_all",))


class ConfigTests(unittest.TestCase):
    def test_valid_config_is_normalized(self):
        cfg = config()
        self.assertEqual(cfg["profiles"]["vision"]["context_length"], 4096)
        self.assertIsNone(cfg["profiles"]["agent"]["context_length"])
        self.assertTrue(cfg["profiles"]["embedding"]["keep_loaded"])
        self.assertTrue(cfg["use_cli_fallback"])

    def test_non_local_url_is_rejected(self):
        with self.assertRaises(ValueError):
            config(base_url="http://example.com:1234/v1")

    def test_bad_profile_is_rejected(self):
        with self.assertRaises(ValueError):
            config(profiles={"agent": {"model": ""}})
        with self.assertRaises(ValueError):
            config(profiles={"agent": {"model": "x", "context_length": -5}})

    def test_management_root_strips_v1(self):
        self.assertEqual(management_root("http://localhost:1235/v1"), "http://localhost:1235")
        self.assertEqual(management_root("http://127.0.0.1:1234"), "http://127.0.0.1:1234")

    def test_profiles_override_app_models(self):
        app = {"llm": {"model": "old-chat", "base_url": "x"}, "agent": {"model": "old-agent"}}
        result = apply_profiles_to_app_config(app, config())
        self.assertEqual(result["llm"]["model"], "qwen2.5-coder-7b-instruct")
        self.assertEqual(result["llm"]["base_url"], "x")
        self.assertEqual(result["agent"]["model"], "google/gemma-4-e2b")
        self.assertEqual(app["llm"]["model"], "old-chat")  # input not mutated

    def test_missing_file_means_no_switching(self):
        with tempfile.TemporaryDirectory() as folder:
            missing = Path(folder) / "models.json"
            self.assertIsNone(model_manager.load_models_config(missing))
            self.assertIsNone(model_manager.profile_model_id("vision", missing))
            self.assertIn("tidak ada", model_manager.switch_for_task("vision", path=missing))


class SwitcherTests(unittest.TestCase):
    def test_switch_unloads_other_llm_and_keeps_embedding(self):
        api = FakeAPI(loaded=["google/gemma-4-e2b", "text-embedding-nomic-embed-text-v1.5"])
        result = ModelSwitcher(config(), api=api).ensure("vision")
        self.assertEqual(result.action, "loaded")
        self.assertEqual(result.unloaded, ["google/gemma-4-e2b"])
        self.assertEqual(api.calls, [("unload", "google/gemma-4-e2b"),
                                     ("load", "qwen3-vl-8b-instruct", 4096)])
        self.assertIn("text-embedding-nomic-embed-text-v1.5", api.loaded)

    def test_already_loaded_does_nothing(self):
        api = FakeAPI(loaded=["qwen2.5-coder-7b-instruct"])
        result = ModelSwitcher(config(), api=api).ensure("code")
        self.assertEqual(result.action, "already_loaded")
        self.assertEqual(api.calls, [])

    def test_unknown_model_id_is_an_error_with_hint(self):
        api = FakeAPI(downloaded={"qwen_qwen3-vl-8b-instruct": "llm"})
        result = ModelSwitcher(config(), api=api).ensure("vision")
        self.assertEqual(result.action, "error")
        self.assertIn("qwen_qwen3-vl-8b-instruct", result.message)
        self.assertEqual(api.calls, [])

    def test_unknown_task_is_an_error(self):
        result = ModelSwitcher(config(), api=FakeAPI()).ensure("audio")
        self.assertEqual(result.action, "error")
        self.assertIn("Unknown task", result.message)

    def test_connection_error_is_reported_not_raised(self):
        api = FakeAPI()
        api.list_models = lambda: (_ for _ in ()).throw(ConnectionError("refused"))
        result = ModelSwitcher(config(), api=api).ensure("agent")
        self.assertEqual(result.action, "error")
        self.assertIn("refused", describe(result))

    def test_cli_fallback_when_rest_missing(self):
        api = FakeAPI(rest=False)
        switcher = ModelSwitcher(config(), api=api)
        first = switcher.ensure("vision")
        second = switcher.ensure("vision")
        self.assertEqual(first.action, "loaded")
        self.assertEqual(second.action, "already_loaded")
        self.assertEqual(api.calls, [("cli_switch", "qwen3-vl-8b-instruct", 4096)])

    def test_gpu_setting_loads_through_lms(self):
        profiles = json.loads(json.dumps(RAW_CONFIG["profiles"]))
        profiles["code"] = {"model": "omnicoder-9b", "context_length": 16384, "gpu": 0.6}
        api = FakeAPI(loaded=["google/gemma-4-e2b"],
                      downloaded={"omnicoder-9b": "llm", "google/gemma-4-e2b": "llm"})
        result = ModelSwitcher(config(profiles=profiles), api=api).ensure("code")
        self.assertEqual(result.action, "loaded")
        self.assertEqual(api.calls, [("unload", "google/gemma-4-e2b"),
                                     ("cli_load", "omnicoder-9b", 16384, 0.6)])
        self.assertIn("gpu 0.6", format_status(ModelSwitcher(config(profiles=profiles), api=api).status()))

    def test_gpu_setting_in_cli_fallback(self):
        profiles = {"code": {"model": "omnicoder-9b", "context_length": 16384, "gpu": "max"}}
        api = FakeAPI(rest=False)
        ModelSwitcher(config(profiles=profiles), api=api).ensure("code")
        self.assertEqual(api.calls, [("cli_switch", "omnicoder-9b", 16384, "max")])

    def test_bad_gpu_setting_is_rejected(self):
        for bad in (1.5, -0.1, "half", True):
            with self.assertRaises(ValueError):
                config(profiles={"code": {"model": "x", "gpu": bad}})

    def test_unload_all_keeps_protected(self):
        api = FakeAPI(loaded=["qwen2.5-coder-7b-instruct", "text-embedding-nomic-embed-text-v1.5"])
        unloaded = ModelSwitcher(config(), api=api).unload_all()
        self.assertEqual(unloaded, ["qwen2.5-coder-7b-instruct"])

    def test_status_text_marks_loaded(self):
        api = FakeAPI(loaded=["google/gemma-4-e2b"])
        text = format_status(ModelSwitcher(config(), api=api).status())
        self.assertIn("agent", text)
        self.assertIn("DIMUAT", text)


class FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class RestApiTests(unittest.TestCase):
    def test_rest_requests(self):
        seen = []

        def opener(request, timeout):
            seen.append((request.get_method(), request.full_url,
                         json.loads(request.data) if request.data else None))
            if request.full_url.endswith("/models"):
                body = {"models": [{"key": "a", "type": "llm",
                                    "loaded_instances": [{"id": "a", "config": {}}]}]}
            else:
                body = {"status": "loaded"}
            return FakeResponse(json.dumps(body).encode())

        api = LMStudioModelAPI("http://localhost:1235/v1", opener=opener)
        self.assertEqual(api.loaded_instances(), [LoadedInstance("a", "a", "llm")])
        api.load("b", 4096)
        api.unload("a")
        self.assertEqual(seen[0][:2], ("GET", "http://localhost:1235/api/v1/models"))
        self.assertEqual(seen[1], ("POST", "http://localhost:1235/api/v1/models/load",
                                   {"model": "b", "context_length": 4096}))
        self.assertEqual(seen[2], ("POST", "http://localhost:1235/api/v1/models/unload",
                                   {"instance_id": "a"}))

    def test_404_means_rest_unavailable(self):
        def opener(request, timeout):
            raise HTTPError(request.full_url, 404, "nf", {}, io.BytesIO(b"{}"))

        with self.assertRaises(RestApiUnavailable):
            LMStudioModelAPI("http://localhost:1235/v1", opener=opener).list_models()

    def test_unreachable_server_is_connection_error(self):
        def opener(request, timeout):
            raise URLError("refused")

        with self.assertRaises(ConnectionError):
            LMStudioModelAPI("http://localhost:1235/v1", opener=opener).list_models()

    def test_cli_commands(self):
        commands = []

        def runner(command, **kwargs):
            commands.append(command[1:])
            return SimpleNamespace(returncode=0, stdout="", stderr="")

        api = LMStudioModelAPI("http://localhost:1235/v1", runner=runner, lms_path="lms")
        api.cli_switch("qwen3-vl-8b-instruct", 4096)
        self.assertEqual(commands, [["unload", "--all"],
                                    ["load", "qwen3-vl-8b-instruct", "--yes", "--context-length", "4096"]])
        commands.clear()
        api.cli_load("omnicoder-9b", 16384, 0.6)
        self.assertEqual(commands, [["load", "omnicoder-9b", "--yes", "--context-length", "16384",
                                     "--gpu", "0.6"]])


class OrchestratorTests(unittest.TestCase):
    def make_assistant(self, switcher):
        assistant = CompetitionAssistant.__new__(CompetitionAssistant)
        assistant.model_switcher = switcher
        return assistant

    def test_no_switcher_is_noop(self):
        assistant = CompetitionAssistant.__new__(CompetitionAssistant)
        self.assertIsNone(model_commands.ensure_task_model(assistant, "agent"))

    def test_ensure_prints_only_when_something_changed(self):
        api = FakeAPI(loaded=["google/gemma-4-e2b"])
        assistant = self.make_assistant(ModelSwitcher(config(), api=api))
        out = io.StringIO()
        with redirect_stdout(out):
            model_commands.ensure_task_model(assistant, "agent")
        self.assertEqual(out.getvalue(), "")
        with redirect_stdout(out):
            model_commands.ensure_task_model(assistant, "code")
        self.assertIn("memuat qwen2.5-coder-7b-instruct", out.getvalue())

    def test_auto_off_skips(self):
        api = FakeAPI()
        assistant = self.make_assistant(ModelSwitcher(config(auto_switch=False), api=api))
        self.assertIsNone(model_commands.ensure_task_model(assistant, "code"))
        self.assertEqual(api.calls, [])

    def test_model_command_use_and_auto(self):
        api = FakeAPI()
        assistant = self.make_assistant(ModelSwitcher(config(), api=api))
        out = io.StringIO()
        with redirect_stdout(out):
            model_commands.handle_model_command(assistant, "use vision")
            model_commands.handle_model_command(assistant, "auto off")
            model_commands.handle_model_command(assistant, "")
        self.assertIn(("load", "qwen3-vl-8b-instruct", 4096), api.calls)
        self.assertFalse(assistant.model_switcher.auto_switch)
        self.assertIn("Profil:", out.getvalue())

    def test_run_dispatches_model_command(self):
        assistant = self.make_assistant(None)
        with patch("builtins.input", side_effect=["/model", "/quit"]):
            with patch.object(model_commands, "handle_model_command") as handler:
                with patch("src.orchestrator.app.handle_model_command", handler):
                    with redirect_stdout(io.StringIO()):
                        assistant.run()
        handler.assert_called_once_with(assistant, "")

    def test_run_agent_switches_to_agent_profile(self):
        assistant = self.make_assistant(None)
        assistant.agent_enabled = True
        assistant.agent = SimpleNamespace(run=lambda message: "ok", last_trace=[])
        with patch("src.orchestrator.chat_commands.ensure_task_model") as ensure:
            with redirect_stdout(io.StringIO()):
                assistant.run_agent("hi")
        ensure.assert_called_once_with(assistant, "agent")


def _vision_patched():
    try:
        from src.vision import vlm_label_review
    except Exception:
        return False
    import inspect
    return "--no-switch" in inspect.getsource(vlm_label_review.main)


@unittest.skipUnless(_vision_patched(), "vlm_label_review not installed or not patched")
class VisionIntegrationTests(unittest.TestCase):
    def test_no_switch_flag_skips_switching(self):
        from src.vision import vlm_label_review as vlm
        with patch.object(vlm, "check_model", return_value={"model_found": True}) as check, \
                patch("src.router.model_manager.switch_for_task") as switch:
            with redirect_stdout(io.StringIO()):
                code = vlm.main(["--no-switch", "check"])
        self.assertEqual(code, 0)
        switch.assert_not_called()
        check.assert_called_once()

    def test_switch_uses_vision_profile(self):
        from src.vision import vlm_label_review as vlm
        with patch.object(vlm, "check_model", return_value={"model_found": True}), \
                patch("src.router.model_manager.switch_for_task", return_value="[model] ok") as switch, \
                patch("src.router.model_manager.profile_model_id", return_value="vision-from-profile"):
            with redirect_stdout(io.StringIO()):
                vlm.main(["check"])
        switch.assert_called_once_with("vision", model_id="vision-from-profile")


if __name__ == "__main__":
    unittest.main()
