import base64
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from src.orchestrator import vision_commands as vc
from src.orchestrator.app import CompetitionAssistant
from src.router.model_manager import ModelSwitcher, SwitchResult, validate_models_config

# 32x32 solid red PNG
PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAACAAAAAgCAIAAAD8GO2jAAAAKklEQVR4nGO4IyJC"
    "U8QwasGoBaMWjFowasGoBaMWjFowasGoBaMWDBULAJ3LED3QqzauAAAAAElFTkSu"
    "QmCC")


def models_config(**extra):
    raw = {
        "base_url": "http://localhost:1235/v1",
        "profiles": {
            "agent": {"model": "google/gemma-4-e2b"},
            "code": {"model": "qwen2.5-coder-7b-instruct"},
            "vision": {"model": "qwen_qwen3-vl-8b-instruct", "context_length": 4096},
        },
    }
    raw.update(extra)
    return validate_models_config(raw)


class FakeSwitcher:
    def __init__(self, config, action="loaded"):
        self.config = config
        self.action = action
        self.calls = []

    @property
    def auto_switch(self):
        return self.config["auto_switch"]

    def ensure(self, task, model_id=None):
        self.calls.append(task)
        model = self.config["profiles"][task]["model"]
        return SwitchResult(task, model, self.action, message="refused" if self.action == "error" else "")


class FakeClient:
    instances = []

    def __init__(self, base_url, model, timeout):
        self.base_url, self.model, self.timeout = base_url, model, timeout
        self.messages = None
        FakeClient.instances.append(self)

    def ask(self, messages):
        self.messages = messages
        return "Kotak merah."


def make_assistant(switcher):
    assistant = CompetitionAssistant.__new__(CompetitionAssistant)
    assistant.model_switcher = switcher
    return assistant


class TestParseArguments(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        (self.root / "gambar.png").write_bytes(PNG)
        (self.root / "b.JPG").write_bytes(PNG)
        (self.root / "folder spasi").mkdir()
        (self.root / "folder spasi" / "foto saya.png").write_bytes(PNG)

    def tearDown(self):
        self._tmp.cleanup()

    def parse(self, text):
        return vc.parse_vision_arguments(text, base_dir=self.root)

    def test_image_then_question(self):
        images, question = self.parse("gambar.png Apa isi gambar ini?")
        self.assertEqual([p.name for p in images], ["gambar.png"])
        self.assertEqual(question, "Apa isi gambar ini?")

    def test_two_images_case_insensitive_extension(self):
        images, question = self.parse("gambar.png b.JPG apa bedanya")
        self.assertEqual([p.name for p in images], ["gambar.png", "b.JPG"])
        self.assertEqual(question, "apa bedanya")

    def test_quoted_path_with_spaces(self):
        images, question = self.parse('"folder spasi/foto saya.png" ada apa?')
        self.assertEqual(images[0].name, "foto saya.png")
        self.assertEqual(question, "ada apa?")

    def test_unquoted_path_with_spaces_when_file_exists(self):
        path = self.root / "folder spasi" / "foto saya.png"
        images, question = vc.parse_vision_arguments(f"{path} jelaskan")
        self.assertEqual(images, [path])
        self.assertEqual(question, "jelaskan")

    def test_image_only_uses_default_question(self):
        images, question = self.parse("gambar.png")
        self.assertEqual(len(images), 1)
        self.assertEqual(question, vc.DEFAULT_QUESTION)

    def test_text_only(self):
        images, question = self.parse("Apa itu model vision?")
        self.assertEqual(images, [])
        self.assertEqual(question, "Apa itu model vision?")

    def test_quoted_question_is_not_an_image(self):
        images, question = self.parse('"halo dunia" artinya apa')
        self.assertEqual(images, [])
        self.assertEqual(question, '"halo dunia" artinya apa')

    def test_missing_image_is_an_error(self):
        with self.assertRaises(vc.VisionCommandError) as caught:
            self.parse("tidakada.png apa ini")
        self.assertIn("tidak ditemukan", str(caught.exception))

    def test_image_name_later_in_text_is_an_error(self):
        with self.assertRaises(vc.VisionCommandError):
            self.parse("tolong lihat tidakada.jpg ya")

    def test_unclosed_quote(self):
        with self.assertRaises(vc.VisionCommandError):
            self.parse('"gambar.png apa ini')

    def test_too_many_images(self):
        with self.assertRaises(vc.VisionCommandError):
            self.parse("gambar.png " * 5 + "apa")

    def test_empty(self):
        with self.assertRaises(vc.VisionCommandError):
            self.parse("   ")


class TestImagesAndMessages(unittest.TestCase):
    def test_encode_image_returns_data_uri(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "a.png"
            path.write_bytes(PNG)
            uri = vc.encode_image(path)
            self.assertTrue(uri.startswith("data:image/"))
            self.assertIn(";base64,", uri)
            self.assertEqual(path.read_bytes(), PNG)  # original untouched

    def test_encode_rejects_empty_and_broken(self):
        with tempfile.TemporaryDirectory() as folder:
            empty = Path(folder) / "e.png"
            empty.write_bytes(b"")
            with self.assertRaises(vc.VisionCommandError):
                vc.encode_image(empty)
            broken = Path(folder) / "b.png"
            broken.write_bytes(b"not an image at all")
            try:
                import PIL  # noqa: F401
            except ImportError:
                self.skipTest("Pillow not installed")
            with self.assertRaises(vc.VisionCommandError):
                vc.encode_image(broken)

    def test_messages_carry_text_then_images(self):
        messages = vc.build_messages("apa?", ["data:image/png;base64,AAAA"])
        self.assertEqual(messages[0]["role"], "system")
        content = messages[1]["content"]
        self.assertEqual(content[0], {"type": "text", "text": "apa?"})
        self.assertEqual(content[1]["type"], "image_url")
        self.assertEqual(content[1]["image_url"]["url"], "data:image/png;base64,AAAA")


class TestSettings(unittest.TestCase):
    def test_uses_vision_profile(self):
        assistant = make_assistant(FakeSwitcher(models_config()))
        settings = vc.resolve_vision_settings(assistant)
        self.assertEqual(settings["model"], "qwen_qwen3-vl-8b-instruct")
        self.assertEqual(settings["base_url"], "http://localhost:1235/v1")

    def test_fallback_to_vision_labeling_json(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "vision_labeling.json"
            path.write_text(json.dumps({"model": "vl-x", "base_url": "http://127.0.0.1:1235/v1"}))
            settings = vc.resolve_vision_settings(make_assistant(None), path)
            self.assertEqual(settings["model"], "vl-x")

    def test_no_profile_is_an_error(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(vc.VisionCommandError):
                vc.resolve_vision_settings(make_assistant(None), Path(folder) / "missing.json")

    def test_rejects_cloud_endpoint(self):
        with self.assertRaises(ValueError):
            vc.VisionChatClient("https://api.example.com/v1", "m")


class TestClient(unittest.TestCase):
    def test_posts_chat_completion_and_strips_think(self):
        seen = {}

        class Response(io.BytesIO):
            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

        def opener(request, timeout):
            seen["url"] = request.full_url
            seen["body"] = json.loads(request.data.decode("utf-8"))
            seen["timeout"] = timeout
            body = {"choices": [{"message": {"content": "<think>hmm</think> Merah."}}]}
            return Response(json.dumps(body).encode("utf-8"))

        client = vc.VisionChatClient("http://localhost:1235/v1", "vl", timeout=42, opener=opener)
        answer = client.ask(vc.build_messages("warna?", ["data:image/png;base64,AAAA"]))
        self.assertEqual(answer, "Merah.")
        self.assertEqual(seen["url"], "http://localhost:1235/v1/chat/completions")
        self.assertEqual(seen["body"]["model"], "vl")
        self.assertFalse(seen["body"]["stream"])
        self.assertEqual(seen["timeout"], 42)


class TestRunVision(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        (self.root / "gambar.png").write_bytes(PNG)
        FakeClient.instances = []

    def tearDown(self):
        self._tmp.cleanup()

    def run_vision(self, assistant, arguments):
        output = io.StringIO()
        with redirect_stdout(output):
            answer = vc.run_vision(assistant, arguments, client_factory=FakeClient, base_dir=self.root)
        return answer, output.getvalue()

    def test_switches_to_vision_and_answers(self):
        switcher = FakeSwitcher(models_config())
        answer, out = self.run_vision(make_assistant(switcher), "gambar.png Apa warnanya?")
        self.assertEqual(answer, "Kotak merah.")
        self.assertEqual(switcher.calls, ["vision"])
        client = FakeClient.instances[0]
        self.assertEqual(client.model, "qwen_qwen3-vl-8b-instruct")
        content = client.messages[1]["content"]
        self.assertEqual(content[0]["text"], "Apa warnanya?")
        self.assertEqual(content[1]["type"], "image_url")
        self.assertIn("Vision > Kotak merah.", out)

    def test_switch_error_stops_before_sending(self):
        switcher = FakeSwitcher(models_config(), action="error")
        answer, out = self.run_vision(make_assistant(switcher), "gambar.png apa?")
        self.assertIsNone(answer)
        self.assertEqual(FakeClient.instances, [])
        self.assertIn("Vision dibatalkan", out)

    def test_auto_switch_off_still_answers_without_switching(self):
        switcher = FakeSwitcher(models_config(auto_switch=False))
        answer, _ = self.run_vision(make_assistant(switcher), "gambar.png apa?")
        self.assertEqual(answer, "Kotak merah.")
        self.assertEqual(switcher.calls, [])

    def test_missing_image_does_not_switch_model(self):
        switcher = FakeSwitcher(models_config())
        answer, out = self.run_vision(make_assistant(switcher), "hilang.png apa?")
        self.assertIsNone(answer)
        self.assertEqual(switcher.calls, [])
        self.assertIn("tidak ditemukan", out)

    def test_no_arguments_prints_help(self):
        answer, out = self.run_vision(make_assistant(None), "")
        self.assertIsNone(answer)
        self.assertIn("/vision GAMBAR", out)

    def test_client_error_is_reported_not_raised(self):
        class Broken(FakeClient):
            def ask(self, messages):
                raise ConnectionError("refused")

        switcher = FakeSwitcher(models_config())
        output = io.StringIO()
        with redirect_stdout(output):
            answer = vc.run_vision(make_assistant(switcher), "gambar.png apa?",
                                   client_factory=Broken, base_dir=self.root)
        self.assertIsNone(answer)
        self.assertIn("Vision error: refused", output.getvalue())

    def test_real_switcher_is_called_with_vision_profile(self):
        calls = []

        class Api:
            use_cli_fallback = False

            def list_models(self):
                return [{"key": "qwen_qwen3-vl-8b-instruct", "type": "vlm", "loaded_instances": []},
                        {"key": "google/gemma-4-e2b", "type": "llm",
                         "loaded_instances": [{"id": "google/gemma-4-e2b"}]}]

            def loaded_instances(self, models=None):
                from src.router.model_manager import LoadedInstance
                return [LoadedInstance("google/gemma-4-e2b", "google/gemma-4-e2b", "llm")]

            def unload(self, instance_id):
                calls.append(("unload", instance_id))

            def load(self, model, context_length=None):
                calls.append(("load", model, context_length))

        switcher = ModelSwitcher(models_config(), api=Api())
        answer, out = self.run_vision(make_assistant(switcher), "gambar.png apa?")
        self.assertEqual(answer, "Kotak merah.")
        self.assertEqual(calls, [("unload", "google/gemma-4-e2b"),
                                 ("load", "qwen_qwen3-vl-8b-instruct", 4096)])
        self.assertIn("memuat qwen_qwen3-vl-8b-instruct", out)


class TestAutoDetect(unittest.TestCase):
    def setUp(self):
        FakeClient.instances = []

    def test_leading_image_path_is_detected(self):
        for text in ["gambar.png apa ini", "D:\\data\\foto.JPG ada apa", '"D:\\folder spasi\\a.png" apa',
                     "'a b.jpeg' apa", "x.webp"]:
            self.assertTrue(vc.looks_like_image_message(text), text)

    def test_other_messages_are_not_detected(self):
        for text in ["", "halo", "/vision a.png", "lihat foto.png ini", "jelaskan data.csv", "apa itu .png?",
                     '"halo dunia" a.png', "/ask a.png"]:
            self.assertFalse(vc.looks_like_image_message(text), text)

    def test_toggle_controls_detection(self):
        assistant = make_assistant(None)
        self.assertTrue(vc.vision_auto_applies(assistant, "a.png apa"))
        with redirect_stdout(io.StringIO()):
            vc.run_vision(assistant, "auto off")
        self.assertFalse(vc.vision_auto_applies(assistant, "a.png apa"))
        with redirect_stdout(io.StringIO()):
            vc.run_vision(assistant, "auto on")
        self.assertTrue(vc.vision_auto_applies(assistant, "a.png apa"))

    def test_auto_toggle_does_not_call_the_model(self):
        switcher = FakeSwitcher(models_config())
        with redirect_stdout(io.StringIO()):
            vc.run_vision(make_assistant(switcher), "auto off", client_factory=FakeClient)
        self.assertEqual(switcher.calls, [])
        self.assertEqual(FakeClient.instances, [])

    def test_exchange_is_added_to_chat_history(self):
        class Conv:
            max_turns = 10
            _history = []

        assistant = make_assistant(None)
        assistant.conversation = Conv()
        vc.remember_exchange(assistant, "apa?", "a.png", "Kotak merah.")
        self.assertEqual(Conv._history[0]["role"], "user")
        self.assertIn("a.png", Conv._history[0]["content"])
        self.assertIn("Kotak merah.", Conv._history[1]["content"])
        vc.remember_exchange(assistant, "x", "a.png", "")  # empty answer: nothing added
        self.assertEqual(len(Conv._history), 2)

    def test_history_is_trimmed_to_max_turns(self):
        class Conv:
            max_turns = 2
            _history = []

        assistant = make_assistant(None)
        assistant.conversation = Conv()
        for i in range(5):
            vc.remember_exchange(assistant, f"q{i}", "a.png", f"jawab{i}")
        self.assertEqual(len(Conv._history), 4)
        self.assertIn("jawab4", Conv._history[-1]["content"])

    def test_run_vision_remembers_answer(self):
        class Conv:
            max_turns = 10
            _history = []

        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "g.png").write_bytes(PNG)
            assistant = make_assistant(FakeSwitcher(models_config()))
            assistant.conversation = Conv()
            with redirect_stdout(io.StringIO()):
                vc.run_vision(assistant, "g.png apa?", client_factory=FakeClient, base_dir=folder)
        self.assertIn("Kotak merah.", Conv._history[-1]["content"])


class TestAppWiring(unittest.TestCase):
    def test_run_loop_dispatches_vision(self):
        assistant = make_assistant(None)
        with patch("builtins.input", side_effect=["/vision gambar.png apa?", "/quit"]), \
                patch("src.orchestrator.app.handle_vision_command") as handler, \
                redirect_stdout(io.StringIO()):
            assistant.run()
        handler.assert_called_once_with(assistant, "gambar.png apa?")

    def test_vision_prefix_only_matches_the_command(self):
        assistant = make_assistant(None)
        assistant.conversation = type("C", (), {"send": lambda self, m: "ok"})()
        with patch("builtins.input", side_effect=["/visionary", "/quit"]), \
                patch("src.orchestrator.app.handle_vision_command") as handler, \
                redirect_stdout(io.StringIO()):
            assistant.run()
        handler.assert_not_called()

    def test_plain_chat_with_leading_image_goes_to_vision(self):
        assistant = make_assistant(None)
        sent = []
        assistant.conversation = type("C", (), {"send": lambda self, m: sent.append(m) or "ok"})()
        with patch("builtins.input", side_effect=["gambar.png apa ini?", "/quit"]), \
                patch("src.orchestrator.app.handle_vision_command") as handler, \
                redirect_stdout(io.StringIO()):
            assistant.run()
        handler.assert_called_once_with(assistant, "gambar.png apa ini?")
        self.assertEqual(sent, [])

    def test_plain_chat_without_image_still_goes_to_chat_model(self):
        assistant = make_assistant(None)
        sent = []
        assistant.conversation = type("C", (), {"send": lambda self, m: sent.append(m) or "ok"})()
        with patch("builtins.input", side_effect=["halo, lihat foto.png ya", "/quit"]), \
                patch("src.orchestrator.app.handle_vision_command") as handler, \
                redirect_stdout(io.StringIO()):
            assistant.run()
        handler.assert_not_called()
        self.assertEqual(sent, ["halo, lihat foto.png ya"])

    def test_auto_off_sends_image_message_to_chat_model(self):
        assistant = make_assistant(None)
        assistant.vision_auto = False
        sent = []
        assistant.conversation = type("C", (), {"send": lambda self, m: sent.append(m) or "ok"})()
        with patch("builtins.input", side_effect=["gambar.png apa ini?", "/quit"]), \
                patch("src.orchestrator.app.handle_vision_command") as handler, \
                redirect_stdout(io.StringIO()):
            assistant.run()
        handler.assert_not_called()
        self.assertEqual(sent, ["gambar.png apa ini?"])

    def test_help_lists_vision(self):
        assistant = make_assistant(None)
        output = io.StringIO()
        with patch("builtins.input", side_effect=["/help", "/quit"]), redirect_stdout(output):
            assistant.run()
        self.assertIn("/vision GAMBAR PERTANYAAN", output.getvalue())


if __name__ == "__main__":
    unittest.main()
