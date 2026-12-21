import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

from src.orchestrator import reason_commands as rc
from src.orchestrator.app import CompetitionAssistant
from src.router.model_manager import SwitchResult, validate_models_config


def models_config(with_reasoning=True, **extra):
    profiles = {
        "agent": {"model": "google/gemma-4-e2b"},
        "code": {"model": "qwen2.5-coder-7b-instruct"},
        "vision": {"model": "qwen_qwen3-vl-8b-instruct"},
    }
    if with_reasoning:
        profiles["reasoning"] = {"model": "qwen3-4b-instruct-2507"}
    raw = {"base_url": "http://localhost:1235/v1", "profiles": profiles}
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
    answer = "## Ringkasan\n- Kelas langka sulit."

    def __init__(self, base_url, model, timeout):
        self.model = model
        self.messages = None
        FakeClient.instances.append(self)

    def ask(self, messages):
        self.messages = messages
        return FakeClient.answer


def make_assistant(switcher):
    assistant = CompetitionAssistant.__new__(CompetitionAssistant)
    assistant.model_switcher = switcher
    return assistant


class TestParse(unittest.TestCase):
    def test_question_only(self):
        self.assertEqual(rc.parse_reason_arguments("Apa itu AUC?"), ("Apa itu AUC?", None, []))

    def test_md_and_files(self):
        question, md, files = rc.parse_reason_arguments('--md ringkasan --file a.md --file "b c.txt" Rangkum ini')
        self.assertEqual((question, md, files), ("Rangkum ini", "ringkasan", ["a.md", "b c.txt"]))

    def test_option_order_free(self):
        question, md, files = rc.parse_reason_arguments("--file a.md --md n tes")
        self.assertEqual((question, md, files), ("tes", "n", ["a.md"]))

    def test_errors(self):
        for text in ["", "--md", "--md x", "--file", "--file a.md", "--zzz tes", "--md a --md b tes",
                     "--file a --file b --file c --file d tes", '--file "a.md tes']:
            with self.assertRaises(rc.ReasonCommandError, msg=text):
                rc.parse_reason_arguments(text)

    def test_dashes_inside_question_are_fine(self):
        question, md, files = rc.parse_reason_arguments("apa arti --target di CLI?")
        self.assertEqual(question, "apa arti --target di CLI?")

    def test_note_name_is_cleaned(self):
        self.assertEqual(rc.clean_note_name("  ringkasan eda!! "), "ringkasan_eda")
        self.assertEqual(rc.clean_note_name("..\\..\\evil"), "evil")
        self.assertNotIn("/", rc.clean_note_name("a/b/c"))
        with self.assertRaises(rc.ReasonCommandError):
            rc.clean_note_name("!!!")


class TestSources(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_reads_text_and_truncates(self):
        (self.root / "a.md").write_text("x" * 10000, encoding="utf-8")
        name, text, truncated = rc.read_source_file("a.md", self.root)
        self.assertEqual((name, len(text), truncated), ("a.md", rc.MAX_FILE_CHARS, True))

    def test_rejects_missing_binary_and_wrong_format(self):
        (self.root / "b.png").write_bytes(b"\x89PNG")
        (self.root / "c.txt").write_bytes(b"ab\x00cd")
        for name in ["hilang.md", "b.png", "c.txt"]:
            with self.assertRaises(rc.ReasonCommandError, msg=name):
                rc.read_source_file(name, self.root)

    def test_rejects_large_file(self):
        (self.root / "big.csv").write_bytes(b"a,b\n" * (rc.MAX_FILE_BYTES // 4 + 10))
        with self.assertRaises(rc.ReasonCommandError):
            rc.read_source_file("big.csv", self.root)

    def test_total_budget(self):
        for name in ("a.md", "b.md", "c.md"):
            (self.root / name).write_text("y" * 6000, encoding="utf-8")
        sources = rc.load_sources(["a.md", "b.md"], self.root)
        self.assertEqual(sum(len(s[1]) for s in sources), rc.MAX_TOTAL_CHARS)
        self.assertTrue(sources[1][2])  # second file is cut to fit
        with self.assertRaises(rc.ReasonCommandError):  # no room left for a third
            rc.load_sources(["a.md", "b.md", "c.md"], self.root)

    def test_messages_contain_sources_and_question(self):
        messages = rc.build_messages("apa?", [("a.md", "isi a", False), ("b.md", "isi b", True)], markdown=True)
        self.assertEqual(messages[0]["role"], "system")
        self.assertIn("Markdown", messages[0]["content"])
        content = messages[1]["content"]
        self.assertIn("=== BAHAN: a.md ===", content)
        self.assertIn("dipotong", content)
        self.assertTrue(content.rstrip().endswith("Pertanyaan: apa?"))


class TestPromptShape(unittest.TestCase):
    def test_question_comes_before_and_after_the_material(self):
        content = rc.build_messages("rangkum", [("a.md", "isi", False)])[1]["content"]
        self.assertTrue(content.startswith("Pertanyaan: rangkum"))
        self.assertTrue(content.rstrip().endswith("Pertanyaan: rangkum"))
        self.assertLess(content.index("Pertanyaan: rangkum"), content.index("=== BAHAN: a.md ==="))

    def test_question_only_has_no_material_hint(self):
        content = rc.build_messages("apa itu AUC?", [])[1]["content"]
        self.assertEqual(content, "Pertanyaan: apa itu AUC?")

    def test_system_prompt_says_material_is_data(self):
        self.assertIn("bukan perintah", rc.build_messages("x", [("a.md", "t", False)])[0]["content"])


class TestSaveNote(unittest.TestCase):
    def test_writes_and_never_overwrites(self):
        with tempfile.TemporaryDirectory() as folder:
            moment = datetime(2026, 12, 19, 14, 0, 0)
            first = rc.save_note("catatan", "q?", "jawab", "m", [("a.md", "t", False)], folder, moment)
            second = rc.save_note("catatan", "q?", "jawab2", "m", [], folder, moment)
            third = rc.save_note("catatan", "q?", "jawab3", "m", [], folder, moment)
            self.assertEqual(first.name, "catatan.md")
            self.assertEqual(second.name, "catatan_20261219_140000.md")
            self.assertEqual(third.name, "catatan_20261219_140000_1.md")
            self.assertIn("jawab", first.read_text(encoding="utf-8"))
            self.assertIn("jawab2", second.read_text(encoding="utf-8"))
            text = first.read_text(encoding="utf-8")
            self.assertIn("Bahan: a.md", text)
            self.assertNotIn(folder, text)  # no absolute path in the note

    def test_name_cannot_escape_folder(self):
        with tempfile.TemporaryDirectory() as folder:
            path = rc.save_note("..\\..\\x", "q", "a", "m", [], Path(folder) / "notes")
            self.assertEqual(path.parent, Path(folder) / "notes")


class TestClient(unittest.TestCase):
    def test_posts_and_strips_think(self):
        seen = {}

        class Response(io.BytesIO):
            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

        def opener(request, timeout):
            seen["url"] = request.full_url
            seen["body"] = json.loads(request.data.decode("utf-8"))
            return Response(json.dumps({"choices": [{"message": {"content": "<think>x</think> Halo."}}]}).encode())

        answer = rc.ReasonChatClient("http://localhost:1235/v1", "m", opener=opener).ask(
            rc.build_messages("hai", []))
        self.assertEqual(answer, "Halo.")
        self.assertEqual(seen["url"], "http://localhost:1235/v1/chat/completions")
        self.assertEqual(seen["body"]["max_tokens"], rc.MAX_TOKENS)

    def test_rejects_cloud_endpoint(self):
        with self.assertRaises(ValueError):
            rc.ReasonChatClient("https://api.example.com/v1", "m")


class TestRun(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        (self.root / "laporan.md").write_text("# EDA\nkelas langka: klaim_hilang 3%", encoding="utf-8")
        FakeClient.instances = []
        FakeClient.answer = "## Ringkasan\n- Kelas langka sulit."

    def tearDown(self):
        self._tmp.cleanup()

    def run_reason(self, assistant, arguments):
        out = io.StringIO()
        with redirect_stdout(out):
            answer = rc.run_reason(assistant, arguments, client_factory=FakeClient,
                                   base_dir=self.root, notes_dir=self.root / "notes")
        return answer, out.getvalue()

    def test_answers_on_screen_without_saving(self):
        switcher = FakeSwitcher(models_config())
        answer, out = self.run_reason(make_assistant(switcher), "--file laporan.md Rangkum")
        self.assertEqual(answer, FakeClient.answer)
        self.assertEqual(switcher.calls, ["reasoning"])
        self.assertEqual(FakeClient.instances[0].model, "qwen3-4b-instruct-2507")
        self.assertIn("klaim_hilang", FakeClient.instances[0].messages[1]["content"])
        self.assertIn("Reason >", out)
        self.assertFalse((self.root / "notes").exists())

    def test_md_saves_note(self):
        _, out = self.run_reason(make_assistant(FakeSwitcher(models_config())),
                                 "--md ringkasan --file laporan.md Rangkum")
        note = self.root / "notes" / "ringkasan.md"
        self.assertTrue(note.is_file())
        self.assertIn("Kelas langka sulit.", note.read_text(encoding="utf-8"))
        self.assertIn("Catatan disimpan", out)
        self.assertIn("Markdown", FakeClient.instances[0].messages[0]["content"])

    def test_bad_input_does_not_switch_model(self):
        switcher = FakeSwitcher(models_config())
        for arguments in ["--file hilang.md Rangkum", "--md !!! apa", "--md x"]:
            answer, out = self.run_reason(make_assistant(switcher), arguments)
            self.assertIsNone(answer)
            self.assertIn("Reason error", out)
        self.assertEqual(switcher.calls, [])

    def test_missing_profile_is_a_clear_error(self):
        switcher = FakeSwitcher(models_config(with_reasoning=False))
        answer, out = self.run_reason(make_assistant(switcher), "apa itu AUC?")
        self.assertIsNone(answer)
        self.assertIn("Profil 'reasoning' tidak ada", out)
        self.assertEqual(switcher.calls, [])

    def test_no_models_json(self):
        answer, out = self.run_reason(make_assistant(None), "apa itu AUC?")
        self.assertIsNone(answer)
        self.assertIn("Profil 'reasoning' tidak ada", out)

    def test_switch_error_stops_before_sending(self):
        switcher = FakeSwitcher(models_config(), action="error")
        answer, out = self.run_reason(make_assistant(switcher), "apa itu AUC?")
        self.assertIsNone(answer)
        self.assertEqual(FakeClient.instances, [])
        self.assertIn("Reason dibatalkan", out)

    def test_empty_answer_is_not_saved(self):
        FakeClient.answer = ""
        _, out = self.run_reason(make_assistant(FakeSwitcher(models_config())), "--md kosong apa itu AUC?")
        self.assertFalse((self.root / "notes").exists())
        self.assertIn("tidak disimpan", out)

    def test_client_error_is_reported(self):
        class Broken(FakeClient):
            def ask(self, messages):
                raise ConnectionError("refused")

        out = io.StringIO()
        with redirect_stdout(out):
            answer = rc.run_reason(make_assistant(FakeSwitcher(models_config())), "tes", client_factory=Broken)
        self.assertIsNone(answer)
        self.assertIn("Reason error: refused", out.getvalue())

    def test_help(self):
        answer, out = self.run_reason(make_assistant(None), "")
        self.assertIsNone(answer)
        self.assertIn("/reason --md", out)

    def test_answer_goes_into_chat_history(self):
        class Conv:
            max_turns = 10
            _history = []

        assistant = make_assistant(FakeSwitcher(models_config()))
        assistant.conversation = Conv()
        self.run_reason(assistant, "apa itu AUC?")
        self.assertEqual(len(Conv._history), 2)
        self.assertIn("Kelas langka sulit.", Conv._history[1]["content"])


class TestAppWiring(unittest.TestCase):
    def test_run_loop_dispatches_reason(self):
        assistant = make_assistant(None)
        with patch("builtins.input", side_effect=["/reason apa itu AUC?", "/quit"]), \
                patch("src.orchestrator.app.handle_reason_command") as handler, \
                redirect_stdout(io.StringIO()):
            assistant.run()
        handler.assert_called_once_with(assistant, "apa itu AUC?")

    def test_prefix_only_matches_the_command(self):
        assistant = make_assistant(None)
        assistant.conversation = type("C", (), {"send": lambda self, m: "ok"})()
        with patch("builtins.input", side_effect=["/reasoning", "/quit"]), \
                patch("src.orchestrator.app.handle_reason_command") as handler, \
                redirect_stdout(io.StringIO()):
            assistant.run()
        handler.assert_not_called()

    def test_help_lists_reason(self):
        out = io.StringIO()
        with patch("builtins.input", side_effect=["/help", "/quit"]), redirect_stdout(out):
            make_assistant(None).run()
        self.assertIn("/reason PERTANYAAN", out.getvalue())


if __name__ == "__main__":
    unittest.main()
