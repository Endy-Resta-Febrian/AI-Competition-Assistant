import io
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

from src.orchestrator import file_routing as fr
from src.orchestrator.app import CompetitionAssistant


class Recorder:
    def __init__(self):
        self.calls = []

    def inspect(self, target):
        self.calls.append(("inspect", target))

    def run_agent(self, message):
        self.calls.append(("agent", message))


def make_assistant():
    assistant = CompetitionAssistant.__new__(CompetitionAssistant)
    recorder = Recorder()
    assistant.inspect = recorder.inspect
    assistant.run_agent = recorder.run_agent
    assistant.recorder = recorder
    return assistant


class TestParsing(unittest.TestCase):
    def test_leading_path(self):
        self.assertEqual(fr.leading_path("data.csv kolom apa?"), ("data.csv", "kolom apa?"))
        self.assertEqual(fr.leading_path('"D:\\a b\\c.md" rangkum'), ("D:\\a b\\c.md", "rangkum"))
        self.assertEqual(fr.leading_path("catatan.txt"), ("catatan.txt", ""))
        self.assertEqual(fr.leading_path("/reason a.md")[0], None)
        self.assertEqual(fr.leading_path("")[0], None)
        self.assertEqual(fr.leading_path('"tidak ditutup')[0], None)

    def test_file_kind(self):
        self.assertEqual(fr.file_kind("a.MD"), "text")
        self.assertEqual(fr.file_kind("a.log"), "text")
        self.assertEqual(fr.file_kind("a.csv"), "table")
        self.assertEqual(fr.file_kind("a.PNG"), "image")
        self.assertEqual(fr.file_kind("a.WAV"), "audio")
        self.assertEqual(fr.file_kind("a.mp3"), "audio")
        self.assertEqual(fr.file_kind("a.MP4"), "video")
        self.assertEqual(fr.file_kind("a.webm"), "video")
        for name in ["a.exe", "a.pdf", "halo", "a.csv.bak", "a.json"]:
            self.assertIsNone(fr.file_kind(name), name)


class TestRouting(unittest.TestCase):
    def route(self, assistant, text):
        out = io.StringIO()
        with redirect_stdout(out):
            handled = fr.route_file_message(assistant, text)
        return handled, out.getvalue()

    def test_text_file_goes_to_reason_with_file(self):
        assistant = make_assistant()
        with patch("src.orchestrator.file_routing.run_reason") as run:
            handled, out = self.route(assistant, "catatan.md rangkum temuan utama")
        self.assertTrue(handled)
        run.assert_called_once_with(assistant, '--file "catatan.md" rangkum temuan utama')
        self.assertIn("[auto] file teks -> /reason", out)

    def test_text_file_without_question_gets_default(self):
        assistant = make_assistant()
        with patch("src.orchestrator.file_routing.run_reason") as run:
            self.route(assistant, '"D:\\a b\\laporan.txt"')
        run.assert_called_once_with(assistant, f'--file "D:\\a b\\laporan.txt" {fr.DEFAULT_TEXT_QUESTION}')

    def test_csv_alone_goes_to_inspect(self):
        assistant = make_assistant()
        handled, out = self.route(assistant, "data.csv")
        self.assertTrue(handled)
        self.assertEqual(assistant.recorder.calls, [("inspect", "data.csv")])
        self.assertIn("[auto] CSV -> /inspect", out)

    def test_csv_with_question_goes_to_agent(self):
        assistant = make_assistant()
        handled, _ = self.route(assistant, "data.csv kolom apa saja?")
        self.assertTrue(handled)
        self.assertEqual(assistant.recorder.calls, [("agent", "data.csv kolom apa saja?")])

    def test_errors_are_printed_not_raised(self):
        assistant = make_assistant()
        assistant.inspect = lambda target: (_ for _ in ()).throw(FileNotFoundError("hilang.csv"))
        assistant.run_agent = lambda message: (_ for _ in ()).throw(RuntimeError("Agent is disabled"))
        _, out = self.route(assistant, "hilang.csv")
        self.assertIn("Inspection error: hilang.csv", out)
        _, out = self.route(assistant, "hilang.csv apa ini?")
        self.assertIn("Agent error: Agent is disabled", out)

    def test_audio_and_video_print_metadata_without_model(self):
        assistant = make_assistant()
        fake = {"status": "ok", "duration_seconds": 3.5}
        with patch("src.orchestrator.file_routing.inspect_media", return_value=fake) as media:
            handled, out = self.route(assistant, "suara.wav apa isinya?")
            self.assertTrue(handled)
            media.assert_called_once_with("audio", "suara.wav")
            self.assertIn("[auto] audio -> metadata", out)
            self.assertIn("Pertanyaan diabaikan", out)
            self.assertIn("duration_seconds: 3.5", out)
            handled, out = self.route(assistant, "klip.mp4")
            media.assert_called_with("video", "klip.mp4")
            self.assertNotIn("Pertanyaan diabaikan", out)
        self.assertEqual(assistant.recorder.calls, [])

    def test_media_error_is_printed_not_raised(self):
        assistant = make_assistant()
        with patch("src.orchestrator.file_routing.inspect_media", side_effect=RuntimeError("rusak")):
            handled, out = self.route(assistant, "klip.mp4")
        self.assertTrue(handled)
        self.assertIn("Inspection error: rusak", out)

    def test_real_wav_file_is_inspected(self):
        import tempfile
        import wave
        from pathlib import Path

        with tempfile.TemporaryDirectory() as folder:
            wav = Path(folder) / "n.wav"
            with wave.open(str(wav), "wb") as handle:
                handle.setnchannels(1)
                handle.setsampwidth(2)
                handle.setframerate(8000)
                handle.writeframes(b"\x00\x01" * 8000)
            info = fr.inspect_media("audio", str(wav))
        self.assertEqual(info["status"], "ok")
        self.assertEqual(info["sample_rate"], 8000)

    def test_missing_media_file_reports_status(self):
        info = fr.inspect_media("video", "tidak_ada_sama_sekali.mp4")
        self.assertEqual(info["status"], "missing")

    def test_other_messages_are_not_routed(self):
        assistant = make_assistant()
        for text in ["halo", "lihat data.csv ya", "/reason a.md x", "gambar.png apa", "model.pkl", 'x"y.md z', ""]:
            handled, _ = self.route(assistant, text)
            self.assertFalse(handled, text)
        self.assertEqual(assistant.recorder.calls, [])

    def test_toggle_off_disables_routing(self):
        assistant = make_assistant()
        assistant.file_auto = False
        handled, _ = self.route(assistant, "data.csv")
        self.assertFalse(handled)
        self.assertEqual(assistant.recorder.calls, [])


class TestAutoCommand(unittest.TestCase):
    def run_auto(self, assistant, arguments):
        out = io.StringIO()
        with redirect_stdout(out):
            fr.handle_auto_command(assistant, arguments)
        return out.getvalue()

    def test_status_on_off(self):
        assistant = make_assistant()
        self.assertIn("gambar aktif, file teks/CSV/audio/video aktif", self.run_auto(assistant, ""))
        self.run_auto(assistant, "off")
        self.assertFalse(assistant.vision_auto)
        self.assertFalse(assistant.file_auto)
        self.assertIn("gambar mati, file teks/CSV/audio/video mati", self.run_auto(assistant, ""))
        self.run_auto(assistant, "on")
        self.assertTrue(assistant.vision_auto and assistant.file_auto)

    def test_bad_argument_prints_help(self):
        self.assertIn("/auto on|off", self.run_auto(make_assistant(), "maybe"))


class TestAppWiring(unittest.TestCase):
    def loop(self, assistant, inputs):
        out = io.StringIO()
        with patch("builtins.input", side_effect=inputs + ["/quit"]), redirect_stdout(out):
            assistant.run()
        return out.getvalue()

    def test_text_message_is_routed_before_chat(self):
        assistant = make_assistant()
        sent = []
        assistant.conversation = type("C", (), {"send": lambda self, m: sent.append(m) or "ok"})()
        with patch("src.orchestrator.app.route_file_message", return_value=True) as route:
            self.loop(assistant, ["catatan.md rangkum"])
        route.assert_called_once_with(assistant, "catatan.md rangkum")
        self.assertEqual(sent, [])

    def test_unrouted_message_still_goes_to_chat_model(self):
        assistant = make_assistant()
        sent = []
        assistant.conversation = type("C", (), {"send": lambda self, m: sent.append(m) or "ok"})()
        self.loop(assistant, ["halo, lihat data.csv ya"])
        self.assertEqual(sent, ["halo, lihat data.csv ya"])

    def test_auto_command_and_help(self):
        assistant = make_assistant()
        out = self.loop(assistant, ["/auto off", "/help"])
        self.assertFalse(assistant.file_auto)
        self.assertIn("/auto on|off", out)

    def test_auto_prefix_only_matches_the_command(self):
        assistant = make_assistant()
        sent = []
        assistant.conversation = type("C", (), {"send": lambda self, m: sent.append(m) or "ok"})()
        with patch("src.orchestrator.app.handle_auto_command") as handler:
            self.loop(assistant, ["/automatic"])
        handler.assert_not_called()


if __name__ == "__main__":
    unittest.main()
