"""The terminal view, with the real chat session in a real worker process and a stand-in for LM Studio."""

import base64
import io
import json
import os
import shutil
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from textual import events

from src.tui.app import AssistantApp
from src.tui.client import EventReader
from src.tui.engine import commands
from src.tui.graph import GraphPanel, SessionGraph, View, draw, find_paths
from src.tui.output import clean, picture
from src.tui.widgets import Card, Entries, Turn, duration
from src.ui import chat

ROOT = Path(__file__).resolve().parents[1]
AGENT, CODE, VISION = "m-agent", "m-code", "m-vision"

# The worker of the tests: settings from the temporary project, and a small program in place of src.main.
WORKER = """
import functools, os, pathlib, sys
if os.environ.get("AICA_TEST_BROKEN"): raise SystemExit("config rusak")
from src.core import config
from src.router import model_manager
from src.tui import engine, worker
config.CONFIG_PATH = pathlib.Path("config/app.json").resolve()
model_manager.MODELS_CONFIG_PATH = pathlib.Path("config/models.json").resolve()
engine.chat.make_chat_server = functools.partial(engine.chat.make_chat_server, runner_argv=[sys.executable, "program.py"])
answer = engine.Engine.answer
def with_a_crash(self, text, mode="agent"):
    if text == "mati": os._exit(7)
    return answer(self, text, mode)
engine.Engine.answer = with_a_crash
sys.exit(worker.main())
"""
PROGRAM = """
import pathlib, sys, time
line = sys.stdin.readline().strip()
print("menerima", line, flush=True)
if line.startswith("/eda"):
    pathlib.Path("jalan.txt").write_text("x")
    time.sleep(60)
print("ditulis: data/hasil.csv")
"""


class LMStudio(BaseHTTPRequestHandler):
    """Answers with the model it was asked for, and keeps the requests."""

    def log_message(self, *args):
        pass

    def _send(self, data):
        body = json.dumps(data).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        loaded = self.server.loaded
        self._send({"data": [{"id": AGENT}], "models": [
            {"key": m, "type": "llm", "loaded_instances": [{"id": m}] if m in loaded else []} for m in (AGENT, CODE, VISION)]})

    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path.endswith("/unload"):
            self.server.loaded.discard(request.get("instance_id"))
            return self._send({})
        if self.path.endswith("/load"):
            self.server.loaded.add(request["model"])
            return self._send({"instance_id": request["model"], "status": "loaded"})
        self.server.asked.append(request)
        last = request["messages"][-1]
        text = last["content"] if isinstance(last["content"], str) else last["content"][0]["text"]
        if "lambat" in text:
            self.server.slow.wait(30)
        answer = {"role": "assistant", "content": f"**{request['model']}** menjawab"}
        reason = "stop"
        if last["role"] == "user" and "cari folder" in text:
            call = {"name": "list_folder", "arguments": json.dumps({"path": "data"})}
            answer = {"role": "assistant", "content": None, "tool_calls": [
                {"id": f"c{len(self.server.asked)}", "type": "function", "function": call}]}
            reason = "tool_calls"
        self._send({"choices": [{"message": answer, "finish_reason": reason}]})


def png():
    from PIL import Image
    out = io.BytesIO()
    Image.new("RGB", (200, 100), "red").save(out, "PNG")
    return out.getvalue()


class TestOutput(unittest.TestCase):
    def test_clean(self):
        self.assertEqual(clean("\x1b[31mmerah\x1b[0m\r\n 10%\r 50%\r100%\r\nakhir\n"), "merah\n100%\nakhir")

    def test_duration_and_picture(self):
        self.assertEqual([duration(5), duration(65), duration(3605)], ["5 detik", "1 menit 5 detik", "1 jam 0 menit 5 detik"])
        view = picture("data:image/png;base64," + base64.b64encode(png()).decode())
        self.assertEqual(view.plain, "\n".join(["▀" * 48] * 12))
        self.assertIsNone(picture("data:image/png;base64,eA=="))

    def test_events_survive_any_split(self):
        stream = 'a\u00e9\x1eb\x1en1{"type": "done", "x": "\\u001e"}\x1ec'.encode()
        for size in range(1, len(stream) + 1):
            reader, found = EventReader("n1"), []
            for i in range(0, len(stream), size):
                found += reader.feed(stream[i:i + size])
            found += reader.feed(b"", final=True)
            self.assertEqual("".join(v for k, v in found if k == "text"), "a\u00e9\x1ebc")
            self.assertEqual([v["type"] for k, v in found if k == "event"], ["done"])


class TestGraph(unittest.TestCase):
    def test_paths(self):
        self.assertEqual(find_paths('/eda "D:\\data ku\\train.csv" --target label'), ["D:\\data ku\\train.csv"])
        self.assertEqual(find_paths("cek data/a.csv, lalu https://x.id/b.csv dan F1 0.61 atau 3.12"), ["data/a.csv"])

    def test_prompts_meet_in_files_topics_and_tools(self):
        graph = SessionGraph(str(ROOT))
        graph.add_prompt(1, "/inspect README.md", "command")
        graph.add_prompt(2, "bagaimana validasi README.md", "agent")
        self.assertFalse([n for n in graph.nodes if n.startswith("topic:")])
        graph.add_prompt(3, "ulangi validasi", "chat")
        files = [n for n in graph.nodes if n.startswith("file:")]
        self.assertEqual(len(files), 1)
        self.assertLessEqual({("prompt:1", files[0]), ("prompt:2", files[0]), ("prompt:1", "prompt:2"),
                              ("prompt:2", "topic:validasi"), ("prompt:3", "topic:validasi")}, set(graph.edges))
        graph.add_result(2, "[model] config/app.json\nditulis: requirements.txt dan tidak_ada.csv", ["csv_summary"])
        labels = {n["label"] for n in graph.nodes.values()}
        self.assertLessEqual({"requirements.txt", "csv_summary"}, labels)
        self.assertFalse({"tidak_ada.csv", "app.json"} & labels)

    def test_layout_settles_inside_the_panel(self):
        graph = SessionGraph()
        for i in range(40):
            graph.add_prompt(i, f"pesan data{i % 4}.csv", "chat")
        self.assertEqual(len(graph.prompts), 25)
        self.assertEqual(set(graph.places), set(graph.nodes))
        graph.settle(400)
        self.assertEqual(graph.heat, 0)
        for x, y in graph.cells(40, 20).values():
            self.assertTrue(0 <= x < 40 and 0 <= y < 20)


    def test_zoom_keeps_the_place_under_the_mouse(self):
        view = View()
        view.zoom_by(3, 40, 20, at=(10, 5))
        self.assertEqual(view.apply((10, 5), 40, 20), (10, 5))
        view.zoom_by(99, 40, 20)
        self.assertEqual(view.zoom, View.LARGEST)
        graph = SessionGraph()
        for i in range(12):
            graph.add_prompt(i, f"pesan data{i % 4}.csv", "chat")
        graph.settle(200)
        rows = draw(graph, 40, 20, view=view).plain.split("\n")
        self.assertEqual({len(row) for row in rows[:20]}, {40})
        view.zoom_by(-99, 40, 20)
        self.assertEqual(view.zoom, View.SMALLEST)


class TestView(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(folder.cleanup)
        self.repo = Path(folder.name).resolve()
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), LMStudio)
        self.server.loaded, self.server.asked, self.server.slow = {CODE}, [], threading.Event()
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.addCleanup(self.server.slow.set)

        base = f"http://127.0.0.1:{self.server.server_port}/v1"
        self.write("config/app.json", json.dumps({"environment": "test", "llm": {"provider": "lm_studio", "base_url": base, "model": "x"},
                                                  "agent": {"enabled": True, "provider": "lm_studio", "model": "x"}}))
        self.write("config/models.json", json.dumps({"provider": "lm_studio", "base_url": base, "auto_switch": True, "use_cli_fallback": False,
                                                     "timeout_seconds": 20, "profiles": {task: {"model": model} for task, model in
                                                                                         (("agent", AGENT), ("code", CODE), ("vision", VISION))}}))
        self.write("data/catatan.md", "Batas akhir lomba adalah hari Jumat.")
        self.write("data/hasil.csv", "a,b\n1,2\n")
        (self.repo / "data" / "foto.png").write_bytes(png())
        self.write("program.py", PROGRAM)
        self.write("worker.py", WORKER)
        for name in ("app.py", "help_text.py"):
            target = self.repo / "src" / "orchestrator" / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(ROOT / "src" / "orchestrator" / name, target)
        old = os.environ.get("PYTHONPATH")
        os.environ["PYTHONPATH"] = str(ROOT)
        self.addCleanup(lambda: os.environ.pop("PYTHONPATH") if old is None else os.environ.update(PYTHONPATH=old))
        self.app = AssistantApp(self.repo, worker_argv=[sys.executable, str(self.repo / "worker.py")])

    def write(self, name, text):
        path = self.repo / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")

    async def until(self, pilot, check, seconds=40):
        end = time.monotonic() + seconds
        while not check():
            self.assertLess(time.monotonic(), end, "timed out")
            await pilot.pause(0.05)
        await pilot.pause()

    async def send(self, pilot, text, wait=True):
        self.app.prompt.fill(text)
        await pilot.pause()
        self.app.menu.display = False
        earlier = self.app.number
        await pilot.press("enter")
        # On a busy computer Enter is handled later; until then the last Turn is the one before.
        await self.until(pilot, lambda: self.app.number > earlier and len(self.app.query(Turn)) > 0
                         and self.app.query(Turn).last().number == self.app.number)
        if wait:
            await self.until(pilot, lambda: self.app.turn is None)
        return self.app.query(Turn).last()

    def kinds(self, turn):
        return [m["kind"] for m in turn.messages]

    async def test_each_task_loads_its_own_model(self):
        async with self.app.run_test(size=(140, 40)) as pilot:
            turn = await self.send(pilot, "halo", wait=False)
            # The graph follows at once, before the answer is there.
            self.assertTrue(self.app.query_one(GraphPanel).display)
            self.assertIn("prompt:1", self.app.graph.nodes)
            await self.until(pilot, lambda: self.app.turn is None)
            self.assertEqual(turn.messages[0]["text"], f"**{AGENT}** menjawab")
            self.assertEqual(self.server.loaded, {AGENT})
            self.assertIn(AGENT, turn.raw)

            turn = await self.send(pilot, 'apa ini? "data/foto.png"')
            self.assertEqual((self.kinds(turn), self.server.loaded), (["image"], {VISION}))
            self.assertEqual(len(turn.query(".picture")), 1)

            await pilot.press("tab")
            turn = await self.send(pilot, "tulis kode")
            self.assertEqual((turn.messages[0]["text"], self.server.loaded), (f"**{CODE}** menjawab", {CODE}))
            await self.until(pilot, lambda: self.app.connection is True)

    async def test_agent_reads_folders_and_pinned_context(self):
        async with self.app.run_test(size=(140, 40)) as pilot:
            turn = await self.send(pilot, "/konteks data/catatan.md")
            self.assertEqual(self.kinds(turn), ["notice"])
            self.assertEqual([Path(p).name for p in self.app.pins], ["catatan.md"])
            turn = await self.send(pilot, "cari folder data")
            self.assertEqual(turn.messages[0]["tools"], ["list_folder"])
            self.assertIn("tool:list_folder", self.app.graph.nodes)
            sent = json.dumps(self.server.asked)
            self.assertIn("hari Jumat", sent)
            self.assertIn("hasil.csv", json.dumps(self.server.asked[-1]["messages"][-1]))
            await self.send(pilot, "/ask kapan batasnya?")
            self.assertEqual(self.app.mode, "chat")
            self.assertIn("hari Jumat", self.server.asked[-1]["messages"][0]["content"])

            await pilot.press("ctrl+n")
            await self.until(pilot, lambda: len(self.app.query(Turn)) == 1 and self.app.turn is None)
            self.assertEqual(self.app.histories["chat"], [])
            self.assertFalse([m for m in self.app.histories["agent"] if "cari folder" in str(m)])
            self.assertEqual(len(self.app.pins), 1)         # as on the page, the context stays

    async def test_folder_rows_open_with_a_click(self):
        async with self.app.run_test(size=(140, 40)) as pilot:
            turn = await self.send(pilot, "/ls data")
            rows = turn.query_one(Entries)
            names = [entry["name"] for entry in rows.entries]
            await pilot.pause()
            await pilot.click(Entries, offset=(3, names.index("catatan.md")))
            await self.until(pilot, lambda: self.app.number == 2 and self.app.turn is None)
            turn = self.app.query(Turn).last()
            self.assertEqual(self.kinds(turn), ["file"])
            self.assertIn("hari Jumat", turn.messages[0]["text"])
            self.assertEqual(self.kinds(await self.send(pilot, "/read /etc/passwd")), ["error"])

    async def test_a_command_runs_after_enter_on_its_card(self):
        async with self.app.run_test(size=(140, 40)) as pilot:
            turn = await self.send(pilot, "/inspect data/hasil.csv")
            card = turn.query_one(Card)
            await pilot.press("enter")          # too soon: a second Enter by accident starts nothing
            self.assertEqual(card.state, "asking")
            card.shown_at -= 5
            await pilot.press("enter")
            await self.until(pilot, lambda: card.state == "done")
            self.assertIn("menerima /inspect data/hasil.csv", card.job["text"])
            self.assertIn("hasil.csv", {n["label"] for n in self.app.graph.nodes.values()})

            card = (await self.send(pilot, "/inspect data/hasil.csv")).query_one(Card)
            await pilot.press("escape")
            await self.until(pilot, lambda: card.state == "closed")

    async def test_a_running_command_can_be_stopped_and_does_not_block_the_chat(self):
        async with self.app.run_test(size=(140, 40)) as pilot:
            card = (await self.send(pilot, "/eda data/hasil.csv")).query_one(Card)
            card.shown_at -= 5
            await pilot.press("enter")
            await self.until(pilot, lambda: card.state == "running" and "menerima" in card.job["text"])
            await pilot.press("ctrl+c")
            self.assertTrue(self.app.is_running)
            self.assertEqual(self.kinds(await self.send(pilot, "halo")), ["assistant"])
            self.assertEqual(card.state, "running")
            await pilot.press("escape")
            await self.until(pilot, lambda: card.state == "cancelled")

    async def test_a_file_is_written_only_after_the_card(self):
        async with self.app.run_test(size=(140, 40)) as pilot:
            await self.send(pilot, "/konteks data/catatan.md")
            card = (await self.send(pilot, '/catatan "Bawa laptop"')).query_one(Card)
            self.assertEqual(len(list((self.repo / "data").glob("*.md"))), 1)
            await pilot.click(card.query(".go").first())
            await self.until(pilot, lambda: card.state == "done")
            self.assertEqual(len(list((self.repo / "data").glob("*.md"))), 2)

    async def test_stop_does_not_wait_for_the_model(self):
        async with self.app.run_test(size=(120, 30)) as pilot:
            await self.send(pilot, "satu")
            before, history = self.app.process, self.app.histories["agent"]
            await self.send(pilot, "lambat", wait=False)
            await self.until(pilot, lambda: "lambat" in json.dumps(self.server.asked))
            await pilot.press("escape")
            await self.until(pilot, lambda: self.app.turn is None, seconds=10)
            self.assertIs(self.app.process, before)
            self.assertEqual(self.app.histories["agent"], history)
            self.assertEqual(self.kinds(await self.send(pilot, "dua")), ["assistant"])

    async def test_a_crash_is_shown_and_the_history_comes_back(self):
        async with self.app.run_test(size=(120, 30)) as pilot:
            await self.send(pilot, "nama saya Ana")
            turn = await self.send(pilot, "mati")
            self.assertIn("kode 7", turn.messages[0]["text"])
            await self.send(pilot, "siapa saya?")
            self.assertIn("nama saya Ana", json.dumps(self.server.asked[-1]))

    async def test_broken_start_is_not_repeated(self):
        os.environ["AICA_TEST_BROKEN"] = "1"
        self.addCleanup(os.environ.pop, "AICA_TEST_BROKEN")
        async with self.app.run_test(size=(120, 30)) as pilot:
            turn = await self.send(pilot, "halo")
            self.assertIn("config rusak", turn.raw + turn.messages[0]["text"])
            self.assertIsNone(self.app.process)

    async def test_every_command_of_the_page_is_in_the_menu(self):
        page = {c["name"] for c in chat.command_catalog(str(ROOT))}
        here = commands(str(ROOT))
        self.assertEqual(page - set(here), {"/history", "/reset", "/agent-history", "/agent-reset"})
        self.assertEqual({c["name"] for c in chat.command_catalog(str(ROOT)) if c["where"] == "terminal"} & {
            n for n, (_, _, where) in here.items() if where == "chat"}, {"/ask", "/agent", "/quit"})
        async with self.app.run_test(size=(120, 30)) as pilot:
            await pilot.press("/", "e", "d")
            self.assertTrue(self.app.menu.display)
            await pilot.press("tab")
            self.assertEqual(self.app.prompt.text, "/eda ")
            await self.app.run_action("leave")
            self.app.prompt.fill("/tidakada")
            await pilot.press("enter")
            await pilot.pause()
            self.assertEqual(len(self.app.query(Turn)), 0)

    async def test_mouse_and_keys_move_the_graph(self):
        async with self.app.run_test(size=(140, 40)) as pilot:
            await self.send(pilot, "/roots")
            panel = self.app.query_one(GraphPanel)
            await pilot._post_mouse_events([events.MouseScrollUp], GraphPanel, offset=(10, 10), button=0)
            self.assertGreater(panel.view.zoom, 1)
            await pilot.press("ctrl+down")
            self.assertEqual(panel.view.zoom, 1)
            await pilot.mouse_down(GraphPanel, offset=(10, 10))
            await pilot.hover(GraphPanel, offset=(15, 12))
            await pilot.mouse_up(GraphPanel, offset=(15, 12))
            self.assertNotEqual((panel.view.x, panel.view.y), (0, 0))
            self.assertIsNone(panel.chosen)
            await pilot.press("ctrl+home")
            self.assertEqual((panel.view.zoom, panel.view.x, panel.view.y), (1, 0, 0))
            panel.graph.settle(999)
            x, y = panel.graph.cells(*panel._room())["prompt:1"]
            corner = panel.content_region.offset - panel.region.offset
            await pilot.click(GraphPanel, offset=(x + corner.x, y + 1 + corner.y))
            self.assertEqual(panel.chosen, "prompt:1")


if __name__ == "__main__":
    unittest.main()
