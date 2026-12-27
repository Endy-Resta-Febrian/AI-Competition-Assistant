"""The terminal view, with a stand-in assistant in a real worker process."""

import os
import sys
import tempfile
import time
import unittest
from pathlib import Path

from textual import events

from src.tui.app import AssistantApp, Turn, command_list
from src.tui.client import EventReader
from src.tui.graph import GraphPanel, SessionGraph, View, draw, find_paths
from src.tui.output import clean, split_answer

ROOT = Path(__file__).resolve().parents[1]

FAKE_ASSISTANT = '''
import os, subprocess, sys, time, types

class Talk:
    def __init__(self): self._history = []
    @property
    def history(self): return list(self._history)

class CompetitionAssistant:
    def __init__(self):
        if os.environ.get("AICA_TEST_BROKEN"): raise ValueError("config rusak")
        self.config = {"llm": {"provider": "lm_studio", "base_url": "http://127.0.0.1:9/v1", "model": "m-chat"},
                       "agent": {"model": "m-agent"}}
        self.conversation, self.agent = Talk(), Talk()
    def _run_command(self, line):
        name, _, rest = line.partition(" ")
        if name == "/agent":
            self.agent._history += [{"role": "user", "content": rest}]
            print("\\nAgent > **beres**\\n\\n=== AGENT TOOL TRACE ===\\nTool: csv_summary | Status: success | Step: 1")
        elif name == "/log": print("nama:", input("Nama? "))
        elif name == "/eda":
            print("mulai", flush=True)
            while True: time.sleep(0.05)
        elif name == "/task":
            import signal, threading, _thread
            signal.signal(signal.SIGINT, signal.SIG_IGN)
            _thread.interrupt_main = lambda *a: None
            print("keras", flush=True); time.sleep(60)
        elif name == "/status":
            subprocess.run([sys.executable, "-c", "import sys; print('anak', repr(sys.stdin.read()))"])
        elif name == "/inspect": os._exit(7)
        else: return False
        return True
    def _chat(self, text):
        self.conversation._history += [{"role": "user", "content": text}]
        print(f"\\nAssistant > jawaban {len(self.conversation._history)} \\u00e9")

module = types.ModuleType("src.orchestrator.app")
module.CompetitionAssistant = CompetitionAssistant
sys.modules["src.orchestrator.app"] = module
from src.tui import worker
sys.exit(worker.main())
'''


class TestOutput(unittest.TestCase):
    def test_answer_and_tools(self):
        parts = split_answer("[model] siap\n\nAgent > **a**\nb\n\n=== AGENT TOOL TRACE ===\n"
                             "Tool: x | Status: error | Step: 2\n")
        self.assertEqual((parts.before, parts.speaker, parts.answer, parts.tools),
                         ("[model] siap", "Agent", "**a**\nb", [("x", "error")]))
        self.assertEqual(split_answer("rows: 5\n").before, "rows: 5")

    def test_clean(self):
        self.assertEqual(clean("\x1b[31mmerah\x1b[0m\r\n 10%\r 50%\r100%\r\nakhir\n"), "merah\n100%\nakhir")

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
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        script = Path(folder.name, "fake.py")
        script.write_text(FAKE_ASSISTANT, encoding="utf-8")
        old = os.environ.get("PYTHONPATH")
        os.environ["PYTHONPATH"] = str(ROOT)
        self.addCleanup(lambda: os.environ.pop("PYTHONPATH") if old is None else os.environ.update(PYTHONPATH=old))
        self.app = AssistantApp(ROOT, [sys.executable, str(script)])

    async def until(self, pilot, check, seconds=20):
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

    async def test_chat_agent_and_graph(self):
        async with self.app.run_test(size=(140, 40)) as pilot:
            turn = await self.send(pilot, "halo data/a.csv", wait=False)
            await pilot.pause()
            # The graph follows at once, before the answer is there.
            self.assertTrue(self.app.query_one(GraphPanel).display)
            self.assertIn("prompt:1", self.app.graph.nodes)
            await self.until(pilot, lambda: self.app.turn is None)
            self.assertIn("jawaban 1 \u00e9", turn.raw)
            await pilot.press("tab")
            await self.send(pilot, "cek")
            self.assertEqual(self.app.histories["agent"], [{"role": "user", "content": "cek"}])
            self.assertIn("tool:csv_summary", self.app.graph.nodes)
            await self.until(pilot, lambda: self.app.connection is False)
            await pilot.press("ctrl+n")
            await pilot.pause()
            self.assertEqual((len(self.app.query(Turn)), self.app.graph.nodes, self.app.histories), (0, {}, {}))

    async def test_mouse_and_keys_move_the_graph(self):
        async with self.app.run_test(size=(140, 40)) as pilot:
            await self.send(pilot, "halo data/a.csv")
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

    async def test_program_can_ask_and_children_cannot_read_the_pipe(self):
        async with self.app.run_test(size=(80, 30)) as pilot:
            turn = await self.send(pilot, "/log", wait=False)
            await self.until(pilot, lambda: self.app.question == "Nama? ")
            self.app.prompt.fill("Ana")
            await pilot.press("enter")
            await self.until(pilot, lambda: self.app.turn is None)
            self.assertIn("nama: Ana", turn.raw)
            self.assertFalse(self.app.query_one(GraphPanel).display)    # too narrow
            turn = await self.send(pilot, "/status")
            self.assertIn("anak ''", turn.raw)

    async def test_stop_soft_and_hard_keep_the_history(self):
        async with self.app.run_test(size=(120, 30)) as pilot:
            await self.send(pilot, "satu")
            for command, word in (("/eda x.csv", "mulai"), ("/task map", "keras")):
                before = self.app.process
                turn = await self.send(pilot, command, wait=False)
                await self.until(pilot, lambda: word in turn.raw)
                await pilot.press("escape")
                await self.until(pilot, lambda: self.app.turn is None)
                self.assertEqual(self.app.process is before, word == "mulai")
            turn = await self.send(pilot, "dua")
            self.assertIn("jawaban 2", turn.raw)

    async def test_a_crash_is_shown_and_the_assistant_comes_back(self):
        async with self.app.run_test(size=(120, 30)) as pilot:
            turn = await self.send(pilot, "/inspect a.csv")
            self.assertIn("kode 7", turn.raw)
            self.assertIn("jawaban 1", (await self.send(pilot, "halo")).raw)

    async def test_broken_start_is_not_repeated(self):
        os.environ["AICA_TEST_BROKEN"] = "1"
        self.addCleanup(os.environ.pop, "AICA_TEST_BROKEN")
        async with self.app.run_test(size=(120, 30)) as pilot:
            turn = await self.send(pilot, "halo")
            self.assertIn("config rusak", turn.raw)
            self.assertIsNone(self.app.process)

    async def test_command_menu(self):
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
        self.assertIn("Profil model", command_list(str(ROOT))["/model"])


if __name__ == "__main__":
    unittest.main()
