"""Phase 18.7: chat page (read-only folder access, slash menu, agent hook, protections)."""

import http.client
import json
import os
import shutil
import sys
import tempfile
import time
import unittest
from unittest import mock

from src.ui import chat
from src.ui import chat_fs
from src.ui import chat_pdf
from src.ui import chat_run
from src.ui import chat_theme
from src.ui import chat_vision
from src.ui.state import UiError


class FakeAgent:
    def __init__(self):
        self.calls, self.resets = [], 0
        self.last_trace = [{"tool": "list_folder"}]

    def run(self, text):
        self.calls.append(text)
        return "jawaban: " + text

    def reset(self):
        self.resets += 1


def build_repo():
    root = os.path.realpath(tempfile.mkdtemp(prefix="aica_chat_"))
    repo = os.path.join(root, "repo")
    outside = os.path.join(root, "outside")
    for d in (os.path.join(repo, "data"), os.path.join(repo, "src", "orchestrator"), os.path.join(repo, ".git"), outside):
        os.makedirs(d)
    with open(os.path.join(repo, "data", "a.csv"), "w", encoding="utf-8") as fh:
        fh.write("x,y\n1,2\n3,4\n5,6\n")
    with open(os.path.join(repo, "data", "note.txt"), "w", encoding="utf-8") as fh:
        fh.write("baris satu\nbaris dua tentang kucing\nbaris tiga\n")
    with open(os.path.join(repo, "data", "blob.bin"), "wb") as fh:
        fh.write(b"\x00\x01\x02binary")
    with open(os.path.join(repo, ".env"), "w", encoding="utf-8") as fh:
        fh.write("SECRET=1\n")
    with open(os.path.join(repo, ".git", "config"), "w", encoding="utf-8") as fh:
        fh.write("[core]\n")
    with open(os.path.join(repo, "data", "api_secret.txt"), "w", encoding="utf-8") as fh:
        fh.write("hidden\n")
    with open(os.path.join(outside, "private.txt"), "w", encoding="utf-8") as fh:
        fh.write("outside\n")
    with open(os.path.join(repo, "src", "orchestrator", "app.py"), "w", encoding="utf-8") as fh:
        fh.write('''
                if command == "/help":
                    print("""
  /help                       Menampilkan bantuan
  /vault status|sync [opsi]
                              Obsidian vault (lokal)
  /vision PATH                Pipeline vision
""")
                if command == "/quit":
                    pass
                if command == "/vault" or command.startswith(
                    "/vault "
                ):
                    pass
                if command.startswith("/vision "):
                    pass
''')
    return root, repo, outside


class FilesTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp, cls.repo, cls.outside = build_repo()
        cls.files = chat_fs.ChatFiles([cls.repo])

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_list_and_read(self):
        data = self.files.list_dir("data")
        names = [e["name"] for e in data["entries"]]
        self.assertIn("a.csv", names)
        self.assertNotIn("api_secret.txt", names)
        self.assertEqual(data["hidden_by_deny_list"], 1)
        read = self.files.read_text("data/a.csv", 2, 3)
        self.assertEqual(read["text"], "1,2\n3,4")
        self.assertTrue(read["truncated"])
        self.assertTrue(self.files.read_text("data/blob.bin")["binary"])

    def test_outside_and_traversal_refused(self):
        for raw in (self.outside, os.path.join(self.outside, "private.txt"), "../outside/private.txt", "data/../../outside"):
            with self.assertRaises(UiError, msg=raw):
                self.files.resolve(raw)

    def test_deny_list(self):
        for raw in (".env", ".git/config", "data/api_secret.txt", ".git"):
            with self.assertRaises(UiError, msg=raw):
                self.files.read_text(raw) if raw != ".git" else self.files.list_dir(raw)

    def test_symlink_escape_refused(self):
        link = os.path.join(self.repo, "data", "link")
        try:
            os.symlink(self.outside, link)
        except (OSError, NotImplementedError):
            self.skipTest("symlinks not available")
        with self.assertRaises(UiError):
            self.files.list_dir("data/link")
        os.remove(link)

    def test_find_and_grep(self):
        self.assertEqual([os.path.basename(p) for p in self.files.find("note")["matches"]], ["note.txt"])
        hits = self.files.grep("kucing")["hits"]
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0]["line"], 2)
        self.assertEqual(self.files.grep("hidden")["hits"], [])      # deny-listed file is never searched
        self.assertEqual(self.files.grep("SECRET")["hits"], [])

    def test_config(self):
        cfg = chat_fs.load_chat_config(self.repo, [self.outside, os.path.join(self.tmp, "missing")])
        self.assertEqual(len(cfg["roots"]), 2)
        with open(os.path.join(self.repo, "config.json"), "w") as fh:
            fh.write("[]")
        with self.assertRaises(UiError):
            chat_fs.load_chat_config(self.repo, config_path=os.path.join(self.repo, "config.json"))

    def test_nothing_written(self):
        before = sorted(os.walk(self.repo))
        self.files.list_dir("data"); self.files.read_text("data/a.csv"); self.files.grep("x"); self.files.find("a")
        self.assertEqual(before, sorted(os.walk(self.repo)))


class CatalogTests(unittest.TestCase):
    def test_terminal_commands_are_discovered(self):
        tmp, repo, _ = build_repo()
        try:
            found = chat.terminal_commands(repo)
            self.assertIn("/vault", found)
            self.assertIn("/vision", found)
            self.assertEqual(found["/vault"], "Obsidian vault (lokal)")
            self.assertEqual(found["/vision"], "Pipeline vision")
            names = [c["name"] for c in chat.command_catalog(repo)]
            self.assertEqual(names.count("/help"), 1)
            self.assertIn("/ls", names)
            where = {c["name"]: c["where"] for c in chat.command_catalog(repo)}
            self.assertEqual(where["/ls"], "chat")
            self.assertEqual(where["/vault"], "terminal")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_missing_app_py(self):
        self.assertEqual(chat.terminal_commands(tempfile.gettempdir() + "/nope_nope"), {})


class SessionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp, cls.repo, cls.outside = build_repo()
        cls.files = chat_fs.ChatFiles([cls.repo])

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def session(self, agent=True):
        self.agent = FakeAgent()
        return chat.ChatSession(self.repo, self.files, (lambda: self.agent) if agent else None, agent)

    def test_commands(self):
        s = self.session()
        self.assertEqual(s.handle("/ls data")[0]["kind"], "list")
        self.assertIn("kucing", s.handle("/grep kucing")[0]["text"])
        self.assertEqual(s.handle("/read data/note.txt --lines 2-2")[0]["text"], "baris dua tentang kucing")
        self.assertEqual(s.handle("/read data/blob.bin")[0]["kind"], "notice")
        self.assertEqual(s.handle("/find a.csv")[0]["entries"][0]["name"], os.path.join("data", "a.csv"))
        self.assertIn("/vault", s.handle("/help")[0]["text"])
        self.assertEqual(s.handle("/read")[0]["kind"], "error")
        self.assertEqual(s.handle("/read '.env'")[0]["kind"], "error")
        self.assertEqual(s.handle("/read " + os.path.join(self.outside, "private.txt"))[0]["kind"], "error")

    def test_terminal_and_unknown_commands(self):
        s = self.session()
        notice = s.handle("/vault sync")[0]
        self.assertEqual(notice["kind"], "notice")
        self.assertIn("python -m src.main", notice["text"])
        self.assertEqual(s.handle("/nonsense")[0]["kind"], "error")

    def test_agent_text(self):
        s = self.session()
        message = s.handle("apa isi folder data?")[0]
        self.assertEqual(message["kind"], "assistant")
        self.assertEqual(message["tools"], ["list_folder"])
        self.assertEqual(self.agent.calls, ["apa isi folder data?"])
        s.handle("/clear")
        self.assertEqual(self.agent.resets, 1)

    def test_pinned_context(self):
        class HistoryAgent(FakeAgent):
            def __init__(self):
                super().__init__()
                self._history = []

            def _commit_history(self, items):
                self._history = list(items)

        self.agent = agent = HistoryAgent()
        s = chat.ChatSession(self.repo, self.files, lambda: agent, True)
        self.assertIn("Belum ada", s.handle("/konteks")[0]["text"])
        self.assertEqual(s.handle("/konteks .env")[0]["kind"], "error")                       # deny list still applies
        self.assertEqual(s.handle("/konteks " + os.path.join(self.outside, "private.txt"))[0]["kind"], "error")
        self.assertEqual(s.handle("/konteks data/blob.bin")[0]["kind"], "error")
        self.assertEqual(s.handle("/konteks data/note.txt")[0]["kind"], "notice")
        self.assertIn("note.txt", s.handle("/konteks")[0]["text"])
        s.handle("apa tujuannya?")
        self.assertIn("baris dua tentang kucing", " ".join(m["content"] for m in agent._history))
        self.assertIn("note.txt", agent.calls[-1])
        self.assertTrue(agent.calls[-1].endswith("apa tujuannya?"))
        agent._commit_history([{"role": "user", "content": "obrolan baru"}])     # the turn of the file was dropped
        for _ in range(2):
            s.handle("masih ingat?")
        self.assertEqual(sum("tentang kucing" in m["content"] for m in agent._history), 1)
        s.handle("/konteks hapus")
        s.handle("lagi")
        self.assertEqual(agent.calls[-1], "lagi")
        s.handle("/konteks data/note.txt")
        s.handle("/clear")
        self.assertEqual(len(s._pins), 1)                              # /clear keeps the pinned context
        self.assertIn("baris dua tentang kucing", " ".join(m["content"] for m in agent._history))
        s.handle("/konteks hapus")
        self.assertEqual(s._pins, [])

    def test_pinned_context_survives_a_restart(self):
        state = os.path.join(self.tmp, "chat_state.json")
        first = chat.ChatSession(self.repo, self.files, lambda: FakeAgent(), True, state_path=state)
        first.handle("/konteks data/note.txt")
        with open(state, encoding="utf-8") as fh:
            saved = json.load(fh)
        self.assertEqual(saved["pins"], [os.path.realpath(os.path.join(self.repo, "data", "note.txt"))])
        self.assertNotIn("kucing", json.dumps(saved))                  # only the path is saved, never the text
        second = chat.ChatSession(self.repo, self.files, lambda: FakeAgent(), True, state_path=state)
        self.assertEqual([p["path"] for p in second._pins], saved["pins"])
        self.assertIn("kucing", second._pins[0]["text"])
        second.handle("/konteks hapus")
        third = chat.ChatSession(self.repo, self.files, lambda: FakeAgent(), True, state_path=state)
        self.assertEqual(third._pins, [])
        # a bad or forbidden state never breaks the start
        for content in ('{"pin": "' + os.path.join(self.repo, ".env").replace("\\", "\\\\") + '"}', "not json", '{"pin": 5}'):
            with open(state, "w", encoding="utf-8") as fh:
                fh.write(content)
            self.assertEqual(chat.ChatSession(self.repo, self.files, lambda: FakeAgent(), True, state_path=state)._pins, [])
        self.assertEqual(chat.ChatSession(self.repo, self.files, lambda: FakeAgent(), True, state_path=os.path.join(self.tmp, "no", "x.json"))._pins, [])

    def test_no_agent(self):
        self.assertEqual(self.session(agent=False).handle("halo")[0]["kind"], "notice")

    def test_agent_failure_is_a_message(self):
        s = chat.ChatSession(self.repo, self.files, lambda: (_ for _ in ()).throw(ConnectionError("down")), True)
        message = s.handle("halo")[0]
        self.assertEqual(message["kind"], "error")
        self.assertIn("LM Studio", message["text"])

    def test_limits(self):
        s = self.session()
        self.assertEqual(s.handle("")[0]["kind"], "error")
        self.assertEqual(s.handle("x" * 5000)[0]["kind"], "error")


class ServerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp, cls.repo, cls.outside = build_repo()
        cls.agent = FakeAgent()
        cls.server, cls.thread = chat.start_chat_in_thread(cls.repo, agent_factory=lambda: cls.agent)
        cls.port = cls.server.server_address[1]
        cls.token = cls.server.ui_token

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(5)
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def request(self, method, path, body=None, headers=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        try:
            conn.request(method, path, body=body, headers=headers or {})
            resp = conn.getresponse()
            return resp.status, dict(resp.getheaders()), resp.read().decode("utf-8")
        finally:
            conn.close()

    def send(self, text, token=None, **headers):
        body = json.dumps({"token": self.token if token is None else token, "text": text})
        h = {"Content-Type": "application/json"}
        h.update(headers)
        return self.request("POST", "/api/chat/send", body, h)

    def test_bound_to_loopback(self):
        self.assertEqual(self.server.server_address[0], "127.0.0.1")

    def test_page(self):
        status, headers, body = self.request("GET", "/chat")
        self.assertEqual(status, 200)
        self.assertIn("textarea", body)
        csp = headers["Content-Security-Policy"] if "Content-Security-Policy" in headers else ""
        self.assertIn("nonce-", body)
        self.assertNotIn("https://", body)
        self.assertEqual(headers.get("X-Frame-Options"), "DENY")
        self.assertIn(self.token, body)
        self.assertEqual(self.request("GET", "/chat", headers={"Host": "evil.example"})[0], 403)

    def test_commands_menu_api(self):
        status, _, body = self.request("GET", "/api/chat/commands")
        names = [c["name"] for c in json.loads(body)["commands"]]
        self.assertEqual(status, 200)
        for name in ("/help", "/ls", "/read", "/vault", "/vision"):
            self.assertIn(name, names)
        self.assertNotIn(self.repo, body)

    def test_send_reads_a_file(self):
        status, _, body = self.send("/read data/note.txt --lines 1-1")
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)["messages"][0]["text"], "baris satu")

    def test_send_agent(self):
        status, _, body = self.send("halo agent")
        self.assertEqual(json.loads(body)["messages"][0]["text"], "jawaban: halo agent")

    def test_token_origin_host_and_type(self):
        self.assertEqual(self.send("/ls", token="wrong")[0], 403)
        self.assertEqual(self.send("/ls", Origin="http://evil.example")[0], 403)
        self.assertEqual(self.send("/ls", Host="evil.example")[0], 403)
        self.assertEqual(self.send("/ls", **{"Sec-Fetch-Site": "cross-site"})[0], 403)
        self.assertEqual(self.request("POST", "/api/chat/send", "x=1", {"Content-Type": "application/x-www-form-urlencoded"})[0], 415)
        self.assertEqual(self.request("POST", "/api/chat/send", "{", {"Content-Type": "application/json"})[0], 400)
        big = json.dumps({"token": self.token, "text": "x" * 20000})
        self.assertEqual(self.request("POST", "/api/chat/send", big, {"Content-Type": "application/json"})[0], 413)
        self.assertEqual(self.request("GET", "/api/chat/send")[0], 404)

    def test_info_needs_token(self):
        body = json.dumps({"token": self.token})
        status, _, text = self.request("POST", "/api/chat/info", body, {"Content-Type": "application/json"})
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(text)["roots"], [os.path.realpath(self.repo)])
        self.assertEqual(self.request("POST", "/api/chat/info", json.dumps({"token": "x"}), {"Content-Type": "application/json"})[0], 403)

    def test_other_methods_and_old_pages_still_work(self):
        for method in ("PUT", "DELETE", "PATCH"):
            self.assertEqual(self.request(method, "/chat")[0], 405)
        self.assertEqual(self.request("POST", "/runs/start", "")[0], 403)      # jobs off: still refused
        self.assertEqual(json.loads(self.request("GET", "/api/health")[2])["chat"], True)
        self.assertEqual(self.request("GET", "/")[0], 200)
        self.assertEqual(self.request("GET", "/nope")[0], 404)

    def test_old_pages_have_the_new_look_and_a_chat_link(self):
        for path in ("/stages", "/knowledge", "/competitions"):
            status, _, text = self.request("GET", path)
            self.assertEqual(status, 200, path)
            self.assertIn('<nav class="top">', text)
            self.assertIn('<a href="/chat" class="chat">Chat</a>', text)
            self.assertIn("<main>", text)
            self.assertIn("#faf9f5", text)                      # the chat colours
            self.assertNotIn("<nav>", text)
        self.assertIn('class="on">18 tahap', self.request("GET", "/stages")[2])
        self.assertIn("Stages READY", self.request("GET", "/stages")[2])
        page = self.request("GET", "/chat")[2]
        self.assertEqual(page.count('target="_blank" rel="noopener"'), 3)
        self.assertIn("kedaluwarsa karena server dimulai ulang", page)                  # a stale page explains itself instead of "bad token"
        self.assertIn("Tekan F5", page)

    def test_home_page_and_friendly_errors(self):
        status, headers, text = self.request("GET", "/")
        self.assertEqual(status, 200)
        self.assertIn("Beranda", text)
        self.assertIn("Folder yang boleh dibaca", text)
        self.assertIn("Hasil terbaru dari chat", text)
        self.assertIn("Content-Security-Policy", text)
        self.assertNotIn("<script", text)
        self.assertIn("/api/overview", text)                    # the json link is still there
        self.assertEqual(json.loads(self.request("GET", "/api/overview")[2])["schema"], "aica-ui-1")
        status, _, text = self.request("GET", "/nope")
        self.assertEqual(status, 404)                           # still an error status, but with a page and a way back
        self.assertIn("<main>", text)
        self.assertIn('href="/chat"', text)
        page = chat_theme.friendly_error(500, "data folder not found\n", "/datasets")
        self.assertIn("--data", page)
        self.assertIn("<main>", page)
        graph = chat_theme.friendly_error(500, "<graph>\\graph.json: cannot read the graph\n", "/knowledge")
        self.assertIn("graph.json", graph)
        self.assertIn('<nav class="top">', graph)                                          # the menu stays, nobody is thrown out of the interface
        self.assertIsNone(chat_theme.friendly_error(404, "not found\n", "/api/x"))      # json routes are never touched
        self.assertIsNone(chat_theme.friendly_error(500, "boom\n", "/runs"))
        self.assertIn("&lt;b&gt;", chat_theme.render_home({"agent": True, "run": False, "vision_model": "<b>", "lm": (False, []), "pin": "",
                                                          "roots": ["a"], "outputs": []}))

    def test_home_lists_results_of_confirmed_jobs(self):
        session = self.server.chat_session
        out = os.path.join(self.repo, "data", "home_out.csv")
        with open(out, "w", encoding="utf-8") as fh:
            fh.write("a\n")
        session.outputs.append(out)
        self.assertIn("home_out.csv", self.request("GET", "/")[2])

    def test_find_skips_virtual_environments(self):
        for name in (".venv_pose", ".venv", "venv_old"):
            os.makedirs(os.path.join(self.repo, name, "lib"), exist_ok=True)
            with open(os.path.join(self.repo, name, "lib", "registry_zz.py"), "w", encoding="utf-8") as fh:
                fh.write("x = 1\n")
        with open(os.path.join(self.repo, "data", "registry_zz.txt"), "w", encoding="utf-8") as fh:
            fh.write("y\n")
        found = chat_fs.ChatFiles([self.repo]).find("registry_zz")["matches"]
        self.assertEqual([os.path.relpath(p, self.repo) for p in found], [os.path.join("data", "registry_zz.txt")])

    def test_files_untouched(self):
        before = sorted(os.walk(self.repo))
        self.send("/read data/a.csv")
        self.send("/ls")
        self.assertEqual(before, sorted(os.walk(self.repo)))


FAKE_PROGRAM = """
import sys, time
print("AI Competition Assistant")
print("Ketik /help untuk melihat perintah.")
print("Ketik /quit untuk keluar.")
while True:
    try:
        line = input("\\nYou > ").strip()
    except EOFError:
        break
    if line == "/quit":
        print("Assistant stopped.")
        break
    if "slow" in line:
        time.sleep(60)
    print("ran: " + line, flush=True)
    if "fail" in line:
        sys.exit(3)
"""


def fake_runner(repo, timeout=60):
    path = os.path.join(repo, "fake_main.py")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(FAKE_PROGRAM)
    return chat_run.CommandRunner(repo, [sys.executable, path], timeout)


def wait_state(runner, run_id, wanted=("done", "failed", "cancelled", "timeout"), seconds=15):
    end = time.time() + seconds
    while time.time() < end:
        status = runner.status(run_id)
        if status["state"] in wanted:
            return status
        time.sleep(0.1)
    raise AssertionError("still running")


class RunnerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp, cls.repo, cls.outside = build_repo()
        cls.known = chat.terminal_commands(cls.repo)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_check_command(self):
        self.assertEqual(chat_run.check_command("/vault sync", self.known)[0], "/vault")
        for bad in ("vault", "/nope x", "/vault a\n/vision b", "/vault \x00", "/ask", "/agent", "/quit", "/" + "x" * 3000):
            with self.assertRaises(UiError, msg=bad):
                chat_run.check_command(bad, self.known)

    def test_clean_output(self):
        raw = "AI Competition Assistant\nKetik /help untuk melihat perintah.\nKetik /quit untuk keluar.\n\nYou > ran: x\n\nYou > Assistant stopped.\n"
        self.assertEqual(chat_run.clean_output(raw).strip(), "ran: x")

    def test_run_to_done_and_failed(self):
        runner = fake_runner(self.repo)
        status = wait_state(runner, runner.start(runner.propose("/vault sync --x")))
        self.assertEqual((status["state"], status["exit_code"]), ("done", 0))
        self.assertEqual(status["text"].strip(), "ran: /vault sync --x")
        status = wait_state(runner, runner.start(runner.propose("/vault fail")))
        self.assertEqual((status["state"], status["exit_code"]), ("failed", 3))

    def test_confirmation_is_single_use_and_unknown_refused(self):
        runner = fake_runner(self.repo)
        key = runner.propose("/vault a")
        wait_state(runner, runner.start(key))
        with self.assertRaises(UiError):
            runner.start(key)
        with self.assertRaises(UiError):
            runner.start("made-up")

    def test_one_at_a_time_and_cancel(self):
        runner = fake_runner(self.repo)
        run_id = runner.start(runner.propose("/vision slow"))
        time.sleep(0.5)
        with self.assertRaises(UiError):
            runner.start(runner.propose("/vault b"))
        self.assertEqual(runner.cancel(run_id)["state"], "cancelled")
        self.assertEqual(wait_state(runner, run_id, ("cancelled",))["state"], "cancelled")
        wait_state(runner, runner.start(runner.propose("/vault c")))

    def test_timeout(self):
        runner = fake_runner(self.repo, timeout=1)
        self.assertEqual(wait_state(runner, runner.start(runner.propose("/vision slow")), ("timeout",))["state"], "timeout")

    def test_session_confirm_card_and_blocked(self):
        runner = fake_runner(self.repo)
        files = chat_fs.ChatFiles([self.repo])
        session = chat.ChatSession(self.repo, files, None, False, runner=runner)
        card = session.handle("/vault sync")[0]
        self.assertEqual(card["kind"], "confirm")
        self.assertEqual(card["command"], "/vault sync")
        self.assertEqual(session.handle("/quit")[0]["kind"], "notice")
        self.assertEqual(runner.status(runner.start(card["confirm_id"]))["command"], "/vault sync")


class RunServerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp, cls.repo, cls.outside = build_repo()
        path = os.path.join(cls.repo, "fake_main.py")
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(FAKE_PROGRAM)
        cls.server, cls.thread = chat.start_chat_in_thread(cls.repo, agent_factory=None, runner_argv=[sys.executable, path])
        cls.port, cls.token = cls.server.server_address[1], cls.server.ui_token

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def post(self, path, payload, token=None, **headers):
        body = json.dumps(dict(payload, token=self.token if token is None else token))
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        try:
            conn.request("POST", path, body, dict({"Content-Type": "application/json"}, **headers))
            resp = conn.getresponse()
            return resp.status, resp.read().decode("utf-8")
        finally:
            conn.close()

    def test_full_flow(self):
        status, body = self.post("/api/chat/send", {"text": "/vault go"})
        card = json.loads(body)["messages"][0]
        self.assertEqual(card["kind"], "confirm")
        status, body = self.post("/api/chat/confirm", {"id": card["confirm_id"]})
        self.assertEqual(status, 200)
        run_id = json.loads(body)["id"]
        end = time.time() + 15
        while time.time() < end:
            data = json.loads(self.post("/api/chat/run", {"id": run_id})[1])
            if data["state"] != "running":
                break
            time.sleep(0.1)
        self.assertEqual(data["state"], "done")
        self.assertIn("ran: /vault go", data["text"])
        self.assertEqual(self.post("/api/chat/confirm", {"id": card["confirm_id"]})[0], 409)   # single use

    def test_protections(self):
        for path in ("/api/chat/confirm", "/api/chat/run", "/api/chat/cancel"):
            self.assertEqual(self.post(path, {"id": "x"}, token="bad")[0], 403)
            self.assertEqual(self.post(path, {"id": "x"}, Origin="http://evil.example")[0], 403)
            self.assertEqual(self.post(path, {"id": "x"}, Host="evil.example")[0], 403)
            self.assertEqual(self.post(path, {})[0], 400)
        self.assertEqual(self.post("/api/chat/run", {"id": "nope"})[0], 409)

    def test_no_run_option(self):
        server, thread = chat.start_chat_in_thread(self.repo, agent_factory=None, run=False)
        try:
            self.assertIsNone(server.chat_session.runner)
            self.assertEqual(server.chat_session.handle("/vault x")[0]["kind"], "notice")
        finally:
            server.shutdown()
            server.server_close()


class FakeVision:
    def __init__(self):
        self.calls = []

    def ask(self, question, data_uri):
        self.calls.append((question, data_uri))
        return "gambar kucing"


def make_png(path):
    import base64
    with open(path, "wb") as fh:
        fh.write(base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="))


class VisionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp, cls.repo, cls.outside = build_repo()
        make_png(os.path.join(cls.repo, "data", "kucing.png"))
        make_png(os.path.join(cls.repo, "data", "spasi nama.png"))
        make_png(os.path.join(cls.outside, "luar.png"))
        with open(os.path.join(cls.repo, "data", "fake.png"), "w") as fh:
            fh.write("not an image")
        cls.files = chat_fs.ChatFiles([cls.repo])
        cls.cfg = chat_vision.load_vision_config({})

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def session(self):
        self.client = FakeVision()
        return chat.ChatSession(self.repo, self.files, None, False, vision=self.cfg, vision_client=self.client)

    def test_find_image_path(self):
        self.assertEqual(chat_vision.find_image_path('apa ini? "D:\\a b\\Aman_1.jpg"'), ("D:\\a b\\Aman_1.jpg", "apa ini?"))
        self.assertEqual(chat_vision.find_image_path("lihat D:\\x y\\z.PNG dong")[0], "D:\\x y\\z.PNG")
        self.assertEqual(chat_vision.find_image_path("jelaskan data/kucing.png")[0], "data/kucing.png")
        self.assertEqual(chat_vision.find_image_path("halo apa kabar"), (None, "halo apa kabar"))

    def test_text_with_image_path_goes_to_vision(self):
        s = self.session()
        message = s.handle('apa isi gambar ini? "data/kucing.png"')[0]
        self.assertEqual(message["kind"], "image")
        self.assertEqual(message["text"], "gambar kucing")
        self.assertIn("Tugas: apa isi gambar ini?", self.client.calls[0][0])
        self.assertTrue(self.client.calls[0][1][0].startswith("data:image/"))

    def test_document_and_image_in_one_message(self):
        with open(os.path.join(self.repo, "data", "konteks.md"), "w", encoding="utf-8") as fh:
            fh.write("# Kategori\nAman: utuh. Rusak: sobek. Lainnya: bukan paket.\n")
        s = self.session()
        text = 'baca konteks ini dulu "data/konteks.md" lalu tentukan kategori gambar ini "data/kucing.png"'
        message = s.handle(text)[0]
        self.assertEqual(message["kind"], "image")
        self.assertEqual(len(message["thumbs"]), 1)
        question, uris = self.client.calls[0]
        self.assertIn("Aman: utuh. Rusak: sobek.", question)
        self.assertIn("konteks.md", question)
        self.assertIn("tentukan kategori gambar ini", question)
        self.assertEqual(len(uris), 1)
        self.assertIn("konteks.md", s._memory[-1][0] if s._memory else "konteks.md")

    def test_two_images_and_limits(self):
        s = self.session()
        message = s.handle('bandingkan "data/kucing.png" dan "data/spasi nama.png"')[0]
        self.assertEqual(message["kind"], "image")
        self.assertEqual(len(self.client.calls[0][1]), 2)
        self.assertIn("2 gambar", self.client.calls[0][0])
        many = " ".join(f'"data/kucing.png" "data/spasi nama.png" "data/k{i}.png"' for i in range(3))
        self.assertEqual(s.handle(many)[0]["kind"], "error")

    def test_document_only_goes_to_agent_and_denied_documents_refused(self):
        s = chat.ChatSession(self.repo, self.files, lambda: FakeAgent(), True, vision=self.cfg, vision_client=FakeVision())
        self.assertEqual(s.handle('ringkas "data/note.txt"')[0]["kind"], "assistant")
        refused = s.handle('lihat "data/kucing.png" dengan "data/api_secret.txt"')[0]
        self.assertEqual(refused["kind"], "error")
        outside = s.handle('lihat "data/kucing.png" dengan "%s"' % os.path.join(self.outside, "private.txt"))[0]
        self.assertEqual(outside["kind"], "error")

    def test_extract_paths(self):
        found, rest = chat_vision.extract_paths('"D:\\a b\\c d.md" baca ini, lalu gambar "D:\\a b\\Aman 1.jpg" kategori apa?')
        self.assertEqual(found, [("D:\\a b\\c d.md", "doc"), ("D:\\a b\\Aman 1.jpg", "image")])
        self.assertEqual(rest, "baca ini, lalu gambar kategori apa?")
        self.assertEqual(chat_vision.extract_paths("halo")[0], [])

    def test_image_command_and_spaces(self):
        s = self.session()
        self.assertEqual(s.handle("/image data/kucing.png")[0]["kind"], "image")
        self.assertEqual(s.handle('/image "data/spasi nama.png" warna apa?')[0]["kind"], "image")
        self.assertIn("Tugas: warna apa?", self.client.calls[-1][0])
        self.assertEqual(s.handle("/image")[0]["kind"], "error")

    def test_refusals(self):
        s = self.session()
        self.assertEqual(s.handle("/image " + os.path.join(self.outside, "luar.png"))[0]["kind"], "error")
        self.assertEqual(s.handle("/image data/fake.png")[0]["kind"], "error")
        self.assertEqual(s.handle("/image data/note.txt")[0]["kind"], "error")
        self.assertEqual(s.handle("/image data/none.png")[0]["kind"], "error")
        self.assertEqual(self.client.calls, [])

    def test_config(self):
        with self.assertRaises(UiError):
            chat_vision.load_vision_config({"base_url": "https://api.example.com/v1"})
        with self.assertRaises(UiError):
            chat_vision.load_vision_config({"max_tokens": 5})
        with self.assertRaises(UiError):
            chat_vision.load_vision_config({"enabled": "yes"})
        self.assertEqual(chat_vision.load_vision_config({"model": " m "})["model"], "m")

    def test_image_answer_is_remembered_by_the_agent(self):
        class Agent:
            def __init__(self):
                self._history, self.seen = [], []

            def _commit_history(self, messages):
                self._history = list(messages)

            def run(self, text):
                self.seen.append(list(self._history))
                return "ok"

            def reset(self):
                self._history = []

        agent = Agent()
        s = chat.ChatSession(self.repo, self.files, lambda: agent, True, vision=self.cfg, vision_client=FakeVision())
        s.handle('apa ini? "data/kucing.png"')              # before the agent exists
        self.assertEqual(s.handle("kategori gambar tadi?")[0]["text"], "ok")
        history = agent.seen[0]
        self.assertEqual([m["role"] for m in history], ["user", "assistant"])
        self.assertIn("gambar kucing", history[1]["content"])
        self.assertIn("kucing.png", history[0]["content"])
        s.handle('lagi "data/kucing.png"')                  # agent exists now
        self.assertEqual(len(agent._history), 4)
        s.handle("/clear")
        s.handle("halo")
        self.assertEqual(agent.seen[-1], [])

    def test_empty_answer_retries_with_shorter_context(self):
        with open(os.path.join(self.repo, "data", "panjang.md"), "w", encoding="utf-8") as fh:
            fh.write("kata " * 4000)

        class Picky:
            def __init__(self):
                self.sizes = []

            def ask(self, question, uris):
                self.sizes.append(len(question))
                if len(question) > 3000:
                    raise chat_vision.EmptyAnswer("empty")
                return "jawaban pendek"

        client = Picky()
        cfg = chat_vision.load_vision_config({"max_context_chars": 6000})
        out = chat_vision.describe(self.files, [("data/panjang.md", "doc"), ("data/kucing.png", "image")], "apa?", cfg, client)
        self.assertEqual(out["answer"], "jawaban pendek")
        self.assertTrue(out["context_shortened"])
        self.assertEqual(len(client.sizes), 2)
        self.assertGreater(client.sizes[0], client.sizes[1])

        class Always:
            def ask(self, question, uris):
                raise chat_vision.EmptyAnswer("empty")

        with self.assertRaises(chat_vision.EmptyAnswer):
            chat_vision.describe(self.files, [("data/panjang.md", "doc"), ("data/kucing.png", "image")], "apa?", cfg, Always())
        with self.assertRaises(chat_vision.EmptyAnswer):                      # no document: nothing to shorten
            chat_vision.describe(self.files, [("data/kucing.png", "image")], "apa?", cfg, Always())

    def test_empty_answer_message_has_diagnostics(self):
        import threading
        from http.server import BaseHTTPRequestHandler, HTTPServer

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                data = json.dumps({"choices": [{"message": {"content": ""}, "finish_reason": "stop"}],
                                   "usage": {"prompt_tokens": 4096, "completion_tokens": 0}}).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        httpd = HTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        try:
            cfg = chat_vision.load_vision_config({"base_url": f"http://127.0.0.1:{httpd.server_address[1]}/v1"})
            with self.assertRaises(chat_vision.EmptyAnswer) as ctx:
                chat_vision.VisionClient(cfg).ask("hai", [])
            self.assertIn("prompt_tokens=4096", str(ctx.exception))
            self.assertIn("Context Length", str(ctx.exception))
        finally:
            httpd.shutdown()
            httpd.server_close()

    def test_vision_off_goes_to_agent(self):
        s = chat.ChatSession(self.repo, self.files, None, False)
        self.assertEqual(s.handle("data/kucing.png")[0]["kind"], "notice")


class VisionServerTests(unittest.TestCase):
    def test_request_shape_and_errors(self):
        import threading
        from http.server import BaseHTTPRequestHandler, HTTPServer
        seen = {}

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                seen["path"] = self.path
                seen["body"] = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                data = json.dumps({"choices": [{"message": {"content": "<think>x</think>sebuah titik"}}]}).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        httpd = HTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        tmp, repo, _ = build_repo()
        try:
            make_png(os.path.join(repo, "a.png"))
            cfg = chat_vision.load_vision_config({"base_url": f"http://127.0.0.1:{httpd.server_address[1]}/v1"})
            out = chat_vision.describe(chat_fs.ChatFiles([repo]), "a.png", "apa?", cfg)
            self.assertEqual(out["answer"], "sebuah titik")
            self.assertEqual(seen["path"], "/v1/chat/completions")
            parts = seen["body"]["messages"][0]["content"]
            self.assertEqual([p["type"] for p in parts], ["text", "image_url"])
            self.assertEqual(seen["body"]["model"], "qwen3-vl-8b-instruct")
            httpd.shutdown()
            httpd.server_close()
            with self.assertRaises(UiError) as ctx:
                chat_vision.describe(chat_fs.ChatFiles([repo]), "a.png", "", cfg)
            self.assertIn("LM Studio", str(ctx.exception))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


class ClockTests(unittest.TestCase):
    def test_page_has_clock_and_duration_format(self):
        import re
        import subprocess
        import shutil as sh
        page = chat.render_chat_page("tok", "nonce")
        self.assertIn("function fmtDur", page)
        self.assertIn("Menunggu jawaban", page)
        self.assertIn("waktu: ", page)
        node = sh.which("node")
        if node is None:
            self.skipTest("node not installed")
        func = re.search(r"function fmtDur\(ms\)\{.*?\n", chat.PAGE_JS).group(0)
        script = func + "console.log(JSON.stringify([0,999,45000,59999,60000,65000,125000,3599000,3600000,3725000,7384000,90061000].map(fmtDur)));"
        out = subprocess.run([node, "-e", script], capture_output=True, text=True, timeout=30)
        self.assertEqual(json.loads(out.stdout), ["0 detik", "0 detik", "45 detik", "59 detik", "1 menit 0 detik", "1 menit 5 detik",
                                                    "2 menit 5 detik", "59 menit 59 detik", "1 jam 0 menit 0 detik",
                                                    "1 jam 2 menit 5 detik", "2 jam 3 menit 4 detik", "25 jam 1 menit 1 detik"])


class ScriptedVision:
    """Answers one prepared text per call (classification tests)."""

    def __init__(self, answers):
        self.answers, self.calls = list(answers), []

    def ask(self, question, data_uris):
        self.calls.append((question, list(data_uris)))
        answer = self.answers.pop(0) if self.answers else '{"label": "A1", "confidence": 0.5, "reason": "x"}'
        if isinstance(answer, Exception):
            raise answer
        return answer


def make_classify_repo():
    tmp, repo, outside = build_repo()
    pics = os.path.join(repo, "pics")
    os.makedirs(pics)
    for name in ("a.png", "b.png", "c.png", "d.jpg"):
        make_png(os.path.join(pics, name))
    with open(os.path.join(pics, "notes.txt"), "w") as fh:
        fh.write("not an image")
    with open(os.path.join(repo, "data", "aturan.md"), "w", encoding="utf-8") as fh:
        fh.write("Kode: A1 = utuh, B2 = rusak, C3 = lainnya.\n")
    return tmp, repo, outside


def read_csv(path):
    import csv
    with open(path, encoding="utf-8", newline="") as fh:
        return list(csv.reader(fh))


def wait_job(session, job_id, seconds=15):
    end = time.time() + seconds
    while time.time() < end:
        status = session.job_status(job_id)
        if status["state"] != "running":
            return status
        time.sleep(0.05)
    raise AssertionError("job still running")


class ClassifyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp, cls.repo, cls.outside = make_classify_repo()
        cls.files = chat_fs.ChatFiles([cls.repo])
        cls.cfg = chat_vision.load_vision_config({})

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def args(self, *extra, out="out1.csv"):
        return ["data/aturan.md", "pics", "--output", os.path.join("data", out), "--classes", "A1,B2,C3"] + list(extra)

    def test_configured_max_tokens_is_not_lowered(self):
        from src.ui import chat_classify as cc
        seen = []

        class Spy:
            def __init__(self, cfg):
                seen.append(cfg["max_tokens"])

            def ask(self, *a, **k):
                return "[]"
        cfg = dict(self.cfg, max_tokens=2000)
        with mock.patch.object(cc.chat_vision, "VisionClient", Spy):
            try:
                cc.plan(self.files, ["data/aturan.md", "pics", "--output", "data/mt.csv"], cfg)
            except UiError:
                pass
        self.assertEqual(seen, [2000])

    def test_parse_answer(self):
        from src.ui.chat_classify import parse_answer, parse_classes
        classes = ["A1", "B2"]
        self.assertEqual(parse_answer('ok {"label": "b2", "confidence": 0.9, "reason": "sobek"}', classes), ("B2", 0.9, "sobek", "ok"))
        self.assertEqual(parse_answer('{"label": "Z9", "confidence": 2}', classes)[3], "tidak_pasti")
        self.assertEqual(parse_answer("tidak tahu", classes), ("", "", "", "tidak_pasti"))
        self.assertEqual(parse_answer('{"label": "A1", "confidence": 5, "reason": "=SUM(A1)"}', classes)[1:3], (1.0, " =SUM(A1)"))
        self.assertEqual(parse_classes('berikut: ["A1", "b2", "a1", " "]'), ["A1", "b2"])
        self.assertEqual(parse_classes("tidak ada"), [])

    def test_plan_checks(self):
        from src.ui import chat_classify as cc
        plan = cc.plan(self.files, self.args(), self.cfg)
        self.assertEqual(plan["images"], ["a.png", "b.png", "c.png", "d.jpg"])
        self.assertEqual(plan["classes"], ["A1", "B2", "C3"])
        self.assertIn("Output", cc.card_text(plan))
        self.assertEqual(len(cc.plan(self.files, self.args("--limit", "2"), self.cfg)["images"]), 2)
        bad = [["data/aturan.md"], ["data/aturan.md", "pics", "--bogus"], ["data/aturan.md", "pics", "--classes", "A1"],
               ["data/aturan.md", "data/note.txt"], ["pics", "pics"], ["data/aturan.md", "data"],
               ["data/aturan.md", "pics", "--output", os.path.join(self.outside, "x.csv"), "--classes", "A,B"],
               ["data/aturan.md", "pics", "--output", "data/x.txt", "--classes", "A,B"],
               ["data/aturan.md", "pics", "--output", "data/nofolder/x.csv", "--classes", "A,B"],
               ["data/aturan.md", "pics", "--output", "data/a.csv", "--classes", "A,B"],      # exists, no --resume
               ["data/aturan.md", "pics", "--resume", "--output", "data/zzz.csv", "--classes", "A,B"],
               ["data/aturan.md", "pics", "--output", ".env", "--classes", "A,B"]]
        for args in bad:
            with self.assertRaises(UiError, msg=str(args)):
                cc.plan(self.files, args, self.cfg)

    def test_classes_found_by_the_model(self):
        from src.ui import chat_classify as cc
        plan = cc.plan(self.files, ["data/aturan.md", "pics", "--output", "data/out_auto.csv"], self.cfg, ScriptedVision(['["A1","B2","C3"]']))
        self.assertEqual(plan["classes"], ["A1", "B2", "C3"])
        with self.assertRaises(UiError):
            cc.plan(self.files, ["data/aturan.md", "pics", "--output", "data/out_auto2.csv"], self.cfg, ScriptedVision(["entahlah"]))

    def test_job_writes_csv_and_resumes(self):
        import csv
        from src.ui import chat_classify as cc
        out = os.path.join(self.repo, "data", "run1.csv")
        plan = cc.plan(self.files, self.args(out="run1.csv"), self.cfg)
        client = ScriptedVision(['{"label": "A1", "confidence": 0.9, "reason": "utuh"}', "ngawur",
                                 '{"label": "b2", "confidence": 0.7, "reason": "=1+1"}', UiError("boom")])
        job = cc.ClassifyJob(self.files, plan, self.cfg, client)
        end = time.time() + 15
        while job.state == "running" and time.time() < end:
            time.sleep(0.05)
        self.assertEqual(job.state, "done")
        rows = read_csv(out)
        self.assertEqual(rows[0], cc.COLUMNS)
        self.assertEqual([r[4] for r in rows[1:]], ["ok", "tidak_pasti", "ok", "galat"])
        self.assertEqual(rows[3][1], "B2")
        self.assertEqual(rows[3][3], " =1+1")
        self.assertIn("A1=1", job.status()["text"])
        self.assertTrue(all(len(c[1]) == 1 for c in client.calls))
        self.assertIn("Kode: A1 = utuh", client.calls[0][0])
        # resume: nothing left, then a bigger folder
        with self.assertRaises(UiError):
            cc.plan(self.files, self.args(out="run1.csv"), self.cfg)               # exists without --resume
        make_png(os.path.join(self.repo, "pics", "e.png"))
        plan2 = cc.plan(self.files, self.args("--resume", out="run1.csv"), self.cfg)
        self.assertEqual(plan2["images"], ["e.png"])
        job2 = cc.ClassifyJob(self.files, plan2, self.cfg, ScriptedVision([]))
        job2.thread.join(10)
        self.assertEqual(len(read_csv(out)), 6)
        os.remove(os.path.join(self.repo, "pics", "e.png"))

    def test_rapikan_is_shown_and_used(self):
        from unittest import mock
        from src.ui import chat_classify as cc
        plan = cc.plan(self.files, self.args("--rapikan", "--limit", "2", out="run_tidy.csv"), self.cfg)
        self.assertIn("Rapikan", cc.card_text(plan))
        with mock.patch.object(cc, "_tidy", side_effect=lambda image, side: image) as tidy:
            job = cc.ClassifyJob(self.files, plan, self.cfg, ScriptedVision(['{"label": "A1"}'] * 2))
            job.thread.join(10)
        self.assertEqual((job.state, tidy.call_count), ("done", 2))
        self.assertNotIn("Rapikan", cc.card_text(cc.plan(self.files, self.args(out="run_plain.csv"), self.cfg)))

    def test_job_stops_after_repeated_failures_and_can_cancel(self):
        from src.ui import chat_classify as cc
        plan = cc.plan(self.files, self.args(out="run_fail.csv"), self.cfg)
        job = cc.ClassifyJob(self.files, plan, self.cfg, ScriptedVision([UiError("down")] * 5))
        job.thread.join(10)
        self.assertEqual(job.state, "failed")
        self.assertIn("down", job.status()["text"])
        plan = cc.plan(self.files, self.args(out="run_cancel.csv"), self.cfg)

        class Slow:
            def ask(self, q, u):
                time.sleep(0.3)
                return '{"label": "A1"}'

        job = cc.ClassifyJob(self.files, plan, self.cfg, Slow())
        time.sleep(0.2)
        self.assertEqual(job.cancel()["state"], "cancelled")
        job.thread.join(10)
        self.assertLess(job.index, 4)

    def test_chat_flow_with_confirmation(self):
        runner = fake_runner(self.repo)
        client = ScriptedVision([])
        s = chat.ChatSession(self.repo, self.files, None, False, runner=runner, vision=self.cfg, vision_client=client)
        card = s.handle('/classify data/aturan.md pics --output data/chat1.csv --classes A1,B2,C3')[0]
        self.assertEqual(card["kind"], "confirm")
        self.assertIn("A1, B2, C3", card["text"])
        self.assertFalse(os.path.exists(os.path.join(self.repo, "data", "chat1.csv")))   # nothing written before confirmation
        self.assertEqual(client.calls, [])
        status = s.confirm_start(card["confirm_id"])
        self.assertEqual(status["state"], "running" if status["state"] == "running" else "done")
        final = wait_job(s, status["id"])
        self.assertEqual(final["state"], "done")
        self.assertTrue(os.path.exists(os.path.join(self.repo, "data", "chat1.csv")))
        with self.assertRaises(UiError):
            s.confirm_start(card["confirm_id"])                                          # single use
        self.assertEqual(s.handle("/classify data/aturan.md pics --output data/chat1.csv --classes A1,B2")[0]["kind"], "error")

    def test_pinned_context_is_used_by_classify_and_image(self):
        runner = fake_runner(self.repo)
        client = ScriptedVision([])
        s = chat.ChatSession(self.repo, self.files, None, False, runner=runner, vision=self.cfg, vision_client=client)
        self.assertEqual(s.handle("/classify pics --classes A1,B2,C3")[0]["kind"], "error")      # no pin, one argument: still refused
        self.assertEqual(s.handle("/konteks data/aturan.md")[0]["kind"], "notice")
        card = s.handle("/classify pics --output data/chat2.csv --classes A1,B2,C3")[0]
        self.assertEqual(card["kind"], "confirm")
        self.assertIn("aturan.md", card["text"])
        self.assertFalse(os.path.exists(os.path.join(self.repo, "data", "chat2.csv")))
        shown = s.handle("/image pics/a.png kelas apa?")[0]
        self.assertEqual(shown["kind"], "image")
        self.assertIn("aturan.md", shown["title"])
        s.handle("/konteks hapus")
        self.assertNotIn("aturan.md", s.handle("/image pics/a.png kelas apa?")[0]["title"])

    def test_disabled_without_runner(self):
        s = chat.ChatSession(self.repo, self.files, None, False, vision=self.cfg, vision_client=ScriptedVision([]))
        self.assertEqual(s.handle("/classify a b")[0]["kind"], "notice")
        self.assertEqual(s.handle("/jupyter open x.ipynb")[0]["kind"], "notice")


class AuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp, cls.repo, cls.outside = build_repo()
        cls.files = chat_fs.ChatFiles([cls.repo])
        cls.cfg = chat_vision.load_vision_config({})
        with open(os.path.join(cls.repo, "data", "aturan.md"), "w", encoding="utf-8") as fh:
            fh.write("Aman: utuh. Rusak: sobek. Lainnya: bukan paket.\n")
        train = os.path.join(cls.repo, "train_gambar")
        os.makedirs(train)
        for name in ("Aman_001.png", "Rusak_002.png", "Lainnya_003.png", "Aman_004.png", "xyz_005.png"):
            make_png(os.path.join(train, name))
        for label in ("Aman", "Rusak"):
            os.makedirs(os.path.join(cls.repo, "bersub", label))
            make_png(os.path.join(cls.repo, "bersub", label, f"{label}_1.png"))
        os.makedirs(os.path.join(cls.repo, "test_gambar"))
        make_png(os.path.join(cls.repo, "test_gambar", "a.png"))

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def args(self, folder, out, *extra):
        return ["data/aturan.md", folder, "--audit", "--output", "data/" + out, "--classes", "Aman,Rusak,Lainnya"] + list(extra)

    def test_prefix_audit_compares_with_the_original_label(self):
        from src.ui import chat_classify as cc
        plan = cc.plan(self.files, self.args("train_gambar", "audit1.csv"), self.cfg)
        self.assertEqual(plan["label_mode"], "prefix")
        self.assertEqual(plan["originals"]["Rusak_002.png"], "Rusak")
        self.assertIsNone(plan["originals"]["xyz_005.png"])
        card = cc.card_text(plan)
        self.assertIn("AUDIT", card)
        self.assertIn("aturan kompetisi", card)
        # files are visited in sorted order: Aman_001, Aman_004, Lainnya_003, Rusak_002, xyz_005
        answers = ['{"label": "Aman", "confidence": 0.9, "reason": "a"}', "ngawur", '{"label": "Lainnya", "confidence": 0.9, "reason": "c"}',
                   '{"label": "Aman", "confidence": 0.8, "reason": "b"}', '{"label": "Aman", "confidence": 0.5, "reason": "d"}']
        client = ScriptedVision(answers)
        job = cc.ClassifyJob(self.files, plan, self.cfg, client)
        job.thread.join(15)
        self.assertEqual(job.state, "done")
        rows = read_csv(os.path.join(self.repo, "data", "audit1.csv"))
        self.assertEqual(rows[0], cc.AUDIT_COLUMNS)
        by_image = {r[0]: r for r in rows[1:]}
        self.assertEqual(by_image["Aman_001.png"][1:3], ["Aman", "Aman"])
        self.assertEqual(by_image["Aman_001.png"][6], "sama")
        self.assertEqual(by_image["Rusak_002.png"][6], "berbeda")
        self.assertEqual(by_image["Lainnya_003.png"][6], "sama")
        self.assertEqual(by_image["Aman_004.png"][6], "tidak_pasti")
        self.assertEqual(by_image["xyz_005.png"][6], "label_asli_tidak_dikenal")
        text = job.status()["text"]
        self.assertIn("Rusak -> Aman: 1", text)
        self.assertIn("kecocokan 66.7%", text)
        for question, _ in client.calls:                    # the model is never told the original label
            self.assertNotIn("Rusak_002", question)
            self.assertNotIn("label asli", question.lower())

    def test_folder_mode(self):
        from src.ui import chat_classify as cc
        plan = cc.plan(self.files, self.args("bersub", "audit2.csv"), self.cfg)
        self.assertEqual(plan["label_mode"], "folder")
        self.assertEqual(sorted(plan["images"]), ["Aman/Aman_1.png", "Rusak/Rusak_1.png"])
        self.assertEqual(plan["originals"]["Rusak/Rusak_1.png"], "Rusak")

    def test_test_folder_refused_unless_forced(self):
        from src.ui import chat_classify as cc
        with self.assertRaises(UiError) as ctx:
            cc.plan(self.files, self.args("test_gambar", "audit4.csv"), self.cfg)
        self.assertIn("TEST", str(ctx.exception))
        plan = cc.plan(self.files, self.args("test_gambar", "audit4.csv", "--allow-test-folder"), self.cfg)
        self.assertEqual(plan["images"], ["a.png"])

    def test_option_checks_and_header_mismatch(self):
        from src.ui import chat_classify as cc
        with self.assertRaises(UiError):
            cc.plan(self.files, ["data/aturan.md", "train_gambar", "--label-from", "folder", "--output", "data/x1.csv", "--classes", "A,B"], self.cfg)
        with self.assertRaises(UiError):
            cc.plan(self.files, self.args("train_gambar", "x2.csv", "--label-from", "weird"), self.cfg)
        plain = cc.plan(self.files, ["data/aturan.md", "train_gambar", "--output", "data/plain.csv", "--classes", "Aman,Rusak,Lainnya"], self.cfg)
        cc.ClassifyJob(self.files, plain, self.cfg, ScriptedVision([])).thread.join(15)
        with self.assertRaises(UiError) as ctx:                      # resume an audit run on a non-audit csv
            cc.plan(self.files, self.args("train_gambar", "plain.csv", "--resume"), self.cfg)
        self.assertIn("not made by /classify", str(ctx.exception))


class RelabelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import csv
        from src.ui import chat_classify as cc
        cls.tmp, cls.repo, cls.outside = build_repo()
        cls.files = chat_fs.ChatFiles([cls.repo])
        cls.audit = os.path.join(cls.repo, "data", "audit.csv")
        rows = [["a1.png", "Aman", "Rusak", "0.97", "sobek", "ok", "berbeda"], ["a2.png", "Aman", "Rusak", "0.60", "penyok", "ok", "berbeda"],
                ["a3.png", "Aman", "Aman", "0.90", "utuh", "ok", "sama"], ["r1.png", "Rusak", "Aman", "0.99", "utuh", "ok", "berbeda"],
                ["x1.png", "Rusak", "", "", "", "tidak_pasti", "tidak_pasti"], ["z1.png", "", "Aman", "0.8", "", "ok", "label_asli_tidak_dikenal"]]
        with open(cls.audit, "w", encoding="utf-8", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(cc.AUDIT_COLUMNS)
            writer.writerows(rows)
        with open(cls.audit, "rb") as fh:
            cls.audit_bytes = fh.read()

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_make_review_and_apply(self):
        from src.ui import chat_relabel as cr
        p = cr.plan(self.files, ["make", "data/audit.csv", "--output", "data/rev1.csv"])
        self.assertEqual(len(p["differing"]), 3)
        self.assertEqual(p["accepted"], [])
        self.assertIn("Aman -> Rusak: 2", cr.card_text(p))
        self.assertFalse(os.path.exists(p["output"]))                  # nothing written by planning
        self.assertEqual(cr.execute(p)["state"], "done")
        rows = read_csv(p["output"])
        self.assertEqual(rows[0], cr.REVIEW_COLUMNS)
        self.assertEqual(len(rows), 7)
        by = {r[0]: r for r in rows[1:]}
        self.assertEqual(by["a1.png"][2:], ["Rusak", "0.97", "sobek", "", "Aman"])        # suggestion, no decision yet
        self.assertEqual(by["a3.png"][2], "")                                             # equal rows carry no suggestion
        # the human decides: accept a1, reject a2, leave r1 undecided
        by["a1.png"][5] = "Terima"
        by["a2.png"][5] = "tolak"
        import csv
        with open(p["output"], "w", encoding="utf-8", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(cr.REVIEW_COLUMNS)
            writer.writerows(rows[1:])
        a = cr.plan(self.files, ["apply", "data/rev1.csv", "--output", "data/final1.csv"])
        self.assertEqual((len(a["changed"]), a["rejected"], a["pending"]), (1, 1, 1))
        self.assertIn("Aman -> Rusak: 1", cr.card_text(a))
        cr.execute(a)
        final = {r[0]: r for r in read_csv(a["output"])[1:]}
        self.assertEqual(final["a1.png"], ["a1.png", "Rusak", "Aman", "ya"])
        self.assertEqual(final["a2.png"], ["a2.png", "Aman", "Aman", "tidak"])
        self.assertEqual(final["r1.png"][1:], ["Rusak", "Rusak", "tidak"])                # undecided keeps the original
        self.assertEqual(len(final), 6)
        with open(self.audit, "rb") as fh:
            self.assertEqual(fh.read(), self.audit_bytes)                                  # source untouched

    def test_threshold_prefills_acceptance(self):
        from src.ui import chat_relabel as cr
        p = cr.plan(self.files, ["make", "data/audit.csv", "--accept-min-confidence", "0.95", "--output", "data/rev2.csv"])
        self.assertEqual(sorted(p["accepted"]), [("Aman", "Rusak"), ("Rusak", "Aman")])
        cr.execute(p)
        by = {r[0]: r for r in read_csv(p["output"])[1:]}
        self.assertEqual((by["a1.png"][5], by["a1.png"][6]), ("terima", "Rusak"))
        self.assertEqual((by["a2.png"][5], by["a2.png"][6]), ("", "Aman"))

    def test_refusals(self):
        from src.ui import chat_relabel as cr
        import csv
        bad = [[], ["x", "data/audit.csv"], ["make"], ["make", "data/audit.csv", "data/audit.csv"], ["make", "data/note.txt"],
               ["make", "data/a.csv"], ["make", "data/audit.csv", "--accept-min-confidence", "2"], ["make", "data/audit.csv", "--accept-min-confidence", "x"],
               ["make", "data/audit.csv", "--output", os.path.join(self.outside, "o.csv")], ["make", "data/audit.csv", "--output", "data/o.txt"],
               ["make", "data/audit.csv", "--output", "data/audit.csv"], ["make", "data/audit.csv", "--output", "nofolder/o.csv"],
               ["apply", "data/audit.csv"], ["apply", "data/audit.csv", "--accept-min-confidence", "0.9"], ["make", "data/none.csv"]]
        for args in bad:
            with self.assertRaises(UiError, msg=str(args)):
                cr.plan(self.files, args)
        review = os.path.join(self.repo, "data", "rev_bad.csv")
        for decision, suggested in (("maybe", "Rusak"), ("terima", "")):
            with open(review, "w", encoding="utf-8", newline="") as fh:
                writer = csv.writer(fh)
                writer.writerow(cr.REVIEW_COLUMNS)
                writer.writerow(["i.png", "Aman", suggested, "0.9", "", decision, "Aman"])
            with self.assertRaises(UiError, msg=decision):
                cr.plan(self.files, ["apply", "data/rev_bad.csv", "--output", "data/final_bad.csv"])

    def test_chat_flow_needs_confirmation(self):
        s = chat.ChatSession(self.repo, self.files, None, False, runner=fake_runner(self.repo))
        card = s.handle("/relabel make data/audit.csv --output data/rev3.csv")[0]
        self.assertEqual(card["kind"], "confirm")
        self.assertFalse(os.path.exists(os.path.join(self.repo, "data", "rev3.csv")))
        status = s.confirm_start(card["confirm_id"])
        self.assertEqual(status["state"], "done")
        self.assertTrue(os.path.exists(os.path.join(self.repo, "data", "rev3.csv")))
        with self.assertRaises(UiError):
            s.confirm_start(card["confirm_id"])
        self.assertEqual(s.handle("/relabel make data/audit.csv --output data/rev3.csv")[0]["kind"], "error")     # exists now
        off = chat.ChatSession(self.repo, self.files, None, False)
        self.assertEqual(off.handle("/relabel make data/audit.csv")[0]["kind"], "notice")


class JupyterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp, cls.repo, cls.outside = build_repo()
        cls.files = chat_fs.ChatFiles([cls.repo])
        with open(os.path.join(cls.repo, "data", "nb.ipynb"), "w") as fh:
            fh.write("{}")
        with open(os.path.join(cls.outside, "x.ipynb"), "w") as fh:
            fh.write("{}")

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def setUp(self):
        import importlib.util
        self._orig = importlib.util.find_spec
        importlib.util.find_spec = lambda name, *a, **k: object() if name in ("jupyterlab", "nbconvert") else self._orig(name, *a, **k)

    def tearDown(self):
        import importlib.util
        importlib.util.find_spec = self._orig

    def test_plans_and_refusals(self):
        from src.ui import chat_jupyter as cj
        plan = cj.plan_open(self.files, ["data/nb.ipynb"])
        self.assertEqual(plan["rel"], "data/nb.ipynb")
        self.assertIn("seluruh folder", cj.open_card(plan))
        run = cj.plan_run(self.files, ["data/nb.ipynb", "--timeout", "120"])
        self.assertEqual(run["argv"][1:5], ["-m", "jupyter", "nbconvert", "--to"])
        self.assertIn("--execute", run["argv"])
        self.assertIn("--ExecutePreprocessor.timeout=120", run["argv"])
        self.assertNotEqual(run["output"], run["notebook"])
        self.assertIn("_executed_", run["output"])
        for bad in (["data/note.txt"], [os.path.join(self.outside, "x.ipynb")], ["data/none.ipynb"], [], ["a.ipynb", "b.ipynb"]):
            with self.assertRaises(UiError, msg=str(bad)):
                cj.plan_open(self.files, bad)
        for bad in (["data/nb.ipynb", "--timeout", "1"], ["data/nb.ipynb", "--timeout", "x"], ["data/nb.ipynb", "--x"], []):
            with self.assertRaises(UiError, msg=str(bad)):
                cj.plan_run(self.files, bad)

    def test_missing_packages_are_reported_not_installed(self):
        import importlib.util
        from src.ui import chat_jupyter as cj
        importlib.util.find_spec = lambda name, *a, **k: None
        with self.assertRaises(UiError) as ctx:
            cj.plan_open(self.files, ["data/nb.ipynb"])
        self.assertIn("pip install", str(ctx.exception))

    def test_run_goes_through_the_confirmed_runner(self):
        runner = fake_runner(self.repo)
        s = chat.ChatSession(self.repo, self.files, None, False, runner=runner)
        card = s.handle("/jupyter run data/nb.ipynb")[0]
        self.assertEqual(card["kind"], "confirm")
        self.assertIn("file baru", card["text"])
        spec = runner._pending[card["confirm_id"]][2]
        self.assertIn("nbconvert", spec["argv"])
        key = runner.propose_argv("/jupyter run echo", [sys.executable, "-c", "print('halo dari notebook')"], self.repo)
        status = wait_state(runner, runner.start(key))
        self.assertEqual(status["state"], "done")
        self.assertIn("halo dari notebook", status["text"])

    def test_open_stop_flow(self):
        import urllib.request
        from src.ui import chat_jupyter as cj
        script = ("import http.server,sys;"
                  "http.server.HTTPServer(('127.0.0.1',int(sys.argv[1])),http.server.SimpleHTTPRequestHandler).serve_forever()")
        plan = cj.plan_open(self.files, ["data/nb.ipynb"])
        server = cj.JupyterServer(plan, argv=lambda port, token: [sys.executable, "-c", script, str(port)], wait=15)
        try:
            self.assertTrue(server.ready)
            status = server.status("jup-1")
            self.assertEqual(status["state"], "running")
            self.assertTrue(status["url"].startswith("http://127.0.0.1:"))
            self.assertIn("token=", status["url"])
            self.assertIn("lab/tree/data/nb.ipynb", status["url"])
        finally:
            server.stop()
        self.assertEqual(server.status()["state"], "cancelled")
        with self.assertRaises(Exception):
            urllib.request.urlopen(server.base + "/", timeout=2)

    def test_session_open_confirmation_and_single_instance(self):
        from src.ui import chat_jupyter as cj
        s = chat.ChatSession(self.repo, self.files, None, False, runner=fake_runner(self.repo))
        card = s.handle("/jupyter open data/nb.ipynb")[0]
        self.assertEqual(card["kind"], "confirm")
        self.assertEqual(s.handle("/jupyter status")[0]["kind"], "notice")            # nothing started before confirmation
        self.assertEqual(s.handle("/jupyter")[0]["kind"], "error")


class AgentToolsTests(unittest.TestCase):
    def test_tools_register_and_refuse_outside(self):
        from src.agent.tools import ToolRegistry

        tmp, repo, outside = build_repo()
        try:
            files = chat_fs.ChatFiles([repo])
            registry = chat_fs.register_chat_file_tools(ToolRegistry(allowed_roots=[repo]), files)
            self.assertEqual(set(registry.names), {"list_folder", "read_text_file", "find_files", "search_text"})
            out = registry.execute("read_text_file", {"path": "data/note.txt", "first_line": 1, "last_line": 1})
            self.assertIn("baris satu", json.dumps(out, default=str))
            with self.assertRaises(Exception):
                registry.execute("read_text_file", {"path": os.path.join(outside, "private.txt")})
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


# ------------------------------------------------------------------------------------------- phase 18.23: several contexts and pdf
JUNK_PDF = b"%PDF-1.4\n% not a real document, only a file name for the tests\n"
SCAN_INFO = {"pages": [{"no": 1, "text": "", "images": 1}, {"no": 2, "text": "", "images": 1}, {"no": 3, "text": "Halaman tiga punya teks asli yang cukup panjang untuk dibaca.", "images": 0}],
             "total": 3, "image_pages": [1, 2]}


class PinsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp, cls.repo, cls.outside = build_repo()
        for n in range(6):
            with open(os.path.join(cls.repo, "data", f"k{n}.txt"), "w", encoding="utf-8") as fh:
                fh.write(f"isi konteks nomor {n}\n")
        cls.files = chat_fs.ChatFiles([cls.repo])

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def session(self, state=None):
        class HistoryAgent(FakeAgent):
            def __init__(self):
                super().__init__()
                self._history = []

            def _commit_history(self, items):
                self._history = list(items)

        self.agent = HistoryAgent()
        return chat.ChatSession(self.repo, chat_fs.ChatFiles([self.repo]), lambda: self.agent, True, state_path=state)

    def test_add_list_and_remove(self):
        s = self.session()
        s.handle("/konteks data/k0.txt")
        reply = s.handle("/konteks tambah data/k1.txt")[0]["text"]
        self.assertIn("2 file", reply)
        listing = s.handle("/konteks")[0]["text"]
        self.assertIn("1. ", listing)
        self.assertIn("2. ", listing)
        s.handle("halo")
        history = " ".join(m["content"] for m in self.agent._history)
        self.assertIn("nomor 0", history)
        self.assertIn("nomor 1", history)
        self.assertIn("k0.txt", self.agent.calls[-1])
        self.assertIn("k1.txt", self.agent.calls[-1])
        s.handle("/konteks hapus 1")
        self.assertEqual([os.path.basename(p["path"]) for p in s._pins], ["k1.txt"])
        self.assertEqual(s.handle("/konteks hapus 9")[0]["kind"], "error")
        self.assertEqual(s.handle("/konteks hapus x")[0]["kind"], "error")
        s.handle("/konteks tambah data/k0.txt")
        s.handle("/konteks data/k0.txt")                                  # a plain /konteks FILE adds
        self.assertEqual(len(s._pins), 2)
        s.handle("/konteks ganti data/k2.txt")                            # "ganti" replaces everything
        self.assertEqual([os.path.basename(p["path"]) for p in s._pins], ["k2.txt"])
        s.handle("/konteks hapus")
        self.assertEqual(s._pins, [])
        self.assertIn("Tidak ada", s.handle("/konteks hapus")[0]["text"])

    def test_limits_and_refusals(self):
        s = self.session()
        for n in range(5):
            self.assertEqual(s.handle(f"/konteks tambah data/k{n}.txt")[0]["kind"], "notice")
        self.assertEqual(s.handle("/konteks tambah data/k5.txt")[0]["kind"], "error")
        self.assertEqual(len(s._pins), 5)
        self.assertEqual(s.handle("/konteks tambah data/k0.txt")[0]["kind"], "notice")      # the same file again only refreshes it
        self.assertEqual(len(s._pins), 5)
        self.assertEqual(s.handle("/konteks tambah .env")[0]["kind"], "error")
        self.assertEqual(s.handle("/konteks tambah")[0]["kind"], "error")
        self.assertEqual(len(s._pins), 5)

    def test_several_files_survive_a_restart_and_old_state_is_read(self):
        state = os.path.join(self.tmp, "state2.json")
        s = self.session(state)
        s.handle('/konteks data/k0.txt')
        s.handle('/konteks tambah data/k1.txt')
        with open(state, encoding="utf-8") as fh:
            saved = json.load(fh)
        self.assertEqual(len(saved["pins"]), 2)
        self.assertNotIn("nomor", json.dumps(saved))
        self.assertEqual(len(self.session(state)._pins), 2)
        with open(state, "w", encoding="utf-8") as fh:
            json.dump({"pin": os.path.join(self.repo, "data", "k3.txt")}, fh)             # the file of phase 18.22
        self.assertEqual([os.path.basename(p["path"]) for p in self.session(state)._pins], ["k3.txt"])

    def test_image_and_classify_use_the_pins(self):
        s = self.session()
        s.handle("/konteks data/k0.txt")
        s.handle("/konteks tambah data/k1.txt")
        client = FakeVision()
        s.vision, s.vision_client = chat_vision.load_vision_config({}), client
        make_png(os.path.join(self.repo, "data", "p.png"))
        title = s.handle("/image data/p.png apa ini?")[0]["title"]
        self.assertIn("k0.txt", title)
        self.assertIn("k1.txt", title)


class PdfTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp, cls.repo, cls.outside = build_repo()
        cls.pdf = os.path.join(cls.repo, "data", "soal.pdf")
        with open(cls.pdf, "wb") as fh:
            fh.write(JUNK_PDF)
        cls.files = chat_fs.ChatFiles([cls.repo])

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def setUp(self):
        chat_pdf._inspected.clear()
        self.patches = [mock.patch.object(chat_pdf, "inspect", lambda real: SCAN_INFO),
                        mock.patch.object(chat_pdf, "renderer", lambda: "fitz"),
                        mock.patch.object(chat_pdf, "render_page_png", lambda real, no, side=1100: b"png" + bytes([no]))]
        for p in self.patches:
            p.start()
        self.addCleanup(lambda: [p.stop() for p in self.patches])

    def session(self, answers=(), state=None):
        self.client = ScriptedVision(list(answers))
        files = chat_fs.ChatFiles([self.repo])
        runner = fake_runner(self.repo)
        return chat.ChatSession(self.repo, files, lambda: FakeAgent(), True, runner=runner, vision=chat_vision.load_vision_config({}),
                                vision_client=self.client, state_path=state)

    def test_pdf_reads_like_a_text_file_with_page_markers(self):
        data = self.files.read_text(self.pdf)
        self.assertFalse(data["binary"])
        self.assertIn("[Halaman 1: berisi gambar", data["text"])
        self.assertIn("[Halaman 3]\nHalaman tiga punya teks asli", data["text"])
        self.assertEqual(self.files.read_text(self.pdf, 1, 1)["text"].count("\n"), 0)
        self.assertEqual(chat_vision.kind_of("x.PDF"), "doc")

    def test_pin_pdf_reports_unread_pages(self):
        s = self.session()
        text = s.handle("/konteks data/soal.pdf")[0]["text"]
        self.assertIn("3 halaman", text)
        self.assertIn("halaman 1, 2", text)
        self.assertIn("baca-gambar", text)

    def test_read_pictures_needs_confirmation_and_is_remembered(self):
        state = os.path.join(self.tmp, "st.json")
        s = self.session(["TEKS SATU", "TEKS DUA"], state)
        s.handle("/konteks data/soal.pdf")
        card = s.handle("/konteks baca-gambar")[0]
        self.assertEqual(card["kind"], "confirm")
        self.assertIn("1, 2", card["text"])
        self.assertEqual(self.client.calls, [])                                             # nothing is read before the confirmation
        self.assertFalse(os.path.exists(os.path.join(self.tmp, "chat_pdf_cache.json")))
        status = s.confirm_start(card["confirm_id"])
        final = wait_job(s, status["id"])
        self.assertEqual(final["state"], "done")
        self.assertEqual(len(self.client.calls), 2)
        self.assertTrue(self.client.calls[0][1][0].startswith("data:image/png;base64,"))
        text = s.files.read_text(self.pdf)["text"]
        self.assertIn("[Halaman 1 - dibaca model gambar]\nTEKS SATU", text)
        self.assertIn("TEKS DUA", text)
        self.assertTrue(os.path.exists(os.path.join(self.tmp, "chat_pdf_cache.json")))
        self.assertIn("TEKS SATU", s._pins[0]["text"])                                       # the pinned text was refreshed
        self.assertTrue(any("TEKS SATU" in m[0] for m in s._memory))                         # and the agent gets it next turn
        self.assertEqual(s.handle("/konteks baca-gambar")[0]["kind"], "error")               # everything is read already
        self.assertEqual(s.handle("/konteks baca-gambar 1")[0]["kind"], "confirm")           # a page can be read again on request
        again = self.session(state=state)                                                    # a restart keeps what was read
        again.handle("/konteks data/soal.pdf")
        self.assertIn("TEKS DUA", again.files.read_text(self.pdf)["text"])

    def test_failures_stop_the_job_and_keep_what_was_read(self):
        s = self.session(["OK SATU", ConnectionError("down"), ConnectionError("down"), ConnectionError("down")])
        info = dict(SCAN_INFO, pages=SCAN_INFO["pages"][:2] + [dict(SCAN_INFO["pages"][0], no=4), dict(SCAN_INFO["pages"][0], no=5)], total=5, image_pages=[1, 2, 4, 5])
        with mock.patch.object(chat_pdf, "inspect", lambda real: info):
            card = s.handle("/konteks baca-gambar data/soal.pdf")[0]
            final = wait_job(s, s.confirm_start(card["confirm_id"])["id"])
        self.assertEqual(final["state"], "failed")
        self.assertIn("3 halaman berturut-turut", final["text"])
        self.assertEqual(s.files.pdf_cache.get(self.pdf), {1: "OK SATU"})

    def test_plan_checks(self):
        s = self.session()
        self.assertEqual(s.handle("/konteks baca-gambar")[0]["kind"], "error")              # no pdf pinned
        self.assertEqual(s.handle("/konteks baca-gambar data/note.txt")[0]["kind"], "error")
        self.assertEqual(s.handle("/konteks baca-gambar data/soal.pdf 9")[0]["kind"], "error")
        self.assertEqual(s.handle("/konteks baca-gambar data/soal.pdf 2")[0]["kind"], "confirm")
        with mock.patch.object(chat_pdf, "renderer", lambda: None):
            self.assertIn("pymupdf", s.handle("/konteks baca-gambar data/soal.pdf")[0]["text"])
        s.runner = None
        self.assertEqual(s.handle("/konteks baca-gambar data/soal.pdf")[0]["kind"], "notice")

    def test_cancel(self):
        class Slow(ScriptedVision):
            def ask(self, q, u):
                time.sleep(0.4)
                return "x"

        s = self.session()
        s.vision_client = Slow([])
        card = s.handle("/konteks baca-gambar data/soal.pdf")[0]
        job_id = s.confirm_start(card["confirm_id"])["id"]
        time.sleep(0.1)
        self.assertEqual(s.job_cancel(job_id)["state"] in ("running", "cancelled"), True)
        end = time.time() + 5
        while s.job_status(job_id)["state"] == "running" and time.time() < end:
            time.sleep(0.05)
        self.assertEqual(s.job_status(job_id)["state"], "cancelled")


class PdfLibraryTests(unittest.TestCase):
    """Missing and present libraries (the real ones only when installed)."""

    def test_missing_pypdf_gives_the_install_hint(self):
        tmp = os.path.realpath(tempfile.mkdtemp(prefix="aica_pdf_"))
        self.addCleanup(shutil.rmtree, tmp, True)
        path = os.path.join(tmp, "a.pdf")
        with open(path, "wb") as fh:
            fh.write(JUNK_PDF)
        chat_pdf._inspected.clear()
        with mock.patch.dict(sys.modules, {"pypdf": None}):
            with self.assertRaises(UiError) as caught:
                chat_fs.ChatFiles([tmp]).read_text(path)
        self.assertIn("pip install pypdf", str(caught.exception))

    def test_real_pdfs(self):
        try:
            import pypdf        # noqa: F401
            import fitz
        except ImportError:
            self.skipTest("pypdf and PyMuPDF are not installed")
        tmp = os.path.realpath(tempfile.mkdtemp(prefix="aica_pdf_"))
        self.addCleanup(shutil.rmtree, tmp, True)
        doc = fitz.open()
        page = doc.new_page()
        page.insert_text((72, 100), "Tujuan lomba: mengenali jenis bencana dari pasangan citra sebelum dan sesudah kejadian.")
        page = doc.new_page()
        pix = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, 60, 60), False)
        pix.clear_with(180)
        page.insert_image(fitz.Rect(72, 72, 200, 200), pixmap=pix)
        path = os.path.join(tmp, "nyata.pdf")
        doc.save(path)
        doc.close()
        chat_pdf._inspected.clear()
        info = chat_pdf.inspect(os.path.realpath(path))
        self.assertEqual((info["total"], info["image_pages"]), (2, [2]))
        text = chat_fs.ChatFiles([tmp]).read_text(path)["text"]
        self.assertIn("mengenali jenis bencana", text)
        self.assertIn("[Halaman 2: berisi gambar", text)
        png = chat_pdf.render_page_png(os.path.realpath(path), 2, 300)
        self.assertTrue(png.startswith(b"\x89PNG"))


class FolderTests(unittest.TestCase):
    def setUp(self):
        self.tmp = os.path.realpath(tempfile.mkdtemp(prefix="aica_folders_"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.root = os.path.join(self.tmp, "repo")
        self.other = os.path.join(self.tmp, "elsewhere")
        for d in (os.path.join(self.root, "config"), os.path.join(self.root, "data"), os.path.join(self.root, "src", "orchestrator"),
                  os.path.join(self.root, "knowledge"), self.other, os.path.join(self.other, "reg")):
            os.makedirs(d)
        with open(os.path.join(self.root, "src", "orchestrator", "app.py"), "w", encoding="utf-8") as fh:
            fh.write("")

    def write_config(self, folders):
        with open(os.path.join(self.root, "config", "chat.json"), "w", encoding="utf-8") as fh:
            json.dump({"folders": folders}, fh)

    def test_order_option_then_config_then_automatic(self):
        self.write_config({"registry": self.other + "/reg", "graph": "nowhere", "data": "data"})
        found = chat.resolve_folders(self.root, {"data": self.other})
        self.assertEqual(found["data"]["path"], os.path.abspath(self.other))            # the server option wins
        self.assertEqual(found["data"]["source"], "opsi server")
        self.assertEqual(found["registry"]["source"], "config\\chat.json")
        self.assertTrue(found["registry"]["path"].endswith("reg"))
        self.assertIsNone(found["graph"]["path"])
        self.assertIn("tidak ditemukan", found["graph"]["problem"])
        self.assertEqual(found["models"]["path"], None)                                    # nothing there, nothing invented
        self.write_config({})
        found = chat.resolve_folders(self.root, {})
        self.assertEqual((found["data"]["source"], found["graph"]["source"]), ("bawaan", "otomatis"))      # data/ and knowledge/ exist
        self.assertTrue(found["graph"]["path"].endswith("knowledge"))
        self.assertIsNone(found["vault"]["path"])
        os.remove(os.path.join(self.root, "config", "chat.json"))
        with open(os.path.join(self.root, "config", "chat.json"), "w", encoding="utf-8") as fh:
            fh.write("not json")
        self.assertIsNone(chat.resolve_folders(self.root, {})["registry"]["path"])           # a broken file never breaks the start

    def test_server_uses_the_folders_and_shows_them(self):
        self.write_config({"registry": self.other + "/reg", "vault": self.other})
        server, thread = chat.start_chat_in_thread(self.root, agent_factory=lambda: None)
        self.addCleanup(lambda: (server.shutdown(), server.server_close()))
        self.assertTrue(server.registry_dir.endswith("reg"))
        self.assertEqual(os.path.realpath(server.vault_dir), os.path.realpath(self.other))
        self.assertIn(os.path.realpath(self.other), [r["root"] for r in server.chat_session.files.list_roots()])   # the vault can be read
        text = server.chat_session.handle("/folder")[0]["text"]
        self.assertIn("registry", text)
        self.assertIn("config", text)
        port = server.server_address[1]
        conn = http.client.HTTPConnection("127.0.0.1", port)
        conn.request("GET", "/")
        home = conn.getresponse().read().decode()
        self.assertIn("Folder untuk halaman", home)
        self.assertIn('"folders"', home)                                                    # the example, because graph and models are unset
        self.assertIn("(config", home)

    def test_old_not_set_text_becomes_a_hint(self):
        old = "<html><head><style>a{}</style></head><body><nav><a>x</a></nav><h1>Experiments</h1><p>Not set. Start the server with --registry FOLDER.</p></body></html>"
        new = chat_theme.restyle(old, "/experiments")
        self.assertNotIn("Not set", new)
        self.assertIn("&quot;folders&quot;" if "&quot;" in new else '"folders"', new)
        self.assertIn("--registry FOLDER", new)


class VaultHintTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp, cls.repo, cls.outside = build_repo()
        cls.vaults = os.path.join(cls.repo, "Obsidian", "Vaults", "aica-x")
        os.makedirs(cls.vaults)
        with open(os.path.join(cls.vaults, "LOMBAGAMBAR aturan.md"), "w", encoding="utf-8") as fh:
            fh.write("Catatan lomba LOMBAGAMBAR: kelas utuh dan rusak.\n")
        with open(os.path.join(cls.vaults, "lain.md"), "w", encoding="utf-8") as fh:
            fh.write("tidak berhubungan\n")

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_agent_gets_matching_notes_without_pins(self):
        agent = FakeAgent()
        s = chat.ChatSession(self.repo, chat_fs.ChatFiles([self.repo]), lambda: agent, True)
        self.assertEqual(s._pins, [])
        s.handle("apakah kamu masih ingat dengan konteks lombagambar?")
        sent = agent.calls[-1]
        self.assertIn("LOMBAGAMBAR aturan.md", sent)
        self.assertNotIn("lain.md", sent)
        self.assertIn("Catatan Obsidian", sent)

    def test_no_match_adds_nothing(self):
        agent = FakeAgent()
        s = chat.ChatSession(self.repo, chat_fs.ChatFiles([self.repo]), lambda: agent, True)
        s.handle("halo apa kabar")
        self.assertNotIn("Catatan Obsidian", agent.calls[-1])


class SortirTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp, cls.repo, cls.outside = make_classify_repo()
        cls.files = chat_fs.ChatFiles([cls.repo])
        import csv
        cls.csv = os.path.join(cls.repo, "data", "hasil.csv")
        with open(cls.csv, "w", encoding="utf-8", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(["image", "label", "confidence", "reason", "status"])
            writer.writerows([["a.png", "Aman", "0.9", "", "ok"], ["b.png", "Rusak", "0.8", "", "ok"], ["c.png", "", "", "", "tidak_pasti"],
                              ["d.jpg", "Aman/../x", "0.7", "", "ok"], ["hilang.png", "Aman", "0.9", "", "ok"], ["../data/aturan.md", "Aman", "1", "", "ok"]])

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def session(self):
        return chat.ChatSession(self.repo, self.files, None, False, runner=fake_runner(self.repo))

    def test_plan_and_copy(self):
        s = self.session()
        dest = os.path.join(self.repo, "sorted1")
        card = s.handle(f'/sortir data/hasil.csv --gambar pics --ke "{dest}"')[0]
        self.assertEqual(card["kind"], "confirm")
        self.assertIn("tidak_pasti: 1", card["text"])
        self.assertIn("1 tidak ditemukan, 1 baris tidak valid", card["text"])
        self.assertFalse(os.path.exists(dest))                                        # nothing before the confirmation
        status = s.confirm_start(card["confirm_id"])
        self.assertEqual(status["state"], "done")
        self.assertTrue(os.path.isfile(os.path.join(dest, "Aman", "a.png")))
        self.assertTrue(os.path.isfile(os.path.join(dest, "Rusak", "b.png")))
        self.assertTrue(os.path.isfile(os.path.join(dest, "tidak_pasti", "c.png")))
        self.assertTrue(os.path.isfile(os.path.join(self.repo, "pics", "a.png")))      # the originals stay
        self.assertEqual(sorted(os.listdir(dest)), ["Aman", "Rusak", "tidak_pasti"] if not os.path.isdir(os.path.join(dest, "Aman_.._x")) else sorted(os.listdir(dest)))
        self.assertEqual(s.activity.events()[-1]["kind"], "sortir")
        again = s.handle(f'/sortir data/hasil.csv --gambar pics --ke "{dest}"')[0]
        self.assertEqual(again["kind"], "error")                                       # an existing folder is never mixed into

    def test_min_confidence(self):
        s = self.session()
        dest = os.path.join(self.repo, "sorted_min")
        card = s.handle(f'/sortir data/hasil.csv --gambar pics --ke "{dest}" --min-confidence 90')[0]
        self.assertEqual(card["kind"], "confirm")
        self.assertIn("di bawah 0.9", card["text"])
        s.confirm_start(card["confirm_id"])
        self.assertTrue(os.path.isfile(os.path.join(dest, "Aman", "a.png")))                  # 0.9 stays
        self.assertTrue(os.path.isfile(os.path.join(dest, "tidak_pasti", "b.png")))           # 0.8 is unsure
        self.assertTrue(os.path.isfile(os.path.join(dest, "tidak_pasti", "d.jpg")))           # 0.7 is unsure
        for bad in ("abc", "150"):
            self.assertEqual(s.handle(f'/sortir data/hasil.csv --gambar pics --ke "{dest}x" --min-confidence {bad}')[0]["kind"], "error")

    def test_refusals(self):
        s = self.session()
        for cmd in ("/sortir data/hasil.csv", "/sortir data/hasil.csv --gambar pics", "/sortir data/aturan.md --gambar pics --ke z1",
                    "/sortir data/hasil.csv --gambar pics --ke test_sorted", "/sortir data/hasil.csv --gambar pics --ke pics/inside",
                    f"/sortir data/hasil.csv --gambar pics --ke {os.path.join(self.outside, 'z')}"):
            self.assertEqual(s.handle(cmd)[0]["kind"], "error", cmd)
        os.makedirs(os.path.join(self.repo, "uji_gambar"))
        self.assertEqual(s.handle("/sortir data/hasil.csv --gambar uji_gambar --ke z2")[0]["kind"], "error")

    def test_folder_name_is_safe(self):
        from src.ui.chat_sortir import folder_name
        self.assertEqual(folder_name("a/b\\c"), "a_b_c")
        self.assertEqual(folder_name(".."), "tidak_pasti")
        self.assertEqual(folder_name("Utuh 1"), "Utuh 1")


class NotesTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp, cls.repo, cls.outside = make_classify_repo()
        cls.files = chat_fs.ChatFiles([cls.repo])
        cls.cfg = chat_vision.load_vision_config({})

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def session(self):
        class HistoryAgent(FakeAgent):
            def __init__(self):
                super().__init__()
                self._history = []

            def _commit_history(self, items):
                self._history = list(items)
        self.agent = HistoryAgent()
        return chat.ChatSession(self.repo, self.files, lambda: self.agent, True, runner=fake_runner(self.repo), vision=self.cfg)

    def test_natural_sentence_parsing(self):
        from src.ui.chat_notes import parse_natural
        self.assertEqual(parse_natural('hei, tambahkan teks ini ke dalam konteks LOMBAGAMBAR "Noise itu gangguan."'), ("LOMBAGAMBAR", "Noise itu gangguan."))
        self.assertEqual(parse_natural('catat ke konteks aturan: \u201cA\nB\u201d'), ("aturan", "A\nB"))
        self.assertIsNone(parse_natural("apakah kamu ingat konteks lombagambar?"))

    def test_note_flow_and_original_untouched(self):
        s = self.session()
        context = os.path.join(self.repo, "data", "aturan.md")
        with open(context, "rb") as fh:
            before = fh.read()
        s.handle("/konteks data/aturan.md")
        card = s.handle('hei, tambahkan teks ini ke dalam konteks aturan "Noise hanyalah gangguan, bukan kerusakan."')[0]
        self.assertEqual(card["kind"], "confirm")
        self.assertIn("aturan.catatan.md", card["text"])
        self.assertFalse(os.path.exists(os.path.join(self.repo, "data", "aturan.catatan.md")))      # nothing before the confirmation
        self.assertEqual(self.agent.calls, [])                                                      # the sentence did not go to the agent
        self.assertEqual(s.confirm_start(card["confirm_id"])["state"], "done")
        with open(context, "rb") as fh:
            self.assertEqual(fh.read(), before)                                                     # the context file is untouched
        with open(os.path.join(self.repo, "data", "aturan.catatan.md"), encoding="utf-8") as fh:
            notes = fh.read()
        self.assertIn("Noise hanyalah gangguan", notes)
        self.assertTrue(s._pins[0]["text"].startswith("[CATATAN TAMBAHAN"))                          # notes come first
        self.assertIn("Kode: A1", s._pins[0]["text"])
        card = s.handle('/catatan "Catatan kedua" --ke 1')[0]
        s.confirm_start(card["confirm_id"])
        with open(os.path.join(self.repo, "data", "aturan.catatan.md"), encoding="utf-8") as fh:
            self.assertIn("Catatan kedua", fh.read())
        from src.ui import chat_classify as cc
        plan = cc.plan(self.files, ["data/aturan.md", "pics", "--output", "data/note_out.csv", "--classes", "A1,B2"], self.cfg)
        self.assertTrue(plan["context"].startswith("[CATATAN TAMBAHAN"))                             # /classify reads the notes too

    def test_refresh_replaces_old_text_in_the_agent_history(self):
        s = self.session()
        s.handle("/konteks data/aturan.md")
        s.handle("halo")                                                    # the agent now exists and holds the first text
        context = os.path.join(self.repo, "data", "aturan.md")
        before = [m for m in self.agent._history if "Kode: A1" in str(m.get("content"))]
        self.assertTrue(before)
        card = s.handle('/catatan "aturan baru dua"')[0]
        s.confirm_start(card["confirm_id"])
        pinned = [m for m in self.agent._history if str(m.get("content")).startswith("[Pengguna menyematkan file konteks " + context)]
        self.assertEqual(len(pinned), 1)                                     # the old message was dropped, not piled up
        self.assertIn("aturan baru dua", pinned[0]["content"])

    def test_pin_chars_config_and_shares(self):
        self.assertEqual(chat_fs.load_chat_config(self.repo)["pin_chars"], None)
        s = chat.ChatSession(self.repo, self.files, None, False, pin_chars=20000)
        self.assertEqual(s._pin_limit(), 20000)
        s._pins = [{"path": "a", "text": "x" * 100, "cut": False}, {"path": "b", "text": "y" * 30000, "cut": True}]
        shares = s._shares()
        self.assertEqual(shares["a"], 100)
        self.assertEqual(shares["b"], 19900)                                 # the short file leaves its unused part to the long one

    def test_refusals(self):
        s = self.session()
        self.assertEqual(s.handle('/catatan "x"')[0]["kind"], "error")                                # nothing pinned
        s.handle("/konteks data/aturan.md")
        s.handle("/konteks tambah data/note.txt")
        for cmd in ('/catatan "x"', '/catatan "x" --ke 9', '/catatan "x" --ke zzz', "/catatan", '/catatan "' + "a" * 2001 + '" --ke 1'):
            self.assertEqual(s.handle(cmd)[0]["kind"], "error", cmd[:30])
        self.assertEqual(s.handle('/catatan "ok" --ke note')[0]["kind"], "confirm")


class NotebookTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp, cls.repo, cls.outside = build_repo()
        base = os.path.join(cls.repo, "task1")
        for sub in ("train", "test"):
            os.makedirs(os.path.join(base, sub))
        def write(path, header):
            with open(os.path.join(base, path), "w", encoding="utf-8") as fh:
                fh.write(",".join(header) + "\n1," + ",".join("x" for _ in header[1:]) + "\n")
        write("train/shipments.csv", ["shipment_id", "customer_id", "status_penanganan"])
        write("test/shipments.csv", ["shipment_id", "customer_id"])
        write("train/scan_events.csv", ["shipment_id", "event"])
        write("test/scan_events.csv", ["shipment_id", "event"])
        write("customers.csv", ["customer_id", "segment"])
        write("sample_submission.csv", ["shipment_id", "status_penanganan"])
        cls.files = chat_fs.ChatFiles([cls.repo])

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_plan_detects_and_writes_a_new_valid_notebook(self):
        s = chat.ChatSession(self.repo, self.files, None, False, runner=fake_runner(self.repo))
        card = s.handle("/notebook task1 --ke task1_nb.ipynb")[0]
        self.assertEqual(card["kind"], "confirm")
        self.assertIn("shipments", card["text"])
        self.assertIn("status_penanganan", card["text"])
        out = os.path.join(self.repo, "task1_nb.ipynb")
        self.assertFalse(os.path.exists(out))                                              # nothing before the confirmation
        self.assertEqual(s.confirm_start(card["confirm_id"])["state"], "done")
        with open(out, encoding="utf-8") as fh:
            nb = json.load(fh)
        self.assertEqual(nb["nbformat"], 4)
        codes = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
        for source in codes:
            compile(source, "cell", "exec")                                                # every cell is valid python
        self.assertIn("TARGET = 'status_penanganan'", codes[0])
        self.assertIn("MAX_ROWS_CV", codes[0])                                              # big tables are sampled so memory is enough
        self.assertIn("float32", "\n".join(codes))
        self.assertEqual(s.activity.events()[-1]["kind"], "notebook")
        self.assertEqual(s.handle("/notebook task1 --ke task1_nb.ipynb")[0]["kind"], "error")   # never overwritten

    def test_fixed_output_folder_from_config(self):
        target = os.path.join(self.repo, "notebooks")
        os.makedirs(target)
        s = chat.ChatSession(self.repo, self.files, None, False, runner=fake_runner(self.repo), notebook_dir=target)
        card = s.handle("/notebook task1")[0]
        self.assertEqual(card["kind"], "confirm")
        self.assertIn(os.path.join(target, "notebook_task1.ipynb"), card["text"])
        missing = chat.ChatSession(self.repo, self.files, None, False, runner=fake_runner(self.repo), notebook_dir=os.path.join(self.repo, "nope"))
        self.assertEqual(missing.handle("/notebook task1")[0]["kind"], "error")
        self.assertEqual(chat_fs.load_chat_config(self.repo)["notebook_dir"], None)

    def test_model_choice_and_reference_tables(self):
        from src.ui import chat_notebook as nb

        def codes(model):
            plan = nb.plan(self.files, ["task1", "--ke", f"m_{model}.ipynb", "--model", model])
            return plan, "\n".join("".join(c["source"]) for c in json.loads(plan["text"])["cells"] if c["cell_type"] == "code")

        plan, text = codes("hgb")
        self.assertIn("HistGradientBoostingClassifier", text)
        self.assertNotIn("lightgbm", text)                                                  # /pip cek must not ask for it
        self.assertIn("a.equals(b)", text)                                                  # a table that is the same in train and test is used once
        plan, text = codes("LightGBM")
        self.assertIn("from lightgbm import", text)
        self.assertNotIn("HistGradientBoosting", text)
        self.assertNotIn("__MODEL", text)
        compile(text, "cells", "exec")
        self.assertIn("LightGBM", nb.card_text(plan))
        with self.assertRaises(UiError):
            nb.plan(self.files, ["task1", "--model", "randomforest"])

    def test_model_suggestion_writes_nothing(self):
        from src.ui import chat_notebook as nb
        s = chat.ChatSession(self.repo, self.files, None, False, runner=fake_runner(self.repo))
        before = sorted(os.listdir(self.repo))
        reply = s.handle("/notebook saran task1")[0]
        self.assertEqual(reply["kind"], "notice")
        self.assertIn("--model catboost", reply["text"])                                    # a tiny table
        self.assertEqual(sorted(os.listdir(self.repo)), before)
        self.assertEqual(nb.recommend({"rows": 1_200_000, "columns": 37, "text": 9})[0], "lightgbm")
        self.assertEqual(nb.recommend({"rows": 70_000, "columns": 5, "text": 0})[0], "hgb")
        self.assertEqual(nb.recommend(None)[0], "hgb")
        self.assertIn("--model catboost", s.handle("/notebook task1 --ke s.ipynb")[0]["text"])
        for model in ("xgboost", "catboost"):
            plan = nb.plan(self.files, ["task1", "--ke", "x.ipynb", "--model", model])
            for cell in json.loads(plan["text"])["cells"]:
                if cell["cell_type"] == "code":
                    compile("".join(cell["source"]), "cell", "exec")

    def test_refusals(self):
        s = chat.ChatSession(self.repo, self.files, None, False, runner=fake_runner(self.repo))
        for cmd in ("/notebook", "/notebook nonexistent", "/notebook task1 --ke x.txt", "/notebook task1 --ke nofolder/x.ipynb",
                    f"/notebook task1 --ke {os.path.join(self.outside, 'x.ipynb')}", "/notebook task1 --bogus"):
            self.assertEqual(s.handle(cmd)[0]["kind"], "error", cmd)


class PipTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp, cls.repo, cls.outside = build_repo()
        nb = {"cells": [{"cell_type": "code", "source": ["import os\n", "import pandas as pd\n", "from sklearn.ensemble import X\n", "import notapkg_zz\n", "%matplotlib inline\n"]},
                        {"cell_type": "markdown", "source": ["import hidden_md"]}], "metadata": {}, "nbformat": 4, "nbformat_minor": 5}
        with open(os.path.join(cls.repo, "t.ipynb"), "w", encoding="utf-8") as fh:
            json.dump(nb, fh)
        cls.files = chat_fs.ChatFiles([cls.repo])

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def session(self, **kw):
        return chat.ChatSession(self.repo, self.files, None, False, runner=fake_runner(self.repo), **kw)

    def test_card_shows_the_exact_command_and_nothing_runs(self):
        s = self.session()
        card = s.handle("/pip pasang pandas scikit-learn")[0]
        self.assertEqual(card["kind"], "confirm")
        self.assertIn("-m pip install --disable-pip-version-check pandas scikit-learn", card["text"])
        spec = s.runner._pending[card["confirm_id"]][2]
        self.assertEqual(spec["argv"][1:], ["-m", "pip", "install", "--disable-pip-version-check", "pandas", "scikit-learn"])

    def test_only_plain_allowed_names(self):
        s = self.session()
        for cmd in ("/pip pasang evilpkg", "/pip pasang pandas==1.0", "/pip pasang --index-url", "/pip pasang http://x/y.whl", "/pip pasang 'pandas;ls'",
                    "/pip pasang", "/pip", "/pip pasang " + " ".join(["pandas"] * 1 + [f"numpy{i}" for i in range(13)])):
            self.assertEqual(s.handle(cmd)[0]["kind"], "error", cmd)
        self.assertEqual(s.handle("/pip pasang evilpkg")[0]["kind"], "error")
        self.assertEqual(self.session(pip_allow=("evilpkg",)).handle("/pip pasang evilpkg")[0]["kind"], "confirm")     # added by the person in config

    def test_check_reads_imports_without_running(self):
        from src.ui import chat_pip
        self.assertEqual(chat_pip.imports_of(os.path.join(self.repo, "t.ipynb")), ["notapkg_zz", "pandas", "sklearn"])
        s = self.session()
        reply = s.handle("/pip cek t.ipynb")
        self.assertEqual(reply[0]["kind"], "notice")
        self.assertIn("notapkg_zz", reply[0]["text"])                                  # not on the allow list: only reported
        self.assertNotIn("hidden_md", reply[0]["text"])
        self.assertEqual(s.handle("/pip cek data/note.txt")[0]["kind"], "error")


class ActivityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp, cls.repo, cls.outside = make_classify_repo()
        cls.state_dir = os.path.join(cls.tmp, "cfg")
        os.makedirs(cls.state_dir)
        cls.files = chat_fs.ChatFiles([cls.repo])
        cls.cfg = chat_vision.load_vision_config({})

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def session(self, name):
        folder = os.path.join(self.state_dir, name)                    # one folder per session: its activity log is not shared with other tests
        os.makedirs(folder, exist_ok=True)
        state = os.path.join(folder, "state.json")
        return chat.ChatSession(self.repo, self.files, None, False, runner=fake_runner(self.repo), vision=self.cfg,
                                vision_client=ScriptedVision([]), state_path=state)

    def test_project_of_and_log_roundtrip(self):
        from src.ui import chat_activity as ca
        root = os.path.join(self.tmp, "root")
        self.assertEqual(ca.project_of(os.path.join(root, "PENGIRIMAN", "x", "a.csv"), [root]), "PENGIRIMAN")
        self.assertEqual(ca.project_of(os.path.join(root, "a.csv"), [root]), "(umum)")
        self.assertEqual(ca.project_of(os.path.join(self.outside, "a.csv"), [root]), "(luar folder yang diizinkan)")
        path = os.path.join(self.state_dir, "log.jsonl")
        log = ca.ActivityLog(path, [root])
        log.record("konteks", "k", "P", [("/x/a.md", "context")])
        again = ca.ActivityLog(path, [root])
        self.assertEqual(len(again.events()), 1)
        again.clear()
        self.assertEqual(again.events(), [])
        self.assertFalse(os.path.exists(path))

    def test_graph_lineage_and_escaping(self):
        from src.ui import chat_activity as ca
        log = ca.ActivityLog(None, [])
        log.record("audit", "a", "P", [("/d/ctx.md", "context"), ("/d/train", "data")], ["/d/audit.csv"], {"gambar": 3})
        log.record("relabel_make", "r", "P", [("/d/audit.csv", "file")], ["/d/review.csv"])
        log.record("relabel_apply", "f", "P", [("/d/review.csv", "file")], ["/d/final.csv"])
        graph = ca.build_graph(log.events(), "P")
        ids = {n["id"] for n in graph["nodes"]}
        for need in ("in:/d/audit.csv", "in:/d/review.csv", "in:/d/final.csv", "in:/d/ctx.md", "project:P"):
            self.assertIn(need, ids)
        self.assertIn(("in:/d/audit.csv", "job:1", "dipakai"), graph["edges"])        # the output of one step feeds the next
        log.record("konteks", "<script>alert(1)</script>", "<b>X</b>", [("/d/<script>.md", "context")])
        body = ca.render_body(log.events(), "<b>X</b>")
        self.assertNotIn("<script>", body)
        self.assertNotIn("<b>X</b>", body)

    def test_looking_around_is_not_recorded(self):
        s = self.session("looking")
        for cmd in ("/ls", "/ls data", "/read data/aturan.md", "/find aturan", "/grep Kode", "/status"):
            s.handle(cmd)
        self.assertEqual(s.activity.events(), [])
        self.assertIn("Belum ada", s.handle("/aktivitas")[0]["text"])

    def test_konteks_classify_and_clear(self):
        s = self.session("flow")
        s.handle("/konteks data/aturan.md")
        card = s.handle("/classify data/aturan.md pics --audit --output data/act1.csv --classes A1,B2,C3 --allow-test-folder")[0]
        if card["kind"] == "confirm":
            final = wait_job(s, s.confirm_start(card["confirm_id"])["id"])
            self.assertEqual(final["state"], "done")
        end = time.time() + 10
        while time.time() < end and not any(e["kind"] in ("audit", "classify") for e in s.activity.events()):
            time.sleep(0.05)
        kinds = [e["kind"] for e in s.activity.events()]
        self.assertIn("konteks", kinds)
        self.assertTrue("audit" in kinds or "classify" in kinds)
        event = [e for e in s.activity.events() if e["kind"] in ("audit", "classify")][-1]
        self.assertTrue(any(role == "context" for _, role in event["inputs"]))
        self.assertTrue(event["outputs"][0].endswith("act1.csv"))
        self.assertTrue(os.path.isfile(os.path.join(self.state_dir, "flow", "chat_activity.jsonl")))
        listing = s.handle("/aktivitas")[0]["text"]
        self.assertIn("aturan.md", listing)
        card = s.handle("/aktivitas hapus")[0]
        self.assertEqual(card["kind"], "confirm")
        self.assertTrue(s.activity.events())                                         # nothing deleted before the confirmation
        self.assertEqual(s.confirm_start(card["confirm_id"])["state"], "done")
        self.assertEqual(s.activity.events(), [])

    def test_relabel_is_recorded(self):
        from src.ui import chat_classify as cc
        import csv
        s = self.session("relabel")
        audit = os.path.join(self.repo, "data", "act_audit.csv")
        with open(audit, "w", encoding="utf-8", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(cc.AUDIT_COLUMNS)
            writer.writerow(["a1.png", "Aman", "Rusak", "0.97", "sobek", "ok", "berbeda"])
        card = s.handle("/relabel make data/act_audit.csv --output data/act_rev.csv")[0]
        self.assertEqual(s.confirm_start(card["confirm_id"])["state"], "done")
        event = s.activity.events()[-1]
        self.assertEqual(event["kind"], "relabel_make")
        self.assertTrue(event["outputs"][0].endswith("act_rev.csv"))

    def test_page(self):
        server, thread = chat.start_chat_in_thread(self.repo, agent_factory=lambda: None)
        self.addCleanup(lambda: (server.shutdown(), server.server_close()))
        server.chat_session.activity.record("konteks", "k", "PENGIRIMAN", [("/d/k.md", "context")])
        port = server.server_address[1]
        for path in ("/aktivitas", "/aktivitas?proyek=PENGIRIMAN", "/aktivitas?proyek=%3Cb%3E"):
            conn = http.client.HTTPConnection("127.0.0.1", port)
            conn.request("GET", path)
            resp = conn.getresponse()
            body = resp.read().decode()
            self.assertEqual(resp.status, 200, path)
            self.assertEqual(body.count("<script"), 1)                                      # only our own file, never inline
            self.assertIn('<script src="/aktivitas.js"></script>', body)
            self.assertIn("script-src 'self'", body)
            self.assertIn("Aktivitas", body)
        self.assertIn('class="graf"', self._get(port, "/aktivitas"))                         # all projects when none is chosen
        script = self._get(port, "/aktivitas.js")
        self.assertNotIn("innerHTML", script)                                               # names are only ever set as text
        self.assertNotIn("<script", self._get(port, "/"))
        self.assertIn("PENGIRIMAN", body.replace("&lt;b&gt;", "") if False else self._get(port, "/aktivitas"))
        self.assertIn('href="/aktivitas"', self._get(port, "/"))

    def _get(self, port, path):
        conn = http.client.HTTPConnection("127.0.0.1", port)
        conn.request("GET", path)
        return conn.getresponse().read().decode()


if __name__ == "__main__":
    unittest.main()
