"""Full-screen terminal view, in the style of OpenCode.

``python -m src.main terminal`` or ``python -m src.tui``

The conversation is on the left. The graph on the right follows it by itself.
Answers come from ``src.tui.engine`` in another process, which is the chat of
the web page; this file only draws and passes the keys on.
"""

import argparse
import re
import secrets
import sys
import time

from rich.text import Text
from textual import events, on
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.message import Message
from textual.theme import Theme
from textual.widgets import OptionList, Static, TextArea
from textual.widgets.option_list import Option

from src.tui.client import AssistantProcess
from src.tui.engine import commands
from src.tui.graph import GraphPanel, find_paths
from src.tui.graph_store import GraphStore, continued_run
from src.tui.output import clean
from src.tui.widgets import MODES, Card, Entries, Turn
from src.ui.state import default_repo_root

LOGO = """\
▄▀█ █ █▀▀ ▄▀█
█▀█ █ █▄▄ █▀█"""

THEME = Theme(name="aica", dark=True, primary="#e8a87c", secondary="#6ea8fe", accent="#b692f6",
              success="#7fd88f", warning="#f5c26b", error="#e06c75", foreground="#e6e6e6",
              background="#0b0b0c", surface="#141416", panel="#1d1d20")

GRAPH_WIDTH = 90                # narrower terminals hide the graph
STOP_SECONDS = 4                # time an answer gets to stop by itself
CARD_SECONDS = 0.6              # a card that has just appeared does not take Enter yet
LEAVE_SECONDS = 4               # time for the second Ctrl+C while something runs
_COMMAND = re.compile(r"/[a-z][a-z0-9_-]*")


class Prompt(TextArea):
    """Enter sends, Ctrl+J adds a line. The arrow keys move in the open menu or through old prompts."""

    class Sent(Message):
        def __init__(self, text):
            super().__init__()
            self.text = text

    def __init__(self, **options):
        super().__init__(compact=True, highlight_cursor_line=False, tab_behavior="focus", **options)
        self.old, self.place = [], 0

    def fill(self, text):
        self.text = text
        self.move_cursor(self.document.end)

    def _browse(self, step):
        self.place = max(0, min(len(self.old), self.place + step))
        self.fill(self.old[self.place] if self.place < len(self.old) else "")

    async def _on_key(self, event: events.Key):
        menu, key = self.app.menu, event.key
        row, last = self.cursor_location[0], self.document.line_count - 1
        if key in ("ctrl+j", "shift+enter"):
            self.insert("\n")
        elif menu.display and key in ("up", "down"):
            menu.action_cursor_up() if key == "up" else menu.action_cursor_down()
        elif menu.display and key in ("tab", "enter"):
            self.app.take_command(send=key == "enter")
        elif key == "tab":
            self.app.action_switch_mode()
        elif key == "enter":
            self.post_message(self.Sent(self.text))
        elif key == "up" and row == 0 and self.old:
            self._browse(-1)
        elif key == "down" and row == last and self.place < len(self.old):
            self._browse(1)
        else:
            await super()._on_key(event)
            return
        event.stop()
        event.prevent_default()


PARTS = ("#welcome", "#turns", "#ask", "#mode", "#keys", "#graph")     # what drawing needs


class AssistantApp(App):
    CSS_PATH = "app.tcss"
    TITLE = "AI Competition Assistant"
    ENABLE_COMMAND_PALETTE = False
    BINDINGS = [
        Binding("escape", "stop", priority=True),
        Binding("ctrl+c", "leave", priority=True),
        Binding("ctrl+p", "commands", priority=True),
        Binding("ctrl+n", "new", priority=True),
        Binding("ctrl+g", "graph", priority=True),
        Binding("ctrl+up", "zoom(1)", priority=True),
        Binding("ctrl+down", "zoom(-1)", priority=True),
        Binding("ctrl+home", "zoom(0)", priority=True),
        Binding("pageup", "scroll(-1)", priority=True),
        Binding("pagedown", "scroll(1)", priority=True),
    ]

    class FromWorker(Message):
        def __init__(self, process, kind, value):
            super().__init__()
            self.process, self.kind, self.value = process, kind, value

    def __init__(self, repo_root=None, options=None, worker_argv=None):
        super().__init__()
        self.repo_root = str(repo_root or default_repo_root())
        self.options, self.worker_argv = options or {}, worker_argv
        self.commands = commands(self.repo_root)
        self.process = None
        self.histories, self.pins = {}, []
        self.info, self.connection = {}, None
        self.mode, self.turn = "agent", None        # agent is what the web page answers with
        self.stop_at, self.leave_until, self.leaving = None, 0, False
        self.graphs = GraphStore(self.repo_root)
        self.graph, self.graph_wanted, self.number = self.graphs.new(), True, 0
        self.fresh = True               # nothing asked yet, so the first prompt may belong to an older graph
        self.session = secrets.token_hex(3)     # tells the prompts of this start from those in older graphs
        self.frame = 0
        self.last_words = ""

    # ------------------------------------------------------------ layout
    def compose(self) -> ComposeResult:
        with Horizontal(id="body"):
            with Vertical(id="main"):
                yield VerticalScroll(id="turns", can_focus=False)
                with Vertical(id="welcome"):
                    yield Static(LOGO, id="logo", markup=False)
                    yield Static("AI Competition Assistant", id="name")
                yield OptionList(id="menu", markup=False)
                with Vertical(id="ask"):
                    yield Prompt(id="prompt", placeholder="Tulis pesan, atau / untuk perintah")
                    yield Static(id="mode", markup=False)
                yield Static(id="keys", markup=False)
            yield GraphPanel(self.graph, id="graph")

    def on_mount(self):
        self.register_theme(THEME)
        self.theme = "aica"
        self.menu = self.query_one("#menu", OptionList)
        self.menu.can_focus = False
        self.menu.display = False
        self.prompt = self.query_one(Prompt)
        self.prompt.focus()
        self._start_worker()
        self.set_interval(0.1, self._tick)
        self._draw()

    def on_resize(self):
        self._draw()

    def on_unmount(self):
        if self.process:
            self.process.close()

    def _ending(self):
        """The app is closing while the worker and the timer still speak. The widgets go one by one,
        so one that is still there does not mean that the others are."""
        return not self.is_running or not all(self.query(name) for name in PARTS)

    def _draw(self):
        """Everything around the conversation."""
        if self._ending():
            return
        chat, agent = self.info.get("chat_model"), self.info.get("agent_model")
        model = (chat if self.mode == "chat" else agent) or ("menyiapkan..." if not self.info else "tidak aktif")
        panel = self.query_one(GraphPanel)
        self.prompt_box = self.query_one("#ask")
        self.prompt_box.set_class(self.mode == "agent", "agent")
        self.prompt_box.set_class(self._card() is not None, "question")
        started = bool(self.query(Turn))
        self.query_one("#welcome").display = not started
        self.query_one("#turns").display = started
        panel.display = started and self.graph_wanted and self.size.width >= GRAPH_WIDTH

        line = Text(no_wrap=True, overflow="ellipsis")
        line.append(MODES[self.mode], "bold #6ea8fe" if self.mode == "chat" else "bold #b692f6")
        line.append(f"  {model}  ").append_text(self._connection_text())
        if self.pins:
            line.append("  konteks: " + ", ".join(re.split(r"[\\/]", pin)[-1] for pin in self.pins), "#808080")
        self.query_one("#mode", Static).update(line)

        if self._card():
            keys = [("enter", "jalankan"), ("esc", "batal")]
        else:
            keys = [("esc", "hentikan")] if self.turn or self._working_cards() else []
            keys.append(("tab", "ganti mode"))
        keys += [("ctrl+j", "baris baru"), ("ctrl+g", "graph"), ("ctrl+c", "keluar")]
        hint = Text(justify="right", no_wrap=True, overflow="ellipsis")
        for key, action in keys:
            hint.append(f"  {key} ", "#e6e6e6").append(action, "#808080")
        self.query_one("#keys", Static).update(hint)

    def _connection_text(self):
        name = {"lm_studio": "LM Studio", "ollama": "Ollama"}.get(self.info.get("provider"), "Model lokal")
        if self.connection is None:
            return Text(f"○ {name}: memeriksa", "#808080")
        return Text(f"● {name} terhubung", "#7fd88f") if self.connection else Text(f"● {name} tidak terhubung", "#e06c75")

    # ------------------------------------------------------------ worker
    def _start_worker(self):
        self.info, self.connection = {}, None
        self.process = AssistantProcess(
            self.repo_root, lambda *message: self.post_message(self.FromWorker(*message)),
            self.options, self.histories, self.worker_argv)

    @on(FromWorker)
    async def _heard(self, message):
        if message.process is not self.process or self._ending():
            return                      # the last words of a process that was replaced
        kind, value = message.kind, message.value
        if kind == "text":
            if self.turn:
                self.turn.add(value)
            else:
                self.last_words = (self.last_words + value)[-4000:]
            return
        if kind == "exit":
            await self._lost(value)
            return
        what = value["type"]
        if what == "ready":
            self.info, self.pins = value, value["pins"]
        elif what == "connection":
            self.connection = value["ok"]
        elif what == "failed":
            self.last_words += value["error"]
        elif what in ("job", "refused"):
            self._job(value)
        elif what == "done":
            self.histories, self.pins = value["histories"], value["pins"]
            await self._finish("dihentikan" if value["stopped"] else "", value["messages"])
        self._draw()

    async def _lost(self, code):
        """The worker ended by itself."""
        self.process = None
        words = clean(self.last_words)
        self.last_words = ""
        ready, turn = bool(self.info), self.turn
        for card in self.query(Card):
            if card.state in ("asking", "starting", "running"):
                card.close("Program asisten berhenti sebelum ini selesai.")
        if turn:
            await self._finish("gagal", [{"kind": "error", "text": f"{words}\nProgram asisten berhenti (kode {code}).".strip()}])
        else:
            self.notify(words[-600:] or f"kode {code}", title="Program asisten berhenti", severity="error", timeout=20, markup=False)
        if ready and not self.leaving:  # one that never got ready would fail again
            self._start_worker()
        self._draw()

    async def _finish(self, note, messages=()):
        turn, self.turn, self.stop_at = self.turn, None, None
        if turn is None:
            return
        if self.leaving:
            self.exit(clean(turn.raw))
            return
        if any(m.get("clear") for m in messages):
            for old in self.query(Turn):
                if old is not turn and not any(card.state == "running" for card in old.query(Card)):
                    await old.remove()
            self.graph, self.fresh = self.graphs.new(), False
            self.query_one(GraphPanel).open(self.graph)
        await turn.finish(list(messages), note)
        if self._ending():
            return
        found = [m.get("title") or "" for m in messages] + [m["text"] for m in messages if m["kind"] == "assistant"]
        self._add_result(turn, "\n".join(found), [t for m in messages for t in m.get("tools") or []])
        self._draw()
        self.call_after_refresh(self._to_end)

    # ------------------------------------------------------------ graph
    def _add_to_graph(self, turn, kind):
        """A prompt that continues earlier work goes to the graph of that work, also after a restart."""
        text, graph, parent = turn.line, None, None
        if text.split()[0] == "/code" and (run := continued_run(text[len("/code"):], self.graphs.runs_dir)):
            graph, parent = self.graphs.with_run(run, self.graph)
        elif self.fresh:
            graph, parent = self.graphs.with_file(find_paths(text))
        self.fresh = False
        if graph and graph is not self.graph:
            self.graph = graph
            first = " ".join(graph.prompts[0]["text"].split())
            self.notify(f"Graph dilanjutkan dari: {first[:80]}", markup=False)
        turn.graph, turn.node = self.graph, f"{self.session}.{turn.number}"
        self.graph.add_prompt(turn.node, text, kind, parent)
        self.graphs.save(self.graph)
        self.query_one(GraphPanel).open(self.graph)     # the newest prompt is the marked one again

    def _add_result(self, turn, output, tools=()):
        if turn.graph:                  # may be another one than the graph on the screen
            turn.graph.add_result(turn.node, output, tools)
            self.graphs.save(turn.graph)
            self.query_one(GraphPanel).refresh()

    async def _tick(self):
        if self._ending():
            return
        for card in self.query(Card):
            card.tick()
        if not self.turn:
            return
        self.frame += 1
        note = "menghentikan" if self.stop_at else "menunggu jawaban" if self.info else "menyiapkan asisten"
        self.turn.draw_running("⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"[self.frame % 10], note)
        self._to_end(force=False)
        if self.stop_at and time.monotonic() > self.stop_at:
            if self._working_cards():         # ending the program would end that work too
                self.stop_at = None
                self.notify("Jawaban ini belum bisa dihentikan tanpa ikut mematikan pekerjaan yang berjalan.", severity="warning")
                return
            self.process.kill()
            self._start_worker()
            await self._finish("dihentikan paksa")

    # ------------------------------------------------------------ cards
    def _card(self):
        """The newest card that still asks."""
        return next((card for card in reversed(self.query(Card)) if card.state == "asking"), None)

    def _working_cards(self):
        return [card for card in self.query(Card) if card.state in ("starting", "running")]

    @on(Card.Decided)
    def _decided(self, event):
        card = event.card
        if card.state == "running":
            self.process.cancel(card.job["id"])
        elif card.state == "asking" and event.go:
            card.start()
            self.process.confirm(card.key)
        elif card.state == "asking":
            card.close("Dibatalkan, tidak dijalankan.")
        self.prompt.focus()
        self._draw()

    def _job(self, event):
        card = next((c for c in self.query(Card) if c.key == event["card"]), None)
        if card is None:
            return
        if event["type"] == "refused":
            card.close(f"Tidak dijalankan: {event['error']}")
            return
        status = event["status"]
        card.show(status)
        if status["state"] != "running":
            turn = next(a for a in card.ancestors if isinstance(a, Turn))
            self._add_result(turn, clean(status.get("text") or ""))
        self._to_end(force=False)

    @on(Entries.Opened)
    async def _entry_opened(self, event):
        await self._sent(Prompt.Sent(event.command))

    def _to_end(self, force=True):
        if self._ending():
            return
        turns = self.query_one("#turns", VerticalScroll)
        if force or turns.max_scroll_y - turns.scroll_y < 4:
            turns.scroll_end(animate=False)

    # ------------------------------------------------------------ prompt
    @on(Prompt.Sent)
    async def _sent(self, message):
        text = message.text.strip()
        card = self._card()
        if not text:
            if card and time.monotonic() - card.shown_at > CARD_SECONDS:
                card.post_message(Card.Decided(card, True))
            return
        if self.turn:
            self.notify("Masih menunggu jawaban. Tekan Esc untuk menghentikannya.", severity="warning")
            return
        name = text.split()[0]
        if name in ("/ask", "/agent"):
            self.mode = "agent" if name == "/agent" else "chat"
            text = text[len(name):].strip()
            if not text:                # the prompt itself has several lines, so these only switch
                self.prompt.fill("")
                self._draw()
                return
            name = text.split()[0]
        if _COMMAND.fullmatch(name) and name not in self.commands:
            self.notify(f"{name} tidak dikenal. Ketik / untuk melihat daftarnya.", severity="warning", markup=False)
            return
        if text == "/quit" and self._working_cards():
            self.notify("Masih ada pekerjaan yang berjalan. Hentikan dulu dengan Esc.", severity="warning")
            return
        if self.process is None:
            self._start_worker()        # the last start failed; the user may have repaired the cause
        self.leaving = text == "/quit"
        self.prompt.old.append(text)
        self.prompt.place = len(self.prompt.old)
        self.prompt.fill("")
        self.number += 1
        self.turn = Turn(self.number, text, self.mode)
        if text not in ("/clear", "/quit"):
            self._add_to_graph(self.turn, "command" if _COMMAND.fullmatch(name) else self.mode)
        await self.query_one("#turns").mount(self.turn)
        self.process.ask(text, self.mode)
        self._draw()
        self.call_after_refresh(self._to_end)

    @on(TextArea.Changed, "#prompt")
    def _typed(self):
        text = self.prompt.text
        self.menu.clear_options()
        if _COMMAND.fullmatch(text) or text == "/":
            names = [n for n in self.commands if n.startswith(text)]
            names += [n for n in self.commands if text[1:] in n and n not in names]
            width = max(map(len, self.commands)) + 2
            for name in names:
                usage, about, where = self.commands[name]
                row = Text(no_wrap=True, overflow="ellipsis").append(name.ljust(width), "bold")
                row.append(about + ("" if where == "chat" else "  (minta konfirmasi)"), "dim")
                self.menu.add_option(Option(row, id=name))
        self.menu.display = self.menu.option_count > 0
        if self.menu.display:
            self.menu.highlighted = 0

    def take_command(self, send):
        """Put the marked command in the prompt; Enter on a fully typed name sends it."""
        name = self.menu.get_option_at_index(self.menu.highlighted or 0).id
        complete = self.prompt.text == name
        self.menu.display = False
        if send and complete:
            self.prompt.post_message(Prompt.Sent(name))
        else:
            self.prompt.fill(name + " ")

    @on(OptionList.OptionSelected, "#menu")
    def _clicked(self, event):
        self.prompt.fill(event.option.id + " ")
        self.prompt.focus()

    # ------------------------------------------------------------ keys
    def action_switch_mode(self):
        self.mode = "agent" if self.mode == "chat" else "chat"
        self._draw()

    def action_commands(self):
        self.prompt.fill("/")

    def action_graph(self):
        self.graph_wanted = not self.graph_wanted
        if self.graph_wanted and self.size.width < GRAPH_WIDTH:
            self.notify(f"Lebarkan jendela sampai {GRAPH_WIDTH} kolom untuk melihat graph.", severity="warning")
        self._draw()

    def action_zoom(self, steps):
        panel = self.query_one(GraphPanel)
        panel.zoom_by(steps) if steps else panel.reset_view()

    @on(GraphPanel.Chosen)
    def _node_chosen(self, message):
        """A click on a prompt in the graph brings its place in the conversation up."""
        for turn in self.query(Turn):
            if message.node == f"prompt:{turn.node}":
                turn.scroll_visible(top=True, animate=False)
        self.prompt.focus()

    def action_scroll(self, pages):
        turns = self.query_one("#turns", VerticalScroll)
        turns.scroll_relative(y=pages * max(1, turns.size.height - 2), animate=False)

    def action_stop(self):
        if self.menu.display:
            self.menu.display = False
        elif self.turn:
            if self.stop_at is None:
                self.stop_at = time.monotonic() + STOP_SECONDS
                self.process.stop()
        elif card := self._card() or next(iter(reversed(self._working_cards())), None):
            card.post_message(Card.Decided(card, False))

    async def action_new(self):
        await self._sent(Prompt.Sent("/clear"))

    def action_leave(self):
        selected = self.screen.get_selected_text()
        if selected:
            self.copy_to_clipboard(selected)
            self.screen.clear_selection()
            self.notify("Teks disalin.")
        elif self.prompt.text:
            self.prompt.fill("")
        elif self.turn and not self.leaving:
            self.action_stop()
        elif self._working_cards() and time.monotonic() > self.leave_until:
            self.leave_until = time.monotonic() + LEAVE_SECONDS
            self.notify("Masih ada pekerjaan yang berjalan. Tekan Ctrl+C sekali lagi untuk menghentikannya dan keluar.",
                        severity="warning", timeout=LEAVE_SECONDS)
        else:
            self.exit("")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m src.main terminal", description="Tampilan terminal; opsinya sama dengan halaman web.")
    parser.add_argument("--root", action="append", default=[], help="folder tambahan yang boleh dibaca (boleh berulang)")
    for name in ("data", "models", "runs", "registry", "graph", "vault"):
        parser.add_argument("--" + name)
    parser.add_argument("--no-agent", action="store_true", help="hanya perintah /, tanpa agent")
    parser.add_argument("--no-run", action="store_true", help="jangan tawarkan menjalankan perintah")
    args = parser.parse_args(sys.argv[1:] if argv is None else list(argv))
    options = {"extra_roots": args.root, "agent": not args.no_agent, "run": not args.no_run,
               "data_dir": args.data, "models_dir": args.models, "runs_dir": args.runs,
               "registry_dir": args.registry, "graph_dir": args.graph, "vault_dir": args.vault}
    words = AssistantApp(options=options).run()
    if words:
        print(words)
    return 0
