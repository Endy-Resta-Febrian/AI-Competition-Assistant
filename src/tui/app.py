"""Full-screen terminal view, in the style of OpenCode.

``python -m src.main tui`` or ``python -m src.tui``

The assistant itself runs in ``src.tui.worker``; this file only draws. All
commands of the plain terminal work here, because the same program runs them.
The conversation is on the left. The graph on the right follows it by itself.
"""

import os
import re
import time

from rich.text import Text
from textual import events, on
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.message import Message
from textual.theme import Theme
from textual.widgets import Markdown, OptionList, Static, TextArea
from textual.widgets.option_list import Option

from src.orchestrator.help_text import HELP_TEXT
from src.tui.client import AssistantProcess
from src.tui.graph import GraphPanel, SessionGraph
from src.tui.output import clean, split_answer
from src.ui.chat import terminal_commands
from src.ui.state import default_repo_root

LOGO = """\
▄▀█ █ █▀▀ ▄▀█
█▀█ █ █▄▄ █▀█"""

THEME = Theme(name="aica", dark=True, primary="#e8a87c", secondary="#6ea8fe", accent="#b692f6",
              success="#7fd88f", warning="#f5c26b", error="#e06c75", foreground="#e6e6e6",
              background="#0b0b0c", surface="#141416", panel="#1d1d20")

VIEW_COMMANDS = {
    "/new": "Mulai sesi baru (riwayat chat dan agent dihapus)",
    "/quit": "Perbarui vault lalu keluar",
}
MODES = {"chat": "Chat", "agent": "Agent"}
GRAPH_WIDTH = 90                # narrower terminals hide the graph
RUNNING_LINES = 200             # lines shown while a command is still printing
MAX_OUTPUT = 200_000            # characters kept of one command
STOP_SECONDS = 4                # time a command gets to stop by itself
_COMMAND = re.compile(r"/[a-z][a-z0-9_-]*")


def duration(seconds):
    minutes, rest = divmod(int(seconds), 60)
    return f"{minutes} menit {rest} detik" if minutes else f"{rest} detik"


def command_list(repo_root):
    """{name: description} of the commands of the plain terminal, plus those of this view."""
    commands = terminal_commands(repo_root)
    commands.pop("/quit", None)         # comes back at the end of the list
    for name, text in re.findall(r"^  (/[a-z-]+) {2,}(\S.*)$", HELP_TEXT, re.MULTILINE):
        if name in commands:
            commands[name] = text
    return {**commands, **VIEW_COMMANDS}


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


class Turn(Vertical):
    """One prompt and everything that came back for it."""

    def __init__(self, number, line, mode):
        super().__init__(classes="turn")
        self.number, self.line, self.mode = number, line, mode
        self.raw, self.began, self.changed = "", time.monotonic(), False

    def compose(self) -> ComposeResult:
        yield Static(Text(self.line), classes=f"asked {self.mode}")
        yield Static("", classes="printed", markup=False)
        yield Static("", classes="state", markup=False)

    def add(self, text):
        self.raw = (self.raw + text)[-MAX_OUTPUT:]
        self.changed = True

    def draw_running(self, frame, note):
        if self.changed:
            self.changed = False
            shown = "\n".join(clean(self.raw).split("\n")[-RUNNING_LINES:])
            self.query_one(".printed", Static).update(Text(shown))
        self.query_one(".state", Static).update(Text(f"{frame} {note} {duration(time.monotonic() - self.began)}"))

    async def finish(self, note):
        parts = split_answer(self.raw)
        self.query_one(".printed", Static).update(Text(parts.before))
        state = self.query_one(".state", Static)
        for name, status in parts.tools:
            good = status == "success"
            await self.mount(Static(Text(f"{'✓' if good else '✗'} {name}"), classes="tool" if good else "tool bad"),
                             before=state)
        if parts.answer:
            await self.mount(Markdown(parts.answer, classes="answer", open_links=False), before=state)
        speaker = self.line.split()[0] if self.line.startswith("/") else MODES[self.mode]
        state.update(Text(f"▣ {parts.speaker or speaker} · {note}"))
        return [name for name, _ in parts.tools]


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

    def __init__(self, repo_root=None, worker_argv=None):
        super().__init__()
        self.repo_root = str(repo_root or default_repo_root())
        self.worker_argv = worker_argv
        self.commands = command_list(self.repo_root)
        self.process = None
        self.histories = {}
        self.info, self.connection = {}, None
        self.mode, self.turn = "chat", None
        self.question = None            # the prompt of a command that waits for an answer
        self.stop_at, self.leaving = None, False
        self.graph, self.graph_wanted, self.number = SessionGraph(self.repo_root), True, 0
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
            self.process.kill()

    def _draw(self):
        """Everything around the conversation."""
        chat, agent = self.info.get("chat_model"), self.info.get("agent_model")
        model = (chat if self.mode == "chat" else agent) or ("menyiapkan..." if not self.info else "tidak aktif")
        panel = self.query_one(GraphPanel)
        self.prompt_box = self.query_one("#ask")
        self.prompt_box.set_class(self.mode == "agent", "agent")
        self.prompt_box.set_class(self.question is not None, "question")
        started = bool(self.query(Turn))
        self.query_one("#welcome").display = not started
        self.query_one("#turns").display = started
        panel.display = started and self.graph_wanted and self.size.width >= GRAPH_WIDTH

        line = Text()
        if self.question is not None:
            line.append("Dijawab untuk perintah: ", "bold #f5c26b").append(clean(self.question) or "masukan")
        else:
            line.append(MODES[self.mode], "bold #6ea8fe" if self.mode == "chat" else "bold #b692f6")
            line.append(f"  {model}")
            line.append("  ").append_text(self._connection_text())
        self.query_one("#mode", Static).update(line)

        keys = [("esc", "hentikan")] if self.turn and self.question is None else [("tab", "ganti mode")]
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
            self.histories, self.worker_argv)

    @on(FromWorker)
    async def _heard(self, message):
        if message.process is not self.process:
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
            self.info = value
        elif what == "connection":
            self.connection = value["ok"]
        elif what == "failed":
            self.last_words += value["error"]
        elif what == "input":
            self.question = value["prompt"]
        elif what == "done":
            self.histories = value["histories"]
            await self._finish("dihentikan" if value["stopped"] else "")
        self._draw()

    async def _lost(self, code):
        """The worker ended by itself."""
        self.process = None
        words = clean(self.last_words)
        self.last_words = ""
        ready, turn = bool(self.info), self.turn
        if turn:
            turn.add(f"\n{words}\nProgram asisten berhenti (kode {code}).")
            await self._finish("gagal")
        else:
            self.notify(words[-600:] or f"kode {code}", title="Program asisten berhenti", severity="error", timeout=20, markup=False)
        if ready and not self.leaving:  # one that never got ready would fail again
            self._start_worker()
        self._draw()

    async def _finish(self, note):
        turn, self.turn = self.turn, None
        self.question, self.stop_at = None, None
        if turn:
            took = duration(time.monotonic() - turn.began)
            tools = await turn.finish(f"{note} · {took}" if note else took)
            self.graph.add_result(turn.number, clean(turn.raw), tools)
            self.query_one(GraphPanel).refresh()
            self._to_end()
        if self.leaving:
            self.exit(clean(turn.raw) if turn else "")

    async def _tick(self):
        if not self.turn:
            return
        self.frame += 1
        note = "menghentikan" if self.stop_at else "menunggu jawaban Anda" if self.question is not None else (
            "berjalan" if self.info else "menyiapkan asisten")
        self.turn.draw_running("⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"[self.frame % 10], note)
        self._to_end(force=False)
        if self.stop_at and time.monotonic() > self.stop_at:
            # It did not react, for example inside a library or while the model is thinking.
            self.process.kill()
            self._start_worker()
            await self._finish("dihentikan paksa")
            self._draw()

    def _to_end(self, force=True):
        turns = self.query_one("#turns", VerticalScroll)
        if force or turns.max_scroll_y - turns.scroll_y < 4:
            turns.scroll_end(animate=False)

    # ------------------------------------------------------------ prompt
    @on(Prompt.Sent)
    async def _sent(self, message):
        text = message.text.strip()
        if self.question is not None:
            self.turn.add(f"{message.text}\n")
            self.process.reply(message.text)
            self.question = None
            self.prompt.fill("")
            self._draw()
            return
        if not text:
            return
        if self.turn:
            self.notify("Masih ada yang berjalan. Tekan Esc untuk menghentikannya.", severity="warning")
            return
        name = text.split()[0]
        if text in ("/ask", "/agent"):  # the prompt itself has several lines, so these only switch
            self.mode = "agent" if text == "/agent" else "chat"
            self.prompt.fill("")
            self._draw()
            return
        if _COMMAND.fullmatch(name) and name not in self.commands:
            self.notify(f"{name} tidak dikenal. Ketik / untuk melihat daftarnya.", severity="warning", markup=False)
            return
        if text == "/new":
            await self.action_new()
            return
        if self.process is None:
            self._start_worker()        # the last start failed; the user may have repaired the cause
        self.leaving = text == "/quit"
        self.prompt.old.append(text)
        self.prompt.place = len(self.prompt.old)
        self.prompt.fill("")
        agent = self.mode == "agent" and not text.startswith("/")
        self.number += 1
        self.turn = Turn(self.number, text, "agent" if agent else "chat")
        kind = "command" if _COMMAND.fullmatch(name) else "agent" if agent else "chat"
        self.graph.add_prompt(self.number, text, kind)
        self.query_one(GraphPanel).show()       # the newest prompt is the marked one again
        await self.query_one("#turns").mount(self.turn)
        self.process.run(f"/agent {text}" if agent else text)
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
                row = Text(no_wrap=True, overflow="ellipsis").append(name.ljust(width), "bold")
                self.menu.add_option(Option(row.append(self.commands[name], "dim"), id=name))
        self.menu.display = self.menu.option_count > 0 and self.question is None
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
        if self.question is None:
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
            if message.node == f"prompt:{turn.number}":
                turn.scroll_visible(top=True, animate=False)
        self.prompt.focus()

    def action_scroll(self, pages):
        turns = self.query_one("#turns", VerticalScroll)
        turns.scroll_relative(y=pages * max(1, turns.size.height - 2), animate=False)

    def action_stop(self):
        if self.menu.display:
            self.menu.display = False
        elif self.turn and self.stop_at is None:
            self.stop_at = time.monotonic() + STOP_SECONDS
            self.process.stop()

    async def action_new(self):
        if self.turn:
            self.notify("Hentikan dulu yang sedang berjalan (Esc).", severity="warning")
            return
        self.prompt.fill("")
        await self.query(Turn).remove()
        self.graph.clear()
        self.query_one(GraphPanel).reset_view()
        if any(self.histories.values()):
            self.histories = {}
            self.process.kill()
            self._start_worker()
        self._draw()

    def action_leave(self):
        selected = self.screen.get_selected_text()
        if selected:
            self.copy_to_clipboard(selected)
            self.screen.clear_selection()
            self.notify("Teks disalin.")
        elif self.prompt.text:
            self.prompt.fill("")
        elif self.turn and not self.leaving:
            self.action_stop()          # never throw a running training away by leaving
        else:
            self.exit("")


def main(repo_root=None):
    words = AssistantApp(repo_root).run()
    if words:
        print(words)
    return 0
