"""The parts of the conversation: a prompt, its answers, and cards that ask before they run."""

import time

from rich.text import Text
from textual import on
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.message import Message
from textual.widgets import Markdown, OptionList, Static
from textual.widgets.option_list import Option

from src.tui.output import clean, picture
from src.ui.chat import _size

MODES = {"agent": "Agent", "chat": "Kode"}
STATES = {"running": "berjalan", "done": "selesai", "failed": "gagal", "timeout": "melewati batas waktu",
          "cancelled": "dihentikan"}
RUNNING_LINES = 200             # lines shown of a command that is still printing
MAX_OUTPUT = 200_000            # characters kept


def duration(seconds):
    minutes, seconds = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return (f"{hours} jam " if hours else "") + (f"{minutes} menit " if minutes or hours else "") + f"{seconds} detik"


class Entries(OptionList):
    """The rows of /ls and /find; a click opens one."""

    class Opened(Message):
        def __init__(self, command):
            super().__init__()
            self.command = command

    can_focus = False

    def __init__(self, entries):
        rows = []
        for entry in entries:
            folder = entry["type"] == "dir"
            row = Text(no_wrap=True, overflow="ellipsis")
            row.append(entry["name"] + ("/" if folder else ""), "bold #6ea8fe" if folder else "")
            rows.append(Option(row.append(f"  {_size(entry.get('size'))}", "#808080")))
        super().__init__(*rows, classes="entries", markup=False)
        self.entries = entries

    def on_option_list_option_selected(self, event):
        event.stop()
        entry = self.entries[event.option_index]
        path = f'"{entry["path"]}"' if " " in entry["path"] else entry["path"]
        self.post_message(self.Opened(("/ls " if entry["type"] == "dir" else "/read ") + path))


class Choice(Static):
    """A word that can be clicked."""

    class Pressed(Message):
        def __init__(self, name):
            super().__init__()
            self.name = name

    def on_click(self):
        self.post_message(self.Pressed(self.name))


class Card(Vertical):
    """Asks before something runs, then shows how it goes."""

    class Decided(Message):
        def __init__(self, card, go):
            super().__init__()
            self.card, self.go = card, go

    def __init__(self, key, text):
        super().__init__(classes="card")
        self.key, self.text = key, text
        self.state = "asking"           # asking, starting, one of STATES, or closed
        self.job, self.shown_at, self.began = None, time.monotonic(), None

    def compose(self) -> ComposeResult:
        yield Static("", classes="title", markup=False)
        yield Static(Text(self.text), classes="body", markup=False)
        with Horizontal(classes="choices"):
            yield Choice(" Jalankan (Enter) ", name="go", classes="go")
            yield Choice(" Batal (Esc) ", name="no", classes="no")
            yield Choice(" Hentikan (Esc) ", name="stop", classes="no")

    def on_mount(self):
        self.query_one(".title").display = False
        self._choices("go", "no")

    def _choices(self, *names):
        for choice in self.query(Choice):
            choice.display = choice.name in names
        self.query_one(".choices").display = bool(names)

    @on(Choice.Pressed)
    def _pressed(self, event):
        event.stop()
        self.post_message(self.Decided(self, event.name == "go"))

    def _say(self, text):
        self.query_one(".body", Static).update(Text(text))

    def start(self):
        self.state, self.began = "starting", time.monotonic()
        self._choices()
        self._title("dimulai")

    def close(self, text):
        self.state = "closed"
        self._choices()
        self.query_one(".title").display = False
        self._say(text)

    def _title(self, state, seconds=None):
        title = self.query_one(".title", Static)
        title.display = True
        took = duration(time.monotonic() - self.began if seconds is None else seconds)
        name = self.job["command"] if self.job else self.text.split("\n")[0]
        title.update(Text(f"{name}  [{state}] · {took}"))

    def tick(self):
        if self.state in ("starting", "running"):
            self._title("dimulai" if self.state == "starting" else STATES["running"])

    def show(self, status):
        self.job, self.state = status, status["state"]
        text = clean(status.get("text") or "")
        running = self.state == "running"
        if running:
            text = "\n".join(text.split("\n")[-RUNNING_LINES:])
        self._choices(*(["stop"] if running else []))
        code = status.get("exit_code")
        self._title(STATES.get(self.state, self.state) + (f", kode {code}" if code is not None else ""),
                    None if running else status.get("elapsed"))
        self.set_class(self.state in ("failed", "timeout"), "bad")
        self._say(text or "(belum ada keluaran)")


def parts(message):
    """The widgets for one message of the chat session."""
    kind, text = message["kind"], message.get("text") or ""
    title = message.get("title")
    head = [Static(Text(title), classes="title", markup=False)] if title else []
    if kind == "confirm":
        return [Card(message["confirm_id"], text)]
    if kind == "list":
        rows = message.get("entries") or []
        return [Static(Text(text), classes="title", markup=False)] + ([Entries(rows)] if rows else [])
    if kind in ("file", "text"):
        return head + [VerticalScroll(Static(Text(clean(text)), markup=False), classes="file", can_focus=False)]
    if kind == "image":
        views = [picture(uri) for uri in message.get("thumbs") or []]
        return head + [Static(view, classes="picture") for view in views if view] + [
            Markdown(text, classes="answer", open_links=False)]
    if kind == "assistant":
        used = message.get("tools") or []
        tools = [Static(Text("alat: " + ", ".join(used)), classes="tool", markup=False)] if used else []
        return tools + [Markdown(text, classes="answer", open_links=False)]
    return [Static(Text(text), classes="notice bad" if kind == "error" else "notice", markup=False)]


class Turn(Vertical):
    """One prompt and everything that came back for it."""

    def __init__(self, number, line, mode):
        super().__init__(classes="turn")
        self.number, self.line, self.mode = number, line, mode
        self.raw, self.messages = "", []
        self.graph, self.node = None, None      # where the prompt is in the graph
        self.began = time.monotonic()

    def compose(self) -> ComposeResult:
        yield Static(Text(self.line), classes=f"asked {self.mode}", markup=False)
        yield Static(Text(clean(self.raw)), classes="printed", markup=False)
        yield Static("", classes="state", markup=False)

    def add(self, text):
        """Something the program printed, such as which model is being loaded."""
        self.raw = (self.raw + text)[-MAX_OUTPUT:]
        for printed in self.query(".printed").results(Static):      # none while this is still being mounted
            printed.update(Text(clean(self.raw)))

    def draw_running(self, frame, note):
        for state in self.query(".state").results(Static):
            state.update(Text(f"{frame} {note} {duration(time.monotonic() - self.began)}"))

    async def finish(self, messages, note):
        self.messages = messages
        state = self.query_one(".state", Static)
        for message in messages:
            await self.mount(*parts(message), before=state)
        speaker = self.line.split()[0] if self.line.startswith("/") else MODES[self.mode]
        took = duration(time.monotonic() - self.began)
        state.update(Text(f"▣ {speaker} · " + (f"{note} · " if note else "") + took))
