"""The graph next to the conversation: prompts, and what connects them.

Every prompt is a node. It is linked to the prompt before it, to the files it
names, to the tools the agent used, to the files its output names, and to a
topic when another prompt uses the same word. A prompt that continues earlier
work is linked to that work instead of the prompt before it.
``src.tui.graph_store`` keeps the graphs.
"""

import math
import os
import re
from collections import Counter

from rich.text import Text
from textual.message import Message
from textual.widget import Widget

COLORS = {"chat": "#6ea8fe", "agent": "#b692f6", "command": "#e8a87c", "file": "#7fd88f", "tool": "#f5c26b",
          "topic": "#d0d0d0"}
LEGEND = (("agent", "agent"), ("chat", "kode"), ("command", "perintah"), ("file", "file"), ("tool", "tool"),
          ("topic", "topik"))
MAX_PROMPTS = 25                # older prompts leave the graph, except the first
MAX_OUTPUT_FILES = 5
MIN_WORD = 4
STOP_WORDS = frozenset("""
    yang untuk dengan dari pada adalah atau juga akan bisa dapat sudah belum tidak bukan jangan agar supaya karena
    kalau jika maka saja lalu kemudian setelah sebelum antara dalam seperti lebih paling sangat semua setiap beberapa
    apakah bagaimana mengapa kenapa kapan dimana mana siapa berapa tolong coba buat buatkan jelaskan berikan tampilkan
    lanjutkan lanjutin lanjut continue tambah tambahkan
    lihat cari kasih saya kamu anda kita kami mereka itulah inilah tersebut tadi sekarang lagi masih hanya cara yaitu
    this that these those with from into have does what when where which while about there their then than them your
    will would could should please make show tell give explain create using used some more most only also just like
""".split())
_QUOTED = re.compile(r'"([^"\n]+)"' + r"|'([^'\n]+)'")
_FILE = re.compile(r"[^\\/]\.[A-Za-z][A-Za-z0-9]{1,6}$")
_CODE_RUN = re.compile(r"^Skrip\s*:.*[\\/]([\w-]+)[\\/]script\.py\s*$", re.MULTILINE)     # printed by /code
_WORD = re.compile(r"[^\W\d_]{%d,}" % MIN_WORD)


def find_paths(text):
    """Paths in the order they are written. A leading /command is not a path."""
    text = re.sub(r"^/[a-z][a-z0-9_-]*(?=\s|$)", "", text)
    found = [a or b for a, b in _QUOTED.findall(text)]
    found += [token.strip("()[]{}<>,;:!?*`").rstrip(".") for token in _QUOTED.sub(" ", text).split()]
    paths = []
    for value in found:
        if "://" in value or value in paths or len(value) > 400:
            continue
        rooted = re.match(r"[A-Za-z]:[\\/]|\\\\|/[^/\s]+/|~[\\/]|\.{1,2}[\\/]", value)
        if rooted or _FILE.search(value):
            paths.append(value)
    return paths


def _words(text):
    """Words that may become a topic, without paths, options and the command name."""
    for path in find_paths(text):
        text = text.replace(path, " ")
    text = re.sub(r"(?:^|\s)(?:--?|/)[\w-]+", " ", text)
    return {word for word in (w.lower() for w in _WORD.findall(text)) if word not in STOP_WORDS}


def _short(text, size=18):
    text = " ".join(text.split())
    return text if len(text) <= size else text[:size - 1] + "…"


class SessionGraph:
    """Nodes and edges, and a position for each node that settles step by step."""

    def __init__(self, root="."):
        self.root = root
        self.prompts = []               # {"id", "kind", "text", "links": [(kind, key, label)], "parent": id, "runs": [/code folder]}
        self.nodes, self.edges, self.places = {}, [], {}
        self.heat = 0.0

    # ------------------------------------------------------------ content
    def restore(self, prompts):
        """Take over saved prompts; KeyError or TypeError when they are not complete."""
        self.prompts = [{"id": str(p["id"]), "kind": p["kind"] if p["kind"] in COLORS else "command", "text": str(p["text"]),
                         "links": [(str(kind), str(key), str(label)) for kind, key, label in p["links"] if kind in COLORS],
                         "parent": p["parent"], "runs": list(p["runs"])} for p in prompts]
        self._build()

    def add_prompt(self, number, text, kind, parent=None):
        """``parent`` is the prompt that this one continues; without it that is the one before."""
        links = [self._file(path) for path in find_paths(text)]
        self.prompts.append({"id": f"prompt:{number}", "kind": kind, "text": text, "links": links, "parent": parent, "runs": []})
        if len(self.prompts) > MAX_PROMPTS:
            del self.prompts[1]
        self._build()

    def _prompt(self, number):
        return next((p for p in self.prompts if p["id"] == f"prompt:{number}"), None)

    def add_files(self, number, paths, run):
        """The files of a /code run that was made elsewhere."""
        prompt = self._prompt(number)
        prompt["links"] += [link for link in dict.fromkeys(map(self._file, paths)) if link not in prompt["links"]]
        prompt["runs"].append(run)
        self._build()

    def add_result(self, number, output, tools=()):
        """What came back: tools of the agent, and files that really exist."""
        prompt = self._prompt(number)
        if prompt is None:
            return
        if prompt["text"].startswith("/code"):
            prompt["runs"] += [run for run in _CODE_RUN.findall(output) if run not in prompt["runs"]]
        links = [("tool", name, name) for name in tools]
        output = re.sub(r"^\[(?:model|run_log|agent)\].*$", "", output, flags=re.MULTILINE)    # notes about the program itself
        files = [self._file(path) for path in find_paths(output)[:200]]
        links += [f for f in files if os.path.isfile(f[1]) and f not in prompt["links"]][:MAX_OUTPUT_FILES]
        prompt["links"] += [link for link in dict.fromkeys(links) if link not in prompt["links"]]
        self._build()

    @staticmethod
    def full_path(root, path):
        return os.path.normpath(os.path.join(root, os.path.expanduser(path)))

    def _file(self, path):
        return "file", self.full_path(self.root, path), re.split(r"[\\/]", path.rstrip("\\/"))[-1] or path

    def _build(self):
        nodes, edges = {}, []
        counted = Counter(word for p in self.prompts for word in _words(p["text"]))
        for index, prompt in enumerate(self.prompts):
            nodes[prompt["id"]] = {"kind": prompt["kind"], "label": _short(prompt["text"]), "title": prompt["text"]}
            if index:
                before = prompt["parent"] if prompt["parent"] in nodes else self.prompts[index - 1]["id"]
                edges.append((before, prompt["id"]))
            links = prompt["links"] + [("topic", w, w) for w in sorted(_words(prompt["text"])) if counted[w] > 1]
            for kind, key, label in links:
                node = f"{kind}:{os.path.normcase(key) if kind == 'file' else key}"
                nodes.setdefault(node, {"kind": kind, "label": _short(label), "title": key})
                if (prompt["id"], node) not in edges:
                    edges.append((prompt["id"], node))
        if nodes.keys() != self.nodes.keys() or edges != self.edges:
            self.heat = 1.0
        self.nodes, self.edges = nodes, edges
        self._place_new()

    # ------------------------------------------------------------ layout
    def _place_new(self):
        self.places = {node: place for node, place in self.places.items() if node in self.nodes}
        for count, node in enumerate(self.nodes):
            if node in self.places:
                continue
            near = [self.places[a if b == node else b] for a, b in self.edges
                    if node in (a, b) and (a if b == node else b) in self.places]
            x, y = near[0] if near else (0.0, 0.0)
            angle = count * 2.399963       # the golden angle spreads the new nodes around their neighbour
            self.places[node] = (x + math.cos(angle), y + math.sin(angle))

    @staticmethod
    def _push(force, a, b, x, y):
        force[a][0] += x
        force[a][1] += y
        force[b][0] -= x
        force[b][1] -= y

    def settle(self, steps=1):
        """Move the nodes a little: all push each other away, edges pull together."""
        names = list(self.nodes)
        for _ in range(steps):
            if self.heat < 0.02:
                self.heat = 0.0
                return
            force = {name: [-0.03 * self.places[name][0], -0.03 * self.places[name][1]] for name in names}
            for i, a in enumerate(names):
                ax, ay = self.places[a]
                for b in names[i + 1:]:
                    dx, dy = ax - self.places[b][0], ay - self.places[b][1]
                    push = 0.6 / max(dx * dx + dy * dy, 0.05)
                    self._push(force, a, b, dx * push, dy * push)
            for a, b in self.edges:
                dx, dy = self.places[b][0] - self.places[a][0], self.places[b][1] - self.places[a][1]
                pull = 0.25 * (math.hypot(dx, dy) - 1.5) / (math.hypot(dx, dy) or 1)
                self._push(force, a, b, dx * pull, dy * pull)
            for name in names:
                fx, fy = force[name]
                scale = min(1.0, 0.6 / (math.hypot(fx, fy) or 1)) * self.heat
                self.places[name] = (self.places[name][0] + fx * scale, self.places[name][1] + fy * scale)
            self.heat *= 0.96

    def cells(self, width, height):
        """{node: (column, row)} fitted into the panel."""
        if not self.places:
            return {}
        left, right, top, bottom = 2, max(3, width - 3), 1, max(2, height - 2)
        xs, ys = [p[0] for p in self.places.values()], [p[1] for p in self.places.values()]

        def fit(value, low, high, start, end):
            return (start + end) // 2 if high - low < 0.01 else round(start + (value - low) / (high - low) * (end - start))
        return {node: (fit(x, min(xs), max(xs), left, right), fit(y, min(ys), max(ys), top, bottom))
                for node, (x, y) in self.places.items()}


def _clip(start, end, right, bottom):
    """The part of a line inside the panel, or None; a zoomed graph has lines far outside."""
    (x, y), dx, dy = start, end[0] - start[0], end[1] - start[1]
    first, last = 0.0, 1.0
    for step, room in ((-dx, x), (dx, right - x), (-dy, y), (dy, bottom - y)):
        if step == 0:
            if room < 0:
                return None
        elif step < 0:
            first = max(first, room / step)
        else:
            last = min(last, room / step)
    if first > last:
        return None
    return (x + dx * first, y + dy * first), (x + dx * last, y + dy * last)


class Canvas:
    """Characters with a colour; lines are drawn with braille dots (2 x 4 per character)."""

    DOTS = ((0x01, 0x08), (0x02, 0x10), (0x04, 0x20), (0x40, 0x80))

    def __init__(self, width, height):
        self.width, self.height = width, height
        self.dots, self.text = {}, {}

    def line(self, start, end, bright):
        ends = _clip(start, end, self.width - 1, self.height - 1)
        if ends is None:
            return
        start, end = ends
        x1, y1, x2, y2 = (round(v) for v in (start[0] * 2 + 1, start[1] * 4 + 2, end[0] * 2 + 1, end[1] * 4 + 2))
        steps = max(abs(x2 - x1), abs(y2 - y1), 1)
        for i in range(steps + 1):
            x, y = round(x1 + (x2 - x1) * i / steps), round(y1 + (y2 - y1) * i / steps)
            cell = (x // 2, y // 4)
            bits, was = self.dots.get(cell, (0, False))
            self.dots[cell] = (bits | self.DOTS[y % 4][x % 2], was or bright)

    def write(self, x, y, text, style):
        """False when it does not fit or would cover something."""
        cells = [(x + i, y) for i in range(len(text))]
        if x < 0 or y < 0 or y >= self.height or x + len(text) > self.width or any(c in self.text for c in cells):
            return False
        self.text.update({cell: (char, style) for cell, char in zip(cells, text)})
        return True

    def render(self):
        out = Text(no_wrap=True)
        for y in range(self.height):
            for x in range(self.width):
                if (x, y) in self.text:
                    out.append(*self.text[x, y])
                elif (x, y) in self.dots:
                    bits, bright = self.dots[x, y]
                    out.append(chr(0x2800 + bits), "#8a8a92" if bright else "#45454b")
                else:
                    out.append(" ")
            out.append("\n")
        return out


class View:
    """How the panel looks at the graph: 1.0 shows all of it."""

    SMALLEST, LARGEST, STEP = 0.5, 6.0, 1.25

    def __init__(self):
        self.reset()

    def reset(self):
        self.zoom, self.x, self.y = 1.0, 0.0, 0.0

    def apply(self, cell, width, height):
        return (round((cell[0] - width / 2) * self.zoom + width / 2 + self.x),
                round((cell[1] - height / 2) * self.zoom + height / 2 + self.y))

    def zoom_by(self, steps, width, height, at=None):
        """Zoom in or out; the place ``at`` stays where it is on the screen."""
        zoom = min(self.LARGEST, max(self.SMALLEST, self.zoom * self.STEP ** steps))
        if abs(zoom - 1) < 0.01:
            zoom = 1.0
        x, y = at or (width / 2, height / 2)
        x, y, ratio = x - width / 2, y - height / 2, zoom / self.zoom
        self.x, self.y, self.zoom = x - (x - self.x) * ratio, y - (y - self.y) * ratio, zoom


def draw(graph, width, height, chosen=None, view=None):
    canvas, cells = Canvas(width, height), graph.cells(width, height)
    if view:
        cells = {node: view.apply(cell, width, height) for node, cell in cells.items()}
    if not cells:
        return canvas.render()
    newest = graph.prompts[-1]["id"]
    focus = chosen if chosen in cells else newest
    for a, b in graph.edges:
        canvas.line(cells[a], cells[b], focus in (a, b))
    cells = {node: (x, y) for node, (x, y) in cells.items() if 0 <= x < width and 0 <= y < height}
    for node, (x, y) in cells.items():
        canvas.text[x, y] = ("◉" if node == focus else "●", COLORS[graph.nodes[node]["kind"]])
    # The marked prompt and its neighbours get their label first, then the newest nodes.
    beside = {n for edge in graph.edges if focus in edge for n in edge}
    order = sorted(reversed(list(cells)), key=lambda n: (n != focus, n not in beside))
    for node in order:
        x, y = cells[node]
        label = graph.nodes[node]["label"]
        style = "bold #ffffff" if node == focus else "#c8c8c8" if node in beside else "#808080"
        middle = min(max(0, x - len(label) // 2), max(0, width - len(label)))
        for left, row in ((x + 2, y), (x - 1 - len(label), y), (middle, y + 1), (middle, y - 1)):
            if canvas.write(left, row, label, style):
                break
    return canvas.render()


class GraphPanel(Widget):
    ALLOW_SELECT = False                # dragging moves the graph
    """Shows a ``SessionGraph``. Click a node to read it, use the wheel to zoom, drag to move."""

    class Chosen(Message):
        def __init__(self, node):
            super().__init__()
            self.node = node

    DETAIL = 4                          # rows below the graph
    FRAME = 1 / 15

    def __init__(self, graph, **options):
        super().__init__(**options)
        self.graph, self.chosen, self.view = graph, None, View()
        self._held = self._dragged = False

    def on_mount(self):
        self.set_interval(self.FRAME, self._move)

    def _move(self):
        if self.graph.heat and self.display:
            self.graph.settle(3)
            self.refresh()

    def _room(self):
        return self.content_size.width, max(3, self.content_size.height - self.DETAIL - 3)

    def open(self, graph):
        """Show another graph."""
        if graph is not self.graph:
            self.graph = graph
            graph.heat = 1.0
            self.view.reset()
        self.show()

    def show(self, node=None):
        self.chosen = node
        self.refresh()

    def render(self):
        width, height = self._room()
        out = Text(no_wrap=True, overflow="ellipsis")
        out.append("Graph", "bold").append(f"  {len(self.graph.nodes)} titik", "#808080")
        out.append(f"  zoom {self.view.zoom:.0%}\n", "#808080")
        out.append_text(draw(self.graph, width, height, self.chosen, self.view))
        node = self.graph.nodes.get(self.chosen)
        words = " ".join(node["title"].split()) if node else "Klik titik: lihat isinya. Roda mouse: zoom. Seret: geser. Klik ganda: kembali."
        rows = [words[i:i + width] for i in range(0, len(words), max(1, width))] or [""]
        if len(rows) > self.DETAIL:
            rows = rows[:self.DETAIL]
            rows[-1] = rows[-1][:-1] + "…"
        out.append("\n".join(rows + [""] * (self.DETAIL - len(rows))) + "\n", "#c8c8c8" if node else "#6a6a6a")
        present = {n["kind"] for n in self.graph.nodes.values()}
        for kind, label in LEGEND:
            if kind in present:
                out.append("● ", COLORS[kind]).append(label + " ", "#808080")
        return out

    def zoom_by(self, steps, at=None):
        self.view.zoom_by(steps, *self._room(), at)
        self.refresh()

    def reset_view(self):
        self.view.reset()
        self.refresh()

    def _wheel(self, event, steps):
        event.stop()
        event.prevent_default()
        place = event.get_content_offset(self)
        self.zoom_by(steps, (place.x, place.y - 1) if place else None)

    def on_mouse_scroll_up(self, event):
        self._wheel(event, 1)

    def on_mouse_scroll_down(self, event):
        self._wheel(event, -1)

    def on_mouse_down(self, event):
        self._held, self._dragged = True, False
        self.capture_mouse()

    def on_mouse_move(self, event):
        if self._held and (event.delta_x or event.delta_y):
            self._dragged = True
            self.view.x += event.delta_x
            self.view.y += event.delta_y
            self.refresh()

    def on_mouse_up(self, event):
        self._held = False
        self.release_mouse()

    def on_click(self, event):
        if self._dragged:
            return
        if event.chain == 2:
            self.reset_view()
            return
        place = event.get_content_offset(self)
        if place is None:
            return
        width, height = self._room()
        near = [(max(abs(x - place.x) / 2, abs(y - (place.y - 1))), node)
                for node, cell in self.graph.cells(width, height).items()
                for x, y in [self.view.apply(cell, width, height)]]
        distance, node = min(near, default=(9, None))
        self.show(node if distance <= 1 else None)
        if self.chosen:
            self.post_message(self.Chosen(self.chosen))
