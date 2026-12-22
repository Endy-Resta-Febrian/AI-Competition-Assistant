"""Phase 18.27: a graph of the work that mattered in the chat.

Only meaningful work is written down: files pinned as context, PDF pages read by the vision model, classifications and audits,
relabel files, Jupyter and the terminal commands the person confirmed. Looking around (/ls /read /find /grep ...) and plain
questions to the agent are never recorded. Only paths, names and counts are kept (never file contents) in a small json-lines
file next to the chat state. The page draws it as plain SVG made on the server (no script, nothing external).
"""

import json
import os
import threading
import time
from html import escape
from urllib.parse import quote

MAX_EVENTS = 2000
PER_PROJECT = 80
KIND_LABEL = {"konteks": "Konteks", "pdf": "PDF dibaca", "classify": "Klasifikasi", "audit": "Audit label", "relabel_make": "Review label",
              "relabel_apply": "Label akhir", "sortir": "Sortir gambar", "notebook": "Notebook", "jupyter": "Jupyter", "command": "Perintah"}
FILL = {"project": ("#1f1e1d", "#ffffff"), "context": ("#e8f1e4", "#1f1e1d"), "data": ("#f3f0e6", "#1f1e1d"), "job": ("#fff7e0", "#1f1e1d"),
        "output": ("#e6eef8", "#1f1e1d"), "file": ("#efece3", "#1f1e1d")}
NODE_W, NODE_H, COL_W, ROW_H, PAD = 210, 44, 270, 62, 16


def _under(path, root):
    try:
        rel = os.path.relpath(path, root)
    except ValueError:
        return None
    return None if rel.startswith("..") or os.path.isabs(rel) else rel


def project_of(path, roots, fallback="(umum)"):
    """Name of the work a path belongs to: the first folder below the outermost allowed folder that contains it."""
    if not path:
        return fallback
    real = os.path.realpath(path)
    best = None
    for root in roots:
        rel = _under(real, os.path.realpath(root))
        if rel is not None and (best is None or len(os.path.realpath(root)) < len(best[0])):
            best = (os.path.realpath(root), rel)
    if best is None:
        return "(luar folder yang diizinkan)"
    parts = best[1].replace("\\", "/").split("/")
    if parts[0] in ("", "."):
        return fallback
    return fallback if len(parts) < 2 and not os.path.isdir(real) else parts[0]


class ActivityLog:
    def __init__(self, path=None, roots=()):
        self.path, self.roots, self._lock = path, list(roots), threading.Lock()
        self._memory = []

    def project(self, *paths):
        for p in paths:
            if p:
                return project_of(p, self.roots)
        return "(umum)"

    def record(self, kind, label, project, inputs=(), outputs=(), detail=None):
        event = {"t": round(time.time(), 1), "kind": kind, "label": str(label)[:160], "project": project,
                 "inputs": [[str(p), role] for p, role in inputs if p], "outputs": [str(p) for p in outputs if p],
                 "detail": {str(k): v for k, v in (detail or {}).items() if isinstance(v, (str, int, float, bool))}}
        with self._lock:
            self._memory.append(event)
            self._memory = self._memory[-MAX_EVENTS:]
            if self.path:
                try:
                    with open(self.path, "a", encoding="utf-8", newline="\n") as fh:
                        fh.write(json.dumps(event, ensure_ascii=False) + "\n")
                except OSError:
                    pass                                    # a log that cannot be written must never break the chat
        return event

    def events(self):
        with self._lock:
            if self.path and os.path.isfile(self.path) and not self._memory:
                try:
                    with open(self.path, encoding="utf-8") as fh:
                        for line in fh.readlines()[-MAX_EVENTS:]:
                            try:
                                item = json.loads(line)
                                if isinstance(item, dict) and item.get("kind") in KIND_LABEL:
                                    self._memory.append(item)
                            except ValueError:
                                continue
                except OSError:
                    pass
            return list(self._memory)

    def clear(self):
        with self._lock:
            self._memory = []
            if self.path and os.path.isfile(self.path):
                os.remove(self.path)


def _short(text, n=28):
    text = str(text)
    return text if len(text) <= n else text[:n - 1] + "\u2026"


def _stamp(t):
    return time.strftime("%d %b %H:%M", time.localtime(t))


def build_graph(events, project):
    """{'nodes': [{id,kind,label,sub,title}], 'edges': [(a,b,label)]} of one project (the last PER_PROJECT events)."""
    items = [e for e in events if e.get("project") == project][-PER_PROJECT:]
    nodes, edges, order = {}, [], []

    def node(nid, kind, label, sub="", title=""):
        if nid not in nodes:
            nodes[nid] = {"id": nid, "kind": kind, "label": label, "sub": sub, "title": title or label}
            order.append(nid)
        return nodes[nid]

    def edge(a, b, label=""):
        if a != b and (a, b, label) not in edges:
            edges.append((a, b, label))

    pid = "project:" + project
    node(pid, "project", project, "kompetisi / proyek", project)
    for i, e in enumerate(items):
        kind = e.get("kind")
        detail = e.get("detail") or {}
        if kind == "konteks":
            for path, _ in e.get("inputs", []):
                node("in:" + path, "context", _short(os.path.basename(path)), "konteks", path)
                edge(pid, "in:" + path, "konteks")
            continue
        job = f"job:{i}"
        sub = ", ".join(f"{k}: {v}" for k, v in list(detail.items())[:3])
        node(job, "job", KIND_LABEL.get(kind, kind) + " " + _stamp(e.get("t", 0)), _short(sub, 34),
             e.get("label", "") + ("\n" + sub if sub else ""))
        for path, role in e.get("inputs", []):
            nid = "in:" + path
            node(nid, role if role in ("context", "data") else "file", _short(os.path.basename(path.rstrip("\\/")) or path),
                 {"context": "konteks", "data": "folder data"}.get(role, "file"), path)
            if role in ("context", "data"):
                edge(pid, nid, "")
            edge(nid, job, "dipakai")
        for path in e.get("outputs", []):
            nid = "in:" + path                                     # the same id as an input: a later step that reads it continues the chain
            node(nid, "output", _short(os.path.basename(path)), "hasil", path)
            edge(job, nid, "hasil")
    return {"nodes": [nodes[n] for n in order], "edges": edges}


def layout(graph):
    layer = {n["id"]: 0 for n in graph["nodes"]}
    for _ in range(len(layer) + 1):
        changed = False
        for a, b, _ in graph["edges"]:
            if layer[b] < layer[a] + 1:
                layer[b] = layer[a] + 1
                changed = True
        if not changed:
            break
        if max(layer.values(), default=0) > len(layer):
            break
    columns = {}
    for n in graph["nodes"]:
        columns.setdefault(layer[n["id"]], []).append(n["id"])
    pos = {}
    for col, ids in columns.items():
        for row, nid in enumerate(ids):
            pos[nid] = (PAD + col * COL_W, PAD + row * ROW_H)
    width = PAD * 2 + (max(columns, default=0)) * COL_W + NODE_W
    height = PAD * 2 + max((len(v) for v in columns.values()), default=1) * ROW_H
    return pos, width, height


def render_svg(graph):
    pos, width, height = layout(graph)
    out = [f"<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{width}\" height=\"{height}\" viewBox=\"0 0 {width} {height}\" role=\"img\">",
           "<defs><marker id=\"ar\" viewBox=\"0 0 8 8\" refX=\"7\" refY=\"4\" markerWidth=\"7\" markerHeight=\"7\" orient=\"auto\"><path d=\"M0,0 L8,4 L0,8 z\" fill=\"#8a867b\"/></marker></defs>"]
    for a, b, label in graph["edges"]:
        (xa, ya), (xb, yb) = pos[a], pos[b]
        x1, y1, x2, y2 = xa + NODE_W, ya + NODE_H / 2, xb, yb + NODE_H / 2
        mid = (x1 + x2) / 2
        out.append(f"<path d=\"M{x1},{y1} C{mid},{y1} {mid},{y2} {x2 - 2},{y2}\" fill=\"none\" stroke=\"#b9b4a6\" stroke-width=\"1.4\" marker-end=\"url(#ar)\"/>")
    for n in graph["nodes"]:
        x, y = pos[n["id"]]
        fill, ink = FILL.get(n["kind"], FILL["file"])
        out.append(f"<g><title>{escape(n['title'])}</title><rect x=\"{x}\" y=\"{y}\" width=\"{NODE_W}\" height=\"{NODE_H}\" rx=\"9\" fill=\"{fill}\" stroke=\"#cfcabd\"/>"
                   f"<text x=\"{x + 10}\" y=\"{y + 18}\" font-size=\"13\" font-weight=\"600\" fill=\"{ink}\">{escape(n['label'])}</text>"
                   f"<text x=\"{x + 10}\" y=\"{y + 34}\" font-size=\"11\" fill=\"{ink}\" opacity=\"0.75\">{escape(n['sub'])}</text></g>")
    out.append("</svg>")
    return "".join(out)


def projects(events):
    found = {}
    for e in events:
        item = found.setdefault(e.get("project", "(umum)"), {"name": e.get("project", "(umum)"), "count": 0, "last": 0})
        item["count"] += 1
        item["last"] = max(item["last"], e.get("t", 0))
    return sorted(found.values(), key=lambda p: -p["last"])


def render_body(events, selected=None):
    """HTML (inside the theme's <main>) of the activity page."""
    names = projects(events)
    head = ("<h1>Aktivitas</h1><p class=\"note\">Graph pekerjaan penting di chat, per kompetisi atau proyek. Yang dicatat: konteks yang disematkan, PDF yang dibaca, "
            "klasifikasi dan audit, file review dan label akhir, Jupyter, dan perintah yang kamu setujui. Melihat-lihat (<code>/ls</code>, <code>/read</code>, "
            "<code>/find</code>) dan tanya-jawab biasa tidak dicatat. Hanya jalur, nama, dan angka yang disimpan, bukan isi file. "
            "Hapus semuanya dengan <code>/aktivitas hapus</code>.</p>")
    if not names:
        return head + "<div class=\"hint\">Belum ada aktivitas. Sematkan konteks dengan <code>/konteks FILE</code> atau jalankan <code>/classify</code>, lalu muat ulang halaman ini.</div>"
    cards = ["<div class=\"cards\">"]
    for p in names:
        border = "border-color:#1f1e1d;" if p["name"] == selected else ""
        cards.append(f"<a class=\"card\" href=\"/aktivitas?proyek={quote(p['name'])}\" style=\"{border}\"><div class=\"k\">proyek</div><div class=\"v\">{escape(p['name'])}</div>"
                     f"<div class=\"k\">{p['count']} kegiatan, terakhir {escape(_stamp(p['last']))}</div></a>")
    cards.append("</div>")
    chosen = [p["name"] for p in names if selected is None or p["name"] == selected]
    body = [head, "".join(cards), ("<p><a href=\"/aktivitas\">Tampilkan semua proyek</a></p>" if selected else "")]
    legend = "".join(f"<span style=\"display:inline-block;margin-right:.8rem\"><span style=\"display:inline-block;width:.9rem;height:.9rem;border-radius:3px;background:{FILL[k][0]};border:1px solid #cfcabd;vertical-align:-2px\"></span> {label}</span>"
                     for k, label in (("project", "proyek"), ("context", "konteks"), ("data", "folder data"), ("job", "pekerjaan"), ("output", "hasil"), ("file", "file")))
    body.append(f"<p class=\"note\">{legend}. Panah menunjukkan alur: konteks dan data masuk ke pekerjaan, pekerjaan menghasilkan file, file itu bisa dipakai pekerjaan berikutnya.</p>")
    for name in chosen:
        body.append(f"<h2>{escape(name)}</h2><div style=\"overflow:auto;background:#fff;border:1px solid #e5e2d9;border-radius:12px\">{render_svg(build_graph(events, name))}</div>")
    return "".join(body)


def summary_lines(events, limit=15):
    lines = []
    for e in events[-limit:][::-1]:
        lines.append(f"{_stamp(e.get('t', 0))}  [{e.get('project', '')}]  {KIND_LABEL.get(e.get('kind'), e.get('kind'))}: {e.get('label', '')}")
    return lines
