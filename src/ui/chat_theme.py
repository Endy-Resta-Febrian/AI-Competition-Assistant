"""Phase 18.21: one look for the whole interface (same colours as the chat), a useful home page and friendly empty states.

Nothing here reads or writes files except os.stat of the result files the chat itself made. Everything shown is escaped.
"""

import html
import json
import os
import re
import time
from urllib.request import Request, urlopen

NAV = (("/chat", "Chat"), ("/", "Beranda"), ("/datasets", "Datasets"), ("/competitions", "Competitions"), ("/models", "Models"),
       ("/runs", "Runs"), ("/experiments", "Experiments"), ("/knowledge", "Knowledge"), ("/aktivitas", "Aktivitas"), ("/crosstest", "Cross-tests"),
       ("/stages", "18 tahap"), ("/api/overview", "JSON"))

THEME_CSS = """
*{box-sizing:border-box}body{margin:0;font-family:system-ui,sans-serif;background:#faf9f5;color:#1f1e1d;line-height:1.5}
nav.top{display:flex;flex-wrap:wrap;gap:.25rem;align-items:center;padding:.55rem 1rem;border-bottom:1px solid #e5e2d9;background:#faf9f5;position:sticky;top:0}
nav.top b{margin-right:.8rem;font-size:1.05rem}
nav.top a{color:#4d4b46;font-size:.88rem;text-decoration:none;padding:.3rem .65rem;border-radius:8px}
nav.top a:hover{background:#efece3}nav.top a.on{background:#1f1e1d;color:#fff}nav.top a.chat{border:1px solid #cfcabd;background:#fff}
main{max-width:62rem;margin:0 auto;padding:1.2rem 1rem 3rem}
h1{font-size:1.5rem;margin:.2rem 0 .4rem}h2{font-size:1.05rem;margin:1.4rem 0 .5rem}
table{border-collapse:collapse;width:100%;background:#fff;border:1px solid #e5e2d9;border-radius:10px;overflow:hidden;font-size:.9rem}
td,th{border-bottom:1px solid #eeebe2;padding:.45rem .75rem;text-align:left;vertical-align:top}th{background:#f3f0e6;color:#4d4b46;font-weight:600}
tr:last-child td{border-bottom:0}main a{color:#8a4b00}pre{background:#fff;border:1px solid #e5e2d9;border-radius:10px;padding:.7rem;overflow:auto;font:12.5px/1.45 ui-monospace,Consolas,monospace}
.READY{color:#116329;font-weight:600}.NEXT,.IN{color:#9a6700;font-weight:600}.PENDING,.UNKNOWN{color:#57606a}.note{color:#6b6a65}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(15rem,1fr));gap:.7rem}
.card{background:#fff;border:1px solid #e5e2d9;border-radius:12px;padding:.8rem 1rem}.card .k{font-size:.78rem;color:#6b6a65}.card .v{font-weight:600;word-break:break-word}
.ok{color:#116329}.bad{color:#8a1c0f}.hint{background:#fff7e0;border:1px solid #e8d9a0;border-radius:12px;padding:.8rem 1rem;margin:1rem 0}
a.card{color:inherit;text-decoration:none}a.card:hover{border-color:#8a867b}code{background:#efece3;border-radius:5px;padding:0 .3rem}.hint pre{white-space:pre-wrap;word-break:break-all}
"""

_STYLE = re.compile(r"<style>.*?</style>", re.S)
_NOT_SET = re.compile(r"Not set\. Start the server with --(\w+) FOLDER\.")
_NAV = re.compile(r"<nav>.*?</nav>", re.S)
_CSP_OLD = "default-src 'none'; style-src 'unsafe-inline'"


def _e(value):
    return html.escape(str(value), quote=True)


def nav_html(active):
    links = []
    for href, label in NAV:
        cls = []
        if href == active:
            cls.append("on")
        if href == "/chat":
            cls.append("chat")
        links.append(f"<a href=\"{_e(href)}\"" + (f" class=\"{' '.join(cls)}\"" if cls else "") + f">{_e(label)}</a>")
    return "<nav class=\"top\"><b>AI Competition Assistant</b>" + "".join(links) + "</nav>"


def shell(title, body, active, script=None):
    """``script`` is the path of one script served by this server; pages without it allow no script at all."""
    csp = _CSP_OLD + ("; script-src 'self'" if script else "")
    tag = f"<script src=\"{_e(script)}\"></script>" if script else ""
    return ("<!DOCTYPE html>\n<html lang=\"id\"><head><meta charset=\"utf-8\">"
            f"<meta http-equiv=\"Content-Security-Policy\" content=\"{csp}\">"
            f"<meta name=\"viewport\" content=\"width=device-width,initial-scale=1\"><title>{_e(title)}</title><style>{THEME_CSS}</style></head>"
            f"<body>{nav_html(active)}<main>{body}</main>{tag}</body></html>\n")


def restyle(page_html, active):
    """Give a page of the older phases the new look. Pages that do not look like them are returned unchanged."""
    if "<nav>" not in page_html or "<style>" not in page_html:
        return page_html
    page_html = _NOT_SET.sub(lambda m: "Folder belum diatur. Isi <code>\"folders\": {\"" + m.group(1) + "\": \"D:/folder\"}</code> di config\\chat.json "
                             "dan mulai ulang server, atau mulai server dengan <code>--" + m.group(1) + " FOLDER</code>. Lihat Beranda untuk daftar folder.", page_html)
    out = _STYLE.sub(lambda m: f"<style>{THEME_CSS}</style>", page_html, count=1)
    out = _NAV.sub(lambda m: nav_html(active), out, count=1)
    return _wrap_main(out)


def _wrap_main(page_html):
    marker = "</nav>"
    i = page_html.find(marker)
    j = page_html.rfind("</body>")
    if i < 0 or j < 0 or j < i:
        return page_html
    return page_html[:i + len(marker)] + "<main>" + page_html[i + len(marker):j] + "</main>" + page_html[j:]


_HINTS = (
    ("data folder not found", "Folder data belum ditemukan",
     "Halaman ini membaca dataset dari sebuah folder. Mulai server dengan <code>--data D:\\folder\\data</code>, "
     "contoh: <code>.venv\\Scripts\\python.exe -m src.ui.chat --data D:\\bebasajakatanya\\DATASCAPE</code>."),
    ("models folder not found", "Folder model belum ditemukan", "Mulai server dengan <code>--models FOLDER_MODEL</code>."),
    ("cannot read the graph", "Graph belum bisa dibaca",
     "Halaman ini membaca file <code>graph.json</code> di folder graph. Periksa folder yang diisi di <code>\"folders\": {\"graph\": ...}</code> pada config\\chat.json: "
     "folder itu harus langsung berisi <code>graph.json</code> (contoh: <code>D:/bebasajakatanya/Graphify/uji1/graphify-out</code>). Bila file ada tapi tetap gagal, "
     "format graph-nya tidak dikenali halaman ini; periksa dengan <code>/read ...graph.json --lines 1-40</code> di chat."),
    ("not found", "Tidak ditemukan", "Item yang diminta tidak ada, atau folder sumbernya belum diberikan saat server dimulai "
                                    "(opsi <code>--data</code>, <code>--models</code>, <code>--runs</code>, <code>--registry</code>, <code>--graph</code>)."),
)


def friendly_error(code, text, path):
    """HTML page for a plain-text error of a page route, or None to leave the response alone."""
    if path.startswith("/api/") or code not in (404, 500) or not isinstance(text, str):
        return None
    low = text.lower()
    for key, title, hint in _HINTS:
        if key in low:
            body = (f"<h1>{_e(title)}</h1><div class=\"hint\">{hint}</div><p class=\"note\">Pesan asli: {_e(text.strip())}</p>"
                    "<p><a href=\"/chat\">Kembali ke chat</a> &middot; <a href=\"/\">Beranda</a></p>")
            return shell(title, body, path)
    return None


def lm_studio(base_url, timeout=1.5):
    """(reachable, [model ids]) of an OpenAI-compatible server; only called with a loopback address."""
    try:
        with urlopen(Request(base_url.rstrip("/") + "/models"), timeout=timeout) as resp:      # nosec - loopback only
            data = json.loads(resp.read(200000).decode("utf-8", "replace"))
        return True, [str(m.get("id")) for m in data.get("data", []) if isinstance(m, dict)][:12]
    except Exception:
        return False, []


def _recent(paths):
    rows = []
    for p in paths[-8:][::-1]:
        try:
            st = os.stat(p)
        except OSError:
            continue
        rows.append(f"<tr><td>{_e(p)}</td><td>{st.st_size:,} B</td><td>{_e(time.strftime('%Y-%m-%d %H:%M', time.localtime(st.st_mtime)))}</td></tr>")
    return rows


def render_home(info):
    """info: dict made by ChatSession.home_info()."""
    up, models = info["lm"]
    card = lambda k, v, cls="": f"<div class=\"card\"><div class=\"k\">{_e(k)}</div><div class=\"v {cls}\">{v}</div></div>"
    onoff = lambda flag: "<span class=\"ok\">aktif</span>" if flag else "<span class=\"bad\">mati</span>"
    cards = "".join((
        card("Agent (Gemma)", onoff(info["agent"])),
        card("Jalankan perintah", onoff(info["run"])),
        card("Model gambar", _e(info["vision_model"]) if info["vision_model"] else "<span class=\"bad\">mati</span>"),
        card("LM Studio (model gambar)", ("<span class=\"ok\">terhubung</span>" if up else "<span class=\"bad\">tidak terjangkau</span>")
             + (": " + _e(", ".join(models)) if models else "")),
        card("Konteks tersemat", _e(info["pin"]) if info["pin"] else "belum ada (<code>/konteks FILE</code>)"),
    ))
    roots = "".join(f"<li><code>{_e(r)}</code></li>" for r in info["roots"])
    folder_rows = []
    for name, item in (info.get("folders") or {}).items():
        state = (f"<span class=\"ok\">{_e(item['path'])}</span> <span class=\"note\">({_e(item['source'])})</span>" if item.get("path")
                 else f"<span class=\"bad\">{_e(item.get('problem') or 'belum diatur')}</span>")
        folder_rows.append(f"<tr><td><code>{_e(name)}</code></td><td>{state}</td></tr>")
    unset = [n for n, i in (info.get("folders") or {}).items() if not i.get("path")]
    folders_html = ""
    if folder_rows:
        folders_html = ("<h2>Folder untuk halaman Datasets, Models, Runs, Experiments, Knowledge</h2><table><tr><th>Nama</th><th>Folder</th></tr>" + "".join(folder_rows) + "</table>"
                        + ("<div class=\"hint\">Yang belum diatur membuat halamannya kosong. Isi di <code>config\\chat.json</code>, lalu mulai ulang server:"
                           "<pre>{\n  \"folders\": {\"data\": \"D:/folder/data\", \"registry\": \"D:/folder/registry\", \"graph\": \"D:/folder/graph\", \"vault\": \"D:/folder/vault\"}\n}</pre>"
                           "Ketik <code>/folder</code> di chat untuk melihat daftar ini.</div>" if unset else ""))
    recent = _recent(info["outputs"])
    table = ("<table><tr><th>File</th><th>Ukuran</th><th>Diubah</th></tr>" + "".join(recent) + "</table>") if recent else \
        "<p class=\"note\">Belum ada. Hasil <code>/classify</code> dan <code>/relabel</code> yang dibuat sejak server dimulai muncul di sini.</p>"
    body = ("<h1>Beranda</h1><p class=\"note\">Ringkasan keadaan asisten. Pekerjaan sehari-hari dilakukan di <a href=\"/chat\">Chat</a>.</p>"
            f"<div class=\"cards\">{cards}</div>"
            f"<h2>Folder yang boleh dibaca</h2><ul>{roots}</ul>{folders_html}"
            f"<h2>Hasil terbaru dari chat</h2>{table}"
            "<h2>Langkah umum</h2><ol><li><code>/konteks \"D:\\...\\file konteks.md\"</code></li>"
            "<li><code>/classify \"D:\\...\\Train_Set\" --audit</code> (hanya data train)</li>"
            "<li><code>/relabel make HASIL.csv</code>, putuskan di Excel, lalu <code>/relabel apply REVIEW.csv</code></li></ol>"
            "<p class=\"note\">Halaman lain di menu hanya membaca folder yang diberikan saat server dimulai. "
            "Status 18 tahap proyek ada di <a href=\"/stages\">18 tahap</a>.</p>")
    return shell("Beranda", body, "/")
