"""Phase 18.1: local read-only web server (127.0.0.1 only, GET only, standard library)."""

import hmac
import json
import os
import secrets
import threading
from urllib.parse import parse_qs, urlsplit
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from src.ui import datasets as ds
from src.ui import jobs as jb
from src.ui import models as md
from src.ui import records as rc
from src.ui import pages
from src.ui.state import UiError, default_repo_root, project_overview

LOCAL_HOSTS = ("127.0.0.1", "localhost")
MAX_BODY = 8192                 # a form is never larger
MAX_DRAIN = 1024 * 1024         # a larger body is not read; the connection is closed after the answer


def _host_ok(header, port):
    """Reject other Host names (DNS rebinding)."""
    host = (header or "").strip().lower()
    return host in {f"{h}:{port}" for h in LOCAL_HOSTS} or host in LOCAL_HOSTS


def make_handler(repo_root, data_dir=None, models_dir=None):
    repo_root = repo_root or default_repo_root()
    class Handler(BaseHTTPRequestHandler):
        server_version = "AICA-UI"

        def log_message(self, *args):
            pass                                    # quiet: no request log, nothing written

        def _send(self, code, body, ctype):
            data = body.encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(data)

        def _json(self, obj):
            return self._send(200, json.dumps(obj, indent=2), "application/json")

        def _html(self, text):
            return self._send(200, text, "text/html; charset=utf-8")

        def _records(self, path, query):
            api = path.startswith("/api/")
            kind = path.replace("/api", "", 1)
            arg = lambda name: (query.get(name) or [""])[0]
            srv = self.server
            missing = lambda what: self._send(404, f"{what} not found\n", "text/plain; charset=utf-8")
            if kind == "/experiments":
                data = rc.experiments(srv.registry_dir)
                return self._json(data) if api else self._html(pages.render_experiments(data))
            if kind == "/experiments/view":
                data = rc.experiment_item(srv.registry_dir, arg("id"))
                if data is None:
                    return missing("item")
                return self._json(data) if api else self._html(pages.render_experiment_item(data))
            if kind == "/knowledge":
                data = rc.knowledge(srv.graph_dir, srv.vault_dir)
                return self._json(data) if api else self._html(pages.render_knowledge(data))
            if kind == "/knowledge/find":
                data = rc.knowledge_find(srv.graph_dir, arg("kind"), arg("tag"), arg("text"))
                return self._json(data) if api else self._html(pages.render_knowledge_find(data))
            if kind == "/crosstest":
                data = rc.crosstest_overview(srv.jobs)
                return self._json(data) if api else self._html(pages.render_crosstest(data))
            if kind == "/crosstest/matrix":
                data = rc.crosstest_matrix(srv.jobs, arg("job"))
                if data is None:
                    return missing("run")
                return self._json(data) if api else self._html(pages.render_crosstest_matrix(data))
            if kind == "/crosstest/compare":
                data = rc.crosstest_compare(srv.jobs, arg("base"), arg("other"))
                if data is None:
                    return missing("run")
                return self._json(data) if api else self._html(pages.render_crosstest_compare(data))
            return missing("page")

        def _runs(self, path, query):
            api = path.startswith("/api/")
            manager = self.server.jobs
            if path.endswith("/runs"):
                data = manager.list_jobs()
                if api:
                    return self._json({"jobs": data})
                return self._html(pages.render_runs(data, manager.kinds, self.server.allow_run, self.server.ui_token))
            job = manager.get_job((query.get("id") or [""])[0])
            if job is None:
                return self._send(404, "job not found\n", "text/plain; charset=utf-8")
            log = manager.tail_log(job["id"])
            return self._json(dict(job, log=log)) if api else self._html(pages.render_run_detail(job, log, self.server.allow_run, self.server.ui_token))

        def _read_body(self):
            """Read the request body (up to 1 MiB, in chunks) BEFORE any answer, so the connection is never closed on
            unread data (on Windows that resets the connection and the client never sees the answer).
            Returns ``(first 8 KB of the body, length or None when missing / -1 when invalid)``."""
            header = self.headers.get("Content-Length")
            if header is None:
                return b"", None
            try:
                length = int(header)
            except ValueError:
                return b"", -1
            if length < 0:
                return b"", -1
            kept, left = b"", min(length, MAX_DRAIN)
            while left > 0:
                chunk = self.rfile.read(min(65536, left))
                if not chunk:
                    break
                if len(kept) < MAX_BODY:
                    kept += chunk[:MAX_BODY - len(kept)]
                left -= len(chunk)
            if length > MAX_DRAIN:
                self.close_connection = True
            return kept, length

        def _post(self):
            """Only /runs/start and /runs/cancel, only with --allow-run, a same-origin request and the page token."""
            port = self.server.server_address[1]
            path = self.path.split("?", 1)[0]
            raw, length = self._read_body()
            if path not in ("/runs/start", "/runs/cancel", "/api/runs/start", "/api/runs/cancel"):
                return self._refuse(drained=True)
            if not self.server.allow_run:
                return self._send(403, "starting jobs is off (start the server with --allow-run)\n", "text/plain; charset=utf-8")
            origin = self.headers.get("Origin")
            if not _host_ok(self.headers.get("Host"), port) or (origin is not None and origin not in {f"http://{h}:{port}" for h in LOCAL_HOSTS}) \
                    or self.headers.get("Sec-Fetch-Site") not in (None, "same-origin", "none"):
                return self._send(403, "forbidden origin\n", "text/plain; charset=utf-8")
            if (self.headers.get("Content-Type") or "").split(";")[0].strip().lower() != "application/x-www-form-urlencoded":
                return self._send(415, "form data only\n", "text/plain; charset=utf-8")
            if length is None or length < 0:
                return self._send(411, "length required\n", "text/plain; charset=utf-8")
            if length > MAX_BODY:
                return self._send(413, "too large\n", "text/plain; charset=utf-8")
            form = {k: v[0] for k, v in parse_qs(raw.decode("utf-8", errors="replace"), keep_blank_values=True).items()}
            if not hmac.compare_digest(form.pop("token", ""), self.server.ui_token):
                return self._send(403, "bad token\n", "text/plain; charset=utf-8")
            manager = self.server.jobs
            api = path.startswith("/api/")
            try:
                if path.endswith("/start"):
                    job = manager.start(form.pop("kind", ""), form)
                    if api:
                        return self._send(200, json.dumps(job, indent=2), "application/json")
                    return self._redirect("/runs/view?id=" + job["id"])
                job_id = form.get("id", "")
                if manager.get_job(job_id) is None:
                    return self._send(404, "job not found\n", "text/plain; charset=utf-8")
                manager.cancel(job_id)
                return self._json({"cancelled": job_id}) if api else self._redirect("/runs/view?id=" + job_id)
            except UiError as error:
                code = 409 if "already running" in str(error) else 400
                return self._send(code, f"{error}\n", "text/plain; charset=utf-8")

        def _redirect(self, location):
            self.send_response(303)
            self.send_header("Location", location)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def _models(self, path, query):
            api = path.startswith("/api/")
            kind = path.replace("/api", "", 1)
            arg = lambda name: (query.get(name) or [""])[0]
            folder = md.resolve_models_dir(repo_root, models_dir)
            if kind == "/models":
                return self._json({"views": ["families", "installed", "check", "hardware"]}) if api else self._html(pages.render_models_index())
            if kind == "/models/families":
                data = md.families(arg("modality"), arg("task"), arg("data_size"))
                return self._json(data) if api else self._html(pages.render_families(data))
            if kind == "/models/installed":
                data = md.installed(folder)
                return self._json(data) if api else self._html(pages.render_installed(data))
            if kind == "/models/check":
                data = md.check_model(folder, arg("key"))
                if data is None:
                    return self._send(404, "model not found\n", "text/plain; charset=utf-8")
                return self._json(data) if api else self._html(pages.render_model_check(data))
            if kind == "/models/hardware":
                data = md.hardware(repo_root)
                return self._json(data) if api else self._html(pages.render_hardware(data))
            return self._send(404, "not found\n", "text/plain; charset=utf-8")

        def _route(self):
            if not _host_ok(self.headers.get("Host"), self.server.server_address[1]):
                return self._send(403, "forbidden host\n", "text/plain; charset=utf-8")
            parts = urlsplit(self.path)
            path = parts.path
            query = parse_qs(parts.query, keep_blank_values=True)
            try:
                if path == "/api/health":
                    return self._send(200, json.dumps({"ok": True, "phase": "18.5"}), "application/json")
                if path in ("/", "/index.html"):
                    return self._send(200, pages.render_dashboard(project_overview(repo_root)), "text/html; charset=utf-8")
                if path == "/api/overview":
                    return self._json(project_overview(repo_root))
                if path == "/competitions":
                    return self._html(pages.render_competitions(ds.list_competitions(repo_root)))
                if path == "/api/competitions":
                    return self._json(ds.list_competitions(repo_root))
                if path in ("/experiments", "/experiments/view", "/knowledge", "/knowledge/find", "/crosstest", "/crosstest/matrix",
                            "/crosstest/compare") or path.startswith("/api/experiments") or path.startswith("/api/knowledge") or path.startswith("/api/crosstest"):
                    return self._records(path, query)
                if path in ("/runs", "/runs/view", "/api/runs", "/api/runs/view"):
                    return self._runs(path, query)
                if path in ("/models", "/models/families", "/models/installed", "/models/check", "/models/hardware") or path.startswith("/api/models"):
                    return self._models(path, query)
                if path in ("/datasets", "/datasets/view", "/datasets/sweep", "/api/datasets", "/api/datasets/view", "/api/datasets/sweep"):
                    folder = ds.resolve_data_dir(repo_root, data_dir)
                    api = path.startswith("/api/")
                    kind = path.replace("/api", "", 1)
                    if kind == "/datasets":
                        listing = ds.list_datasets(folder)
                        return self._json(listing) if api else self._html(pages.render_datasets(listing))
                    if kind == "/datasets/sweep":
                        report = ds.sweep_report(folder)
                        return self._json(report) if api else self._html(pages.render_sweep_page(report))
                    rel = (query.get("path") or [""])[0]
                    rec = ds.dataset_detail(folder, rel) if rel else None
                    if rec is None:
                        return self._send(404, "dataset not found\n", "text/plain; charset=utf-8")
                    return self._json(rec) if api else self._html(pages.render_dataset_detail(rec))
            except UiError as error:
                return self._send(500, f"{error}\n", "text/plain; charset=utf-8")
            except Exception as error:          # never leak a traceback or a path to the browser
                return self._send(500, f"internal error ({type(error).__name__})\n", "text/plain; charset=utf-8")
            return self._send(404, "not found\n", "text/plain; charset=utf-8")

        do_GET = do_HEAD = _route

        def _refuse(self, drained=False):
            if not drained:
                self._read_body()
            self.send_response(405)
            self.send_header("Allow", "GET, HEAD")
            self.send_header("Content-Length", "0")
            self.end_headers()

        do_POST = _post
        do_PUT = do_DELETE = do_PATCH = _refuse

    return Handler


def make_server(repo_root=None, port=0, data_dir=None, models_dir=None, runs_dir=None, allow_run=False, kinds=None, timeout=jb.DEFAULT_TIMEOUT,
                registry_dir=None, graph_dir=None, vault_dir=None):
    """Server bound to 127.0.0.1 (port 0 = free port). Caller starts/stops it."""
    if not isinstance(port, int) or not 0 <= port <= 65535:
        raise UiError("port must be 0-65535")
    root = repo_root or default_repo_root()
    httpd = ThreadingHTTPServer(("127.0.0.1", port), make_handler(repo_root, data_dir, models_dir))
    httpd.allow_run = bool(allow_run)
    httpd.registry_dir, httpd.graph_dir, httpd.vault_dir = registry_dir, graph_dir, vault_dir
    httpd.ui_token = secrets.token_urlsafe(24)
    httpd.jobs = jb.JobManager(runs_dir or os.path.join(os.path.abspath(root), "runs", "ui"), root, data_dir, kinds, timeout=timeout)
    return httpd



def serve(repo_root=None, port=8765, out=print, data_dir=None, models_dir=None, runs_dir=None, allow_run=False,
          registry_dir=None, graph_dir=None, vault_dir=None):
    server = make_server(repo_root, port, data_dir, models_dir, runs_dir, allow_run, registry_dir=registry_dir, graph_dir=graph_dir, vault_dir=vault_dir)
    mode = "jobs ENABLED, writes only into the runs folder" if allow_run else "read-only"
    out(f"UI on http://127.0.0.1:{server.server_address[1]}/  ({mode}; Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


def start_in_thread(repo_root=None, data_dir=None, models_dir=None, **options):
    server = make_server(repo_root, 0, data_dir, models_dir, **options)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread
