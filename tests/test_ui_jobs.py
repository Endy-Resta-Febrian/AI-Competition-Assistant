"""Phase 18.4: run workflows from the UI (jobs write only into their own new folder)."""

import contextlib
import http.client
import io
import json
import os
import shutil
import sys
import tempfile
import unittest
from urllib.parse import urlencode

from src.ui import jobs as jb
from src.ui import server as sv
from src.ui.cli import main
from src.ui.state import UiError, default_repo_root


def echo(params, ctx):
    return ["-c", "print('hello from the job')"]


def fail(params, ctx):
    return ["-c", "import sys; print('boom'); sys.exit(3)"]


def sleeper(params, ctx):
    return ["-c", "import time; time.sleep(60)"]


def bad(params, ctx):
    raise UiError("bad parameters")


TEST_KINDS = {"echo": {"label": "Echo", "build": echo, "fields": []}, "fail": {"label": "Fail", "build": fail, "fields": []},
              "sleeper": {"label": "Sleep", "build": sleeper, "fields": []}, "bad": {"label": "Bad", "build": bad, "fields": []}}


def run_cli(*argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = main(list(argv))
    return code, out.getvalue(), err.getvalue()


class ManagerTests(unittest.TestCase):
    def setUp(self):
        self.runs = tempfile.mkdtemp(prefix="aica_ui_runs_")
        self.addCleanup(shutil.rmtree, self.runs, True)
        self.manager = jb.JobManager(os.path.join(self.runs, "ui"), default_repo_root(), kinds=TEST_KINDS, timeout=30)

    def test_done_job_writes_only_its_folder(self):
        job = self.manager.start("echo")
        done = self.manager.wait(job["id"])
        self.assertEqual(done["status"], "done")
        self.assertEqual(done["exit_code"], 0)
        self.assertIn("hello from the job", self.manager.tail_log(job["id"]))
        self.assertEqual(sorted(os.listdir(os.path.join(self.runs, "ui"))), [job["id"]])
        self.assertEqual(sorted(os.listdir(os.path.join(self.runs, "ui", job["id"]))), ["job.json", "log.txt"])
        self.assertEqual([j["id"] for j in self.manager.list_jobs()], [job["id"]])

    def test_failed_job(self):
        job = self.manager.start("fail")
        done = self.manager.wait(job["id"])
        self.assertEqual((done["status"], done["exit_code"]), ("failed", 3))
        self.assertIn("boom", self.manager.tail_log(job["id"]))

    def test_one_job_at_a_time_and_cancel(self):
        job = self.manager.start("sleeper")
        with self.assertRaises(UiError):
            self.manager.start("echo")
        self.assertTrue(self.manager.cancel(job["id"]))
        self.assertEqual(self.manager.wait(job["id"])["status"], "cancelled")
        self.assertFalse(self.manager.cancel(job["id"]))
        again = self.manager.start("echo")              # free again
        self.assertEqual(self.manager.wait(again["id"])["status"], "done")

    def test_timeout(self):
        quick = jb.JobManager(os.path.join(self.runs, "ui"), default_repo_root(), kinds=TEST_KINDS, timeout=1)
        job = quick.start("sleeper")
        self.assertEqual(quick.wait(job["id"])["status"], "timeout")

    def test_bad_parameters_leave_no_folder(self):
        with self.assertRaises(UiError):
            self.manager.start("bad")
        with self.assertRaises(UiError):
            self.manager.start("nope")
        self.assertEqual(os.listdir(os.path.join(self.runs, "ui")) if os.path.isdir(os.path.join(self.runs, "ui")) else [], [])

    def test_job_ids_are_validated(self):
        for bad_id in ("../x", "x", "20261212-000000-echo-0", "20261212-000000-echo-000/../.."):
            self.assertIsNone(self.manager.get_job(bad_id))
            self.assertIsNone(self.manager.tail_log(bad_id))

    def test_stale_running_job_is_reported_as_interrupted(self):
        job_id = "20261212-000000-echo-000"
        os.makedirs(os.path.join(self.runs, "ui", job_id))
        with open(os.path.join(self.runs, "ui", job_id, "job.json"), "w", encoding="utf-8") as fh:
            json.dump({"id": job_id, "kind": "echo", "status": "running", "started": "x", "command": []}, fh)
        self.assertEqual(self.manager.get_job(job_id)["status"], "interrupted")


class RealKindTests(unittest.TestCase):
    def setUp(self):
        self.runs = tempfile.mkdtemp(prefix="aica_ui_real_")
        self.addCleanup(shutil.rmtree, self.runs, True)
        self.manager = jb.JobManager(os.path.join(self.runs, "ui"), default_repo_root(), timeout=300)

    def test_make_then_validation_of_run(self):
        from src.cross_testing import catalog
        first = catalog.SCENARIOS[0]["id"]
        job = self.manager.start("crosstest-make", {"scenario": first, "seed": "7"})
        done = self.manager.wait(job["id"], 120)
        self.assertEqual(done["status"], "done", self.manager.tail_log(job["id"]))
        out = os.path.join(self.runs, "ui", job["id"], "out")
        self.assertTrue(os.path.isdir(out))
        self.assertTrue(os.path.isfile(os.path.join(out, "manifest.json")) or os.listdir(out))
        self.assertTrue(all(w not in " ".join(done["command"]) for w in (self.runs,)))

    def test_parameter_checks(self):
        with self.assertRaises(UiError):
            self.manager.start("crosstest-make", {"scenario": "no-such-scenario"})
        with self.assertRaises(UiError):
            self.manager.start("crosstest-make", {"seed": "abc"})
        with self.assertRaises(UiError):
            self.manager.start("crosstest-make", {"seed": "-1"})
        with self.assertRaises(UiError):
            self.manager.start("crosstest-run", {"fixtures_job": "../../etc"})
        with self.assertRaises(UiError):
            self.manager.start("crosstest-run", {"fixtures_job": "20261212-000000-crosstest-make-000"})
        self.assertEqual(self.manager.list_jobs(), [])


class JobServerTests(unittest.TestCase):
    def setUp(self):
        self.runs = tempfile.mkdtemp(prefix="aica_ui_srv_runs_")
        self.addCleanup(shutil.rmtree, self.runs, True)
        self.server, self.thread = sv.start_in_thread(default_repo_root(), runs_dir=os.path.join(self.runs, "ui"),
                                                      allow_run=True, kinds=TEST_KINDS, timeout=30)
        self.port = self.server.server_address[1]
        self.addCleanup(self.stop)

    def stop(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(5)

    def request(self, method, path, form=None, headers=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        try:
            body = urlencode(form) if form is not None else None
            h = {"Content-Type": "application/x-www-form-urlencoded"} if form is not None else {}
            h.update(headers or {})
            conn.request(method, path, body=body, headers=h)
            resp = conn.getresponse()
            return resp.status, dict(resp.getheaders()), resp.read().decode("utf-8")
        finally:
            conn.close()

    def test_start_and_view(self):
        token = self.server.ui_token
        self.assertIn(token, self.request("GET", "/runs")[2])
        status, headers, _ = self.request("POST", "/runs/start", {"token": token, "kind": "echo"})
        self.assertEqual(status, 303)
        job_id = headers["Location"].split("id=")[1]
        self.server.jobs.wait(job_id)
        status, _, body = self.request("GET", headers["Location"])
        self.assertEqual(status, 200)
        self.assertIn("hello from the job", body)
        self.assertEqual(json.loads(self.request("GET", "/api/runs")[2])["jobs"][0]["status"], "done")
        self.assertEqual(json.loads(self.request("GET", "/api/runs/view?id=" + job_id)[2])["exit_code"], 0)
        self.assertEqual(self.request("GET", "/runs/view?id=nope")[0], 404)

    def test_post_needs_token_origin_and_form(self):
        token = self.server.ui_token
        self.assertEqual(self.request("POST", "/runs/start", {"token": "wrong", "kind": "echo"})[0], 403)
        self.assertEqual(self.request("POST", "/runs/start", {"kind": "echo"})[0], 403)
        self.assertEqual(self.request("POST", "/runs/start", {"token": token, "kind": "echo"}, {"Origin": "http://evil.example"})[0], 403)
        self.assertEqual(self.request("POST", "/runs/start", {"token": token, "kind": "echo"}, {"Sec-Fetch-Site": "cross-site"})[0], 403)
        self.assertEqual(self.request("POST", "/runs/start", None, {"Content-Type": "application/json"})[0], 415)
        self.assertEqual(self.request("POST", "/runs/start", {"token": token, "kind": "nope"})[0], 400)
        self.assertEqual(self.request("POST", "/", {"token": token})[0], 405)
        self.assertEqual(self.request("PUT", "/runs/start")[0], 405)
        self.assertEqual(os.listdir(os.path.join(self.runs, "ui")) if os.path.isdir(os.path.join(self.runs, "ui")) else [], [])

    def test_refusals_are_answered_even_with_a_body(self):
        """The server reads the body before it answers, so no refusal resets the connection (a Windows flake)."""
        token = self.server.ui_token
        body = "x=" + "a" * 4000
        for _ in range(25):
            self.assertEqual(self.request("POST", "/", {"token": token, "pad": body})[0], 405)
            self.assertEqual(self.request("POST", "/runs/start", {"token": "wrong", "pad": body})[0], 403)
            self.assertEqual(self.request("PUT", "/", {"pad": body})[0], 405)
        self.assertEqual(self.request("POST", "/runs/start", {"token": token, "kind": "echo", "pad": "b" * 20000})[0], 413)
        self.assertEqual(os.listdir(os.path.join(self.runs, "ui")) if os.path.isdir(os.path.join(self.runs, "ui")) else [], [])

    def test_second_job_is_409_and_cancel(self):
        token = self.server.ui_token
        _, headers, _ = self.request("POST", "/runs/start", {"token": token, "kind": "sleeper"})
        job_id = headers["Location"].split("id=")[1]
        self.assertEqual(self.request("POST", "/runs/start", {"token": token, "kind": "echo"})[0], 409)
        self.assertEqual(self.request("POST", "/runs/cancel", {"token": token, "id": "nope"})[0], 404)
        self.assertEqual(self.request("POST", "/runs/cancel", {"token": token, "id": job_id})[0], 303)
        self.assertEqual(self.server.jobs.wait(job_id)["status"], "cancelled")


class ReadOnlyServerTests(unittest.TestCase):
    def test_jobs_are_off_by_default(self):
        runs = tempfile.mkdtemp(prefix="aica_ui_off_")
        self.addCleanup(shutil.rmtree, runs, True)
        server, thread = sv.start_in_thread(default_repo_root(), runs_dir=os.path.join(runs, "ui"), kinds=TEST_KINDS)
        self.addCleanup(thread.join, 5)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        conn = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=30)
        conn.request("POST", "/runs/start", body=urlencode({"token": server.ui_token, "kind": "echo"}),
                     headers={"Content-Type": "application/x-www-form-urlencoded"})
        self.assertEqual(conn.getresponse().status, 403)
        conn.close()
        conn = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=30)
        conn.request("GET", "/runs")
        body = conn.getresponse().read().decode()
        conn.close()
        self.assertIn("--allow-run", body)
        self.assertNotIn(server.ui_token, body)
        self.assertEqual(os.listdir(runs), [])


class CliTests(unittest.TestCase):
    def test_runs_commands_read_only(self):
        runs = tempfile.mkdtemp(prefix="aica_ui_cli_")
        self.addCleanup(shutil.rmtree, runs, True)
        manager = jb.JobManager(runs, default_repo_root(), kinds=TEST_KINDS)
        job = manager.start("echo")
        manager.wait(job["id"])
        code, out, _ = run_cli("runs", "--runs", runs)
        self.assertEqual(code, 0)
        self.assertIn(job["id"], out)
        code, out, _ = run_cli("run-status", "--runs", runs, "--id", job["id"], "--json")
        self.assertIn("hello from the job", json.loads(out)["log"])
        self.assertEqual(run_cli("run-status", "--runs", runs, "--id", "nope")[0], 2)
        self.assertEqual(run_cli("runs", "--runs", os.path.join(runs, "none"))[0], 0)


if __name__ == "__main__":
    unittest.main()
