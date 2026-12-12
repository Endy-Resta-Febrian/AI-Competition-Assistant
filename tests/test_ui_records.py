"""Phase 18.5: experiment, knowledge and cross-test views (read only)."""

import contextlib
import http.client
import io
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path

from src.cross_testing import catalog
from src.experiment_management import note_item
from src.knowledge_management import write_graph
from src.ui import jobs as jb
from src.ui import records as rc
from src.ui import server as sv
from src.ui.cli import main
from src.ui.state import UiError, default_repo_root
from tests.test_knowledge_management_notes import NotesBase


def run_cli(*argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = main(list(argv))
    return code, out.getvalue(), err.getvalue()


def snapshot(root):
    return sorted((os.path.join(d, f), os.path.getsize(os.path.join(d, f))) for d, _, fs in os.walk(str(root)) for f in fs)


class RecordsBase(NotesBase):
    def setUp(self):
        super().setUp()
        self.graph_dir = str(self.dir / "kg")
        write_graph(self.g, self.graph_dir)
        self.registry_dir = str(self.reg)


class ExperimentTests(RecordsBase):
    def test_list_and_item(self):
        data = rc.experiments(self.registry_dir)
        self.assertTrue(data["ok"])
        self.assertEqual(data["total"], 3)
        ids = {i["id"] for i in data["items"]}
        self.assertIn(self.run_id, ids)
        note_item(self.reg, self.run_id, "private thought")
        item = rc.experiment_item(self.registry_dir, self.run_id)
        self.assertEqual(json.loads(item["json"])["kind"], "run")
        self.assertNotIn("private", item["json"])
        self.assertIsNone(rc.experiment_item(self.registry_dir, "run-nope"))
        self.assertIsNone(rc.experiment_item(None, self.run_id))

    def test_not_configured_or_missing(self):
        self.assertEqual(rc.experiments(None), {"configured": False})
        self.assertFalse(rc.experiments(str(self.dir / "none"))["found"])

    def test_tampered_registry_is_reported(self):
        path = Path(self.registry_dir) / "registry.jsonl"
        text = path.read_bytes().decode("utf-8")
        path.write_bytes(text.replace('"run"', '"RUN"', 1).encode("utf-8"))
        self.assertFalse(rc.experiments(self.registry_dir)["ok"])


class KnowledgeTests(RecordsBase):
    def test_status_and_find(self):
        data = rc.knowledge(self.graph_dir, str(self.vault))
        self.assertTrue(data["status"]["graph"]["ok"])
        self.assertIsNotNone(data["status"]["vault"])
        found = rc.knowledge_find(self.graph_dir, kind="run")
        self.assertEqual([r["id"] for r in found["rows"]], [self.run_id])
        self.assertEqual(rc.knowledge(None), {"configured": False})

    def test_bad_graph_does_not_leak_the_path(self):
        with self.assertRaises(UiError) as ctx:
            rc.knowledge(str(self.dir / "nothing"))
        self.assertNotIn(str(self.dir), str(ctx.exception))

    def test_private_notes_are_not_shown(self):
        self.add_mine(self.run_note, "\nprivate idea\n")
        self.assertNotIn("private idea", json.dumps(rc.knowledge(self.graph_dir, str(self.vault))))


class ServerTests(RecordsBase):
    def setUp(self):
        super().setUp()
        self.runs = tempfile.mkdtemp(prefix="aica_ui_rec_")
        self.addCleanup(shutil.rmtree, self.runs, True)
        self.server, self.thread = sv.start_in_thread(default_repo_root(), runs_dir=os.path.join(self.runs, "ui"),
                                                      registry_dir=self.registry_dir, graph_dir=self.graph_dir, vault_dir=str(self.vault))
        self.port = self.server.server_address[1]
        self.addCleanup(self.stop)

    def stop(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(5)

    def get(self, path):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        try:
            conn.request("GET", path)
            resp = conn.getresponse()
            return resp.status, resp.read().decode("utf-8")
        finally:
            conn.close()

    def test_pages_and_nothing_written(self):
        before = snapshot(self.dir)
        for path in ("/experiments", f"/experiments/view?id={self.run_id}", "/knowledge", "/knowledge/find?kind=run", "/crosstest"):
            self.assertEqual(self.get(path)[0], 200, path)
        self.assertIn(self.run_id, self.get("/experiments")[1])
        self.assertEqual(json.loads(self.get("/api/knowledge/find?kind=run")[1])["total"], 1)
        self.assertEqual(self.get("/experiments/view?id=nope")[0], 404)
        self.assertEqual(self.get("/crosstest/matrix?job=nope")[0], 404)
        self.assertEqual(self.get("/crosstest/compare?base=a&other=b")[0], 404)
        self.assertEqual(snapshot(self.dir), before)

    def test_folders_cannot_come_from_the_request(self):
        other = tempfile.mkdtemp(prefix="aica_ui_other_")
        self.addCleanup(shutil.rmtree, other, True)
        status, body = self.get("/api/experiments?registry=" + other.replace("\\", "/"))
        self.assertEqual(json.loads(body)["total"], 3)

    def test_unconfigured_pages_say_so(self):
        server, thread = sv.start_in_thread(default_repo_root(), runs_dir=os.path.join(self.runs, "none"))
        self.addCleanup(thread.join, 5)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        conn = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=30)
        conn.request("GET", "/experiments")
        self.assertIn("--registry", conn.getresponse().read().decode())
        conn.close()


class CrossTestViewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runs = tempfile.mkdtemp(prefix="aica_ui_ct_")
        cls.manager = jb.JobManager(os.path.join(cls.runs, "ui"), default_repo_root(), timeout=300)
        cls.scenario = catalog.SCENARIOS[0]["id"]
        make = cls.manager.wait(cls.manager.start("crosstest-make", {"scenario": cls.scenario})["id"], 120)
        assert make["status"] == "done", cls.manager.tail_log(make["id"])
        cls.jobs = []
        for _ in range(2):
            job = cls.manager.start("crosstest-run", {"fixtures_job": make["id"], "scenario": cls.scenario})
            job = cls.manager.wait(job["id"], 300)
            assert job["status"] == "done", cls.manager.tail_log(job["id"])
            cls.jobs.append(job["id"])

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.runs, ignore_errors=True)

    def test_overview_matrix_compare(self):
        overview = rc.crosstest_overview(self.manager)
        self.assertEqual(sorted(r["id"] for r in overview["runs"]), sorted(self.jobs))
        self.assertEqual(overview["coverage"]["scenarios"], len(catalog.SCENARIOS))
        data = rc.crosstest_matrix(self.manager, self.jobs[0])
        self.assertIn(data["verdict"], ("PASS", "WARN", "FAIL"))
        self.assertEqual(data["matrix"]["cells"]["tabular"]["binary_classification"], "PASS")
        cmp_ = rc.crosstest_compare(self.manager, self.jobs[0], self.jobs[1])
        self.assertEqual(cmp_["compare"]["verdict"], "SAME")
        self.assertIsNone(rc.crosstest_matrix(self.manager, "../x"))
        make_id = [j["id"] for j in self.manager.list_jobs() if j["kind"] == "crosstest-make"][0]
        self.assertIsNone(rc.crosstest_matrix(self.manager, make_id))

    def test_cli_reads_only(self):
        before = snapshot(self.runs)
        runs = os.path.join(self.runs, "ui")
        self.assertEqual(run_cli("crosstest", "--runs", runs)[0], 0)
        code, out, _ = run_cli("crosstest", "--runs", runs, "--run", self.jobs[0])
        self.assertEqual(code, 0)
        self.assertIn("tabular", out)
        code, out, _ = run_cli("crosstest", "--runs", runs, "--compare", self.jobs[0], self.jobs[1], "--json")
        self.assertEqual(json.loads(out)["compare"]["verdict"], "SAME")
        self.assertEqual(run_cli("crosstest", "--runs", runs, "--run", "nope")[0], 2)
        self.assertEqual(snapshot(self.runs), before)


class CliRecordTests(RecordsBase):
    def test_commands(self):
        code, out, _ = run_cli("experiments", "--registry", self.registry_dir)
        self.assertEqual(code, 0)
        self.assertIn(self.run_id, out)
        code, out, _ = run_cli("knowledge", "--graph", self.graph_dir, "--vault", str(self.vault), "--json")
        self.assertEqual(code, 0)
        self.assertTrue(json.loads(out)["status"]["graph"]["ok"])
        self.assertEqual(run_cli("knowledge", "--graph", str(self.dir / "nothing"))[0], 2)

    def test_commands_do_not_write(self):
        before = snapshot(self.dir)
        run_cli("experiments", "--registry", self.registry_dir)
        run_cli("knowledge", "--graph", self.graph_dir, "--vault", str(self.vault))
        self.assertEqual(snapshot(self.dir), before)


if __name__ == "__main__":
    unittest.main()
