import contextlib
import io
import json
import os
import unittest
from pathlib import Path

from src.experiment_management import (
    RegistryError,
    build_lineage,
    note_item,
    query_items,
    read_registry,
    stale_records,
    tag_item,
    trace,
)
from src.experiment_management import lineage as lin
from src.experiment_management import registry as reg
from src.experiment_management.cli import main
from src.prediction_submission import (
    build_submission_file,
    create_blend,
    record_event,
    record_prepared,
    validate_submission,
)
from tests.test_experiment_management_registry import FAKE_ENV, RegistryBase
from tests.test_prediction_submission_ledger import BlendBase


class World(RegistryBase, BlendBase):
    """A run, its prediction and a validated submission, all registered."""

    def build(self, with_submission=True):
        self.run_id = self.register("run", self.run)["item"]
        self.pred_id = self.register("prediction", self.folder)["item"]
        self.sub_dir = None
        self.sub_id = None
        if with_submission:
            self.sub_dir = Path(build_submission_file(self.mspec(), self.folder, self.dir)["path"]).parent
            validate_submission(self.sub_dir, self.dir)
            self.sub_id = self.register("submission", self.sub_dir)["item"]
        return self

    def graph(self, ledger=None):
        return build_lineage(self.reg, ledger, self.dir)

    def relations(self, graph):
        return {(e["from"], e["to"], e["relation"]) for e in graph["edges"]}


class LineageTests(World):
    def test_chain_from_data_to_submission(self):
        self.build()
        graph = self.graph()
        rel = self.relations(graph)
        self.assertIn((self.run_id, self.pred_id, "source_run"), rel)
        self.assertIn((self.pred_id, self.sub_id, "predictions"), rel)
        data = [n for n in graph["nodes"].values() if n["kind"] == "data"]
        self.assertTrue(data)
        self.assertTrue(any(e["relation"] == "trained_on" and e["to"] == self.run_id for e in graph["edges"]))
        self.assertTrue(any(e["relation"] == "test_data" and e["to"] == self.pred_id for e in graph["edges"]))
        self.assertEqual(graph["unresolved"], [])
        self.assertFalse(any(e["stale"] for e in graph["edges"]))
        up = trace(graph, self.sub_id)
        self.assertEqual(up["ancestors"][0], self.pred_id)
        self.assertIn(self.run_id, up["ancestors"])
        self.assertTrue(any(a.startswith("data-") for a in up["ancestors"]))
        self.assertEqual(trace(graph, self.run_id)["descendants"], [self.pred_id, self.sub_id])
        with self.assertRaises(RegistryError):
            trace(graph, "run-nope")

    def test_unresolved_parents_are_reported_not_guessed(self):
        self.pred_id = self.register("prediction", self.folder)["item"]
        graph = self.graph()
        self.assertEqual([(u["item"], u["relation"]) for u in graph["unresolved"]], [(self.pred_id, "source_run")])
        self.assertFalse(any(e["relation"] == "source_run" for e in graph["edges"]))
        sub = Path(build_submission_file(self.mspec(), self.folder, self.dir)["path"]).parent
        reg.register(self.reg, "submission", sub, self.dir, env=FAKE_ENV)
        entries, _ = read_registry(self.reg)
        self.assertEqual(len(entries), 2)
        graph = self.graph()
        self.assertEqual(len(graph["unresolved"]), 1)

    def test_a_blend_links_its_components(self):
        other = self.second()
        a = self.register("prediction", self.folder)["item"]
        b = self.register("prediction", other)["item"]
        blend = Path(create_blend([self.folder, other], "blend1", self.dir / "preds", base_dir=self.dir)["folder"])
        c = self.register("prediction", blend)["item"]
        rel = self.relations(self.graph())
        self.assertIn((a, c, "blend_component"), rel)
        self.assertIn((b, c, "blend_component"), rel)

    def test_blend_with_unregistered_component_is_unresolved(self):
        other = self.second()
        self.register("prediction", self.folder)
        blend = Path(create_blend([self.folder, other], "blend1", self.dir / "preds", base_dir=self.dir)["folder"])
        c = self.register("prediction", blend)["item"]
        mine = [u for u in self.graph()["unresolved"] if u["item"] == c and u["relation"] == "blend_component"]
        self.assertEqual(len(mine), 1)

    def test_ledger_state_is_attached_to_the_submission(self):
        self.build()
        ledger = self.dir / "ledger" / "ledger.jsonl"
        record_prepared(ledger, self.sub_dir, self.dir)
        sha = reg.get_item(self.reg, self.sub_id)["facts"]["submission_sha256"]
        self.assertEqual(self.graph(ledger)["nodes"][self.sub_id]["ledger"]["state"], "prepared")
        record_event(ledger, sha, "submitted")
        record_event(ledger, sha, "scored", public_score=0.81, metric="f1")
        graph = self.graph(ledger)
        self.assertEqual(graph["nodes"][self.sub_id]["ledger"]["public_scores"][0]["score"], 0.81)
        self.assertEqual(graph["ledger_problems"], [])
        text = "\n".join(lin.render(graph, self.sub_id))
        self.assertIn("score:0.81", text)
        self.assertIn("source_run:", text)
        self.assertEqual(self.graph()["nodes"][self.sub_id].get("ledger"), None)

    def test_ledger_submission_not_in_registry_is_listed(self):
        self.build(with_submission=False)
        sub = Path(build_submission_file(self.mspec(), self.folder, self.dir)["path"]).parent
        validate_submission(sub, self.dir)
        ledger = self.dir / "l.jsonl"
        record_prepared(ledger, sub, self.dir)
        self.assertEqual(len(self.graph(ledger)["ledger_unregistered"]), 1)

    def test_render_whole_registry(self):
        self.build()
        text = "\n".join(lin.render(self.graph()))
        self.assertIn(self.run_id, text)
        self.assertIn(self.sub_id, text)
        self.assertIn(self.pred_id, text)
        self.assertIn("trained_on:", text)

    def test_a_broken_registry_is_reported(self):
        self.build()
        (self.reg / "registry.jsonl").write_bytes(b"junk\n")
        self.assertTrue(self.graph()["registry_problems"])


class QueryTests(World):
    def test_tags_kind_status_text_and_descent(self):
        self.build()
        tag_item(self.reg, self.run_id, ["good", "v1"])
        tag_item(self.reg, self.pred_id, ["good"])
        tag_item(self.reg, self.sub_id, ["v1", "final"])
        note_item(self.reg, self.pred_id, "the Passenger baseline")

        def ids(**kw):
            found, problems = query_items(self.reg, **kw)
            self.assertEqual(problems, [])
            return {i["item"] for i in found}
        self.assertEqual(ids(tags_all=["good", "v1"]), {self.run_id})
        self.assertEqual(ids(tags_any=["final", "good"]), {self.run_id, self.pred_id, self.sub_id})
        self.assertEqual(ids(tags_all=["good"], tags_not=["v1"]), {self.pred_id})
        self.assertEqual(ids(kind="submission"), {self.sub_id})
        self.assertEqual(ids(status="COMPLETED", kind="run"), {self.run_id})
        self.assertEqual(ids(status="READY"), {self.sub_id})
        self.assertEqual(ids(text="passenger"), {self.pred_id})
        self.assertEqual(ids(descends_from=self.run_id), {self.pred_id, self.sub_id})
        self.assertEqual(ids(descends_from=self.run_id, tags_all=["v1"]), {self.sub_id})
        self.assertEqual(ids(tags_all=["nothing"]), set())
        self.assertEqual(ids(), {self.run_id, self.pred_id, self.sub_id})
        with self.assertRaises(RegistryError):
            query_items(self.reg, descends_from="run-nope")


class StaleTests(World):
    def rows(self, **kw):
        report = stale_records(self.reg, self.dir, **kw)
        return {r["item"]: r for r in report["items"]}, report

    def test_everything_current(self):
        self.build()
        rows, report = self.rows()
        self.assertEqual({r["status"] for r in rows.values()}, {lin.CURRENT})
        self.assertEqual(report["counts"]["CURRENT"], 3)

    def test_missing_folder_makes_children_stale(self):
        self.build()
        import shutil
        shutil.rmtree(self.sub_dir)
        rows, _ = self.rows()
        self.assertEqual(rows[self.sub_id]["status"], lin.MISSING)
        self.assertEqual(rows[self.pred_id]["status"], lin.CURRENT)

    def test_changed_prediction_is_invalid_or_stale_and_marks_the_submission(self):
        self.build()
        target = self.folder / "test_predictions.csv"
        target.write_bytes(target.read_bytes() + b"t99,0,0.9,0.1\n")
        rows, _ = self.rows()
        self.assertIn(rows[self.pred_id]["status"], (lin.STALE, lin.INVALID))
        self.assertTrue(rows[self.pred_id]["reasons"])
        self.assertEqual(rows[self.sub_id]["status"], lin.STALE)
        self.assertIn(self.pred_id, " ".join(rows[self.sub_id]["reasons"]))
        self.assertEqual(rows[self.run_id]["status"], lin.CURRENT)

    def test_a_new_version_of_the_parent_makes_the_link_stale(self):
        self.build()
        item = reg.get_item(self.reg, self.run_id)
        facts = dict(item["facts"], spec_sha256="f" * 64)
        reg._append(self.reg, {"event": "updated", "item": self.run_id, "kind": "run", "path": item["path"],
                               "facts": facts, "state_sha": reg.state_sha(facts),
                               "environment_sha": item["environment_sha"]})
        graph = self.graph()
        stale_edges = [e for e in graph["edges"] if e["stale"]]
        self.assertEqual([(e["from"], e["to"]) for e in stale_edges], [(self.run_id, self.pred_id)])
        rows, _ = self.rows()
        self.assertEqual(rows[self.run_id]["status"], lin.STALE)
        self.assertEqual(rows[self.pred_id]["status"], lin.STALE)
        self.assertEqual(rows[self.sub_id]["status"], lin.STALE)

    def test_unlinked_is_not_current(self):
        self.register("prediction", self.folder)
        rows, _ = self.rows()
        self.assertEqual(list(rows.values())[0]["status"], lin.UNLINKED)

    def test_ledger_says_submitted_but_not_ready(self):
        self.build()
        ledger = self.dir / "l.jsonl"
        record_prepared(ledger, self.sub_dir, self.dir)
        sha = reg.get_item(self.reg, self.sub_id)["facts"]["submission_sha256"]
        record_event(ledger, sha, "submitted")
        item = reg.get_item(self.reg, self.sub_id)
        facts = dict(item["facts"], validation="NOT_READY")
        reg._append(self.reg, {"event": "updated", "item": self.sub_id, "kind": "submission", "path": item["path"],
                               "facts": facts, "state_sha": reg.state_sha(facts),
                               "environment_sha": item["environment_sha"]})
        rows, _ = self.rows(ledger=ledger)
        self.assertTrue(any("ledger says" in r for r in rows[self.sub_id]["reasons"]))

    def test_registry_problems_are_returned(self):
        self.build()
        (self.reg / "registry.jsonl").write_bytes(b"junk\n")
        self.assertTrue(stale_records(self.reg, self.dir)["registry_problems"])


class CliTests(World):
    def cli(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        cwd = os.getcwd()
        os.chdir(self.dir)
        try:
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                code = main(list(argv))
        finally:
            os.chdir(cwd)
        return code, out.getvalue(), err.getvalue()

    def test_commands(self):
        self.build()
        reg_dir = str(self.reg)
        tag_item(self.reg, self.run_id, ["good"])
        code, out, _ = self.cli("lineage", "--registry", reg_dir)
        self.assertEqual(code, 0)
        self.assertIn(self.sub_id, out)
        code, out, _ = self.cli("lineage", "--registry", reg_dir, "--item", self.sub_id, "--json")
        self.assertEqual(json.loads(out)["ancestors"][0], self.pred_id)
        self.assertEqual(self.cli("lineage", "--registry", reg_dir, "--item", "run-nope")[0], 2)
        code, out, _ = self.cli("query", "--registry", reg_dir, "--tag-all", "good")
        self.assertIn("1 item(s).", out)
        self.assertIn(self.run_id, out)
        code, out, _ = self.cli("query", "--registry", reg_dir, "--descends-from", self.run_id, "--kind", "submission")
        self.assertIn(self.sub_id, out)
        code, out, _ = self.cli("stale", "--registry", reg_dir)
        self.assertEqual(code, 0, out)
        self.assertIn("3 CURRENT", out)
        self.assertIn("Nothing was changed.", out)
        import shutil
        shutil.rmtree(self.sub_dir)
        code, out, _ = self.cli("stale", "--registry", reg_dir)
        self.assertEqual(code, 2)
        self.assertIn("MISSING", out)
        (self.reg / "registry.jsonl").write_bytes(b"junk\n")
        self.assertEqual(self.cli("lineage", "--registry", reg_dir)[0], 2)
        self.assertEqual(self.cli("query", "--registry", reg_dir)[0], 2)


if __name__ == "__main__":
    unittest.main()
