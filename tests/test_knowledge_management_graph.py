import contextlib
import io
import json
import os
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

from src.experiment_management import build_manifest, generate_notebook, note_item, tag_item, write_manifest
from src.knowledge_management import (
    GraphError,
    build_graph,
    check_graph,
    neighbours,
    read_graph,
    render_graphml,
    write_graph,
)
from src.knowledge_management import graph as kg
from src.knowledge_management.cli import main
from src.prediction_submission import record_event, record_prepared
from tests.test_experiment_management_lineage import World
from tests.test_experiment_management_registry import FAKE_ENV


class GraphBase(World):
    def graph(self, **kw):
        return build_graph(self.reg, base_dir=self.dir, **kw)

    def kinds(self, graph):
        return {n["id"]: n["kind"] for n in graph["nodes"]}


class BuildTests(GraphBase):
    def test_nodes_edges_and_ids(self):
        self.build()
        tag_item(self.reg, self.run_id, ["good"])
        note_item(self.reg, self.run_id, "private thought about the run")
        graph = self.graph()
        kinds = self.kinds(graph)
        self.assertEqual(kinds[self.run_id], "run")
        self.assertEqual(kinds[self.pred_id], "prediction")
        self.assertEqual(kinds[self.sub_id], "submission")
        self.assertTrue(any(k == "data" for k in kinds.values()))
        rel = {(e["from"], e["to"], e["relation"]) for e in graph["edges"]}
        self.assertIn((self.run_id, self.pred_id, "source_run"), rel)
        self.assertIn((self.pred_id, self.sub_id, "predictions"), rel)
        run = [n for n in graph["nodes"] if n["id"] == self.run_id][0]
        self.assertEqual(run["tags"], ["good"])
        self.assertEqual(run["attrs"]["notes"], 1)
        self.assertNotIn("private thought", json.dumps(graph))
        self.assertEqual(check_graph(graph), [])
        self.assertEqual(graph["counts"]["run"], 1)

    def test_same_records_same_hash_whatever_the_time(self):
        self.build()
        a, b = self.graph(), self.graph()
        self.assertEqual(a["graph_sha256"], b["graph_sha256"])
        tag_item(self.reg, self.run_id, ["x"])
        self.assertNotEqual(self.graph()["graph_sha256"], a["graph_sha256"])

    def test_manifests_notebooks_and_ledger(self):
        self.build()
        manifests, notebooks = self.dir / "manifests", self.dir / "notebooks"
        write_manifest(build_manifest("run", self.run, self.dir, env=FAKE_ENV), manifests / "run.json")
        generate_notebook("run", self.run, notebooks / "run.ipynb", self.dir, env=FAKE_ENV)
        ledger = self.dir / "ledger.jsonl"
        sha = record_prepared(ledger, self.sub_dir, self.dir)["submission_sha256"]
        record_event(ledger, sha, "submitted")
        record_event(ledger, sha, "scored", public_score=0.8, metric="f1")
        graph = self.graph(manifests=manifests, notebooks=notebooks, ledger=ledger)
        kinds = self.kinds(graph)
        self.assertEqual(sorted(k for k in kinds.values() if k in ("manifest", "notebook")), ["manifest", "notebook"])
        relations = {e["relation"] for e in graph["edges"]}
        self.assertTrue({"documents", "describes"} <= relations)
        sub = [n for n in graph["nodes"] if n["id"] == self.sub_id][0]
        self.assertEqual(sub["attrs"]["ledger_state"], "scored")
        self.assertEqual(sub["attrs"]["public_scores"][0]["score"], 0.8)
        nb = [n for n in graph["nodes"] if n["kind"] == "notebook"][0]
        self.assertEqual(nb["attrs"]["verdict"], "PASS")
        self.assertEqual(check_graph(graph), [])

    def test_a_manifest_of_an_unregistered_item_is_dropped_and_reported(self):
        self.build()
        manifests = self.dir / "manifests"
        other = self.second()
        write_manifest(build_manifest("prediction", other, self.dir, env=FAKE_ENV), manifests / "other.json")
        graph = self.graph(manifests=manifests)
        self.assertNotIn("manifest", set(self.kinds(graph).values()))
        self.assertIn("not in the registry", graph["dropped"][0]["reason"])

    def test_refusals(self):
        self.build()
        with self.assertRaises(GraphError):
            self.graph(manifests=self.dir / "none")
        with self.assertRaises(GraphError):
            self.graph(notebooks=self.dir / "none")
        (self.reg / "registry.jsonl").write_bytes(b"junk\n")
        with self.assertRaises(GraphError):
            self.graph()

    def test_secrets_and_absolute_paths_are_dropped(self):
        dropped = []
        node = kg._node("x", "run", "t", {"a": "ghp_" + "Ab1" * 12, "b": "C:\\Users\\me\\x", "c": "artifacts\\runs\\x",
                                          "d": ["/home/me/y", "fine"]}, [], dropped)
        self.assertEqual(node["attrs"], {"a": None, "b": None, "c": "artifacts\\runs\\x", "d": [None, "fine"]})
        self.assertEqual(len(dropped), 3)


class WriteReadTests(GraphBase):
    def test_write_read_check_and_graphml(self):
        self.build()
        graph = self.graph()
        out = self.dir / "kg"
        written = write_graph(graph, out)
        self.assertEqual(sorted(p.name for p in out.iterdir()), ["graph.graphml", "graph.json"])
        self.assertEqual(written["graph_sha256"], graph["graph_sha256"])
        for name in ("graph.json", "graph.graphml"):
            raw = (out / name).read_bytes()
            raw.decode("ascii")
            self.assertNotIn(b"\r", raw)
            self.assertNotIn(str(self.dir).encode(), raw)
        self.assertEqual(read_graph(out)["graph_sha256"], graph["graph_sha256"])
        root = ET.fromstring((out / "graph.graphml").read_text(encoding="ascii"))
        ns = {"g": "http://graphml.graphdrawing.org/xmlns"}
        self.assertEqual(len(root.findall(".//g:node", ns)), len(graph["nodes"]))
        self.assertEqual(len(root.findall(".//g:edge", ns)), len(graph["edges"]))
        with self.assertRaises(GraphError):
            write_graph(graph, out)

    def test_an_edited_graph_does_not_verify(self):
        self.build()
        out = self.dir / "kg"
        write_graph(self.graph(), out)
        data = json.loads((out / "graph.json").read_text(encoding="ascii"))
        data["nodes"][0]["title"] = "changed"
        (out / "graph.json").write_text(json.dumps(data), encoding="ascii")
        with self.assertRaises(GraphError):
            read_graph(out)
        data = json.loads((out / "graph.json").read_text(encoding="ascii"))
        data["edges"].append({"from": "nope", "to": "nope2", "relation": "x", "stale": False})
        self.assertTrue(any("does not exist" in p for p in check_graph(data)))
        self.assertEqual(check_graph({}), ["not a knowledge graph (aica-knowledge-graph/1)"])
        with self.assertRaises(GraphError):
            read_graph(self.dir / "empty")

    def test_xml_is_escaped(self):
        graph = {"schema": kg.GRAPH_SCHEMA, "nodes": [{"id": "a&b", "kind": "run", "title": "<x> & \"y\"", "tags": [],
                                                       "attrs": {}}], "edges": []}
        root = ET.fromstring(render_graphml(graph))
        self.assertEqual(root.find(".//{http://graphml.graphdrawing.org/xmlns}node").get("id"), "a&b")

    def test_neighbours(self):
        self.build()
        graph = self.graph()
        around = neighbours(graph, self.pred_id)
        self.assertIn(self.run_id, [e["from"] for e in around["in"]])
        self.assertEqual([e["to"] for e in around["out"]], [self.sub_id])
        with self.assertRaises(GraphError):
            neighbours(graph, "run-nope")


class CliTests(GraphBase):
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
        out_dir = str(self.dir / "kg")
        code, out, err = self.cli("build", "--registry", str(self.reg), "--output-dir", out_dir)
        self.assertEqual(code, 0, err)
        self.assertIn("run 1", out)
        self.assertEqual(self.cli("build", "--registry", str(self.reg), "--output-dir", out_dir)[0], 2)
        code, out, _ = self.cli("check", "--graph", out_dir)
        self.assertEqual((code, "graph OK." in out), (0, True))
        code, out, _ = self.cli("show", "--graph", out_dir)
        self.assertIn(self.run_id, out)
        code, out, _ = self.cli("show", "--graph", out_dir, "--item", self.pred_id)
        self.assertIn("source_run", out)
        self.assertEqual(self.cli("show", "--graph", out_dir, "--item", "run-nope")[0], 2)
        (Path(out_dir) / "graph.json").write_text("{}", encoding="ascii")
        self.assertEqual(self.cli("check", "--graph", out_dir)[0], 2)
        self.assertEqual(self.cli("check", "--graph", str(self.dir / "none"))[0], 2)


if __name__ == "__main__":
    unittest.main()
