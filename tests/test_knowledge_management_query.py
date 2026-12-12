import contextlib
import io
import json
import unittest
from pathlib import Path

from src.knowledge_management import (
    QueryError,
    find_nodes,
    insights,
    lineage,
    path_between,
    prepare_graphify,
    render_report,
    write_graph,
    write_report,
)
from src.knowledge_management import query as kq
from src.knowledge_management import vault as kv
from src.knowledge_management.cli import main
from src.prediction_submission import record_event, record_prepared
from tests.test_knowledge_management_notes import NotesBase

TOKEN = "gh" + "p_" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4"


class QueryBase(NotesBase):
    def data_id(self, graph=None):
        return [n["id"] for n in (graph or self.g)["nodes"] if n["kind"] == "data"][0]

    def scored_graph(self):
        ledger = self.dir / "ledger.jsonl"
        sha = record_prepared(ledger, self.sub_dir, self.dir)["submission_sha256"]
        record_event(ledger, sha, "submitted")
        record_event(ledger, sha, "scored", public_score=0.8, metric="f1")
        return self.graph(ledger=ledger)

    def with_lonely_node(self):
        graph = json.loads(json.dumps(self.g))
        lonely = dict(graph["nodes"][0], id="run-lonely", title="lonely run", tags=[])
        lonely["kind"] = "run"
        graph["nodes"].append(lonely)
        graph["graph_sha256"] = kv.kg._canonical({"nodes": graph["nodes"], "edges": graph["edges"]})
        return graph


class FindTests(QueryBase):
    def test_filters(self):
        self.assertEqual([r["id"] for r in find_nodes(self.g, kind="run")], [self.run_id])
        self.assertEqual([r["id"] for r in find_nodes(self.g, tag="FINAL")], [self.sub_id])
        self.assertEqual([r["id"] for r in find_nodes(self.g, text=self.pred_id[-6:].upper())], [self.pred_id])
        run = find_nodes(self.g, kind="run")[0]
        status = [n for n in self.g["nodes"] if n["id"] == self.run_id][0]["attrs"]["status"]
        self.assertEqual(len(find_nodes(self.g, kind="run", where={"status": status.lower()})), 1)
        self.assertEqual(find_nodes(self.g, kind="run", where={"status": "nope"}), [])
        self.assertEqual(run["tags"], ["good", "v1"])

    def test_a_bad_graph_is_refused(self):
        graph = json.loads(json.dumps(self.g))
        graph["nodes"][0]["title"] = "edited"
        with self.assertRaises(QueryError):
            find_nodes(graph)


class LineageTests(QueryBase):
    def test_up_down_and_depth(self):
        up = lineage(self.g, self.sub_id, "up")
        self.assertEqual((up[0]["id"], up[0]["distance"], up[0]["relation"]), (self.pred_id, 1, "predictions"))
        self.assertIn(self.run_id, [r["id"] for r in up if r["distance"] == 2])
        self.assertIn(self.data_id(), [r["id"] for r in up])
        down = lineage(self.g, self.run_id, "down")
        self.assertEqual([r["id"] for r in down[:2]], [self.pred_id, self.sub_id])
        self.assertEqual([r["id"] for r in lineage(self.g, self.run_id, "down", depth=1)], [self.pred_id])
        both = lineage(self.g, self.pred_id, "both", depth=1)
        self.assertEqual({r["direction"] for r in both}, {"up", "down"})
        with self.assertRaises(QueryError):
            lineage(self.g, "nothing")
        with self.assertRaises(QueryError):
            lineage(self.g, self.run_id, "sideways")

    def test_path_between(self):
        chain = path_between(self.g, self.data_id(), self.sub_id)
        self.assertEqual(chain[0]["from"], self.data_id())
        self.assertEqual(chain[-1]["to"], self.sub_id)
        back = path_between(self.g, self.sub_id, self.run_id)
        self.assertEqual(len(back), 2)
        self.assertEqual(path_between(self.g, self.run_id, self.run_id), [])
        lonely = self.with_lonely_node()
        self.assertIsNone(path_between(lonely, "run-lonely", self.sub_id))


class ReportTests(QueryBase):
    def test_insights(self):
        info = insights(self.g)
        self.assertEqual([r["id"] for r in info["submissions_not_scored"]], [self.sub_id])
        self.assertEqual(info["runs_without_predictions"], [])
        self.assertEqual(info["best_scores"], {})
        self.assertEqual(info["tags"], {"final": 1, "good": 1, "v1": 1})
        scored = insights(self.scored_graph())
        self.assertEqual(scored["submissions_not_scored"], [])
        self.assertEqual(scored["best_scores"]["f1"][0]["score"], 0.8)
        self.assertEqual([r["id"] for r in insights(self.with_lonely_node())["unlinked"]], ["run-lonely"])

    def test_report_text_and_file(self):
        text = render_report(self.scored_graph())
        text.encode("ascii")
        self.assertIn("## Best public scores", text)
        self.assertIn("| 0.8 |", text)
        self.assertIn("## Open ends", text)
        self.assertNotIn(str(self.dir), text)
        out = self.dir / "reports" / "knowledge.md"
        write_report(self.g, out)
        self.assertTrue(out.read_text(encoding="ascii").startswith("# Knowledge report"))
        with self.assertRaises(QueryError):
            write_report(self.g, out)


class GraphifyTests(QueryBase):
    def test_default_folder_leaves_your_notes_out(self):
        self.add_mine(self.run_note, "\nprivate idea about the run\n")
        out = self.dir / "graphify"
        done = prepare_graphify(self.g, out, self.vault)
        self.assertFalse(done["include_my_notes"])
        self.assertTrue((out / "notes" / "Runs" / f"{self.run_id}.md").is_file())
        self.assertTrue((out / "KNOWLEDGE_REPORT.md").is_file())
        readme = (out / "README_GRAPHIFY.md").read_text(encoding="utf-8")
        self.assertIn("did NOT run Graphify", readme)
        self.assertIn("is NOT included", readme)
        everything = "".join(p.read_text(encoding="utf-8") for p in out.rglob("*") if p.is_file())
        self.assertNotIn("private idea", everything)
        manifest = json.loads((out / kq.GRAPHIFY_FILE).read_text(encoding="ascii"))
        self.assertFalse(manifest["graphify_run"])
        self.assertEqual(set(manifest["files"]), {p.relative_to(out).as_posix() for p in out.rglob("*")
                                                  if p.is_file() and p.name != kq.GRAPHIFY_FILE})
        self.assertFalse((out / "graphify-out").exists())
        self.assertEqual(len(list((out / "notes").rglob("*.md"))), len(kv.plan_vault(self.g)))

    def test_your_notes_only_when_asked_and_checked(self):
        self.add_mine(self.run_note, "\nidea \u2713 for the report\n")
        with self.assertRaises(QueryError):
            prepare_graphify(self.g, self.dir / "g0", include_my_notes=True)
        out = self.dir / "g1"
        prepare_graphify(self.g, out, self.vault, include_my_notes=True)
        note = (out / "notes" / "Runs" / f"{self.run_id}.md").read_text(encoding="utf-8")
        self.assertIn("idea \u2713 for the report", note)
        self.assertIn("IS included", (out / "README_GRAPHIFY.md").read_text(encoding="utf-8"))
        self.add_mine(self.vault / "Index.md", "\nkey " + TOKEN + "\n")
        with self.assertRaises(QueryError):
            prepare_graphify(self.g, self.dir / "g2", self.vault, include_my_notes=True)
        self.assertFalse((self.dir / "g2").exists())

    def test_folder_rules(self):
        with self.assertRaises(QueryError):
            prepare_graphify(self.g, self.vault / "graphify", self.vault)
        full = self.dir / "full"
        full.mkdir()
        (full / "keep.txt").write_text("mine", encoding="ascii")
        with self.assertRaises(QueryError):
            prepare_graphify(self.g, full)
        self.assertEqual([p.name for p in full.iterdir()], ["keep.txt"])

    def test_graphify_is_never_run(self):
        source = Path(kq.__file__).read_text(encoding="utf-8")
        for word in ("subprocess", "os.system", "import graphify", "urllib", "requests", "socket"):
            self.assertNotIn(word, source)


class CliTests(QueryBase):
    def cli(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = main(list(argv))
        return code, out.getvalue(), err.getvalue()

    def test_commands(self):
        graph_dir = str(self.dir / "kg")
        write_graph(self.g, graph_dir)
        code, out, err = self.cli("find", "--graph", graph_dir, "--kind", "run", "--where", "notes=0")
        self.assertEqual(code, 0, err)
        self.assertIn(self.run_id, out)
        self.assertEqual(self.cli("find", "--graph", graph_dir, "--where", "broken")[0], 2)
        code, out, _ = self.cli("lineage", "--graph", graph_dir, "--item", self.sub_id, "--direction", "up")
        self.assertEqual(code, 0)
        self.assertIn("comes from", out)
        self.assertEqual(self.cli("lineage", "--graph", graph_dir, "--item", "nothing")[0], 2)
        code, out, _ = self.cli("path", "--graph", graph_dir, "--from", self.run_id, "--to", self.sub_id)
        self.assertEqual(code, 0)
        self.assertIn("2 step(s).", out)
        code, out, _ = self.cli("report", "--graph", graph_dir)
        self.assertEqual(code, 0)
        self.assertIn("# Knowledge report", out)
        report = str(self.dir / "r.md")
        self.assertEqual(self.cli("report", "--graph", graph_dir, "--output", report)[0], 0)
        self.assertEqual(self.cli("report", "--graph", graph_dir, "--output", report)[0], 2)
        code, out, _ = self.cli("graphify-prepare", "--graph", graph_dir, "--output-dir", str(self.dir / "gf"),
                                "--vault", str(self.vault))
        self.assertEqual(code, 0)
        self.assertIn("Graphify was NOT run", out)
        self.assertIn("your notes included: no", out)
        self.assertEqual(self.cli("graphify-prepare", "--graph", graph_dir, "--output-dir", str(self.dir / "gf"))[0], 2)


if __name__ == "__main__":
    unittest.main()
