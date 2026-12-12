import contextlib
import io
import json
import os
import re
import unittest
from pathlib import Path

from src.experiment_management import tag_item
from src.knowledge_management import VaultError, build_graph, plan_vault, verify_vault, write_graph, write_vault
from src.knowledge_management import vault as kv
from src.knowledge_management.cli import main
from tests.test_knowledge_management_graph import GraphBase


def frontmatter(text):
    match = re.match(r"---\n(.*?)\n---\n", text, re.S)
    return match.group(1) if match else None


class VaultBase(GraphBase):
    def setUp(self):
        super().setUp()
        self.build()
        tag_item(self.reg, self.run_id, ["good", "v1"])
        tag_item(self.reg, self.sub_id, ["final"])
        self.g = self.graph()


class PlanTests(VaultBase):
    def test_one_note_per_node_plus_index_and_tags(self):
        files = plan_vault(self.g)
        notes = {p for p in files if p.split("/")[0] in kv.KIND_DIRS.values()}
        self.assertEqual(len(notes), len(self.g["nodes"]))
        self.assertIn("Index.md", files)
        self.assertEqual({p for p in files if p.startswith("Tags/")}, {"Tags/tag-final.md", "Tags/tag-good.md",
                                                                       "Tags/tag-v1.md"})
        self.assertIn(f"Runs/{self.run_id}.md", files)

    def test_note_content(self):
        files = plan_vault(self.g)
        run = files[f"Runs/{self.run_id}.md"]
        front = frontmatter(run)
        self.assertIn(f'id: "{self.run_id}"', front)
        self.assertIn('  - "aica/run"', front)
        self.assertIn('  - "good"', front)
        self.assertIn("aica_generated: true", front)
        self.assertIn("## Leads to", run)
        self.assertIn(f"[[{self.pred_id}|", run)
        self.assertTrue(run.rstrip().endswith(kv.MY_NOTES))
        self.assertEqual(run.count(kv.BEGIN), 1)
        self.assertEqual(run.count(kv.END), 1)
        pred = files[f"Predictions/{self.pred_id}.md"]
        self.assertIn("## Comes from", pred)
        self.assertIn(f"source_run: [[{self.run_id}|", pred)
        sub = files[f"Submissions/{self.sub_id}.md"]
        self.assertIn(f"predictions: [[{self.pred_id}|", sub)
        index = files["Index.md"]
        self.assertIn(f"[[{self.sub_id}|", index)
        self.assertIn("[[tag-good|good]]", index)

    def test_every_wikilink_points_at_a_note(self):
        files = plan_vault(self.g)
        names = {Path(p).stem for p in files}
        for path, text in files.items():
            for target in re.findall(r"\[\[([^\]|]+)(?:\|[^\]]*)?\]\]", text):
                self.assertIn(target, names, (path, target))

    def test_text_is_safe(self):
        files = plan_vault(self.g)
        for path, text in files.items():
            text.encode("ascii")
            self.assertNotIn("\r", text)
            self.assertNotIn(str(self.dir), text)
        self.assertEqual(plan_vault(self.g), files)

    def test_awkward_titles_cannot_break_notes(self):
        graph = json.loads(json.dumps(self.g))
        graph["nodes"][0]["title"] = "a | b [[x]] # y\nsecond `line`"
        sha = kv.kg._canonical({"nodes": graph["nodes"], "edges": graph["edges"]})
        graph["graph_sha256"] = sha
        text = plan_vault(graph)[kv.note_path(graph["nodes"][0])]
        title_line = [l for l in text.split("\n") if l.startswith("# ")][0]
        self.assertNotIn("|", title_line)
        self.assertNotIn("[[", title_line)
        self.assertEqual(text.count("\n# "), 1)

    def test_a_bad_graph_or_unsafe_text_gives_no_vault(self):
        graph = json.loads(json.dumps(self.g))
        graph["nodes"][0]["title"] = "changed"
        with self.assertRaises(VaultError):
            plan_vault(graph)
        graph = json.loads(json.dumps(self.g))
        graph["nodes"][0]["attrs"]["note"] = "C:\\Users\\me\\x"
        graph["graph_sha256"] = kv.kg._canonical({"nodes": graph["nodes"], "edges": graph["edges"]})
        with self.assertRaises(VaultError):
            plan_vault(graph)
        graph = json.loads(json.dumps(self.g))
        graph["nodes"][0]["id"] = "Bad Id"
        graph["graph_sha256"] = kv.kg._canonical({"nodes": graph["nodes"], "edges": graph["edges"]})
        with self.assertRaises(VaultError):
            plan_vault(graph)


class WriteTests(VaultBase):
    def test_write_and_verify(self):
        out = self.dir / "vault"
        written = write_vault(self.g, out)
        self.assertEqual(written["notes"], len(plan_vault(self.g)))
        self.assertTrue((out / ".aica-vault.json").is_file())
        self.assertTrue((out / "Runs" / f"{self.run_id}.md").is_file())
        result = verify_vault(out)
        self.assertEqual((result["ok"], result["missing"], result["edited"], result["extra"]), (True, [], [], []))
        with self.assertRaises(VaultError):
            write_vault(self.g, out)

    def test_verify_reports_missing_edited_and_extra(self):
        out = self.dir / "vault"
        write_vault(self.g, out)
        note = out / "Runs" / f"{self.run_id}.md"
        note.write_text(note.read_text(encoding="ascii") + "my own thought\n", encoding="ascii")
        (out / "Index.md").unlink()
        (out / "mine.md").write_text("hello", encoding="ascii")
        (out / ".obsidian").mkdir()
        (out / ".obsidian" / "app.json").write_text("{}", encoding="ascii")
        result = verify_vault(out)
        self.assertFalse(result["ok"])
        self.assertEqual(result["missing"], ["Index.md"])
        self.assertEqual(result["edited"], [f"Runs/{self.run_id}.md"])
        self.assertEqual(result["extra"], ["mine.md"])
        self.assertEqual(kv.block_of(note.read_text(encoding="ascii"))[:len(kv.BEGIN)], kv.BEGIN)

    def test_verify_refuses_a_folder_that_is_not_a_vault(self):
        with self.assertRaises(VaultError):
            verify_vault(self.dir)
        (self.dir / ".aica-vault.json").write_text("{}", encoding="ascii")
        with self.assertRaises(VaultError):
            verify_vault(self.dir)

    def test_a_non_empty_folder_is_never_used(self):
        out = self.dir / "full"
        out.mkdir()
        (out / "keep.md").write_text("mine", encoding="ascii")
        with self.assertRaises(VaultError):
            write_vault(self.g, out)
        self.assertEqual([p.name for p in out.iterdir()], ["keep.md"])

    def test_vault_from_a_written_graph(self):
        write_graph(self.g, self.dir / "kg")
        from src.knowledge_management import read_graph
        out = self.dir / "vault2"
        write_vault(read_graph(self.dir / "kg"), out)
        self.assertEqual(verify_vault(out)["ok"], True)
        self.assertEqual(build_graph(self.reg, base_dir=self.dir)["graph_sha256"], self.g["graph_sha256"])


class CliTests(VaultBase):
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
        graph_dir, vault = str(self.dir / "kg"), str(self.dir / "vault")
        write_graph(self.g, graph_dir)
        code, out, err = self.cli("vault", "--graph", graph_dir, "--output-dir", vault)
        self.assertEqual(code, 0, err)
        self.assertIn("My notes", out)
        self.assertEqual(self.cli("vault", "--graph", graph_dir, "--output-dir", vault)[0], 2)
        code, out, _ = self.cli("vault-verify", "--vault", vault)
        self.assertEqual(code, 0)
        self.assertIn("0 missing, 0 edited, 0 extra", out)
        (Path(vault) / "Index.md").unlink()
        code, out, _ = self.cli("vault-verify", "--vault", vault)
        self.assertEqual(code, 2)
        self.assertIn("missing  Index.md", out)
        self.assertEqual(self.cli("vault", "--graph", str(self.dir / "none"), "--output-dir", str(self.dir / "v3"))[0], 2)
        self.assertEqual(self.cli("vault-verify", "--vault", str(self.dir / "none"))[0], 2)


if __name__ == "__main__":
    unittest.main()
