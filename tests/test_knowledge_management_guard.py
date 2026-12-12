import contextlib
import io
import json
import unittest

from src.experiment_management import tag_item
from src.knowledge_management import apply_sync, check_vault, write_graph, write_guard_report
from src.knowledge_management import guard as kgd
from src.knowledge_management import vault as kv
from src.knowledge_management.cli import main
from tests.test_knowledge_management_notes import NotesBase

TOKEN = "gh" + "p_" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4"
WINDOWS_PATH = "C:" + "\\Users\\someone\\data.csv"


class GuardBase(NotesBase):
    def guard(self, graph=None):
        return check_vault(self.vault, graph)

    def found(self, report, check=None, path=None):
        return [f for f in report["findings"] if (check is None or f["check"] == check) and (path is None or f["path"] == path)]

    def write_mine(self, text, path=None):
        path = path or self.run_note
        self.add_mine(path, "\n" + text + "\n")

    @property
    def run_rel(self):
        return f"Runs/{self.run_id}.md"


class CleanTests(GuardBase):
    def test_a_fresh_vault_passes_and_nothing_changes(self):
        before = self.snapshot()
        report = self.guard(self.g)
        self.assertEqual(report["verdict"], kgd.VERDICT_PASS, report["findings"])
        self.assertEqual(report["notes"], len(kv.plan_vault(self.g)))
        self.assertGreater(report["links"], 0)
        self.assertFalse(report["stale"])
        self.assertEqual(self.snapshot(), before)

    def test_obsidian_folder_and_good_links_are_fine(self):
        (self.vault / ".obsidian").mkdir()
        (self.vault / ".obsidian" / "workspace.json").write_text('{"x": "C:' + '\\\\x"}', encoding="ascii")
        (self.vault / "pic.png").write_bytes(b"\x89PNG")
        self.write_mine(f"See [[{self.pred_id}|the prediction]], [[Runs/{self.run_id}.md#Leads to]], ![[pic.png]], "
                        f"[[Index]] and [index](../Index.md).\nRelative path data\\\\raw\\\\x.csv is fine.")
        report = self.guard()
        self.assertEqual(report["verdict"], kgd.VERDICT_PASS, report["findings"])


class ContentTests(GuardBase):
    def test_a_secret_in_your_notes_fails_without_showing_it(self):
        self.write_mine("line one\nmy key " + TOKEN)
        report = self.guard()
        self.assertEqual(report["verdict"], kgd.VERDICT_FAIL)
        hit = self.found(report, "secret")[0]
        self.assertEqual((hit["path"], hit["region"]), (self.run_rel, "yours"))
        lines = self.run_note.read_text(encoding="utf-8").split("\n")
        self.assertIn(TOKEN, lines[hit["line"] - 1])
        self.assertNotIn(TOKEN, json.dumps(report))

    def test_absolute_paths_but_not_relative_ones(self):
        mine = self.vault / "mine.md"
        mine.write_text(f"[[Index]]\nfile {WINDOWS_PATH}\nunc \\\\server\\share\\x\nok data\\\\raw\\\\x.csv\n",
                        encoding="ascii")
        report = self.guard()
        lines = sorted(f["line"] for f in self.found(report, "absolute_path", "mine.md"))
        self.assertEqual(lines, [2, 3])
        self.assertNotIn("someone", json.dumps(report))

    def test_test_labels(self):
        self.write_mine("Do not load test_labels.csv\nThe answers look good.\n```python\nscore(y_test, pred)\n```")
        report = self.guard()
        self.assertEqual([f["severity"] for f in self.found(report, "test_labels")], [kgd.FAIL])
        names = self.found(report, "test_label_name")
        self.assertEqual(len(names), 1)
        self.assertEqual(names[0]["severity"], kgd.WARN)
        self.assertIn("y_test", self.run_note.read_text(encoding="utf-8").split("\n")[names[0]["line"] - 1])


class LinkTests(GuardBase):
    def test_broken_links_in_your_text_warn(self):
        self.write_mine("[[no-such-note]] and ![[missing.png]] and [x](nowhere.md)")
        report = self.guard()
        broken = self.found(report, "broken_link", self.run_rel)
        self.assertEqual(len(broken), 3)
        self.assertEqual({f["severity"] for f in broken}, {kgd.WARN})
        self.assertEqual(report["verdict"], kgd.VERDICT_WARN)

    def test_a_missing_note_breaks_the_tools_links(self):
        (self.vault / "Predictions" / f"{self.pred_id}.md").unlink()
        report = self.guard()
        self.assertEqual(report["verdict"], kgd.VERDICT_FAIL)
        self.assertTrue(self.found(report, "missing", f"Predictions/{self.pred_id}.md"))
        tool = [f for f in self.found(report, "broken_link") if f["region"] == "tool"]
        self.assertTrue(tool)
        self.assertEqual({f["severity"] for f in tool}, {kgd.FAIL})
        apply_sync(self.g, self.vault)
        self.assertEqual(self.guard()["verdict"], kgd.VERDICT_PASS)

    def test_orphans_and_ambiguous_names(self):
        (self.vault / "mine.md").write_text("nobody links here\n", encoding="ascii")
        report = self.guard()
        self.assertTrue(self.found(report, "orphan", "mine.md"))
        self.write_mine("[[mine]]")
        self.assertFalse(self.found(self.guard(), "orphan", "mine.md"))
        (self.vault / "Extra").mkdir()
        (self.vault / "Extra" / f"{self.run_id}.md").write_text("[[Index]]\n", encoding="ascii")
        self.assertTrue(self.found(self.guard(), "ambiguous"))


class StructureTests(GuardBase):
    def test_edited_region_temp_file_and_bad_encoding(self):
        self.run_note.write_bytes(self.run_note.read_bytes().replace(b"## Leads to", b"## Leads to (edit)"))
        (self.vault / "Runs" / ".x.md.aica-tmp").write_bytes(b"x")
        (self.vault / "bad.md").write_bytes(b"\xff\xfe\x00bad")
        report = self.guard()
        self.assertTrue(self.found(report, "managed", self.run_rel))
        self.assertTrue(self.found(report, "temporary"))
        self.assertEqual(self.found(report, "encoding", "bad.md")[0]["severity"], kgd.FAIL)

    def test_stale_vault_bad_graph_and_unreadable_vault(self):
        tag_item(self.reg, self.run_id, ["fresh"])
        newer = self.graph()
        report = self.guard(newer)
        self.assertTrue(report["stale"])
        self.assertTrue(self.found(report, "stale"))
        broken = json.loads(json.dumps(newer))
        broken["nodes"][0]["title"] = "changed"
        self.assertTrue(self.found(self.guard(broken), "graph"))
        (self.vault / kv.VAULT_FILE).unlink()
        report = self.guard()
        self.assertEqual(report["verdict"], kgd.VERDICT_FAIL)
        self.assertNotIn(str(self.dir), json.dumps(report))
        self.assertEqual(check_vault(self.dir / "none")["verdict"], kgd.VERDICT_FAIL)

    def test_report_file(self):
        self.write_mine("secret " + TOKEN)
        report = self.guard()
        out = self.dir / "reports" / "guard.json"
        write_guard_report(report, out, self.vault)
        text = out.read_text(encoding="ascii")
        self.assertNotIn(TOKEN, text)
        self.assertEqual(json.loads(text)["verdict"], kgd.VERDICT_FAIL)
        with self.assertRaises(kv.VaultError):
            write_guard_report(report, out, self.vault)
        with self.assertRaises(kv.VaultError):
            write_guard_report(report, self.vault / "guard.json", self.vault)
        self.assertFalse((self.vault / "guard.json").exists())


class CliTests(GuardBase):
    def cli(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = main(list(argv))
        return code, out.getvalue(), err.getvalue()

    def test_commands(self):
        vault, graph_dir = str(self.vault), str(self.dir / "kg")
        write_graph(self.g, graph_dir)
        code, out, err = self.cli("guard", "--vault", vault, "--graph", graph_dir)
        self.assertEqual(code, 0, err)
        self.assertIn("verdict: PASS", out)
        (self.vault / "mine.md").write_text("alone\n", encoding="ascii")
        code, out, _ = self.cli("guard", "--vault", vault)
        self.assertEqual(code, 0)
        self.assertIn("PASS_WITH_WARNINGS", out)
        self.assertEqual(self.cli("guard", "--vault", vault, "--strict")[0], 3)
        self.write_mine("key " + TOKEN)
        report = str(self.dir / "guard.json")
        code, out, _ = self.cli("guard", "--vault", vault, "--report", report)
        self.assertEqual(code, 3)
        self.assertIn("secret", out)
        self.assertNotIn(TOKEN, out)
        self.assertIn("report: ", out)
        self.assertEqual(self.cli("guard", "--vault", vault, "--report", report)[0], 2)
        self.assertEqual(self.cli("guard", "--vault", vault, "--graph", str(self.dir / "none"))[0], 2)


if __name__ == "__main__":
    unittest.main()
