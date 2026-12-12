import contextlib
import io
import json
import unittest
from pathlib import Path
from unittest import mock

from src.experiment_management import tag_item
from src.knowledge_management import NotesError, apply_sync, plan_sync, read_vault_notes, verify_vault, write_graph, write_vault
from src.knowledge_management import notes as kn
from src.knowledge_management import vault as kv
from src.knowledge_management.cli import main
from tests.test_knowledge_management_vault import VaultBase

MINE = "\nMy idea: try a lower learning rate.\n\n- second line, with ## a heading-like text\n- emoji \u2713 and accents \u00e9\n"


class NotesBase(VaultBase):
    def setUp(self):
        super().setUp()
        self.vault = self.dir / "vault"
        write_vault(self.g, self.vault)
        self.run_note = self.vault / "Runs" / f"{self.run_id}.md"

    def add_mine(self, path, mine=MINE):
        text = path.read_bytes().decode("utf-8")
        managed, empty = kn.split_note(text)
        self.assertEqual(empty, "\n")
        path.write_bytes((managed + mine).encode("utf-8"))

    def mine_of(self, path):
        return kn.split_note(path.read_bytes().decode("utf-8"))[1]

    def new_graph(self):
        tag_item(self.reg, self.run_id, ["fresh"], ["v1"])
        return self.graph()

    def snapshot(self):
        return {p.relative_to(self.vault).as_posix(): p.read_bytes() for p in self.vault.rglob("*") if p.is_file()}

    def actions(self, plan):
        return {row["path"]: row["action"] for row in plan["actions"]}


class SplitTests(unittest.TestCase):
    def test_regions(self):
        note = f"---\nid: \"x\"\n---\n\n{kv.BEGIN}\n# X\n{kv.END}\n\n{kv.MY_NOTES}\n\nhello\n"
        managed, mine = kn.split_note(note)
        self.assertTrue(managed.endswith(kv.MY_NOTES + "\n"))
        self.assertEqual(mine, "\nhello\n")
        self.assertEqual(managed + mine, note)

    def test_broken_notes(self):
        self.assertIsNone(kn.split_note("just text")[0])
        self.assertIsNone(kn.split_note(f"{kv.END}\n{kv.BEGIN}\n\n{kv.MY_NOTES}\n")[0])
        self.assertIsNone(kn.split_note(f"{kv.BEGIN}\nx\n{kv.END}\n\nno heading\n")[0])
        self.assertIsNone(kn.split_note(f"{kv.BEGIN}\n{kv.BEGIN}\n{kv.END}\n\n{kv.MY_NOTES}\n")[0])
        managed, mine = kn.split_note(f"{kv.BEGIN}\n{kv.END}\n\n{kv.MY_NOTES}")
        self.assertEqual((managed[-len(kv.MY_NOTES) - 1:], mine), (kv.MY_NOTES + "\n", ""))
        managed, mine = kn.split_note(f"{kv.BEGIN}\n{kv.END}\n\n{kv.MY_NOTES}\n\nI quote {kv.BEGIN} here\n")
        self.assertIn(kv.BEGIN, mine)


class ReadTests(NotesBase):
    def test_fresh_vault_has_no_text(self):
        result = read_vault_notes(self.vault)
        self.assertEqual((result["with_text"], result["conflicts"]), (0, 0))
        self.assertEqual(len(result["notes"]), len(kv.plan_vault(self.g)))

    def test_your_text_is_read_back_and_nothing_written(self):
        self.add_mine(self.run_note)
        before = self.snapshot()
        result = read_vault_notes(self.vault)
        row = [r for r in result["notes"] if r["path"] == f"Runs/{self.run_id}.md"][0]
        self.assertEqual((row["state"], row["text"]), ("ok", MINE.strip("\n")))
        self.assertEqual(row["lines"], 4)
        self.assertEqual(result["with_text"], 1)
        self.assertEqual(self.snapshot(), before)

    def test_unsafe_record_is_refused(self):
        record = json.loads((self.vault / kv.VAULT_FILE).read_text(encoding="ascii"))
        record["files"]["../outside.md"] = "0" * 64
        (self.vault / kv.VAULT_FILE).write_text(json.dumps(record), encoding="ascii")
        with self.assertRaises(NotesError):
            read_vault_notes(self.vault)
        with self.assertRaises(NotesError):
            apply_sync(self.g, self.vault)
        self.assertFalse((self.dir / "outside.md").exists())


class SyncTests(NotesBase):
    def test_same_graph_changes_nothing(self):
        self.add_mine(self.run_note)
        before = self.snapshot()
        plan = apply_sync(self.g, self.vault)
        self.assertEqual(set(self.actions(plan).values()), {"unchanged"})
        self.assertEqual(plan["written"], [])
        after = self.snapshot()
        del before[kv.VAULT_FILE], after[kv.VAULT_FILE]
        self.assertEqual(after, before)

    def test_plan_reads_only(self):
        self.add_mine(self.run_note)
        before = self.snapshot()
        plan = plan_sync(self.new_graph(), self.vault)
        self.assertEqual(self.actions(plan)[f"Runs/{self.run_id}.md"], "update")
        self.assertEqual(self.snapshot(), before)
        self.assertNotIn("_writes", kn.public_plan(plan))
        self.assertNotIn("learning rate", json.dumps(kn.public_plan(plan)))

    def test_new_graph_keeps_your_text_byte_for_byte(self):
        self.add_mine(self.run_note)
        index = self.vault / "Index.md"
        self.add_mine(index, "\nindex thoughts\n")
        graph = self.new_graph()
        plan = apply_sync(graph, self.vault)
        acts = self.actions(plan)
        self.assertEqual(acts[f"Runs/{self.run_id}.md"], "update")
        self.assertEqual(acts["Tags/tag-fresh.md"], "create")
        self.assertEqual(acts["Tags/tag-v1.md"], "retired")
        self.assertEqual(plan["counts"]["conflict"], 0)
        text = self.run_note.read_bytes().decode("utf-8")
        self.assertEqual(self.mine_of(self.run_note), MINE)
        self.assertIn('"fresh"', text)
        self.assertNotIn('"v1"', text.split(kv.MY_NOTES)[0])
        self.assertEqual(self.mine_of(index), "\nindex thoughts\n")
        self.assertTrue((self.vault / "Tags" / "tag-v1.md").is_file())
        record = json.loads((self.vault / kv.VAULT_FILE).read_text(encoding="ascii"))
        self.assertEqual((record["phase"], record["graph_sha256"]), ("16.3", graph["graph_sha256"]))
        self.assertEqual(record["retired"], ["Tags/tag-v1.md"])
        self.assertNotIn("learning rate", json.dumps(record))
        verify = verify_vault(self.vault)
        self.assertEqual((verify["ok"], verify["edited"], verify["extra"]), (True, [], []))
        again = apply_sync(graph, self.vault)
        self.assertEqual(again["written"], [])
        self.assertEqual(self.mine_of(self.run_note), MINE)
        self.run_note.write_bytes(self.run_note.read_bytes() + b"later line\n")
        third = apply_sync(self.new_graph_after(), self.vault)
        self.assertEqual(third["counts"]["conflict"], 0)
        self.assertTrue(self.run_note.read_bytes().endswith(b"later line\n"))

    def new_graph_after(self):
        tag_item(self.reg, self.run_id, ["third"])
        return self.graph()

    def test_crlf_and_bom_notes_keep_their_form(self):
        text = self.run_note.read_bytes().decode("ascii")
        self.run_note.write_bytes(b"\xef\xbb\xbf" + (text + "crlf line\n").replace("\n", "\r\n").encode("ascii"))
        apply_sync(self.new_graph(), self.vault)
        data = self.run_note.read_bytes()
        self.assertTrue(data.startswith(b"\xef\xbb\xbf"))
        self.assertNotIn(b"\n", data.replace(b"\r\n", b""))
        self.assertTrue(data.endswith(b"\r\ncrlf line\r\n"))
        self.assertIn(b'"fresh"', data)

    def test_edited_block_is_a_conflict_and_not_touched(self):
        self.add_mine(self.run_note)
        self.run_note.write_bytes(self.run_note.read_bytes().replace(b"## Leads to", b"## Leads to (my edit)"))
        before = self.run_note.read_bytes()
        plan = apply_sync(self.new_graph(), self.vault)
        self.assertEqual(self.actions(plan)[f"Runs/{self.run_id}.md"], "conflict")
        self.assertIn("managed region", [r for r in plan["actions"] if r["action"] == "conflict"][0]["reason"])
        self.assertEqual(self.run_note.read_bytes(), before)
        self.assertIn("Tags/tag-fresh.md", plan["written"])
        self.assertEqual(plan_sync(self.graph(), self.vault)["counts"]["conflict"], 1)
        notes = read_vault_notes(self.vault)
        self.assertEqual(notes["conflicts"], 1)

    def test_broken_markers_are_a_conflict(self):
        self.run_note.write_bytes(self.run_note.read_bytes().replace(kv.END.encode(), b""))
        before = self.run_note.read_bytes()
        plan = apply_sync(self.new_graph(), self.vault)
        self.assertEqual(self.actions(plan)[f"Runs/{self.run_id}.md"], "conflict")
        self.assertEqual(self.run_note.read_bytes(), before)
        self.run_note.write_bytes(b"\xff\xfe not utf-8")
        self.assertEqual(self.actions(plan_sync(self.graph(), self.vault))[f"Runs/{self.run_id}.md"], "conflict")

    def test_your_file_with_a_new_note_name_is_never_overwritten(self):
        mine = self.vault / "Tags" / "tag-fresh.md"
        mine.write_bytes(b"my own tag page\n")
        plan = apply_sync(self.new_graph(), self.vault)
        self.assertEqual(self.actions(plan)["Tags/tag-fresh.md"], "conflict")
        self.assertEqual(mine.read_bytes(), b"my own tag page\n")
        record = json.loads((self.vault / kv.VAULT_FILE).read_text(encoding="ascii"))
        self.assertNotIn("Tags/tag-fresh.md", record["files"])

    def test_a_deleted_note_is_written_again(self):
        self.run_note.unlink()
        plan = apply_sync(self.new_graph(), self.vault)
        self.assertEqual(self.actions(plan)[f"Runs/{self.run_id}.md"], "restore")
        self.assertEqual(self.mine_of(self.run_note), "\n")
        self.assertTrue(verify_vault(self.vault)["ok"])

    def test_retired_and_deleted_note_leaves_the_record(self):
        graph = self.new_graph()
        (self.vault / "Tags" / "tag-v1.md").unlink()
        apply_sync(graph, self.vault)
        record = json.loads((self.vault / kv.VAULT_FILE).read_text(encoding="ascii"))
        self.assertNotIn("Tags/tag-v1.md", record["files"])
        self.assertEqual(record["retired"], [])
        self.assertTrue(verify_vault(self.vault)["ok"])

    def test_a_file_changed_during_sync_is_left_alone(self):
        self.add_mine(self.run_note)
        real = kn.plan_sync

        def plan_then_edit(*args, **kwargs):
            plan = real(*args, **kwargs)
            self.run_note.write_bytes(self.run_note.read_bytes() + b"typed while syncing\n")
            return plan

        with mock.patch.object(kn, "plan_sync", plan_then_edit):
            plan = apply_sync(self.new_graph(), self.vault)
        self.assertIn(f"Runs/{self.run_id}.md", plan["skipped"])
        self.assertEqual(self.actions(plan)[f"Runs/{self.run_id}.md"], "conflict")
        self.assertTrue(self.run_note.read_bytes().endswith(b"typed while syncing\n"))
        self.assertNotIn(b'"fresh"', self.run_note.read_bytes())

    def test_a_sync_that_stopped_before_its_record_can_run_again(self):
        self.add_mine(self.run_note)
        graph = self.new_graph()
        real = kn._replace_file

        def fail_on_record(target, data):
            if target.name == kv.VAULT_FILE:
                raise OSError("disk full")
            return real(target, data)

        with mock.patch.object(kn, "_replace_file", fail_on_record):
            with self.assertRaises(OSError):
                apply_sync(graph, self.vault)
        self.assertIn(b'"fresh"', self.run_note.read_bytes())
        plan = apply_sync(graph, self.vault)
        self.assertEqual(plan["counts"]["conflict"], 0)
        self.assertEqual(self.mine_of(self.run_note), MINE)
        self.assertEqual(verify_vault(self.vault)["edited"], [])

    def test_no_temporary_files_are_left(self):
        self.add_mine(self.run_note)
        apply_sync(self.new_graph(), self.vault)
        self.assertEqual([p for p in self.vault.rglob("*.aica-tmp")], [])


class ResetTests(NotesBase):
    def setUp(self):
        super().setUp()
        self.add_mine(self.run_note)
        self.edited = self.run_note.read_bytes().replace(b"## Leads to", b"## Leads to (my edit)")
        self.run_note.write_bytes(self.edited)
        self.rel = f"Runs/{self.run_id}.md"

    def test_reset_needs_a_backup_outside_the_vault(self):
        graph = self.new_graph()
        with self.assertRaises(NotesError):
            apply_sync(graph, self.vault, [self.rel])
        with self.assertRaises(NotesError):
            apply_sync(graph, self.vault, [self.rel], self.vault / "bk")
        with self.assertRaises(NotesError):
            apply_sync(graph, self.vault, ["Runs/none.md"], self.dir / "bk")
        self.assertEqual(self.run_note.read_bytes(), self.edited)

    def test_reset_keeps_your_notes_and_backs_up_the_old_note(self):
        backup = self.dir / "bk"
        plan = apply_sync(self.new_graph(), self.vault, [self.rel], backup)
        self.assertIn(self.rel, plan["written"])
        self.assertEqual((backup / "Runs" / f"{self.run_id}.md").read_bytes(), self.edited)
        self.assertEqual(self.mine_of(self.run_note), MINE)
        self.assertNotIn(b"(my edit)", self.run_note.read_bytes())
        self.assertEqual(plan_sync(self.graph(), self.vault)["counts"]["conflict"], 0)
        with self.assertRaises(NotesError):
            self.run_note.write_bytes(self.edited)
            apply_sync(self.graph(), self.vault, [self.rel], backup)


class CliTests(NotesBase):
    def cli(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = main(list(argv))
        return code, out.getvalue(), err.getvalue()

    def test_commands(self):
        vault = str(self.vault)
        self.add_mine(self.run_note)
        code, out, err = self.cli("notes", "--vault", vault)
        self.assertEqual(code, 0, err)
        self.assertIn("1 with your text, 0 conflict(s)", out)
        code, out, _ = self.cli("notes", "--vault", vault, "--note", self.run_id)
        self.assertEqual(code, 0)
        self.assertIn("learning rate", out)
        code, out, _ = self.cli("notes", "--vault", vault, "--note", "Runs\\" + self.run_id + ".md")
        self.assertIn("learning rate", out)
        self.assertEqual(self.cli("notes", "--vault", vault, "--note", "nothing")[0], 2)
        graph_dir = str(self.dir / "kg2")
        write_graph(self.new_graph(), graph_dir)
        before = self.snapshot()
        code, out, _ = self.cli("sync", "--graph", graph_dir, "--vault", vault)
        self.assertEqual(code, 0)
        self.assertIn("Plan only, nothing was written", out)
        self.assertIn("(your notes kept)", out)
        self.assertEqual(self.snapshot(), before)
        code, out, _ = self.cli("sync", "--graph", graph_dir, "--vault", vault, "--apply")
        self.assertEqual(code, 0)
        self.assertIn("was not changed", out)
        self.assertEqual(self.mine_of(self.run_note), MINE)
        self.run_note.write_bytes(self.run_note.read_bytes().replace(b"## Leads to", b"## Leads to (x)"))
        code, out, _ = self.cli("sync", "--graph", graph_dir, "--vault", vault, "--apply")
        self.assertEqual(code, 3)
        self.assertIn("conflict  Runs/", out)
        code, _, err = self.cli("sync", "--graph", graph_dir, "--vault", vault, "--apply", "--reset", f"Runs\\{self.run_id}.md")
        self.assertEqual(code, 2)
        self.assertIn("--backup-dir", err)
        code, out, _ = self.cli("sync", "--graph", graph_dir, "--vault", vault, "--apply", "--reset",
                                f"Runs\\{self.run_id}.md", "--backup-dir", str(self.dir / "bk"))
        self.assertEqual(code, 0, out)
        self.assertEqual(self.cli("sync", "--graph", str(self.dir / "none"), "--vault", vault)[0], 2)
        self.assertEqual(self.cli("notes", "--vault", str(self.dir / "none"))[0], 2)


if __name__ == "__main__":
    unittest.main()
