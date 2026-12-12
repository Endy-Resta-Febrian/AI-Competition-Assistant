import contextlib
import io
import json
import unittest

from src.experiment_management import tag_item
from src.knowledge_management import apply_sync, knowledge_status, render_status, write_graph
from src.knowledge_management.cli import main
from tests.test_knowledge_management_notes import NotesBase

TOKEN = "gh" + "p_" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4"


class StatusTests(NotesBase):
    def test_graph_only(self):
        status = knowledge_status(self.g)
        self.assertTrue(status["graph"]["ok"])
        self.assertEqual(status["graph"]["counts"]["run"], 1)
        self.assertEqual(status["graph"]["open_ends"]["submissions_not_scored"], 1)
        self.assertIsNone(status["vault"])
        self.assertIn("vault", status["next_steps"][0])
        render_status(status).encode("ascii")

    def test_up_to_date_vault(self):
        self.add_mine(self.run_note, "\nprivate thought\n")
        before = self.snapshot()
        status = knowledge_status(self.g, self.vault)
        v = status["vault"]
        self.assertEqual((v["stale"], v["with_your_text"], v["conflicts"], v["guard"]["verdict"]),
                         (False, 1, 0, "PASS"))
        self.assertEqual(v["sync"], {"unchanged": v["notes"]})
        self.assertIn("nothing to do", status["next_steps"][0])
        self.assertNotIn("private thought", json.dumps(status))
        self.assertNotIn(str(self.dir), json.dumps(status))
        self.assertEqual(self.snapshot(), before)

    def test_stale_vault_conflict_and_guard_fail(self):
        self.add_mine(self.run_note, "\nkey " + TOKEN + "\n")
        index = self.vault / "Index.md"
        index.write_bytes(index.read_bytes().replace(b"# Experiment knowledge base", b"# My base"))
        tag_item(self.reg, self.run_id, ["fresh"])
        newer = self.graph()
        status = knowledge_status(newer, self.vault)
        v = status["vault"]
        self.assertTrue(v["stale"])
        self.assertEqual(v["conflicts"], 1)
        self.assertGreater(v["sync"]["update"], 0)
        self.assertEqual(v["guard"]["verdict"], "FAIL")
        self.assertEqual(v["guard"]["by_check"]["secret"], 1)
        steps = " ".join(status["next_steps"])
        self.assertIn("sync", steps)
        self.assertIn("conflicts", steps)
        self.assertIn("guard", steps)
        text = render_status(status)
        self.assertIn("OLDER than the graph", text)
        self.assertNotIn(TOKEN, text + json.dumps(status))

    def test_unusable_vault_and_bad_graph(self):
        (self.vault / ".aica-vault.json").unlink()
        status = knowledge_status(self.g, self.vault)
        self.assertFalse(status["vault"]["folder_ok"])
        self.assertEqual(status["vault"]["guard"]["verdict"], "FAIL")
        self.assertNotIn(str(self.dir), json.dumps(status))
        broken = json.loads(json.dumps(self.g))
        broken["nodes"][0]["title"] = "edited"
        self.assertFalse(knowledge_status(broken)["graph"]["ok"])


class CliTests(NotesBase):
    def cli(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = main(list(argv))
        return code, out.getvalue(), err.getvalue()

    def test_status_command(self):
        graph_dir = str(self.dir / "kg")
        write_graph(self.g, graph_dir)
        code, out, err = self.cli("status", "--graph", graph_dir, "--vault", str(self.vault))
        self.assertEqual(code, 0, err)
        self.assertIn("Knowledge status (Stage 16)", out)
        self.assertIn("guard: PASS", out)
        code, out, _ = self.cli("status", "--graph", graph_dir, "--json")
        self.assertEqual(json.loads(out)["schema"], "aica-knowledge-status/1")
        self.add_mine(self.run_note, "\n" + TOKEN + "\n")
        self.assertEqual(self.cli("status", "--graph", graph_dir, "--vault", str(self.vault))[0], 3)
        apply_sync(self.g, self.vault)
        self.assertEqual(self.cli("status", "--graph", str(self.dir / "none"))[0], 2)


if __name__ == "__main__":
    unittest.main()
