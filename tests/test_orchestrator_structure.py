"""The pieces of the terminal assistant fit together after the split."""

import importlib
from pathlib import Path
import unittest

from src.orchestrator.command_arguments import (
    parse_dataset_intelligence,
    parse_eda,
    parse_regression,
)
from src.orchestrator.stage_commands import STAGE_COMMANDS
from src.ui import chat


class StructureTests(unittest.TestCase):
    def test_every_stage_command_has_its_function(self):
        for name, stage in STAGE_COMMANDS.items():
            with self.subTest(name):
                module = importlib.import_module(stage.module)
                self.assertTrue(callable(getattr(module, stage.function)))

    def test_chat_page_still_finds_commands_and_descriptions(self):
        found = chat.terminal_commands(str(Path(__file__).parents[1]))
        for name in ("/task", "/competition", "/agent-reset", "/eda"):
            self.assertIn(name, found)
        self.assertEqual(found["/regression"],
                         "Menjalankan ML regression lengkap")

    def test_arguments_keep_quoted_windows_paths(self):
        self.assertEqual(parse_regression(r'"D:\a b\c.csv" --target y'),
                         (r"D:\a b\c.csv", "y"))
        self.assertEqual(parse_eda("a.csv"), ("a.csv", None, None))
        self.assertEqual(
            parse_dataset_intelligence("a.csv --task-type Regression"),
            ("a.csv", None, "regression"))
        with self.assertRaisesRegex(ValueError, "duplikat"):
            parse_dataset_intelligence("a.csv --target x --target y")


if __name__ == "__main__":
    unittest.main()
