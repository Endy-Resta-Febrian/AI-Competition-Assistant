import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd

from src.orchestrator.app import CompetitionAssistant


class TestDatasetIntelligenceCLI(unittest.TestCase):

    def setUp(self):
        self.assistant = CompetitionAssistant.__new__(
            CompetitionAssistant
        )

    @patch("src.orchestrator.data_commands.DatasetIntelligencePipeline")
    def test_run_dataset_intelligence_invokes_pipeline(self, mock_pipeline):
        with tempfile.TemporaryDirectory() as temp:
            csv_path = Path(temp) / "sample.csv"
            dataframe = pd.DataFrame({
                "feature": [1, 2, 3, 4],
                "label": ["a", "b", "a", "b"],
            })
            dataframe.to_csv(csv_path, index=False)

            expected_report = {
                "dataset": {"rows": 4, "columns": 2},
                "readiness": {"status": "BLOCKED", "issues": []},
                "report_path": "reports/sample.json",
            }
            mock_pipeline.return_value.run.return_value = expected_report

            output = io.StringIO()
            with redirect_stdout(output):
                result = self.assistant.run_dataset_intelligence(
                    str(csv_path),
                    target="label",
                    task_type="classification",
                )

            self.assertIs(result, expected_report)
            kwargs = mock_pipeline.call_args.kwargs
            self.assertEqual(kwargs["target"], "label")
            self.assertEqual(kwargs["task_type"], "classification")
            self.assertEqual(
                kwargs["dataframe"]["label"].tolist(),
                ["a", "b", "a", "b"],
            )
            mock_pipeline.return_value.run.assert_called_once_with()
            self.assertIn("Readiness     : BLOCKED", output.getvalue())

    def test_run_dataset_intelligence_rejects_missing_file(self):
        with self.assertRaises(FileNotFoundError):
            self.assistant.run_dataset_intelligence(
                "file-yang-tidak-ada.csv"
            )

    def test_run_dataset_intelligence_rejects_non_csv(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "sample.txt"
            path.write_text("sample", encoding="utf-8")

            with self.assertRaises(ValueError):
                self.assistant.run_dataset_intelligence(str(path))

    def test_cli_parses_quoted_windows_path_and_options(self):
        self.assistant.conversation = SimpleNamespace(history=[])

        command = (
            '/dataset-intelligence '
            '"D:\\data folder\\sample.csv" '
            '--target "fraud label" '
            '--task-type classification'
        )

        with patch.object(
            self.assistant,
            "run_dataset_intelligence",
        ) as runner:
            with patch(
                "builtins.input",
                side_effect=[command, "/quit"],
            ):
                with redirect_stdout(io.StringIO()):
                    self.assistant.run()

        runner.assert_called_once_with(
            r"D:\data folder\sample.csv",
            target="fraud label",
            task_type="classification",
        )

    def test_cli_rejects_unknown_option(self):
        self.assistant.conversation = SimpleNamespace(history=[])

        with patch.object(
            self.assistant,
            "run_dataset_intelligence",
        ) as runner:
            with patch(
                "builtins.input",
                side_effect=[
                    "/dataset-intelligence sample.csv --unknown value",
                    "/quit",
                ],
            ):
                output = io.StringIO()
                with redirect_stdout(output):
                    self.assistant.run()

        runner.assert_not_called()
        self.assertIn("Argumen tidak dikenal", output.getvalue())

    def test_existing_eda_command_still_dispatches(self):
        self.assistant.conversation = SimpleNamespace(history=[])

        with patch.object(self.assistant, "run_eda") as runner:
            with patch(
                "builtins.input",
                side_effect=[
                    "/eda sample.csv --target quality",
                    "/quit",
                ],
            ):
                with redirect_stdout(io.StringIO()):
                    self.assistant.run()

        runner.assert_called_once_with(
            "sample.csv",
            target="quality",
            task_type=None,
        )


if __name__ == "__main__":
    unittest.main()
