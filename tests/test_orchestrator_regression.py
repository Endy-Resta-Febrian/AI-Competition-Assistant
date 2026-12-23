import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd

from src.orchestrator.app import CompetitionAssistant


class TestOrchestratorRegression(unittest.TestCase):

    def setUp(self):
        self.assistant = CompetitionAssistant.__new__(
            CompetitionAssistant
        )

    @patch("src.orchestrator.data_commands.RegressionFinalEvaluator")
    @patch("src.orchestrator.data_commands.RegressionModelSelector")
    @patch("src.orchestrator.data_commands.RegressionPreprocessor")
    def test_regression_pipeline_integration(
        self,
        mock_preprocessor,
        mock_selector,
        mock_evaluator,
    ):
        with tempfile.TemporaryDirectory() as temp:
            csv_path = Path(temp) / "sample.csv"
            pd.DataFrame({
                "feature": [1, 2, 3],
                "target": [10, 20, 30],
            }).to_csv(csv_path, index=False)

            preprocessing_result = SimpleNamespace(
                dropped_target_rows=0,
                X_train_raw=pd.DataFrame({"feature": [1, 2]}),
                X_validation_raw=pd.DataFrame({"feature": [3]}),
                X_test_raw=pd.DataFrame({"feature": [4]}),
            )

            selection_result = SimpleNamespace(
                selected_model_name="linear_regression",
                selection_table=pd.DataFrame({
                    "model_name": ["linear_regression"],
                    "mean_rmse": [1.0],
                }),
            )

            final_result = SimpleNamespace(
                selected_model_name="linear_regression",
                training_samples=3,
                test_samples=1,
                metrics={
                    "mae": 1.0,
                    "rmse": 1.0,
                    "r2": 0.9,
                },
                predictions=pd.Series([40.0]),
            )

            mock_preprocessor.return_value.prepare.return_value = (
                preprocessing_result
            )
            mock_selector.return_value.select.return_value = (
                selection_result
            )
            mock_evaluator.return_value.evaluate.return_value = (
                final_result
            )

            with patch("builtins.print"):
                result = self.assistant.run_regression(
                    str(csv_path),
                    "target",
                )

            self.assertIs(result, final_result)
            mock_preprocessor.return_value.prepare.assert_called_once()
            mock_selector.return_value.select.assert_called_once_with(
                preprocessing_result
            )
            mock_evaluator.return_value.evaluate.assert_called_once_with(
                selection_result,
                preprocessing_result,
            )

    def test_regression_missing_file_raises_error(self):
        with self.assertRaises(FileNotFoundError):
            self.assistant.run_regression(
                "file_tidak_ada.csv",
                "target",
            )

    def test_regression_rejects_non_csv(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "sample.txt"
            path.write_text("sample", encoding="utf-8")

            with self.assertRaises(ValueError):
                self.assistant.run_regression(
                    str(path),
                    "target",
                )


if __name__ == "__main__":
    unittest.main()
