import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd

from src.competition.workflow import AuditPriorityWorkflow


class TestAuditPriorityWorkflow(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.base = Path(self.temp_dir.name)

        self.train_path = self.base / "train.csv"
        pd.DataFrame({
            "claim_id": ["A", "B", "C", "D"],
            "feature": [1, 2, 3, 4],
            "label": [0, 1, 0, 1],
        }).to_csv(self.train_path, index=False)

        self.spec = SimpleNamespace(
            task_type="classification",
            audit_fraction=0.05,
            target_column="label",
            dataset=SimpleNamespace(
                train_path=str(self.train_path)
            ),
            issues=[],
        )

        self.mapping = {
            "valid": True,
            "errors": [],
            "checks": {
                "target_absent_from_test": True,
            },
            "submission": {
                "id_order_matches": True,
            },
            "feature_columns": ["feature"],
            "feature_roles": {
                "categorical": [],
                "ordinal": [],
                "numerical": ["feature"],
            },
        }

        self.workflow = AuditPriorityWorkflow(
            self.base / "audit_priority.json"
        )

    def tearDown(self):
        self.temp_dir.cleanup()

    @patch("src.competition.workflow.ClassificationFinalEvaluator")
    @patch("src.competition.workflow.ClassificationModelSelector")
    @patch("src.competition.workflow.ClassificationModelComparison")
    @patch("src.competition.workflow.ClassificationTrainer")
    @patch("src.competition.workflow.ClassificationPreprocessor")
    @patch("src.competition.workflow.DatasetMapper")
    @patch("src.competition.workflow.load_competition_spec")
    def test_runs_complete_workflow(
        self,
        mock_loader,
        mock_mapper,
        mock_preprocessor,
        mock_trainer,
        mock_comparison,
        mock_selector,
        mock_evaluator,
    ):
        mock_loader.return_value = self.spec
        mock_mapper.return_value.map.return_value = self.mapping

        preprocessing_result = object()
        training_result = SimpleNamespace(
            models={"dummy": object()},
            errors=[],
        )
        comparison_result = SimpleNamespace(
            comparison_table=pd.DataFrame({"model": ["dummy"]}),
            errors=[],
        )
        selection_result = object()
        final_result = object()

        mock_preprocessor.return_value.prepare.return_value = (
            preprocessing_result
        )
        mock_trainer.return_value.train.return_value = training_result
        mock_comparison.return_value.compare.return_value = (
            comparison_result
        )
        mock_selector.return_value.select.return_value = selection_result
        mock_evaluator.return_value.evaluate.return_value = final_result

        result = self.workflow.run()

        self.assertIs(result.final_evaluation_result, final_result)
        self.assertIs(result.preprocessing_result, preprocessing_result)
        self.assertIs(result.training_result, training_result)
        self.assertIs(result.selection_result, selection_result)

        mock_preprocessor.return_value.prepare.assert_called_once()
        mock_trainer.return_value.train.assert_called_once_with(
            preprocessing_result
        )
        mock_comparison.return_value.compare.assert_called_once_with(
            training_result,
            preprocessing_result,
        )
        mock_selector.return_value.select.assert_called_once_with(
            comparison_result
        )
        mock_evaluator.return_value.evaluate.assert_called_once_with(
            selection_result,
            training_result,
            preprocessing_result,
        )

    @patch("src.competition.workflow.DatasetMapper")
    @patch("src.competition.workflow.load_competition_spec")
    def test_rejects_target_in_test(
        self,
        mock_loader,
        mock_mapper,
    ):
        mock_loader.return_value = self.spec

        invalid_mapping = dict(self.mapping)
        invalid_mapping["checks"] = {
            "target_absent_from_test": False,
        }
        mock_mapper.return_value.map.return_value = invalid_mapping

        with patch(
            "src.competition.workflow.ClassificationPreprocessor"
        ) as mock_preprocessor:
            with self.assertRaisesRegex(
                ValueError,
                "Target leakage detected",
            ):
                self.workflow.run()

            mock_preprocessor.assert_not_called()

    @patch("src.competition.workflow.DatasetMapper")
    @patch("src.competition.workflow.load_competition_spec")
    def test_rejects_non_binary_target(
        self,
        mock_loader,
        mock_mapper,
    ):
        mock_loader.return_value = self.spec
        mock_mapper.return_value.map.return_value = self.mapping

        pd.DataFrame({
            "claim_id": ["A", "B", "C", "D"],
            "feature": [1, 2, 3, 4],
            "label": [0, 1, 2, 1],
        }).to_csv(self.train_path, index=False)

        with self.assertRaisesRegex(
            ValueError,
            "exactly labels 0 and 1",
        ):
            self.workflow.run()


if __name__ == "__main__":
    unittest.main()
