import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from src.submission.engine import SubmissionEngine


class TestSubmissionEngine(unittest.TestCase):

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

        self.engine = SubmissionEngine(
            output_dir=self.root / "submissions"
        )

        self.test = pd.DataFrame({
            "record_id": [101, 102, 103],
            "feature": [1.0, 2.0, 3.0],
        })

        self.sample = pd.DataFrame({
            "record_id": [101, 102, 103],
            "prediction": [0.0, 0.0, 0.0],
        })

        self.spec = SimpleNamespace(
            name="Example Competition",
            task_type="regression",
            id_column="record_id",
            prediction_column="prediction",
            metadata={},
            dataset=SimpleNamespace(id_column="record_id"),
        )

        self.mapping = {"valid": True}

    def tearDown(self):
        self.temp.cleanup()

    def test_build_preserves_sample_schema_and_order(self):
        predictions = pd.Series(
            [10.0, 20.0, 30.0],
            index=self.test.index,
            name="prediction",
        )

        result = self.engine.build_submission(
            predictions,
            self.test,
            self.sample,
            self.spec,
            self.mapping,
        )

        self.assertEqual(
            list(result.columns),
            ["record_id", "prediction"],
        )
        self.assertEqual(
            result["record_id"].tolist(),
            [101, 102, 103],
        )
        self.assertEqual(
            result["prediction"].tolist(),
            [10.0, 20.0, 30.0],
        )

    def test_preserves_extra_sample_columns(self):
        sample = self.sample.copy()
        sample["extra"] = ["A", "B", "C"]

        result = self.engine.build_submission(
            [1, 2, 3],
            self.test,
            sample,
            self.spec,
            self.mapping,
        )

        self.assertEqual(
            list(result.columns),
            ["record_id", "prediction", "extra"],
        )

    def test_accepts_binary_probabilities(self):
        self.spec.task_type = "classification"

        result = self.engine.build_submission(
            [0.1, 0.5, 0.9],
            self.test,
            self.sample,
            self.spec,
            self.mapping,
        )

        self.assertTrue(
            result["prediction"].between(0, 1).all()
        )

    def test_rejects_classification_probability_above_one(self):
        self.spec.task_type = "classification"

        with self.assertRaisesRegex(ValueError, "between 0 and 1"):
            self.engine.build_submission(
                [0.1, 1.1, 0.9],
                self.test,
                self.sample,
                self.spec,
                self.mapping,
            )

    def test_rejects_classification_probability_below_zero(self):
        self.spec.task_type = "classification"

        with self.assertRaisesRegex(ValueError, "between 0 and 1"):
            self.engine.build_submission(
                [0.1, -0.1, 0.9],
                self.test,
                self.sample,
                self.spec,
                self.mapping,
            )

    def test_rejects_invalid_mapping(self):
        with self.assertRaisesRegex(ValueError, "invalid"):
            self.engine.build_submission(
                [1, 2, 3],
                self.test,
                self.sample,
                self.spec,
                {"valid": False},
            )

    def test_rejects_missing_id_column(self):
        test = self.test.drop(columns=["record_id"])

        with self.assertRaisesRegex(ValueError, "ID column"):
            self.engine.build_submission(
                [1, 2, 3],
                test,
                self.sample,
                self.spec,
                self.mapping,
            )

    def test_rejects_id_order_mismatch(self):
        sample = self.sample.iloc[::-1].reset_index(drop=True)

        with self.assertRaisesRegex(ValueError, "same order"):
            self.engine.build_submission(
                [1, 2, 3],
                self.test,
                sample,
                self.spec,
                self.mapping,
            )

    def test_rejects_duplicate_test_ids(self):
        test = self.test.copy()
        test.loc[1, "record_id"] = 101

        with self.assertRaisesRegex(ValueError, "unique"):
            self.engine.build_submission(
                [1, 2, 3],
                test,
                self.sample,
                self.spec,
                self.mapping,
            )

    def test_rejects_duplicate_submission_ids(self):
        sample = self.sample.copy()
        sample.loc[1, "record_id"] = 101

        with self.assertRaisesRegex(ValueError, "unique"):
            self.engine.build_submission(
                [1, 2, 3],
                self.test,
                sample,
                self.spec,
                self.mapping,
            )

    def test_rejects_prediction_count_mismatch(self):
        with self.assertRaisesRegex(ValueError, "count"):
            self.engine.build_submission(
                [1, 2],
                self.test,
                self.sample,
                self.spec,
                self.mapping,
            )

    def test_rejects_non_finite_predictions(self):
        with self.assertRaisesRegex(ValueError, "non-finite"):
            self.engine.build_submission(
                [1.0, np.inf, 3.0],
                self.test,
                self.sample,
                self.spec,
                self.mapping,
            )

    def test_rejects_missing_predictions(self):
        with self.assertRaisesRegex(ValueError, "non-finite"):
            self.engine.build_submission(
                [1.0, np.nan, 3.0],
                self.test,
                self.sample,
                self.spec,
                self.mapping,
            )

    def test_rejects_prediction_series_wrong_index(self):
        predictions = pd.Series(
            [1, 2, 3],
            index=[10, 11, 12],
        )

        with self.assertRaisesRegex(ValueError, "index/order"):
            self.engine.build_submission(
                predictions,
                self.test,
                self.sample,
                self.spec,
                self.mapping,
            )

    def test_rejects_missing_prediction_column(self):
        sample = self.sample.drop(columns=["prediction"])

        with self.assertRaisesRegex(ValueError, "missing"):
            self.engine.build_submission(
                [1, 2, 3],
                self.test,
                sample,
                self.spec,
                self.mapping,
            )

    def test_rejects_multidimensional_predictions(self):
        with self.assertRaisesRegex(ValueError, "one-dimensional"):
            self.engine.build_submission(
                np.array([[1, 2], [3, 4], [5, 6]]),
                self.test,
                self.sample,
                self.spec,
                self.mapping,
            )

    def test_generate_saves_submission(self):
        result = self.engine.generate(
            predictions=[10.0, 20.0, 30.0],
            test_dataframe=self.test,
            sample_submission=self.sample,
            spec=self.spec,
            mapping=self.mapping,
            run_id="run-001",
        )

        path = Path(result.path)

        self.assertTrue(path.is_file())
        self.assertEqual(result.row_count, 3)
        self.assertEqual(
            result.columns,
            ("record_id", "prediction"),
        )

        saved = pd.read_csv(path)
        self.assertEqual(
            saved["prediction"].tolist(),
            [10.0, 20.0, 30.0],
        )

    def test_generate_does_not_overwrite_existing_file(self):
        output_path = self.root / "existing.csv"
        output_path.write_text("original", encoding="utf-8")

        with self.assertRaises(FileExistsError):
            self.engine.generate(
                predictions=[10.0, 20.0, 30.0],
                test_dataframe=self.test,
                sample_submission=self.sample,
                spec=self.spec,
                mapping=self.mapping,
                run_id="run-002",
                output_path=output_path,
            )

        self.assertEqual(
            output_path.read_text(encoding="utf-8"),
            "original",
        )

    def test_save_requires_csv_extension(self):
        with self.assertRaisesRegex(ValueError, ".csv"):
            self.engine.save_submission(
                self.sample,
                self.root / "submission.parquet",
            )


if __name__ == "__main__":
    unittest.main()
