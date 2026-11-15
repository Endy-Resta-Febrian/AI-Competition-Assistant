import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.eda.pipeline import EDAPipeline


class TestEDAPipeline(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.output_dir = Path(self.temp_dir.name)

        self.df = pd.DataFrame({
            "alcohol": [8, 9, 10, 11, 12, 13, 14, 10],
            "acidity": [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.5],
            "quality": [3, 4, 5, 5, 6, 6, 7, 8]
        })

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_pipeline_execution(self):
        pipeline = EDAPipeline(
            self.df,
            target="quality",
            output_dir=self.output_dir,
            task_type="regression",
            prefix="test"
        )

        result = pipeline.run()

        self.assertEqual(result["dataset"]["rows"], 8)
        self.assertEqual(result["dataset"]["columns"], 3)
        self.assertEqual(result["visualizations"]["total_files"], 10)
        self.assertEqual(
            len(result["visualizations"]["target_relationships"]),
            2
        )

    def test_report_creation(self):
        pipeline = EDAPipeline(
            self.df,
            target="quality",
            output_dir=self.output_dir,
            task_type="regression",
            prefix="test"
        )

        pipeline.run()

        report = self.output_dir / "test_eda_report.json"

        self.assertTrue(report.exists())

        with report.open(encoding="utf-8") as file:
            data = json.load(file)

        self.assertIn("descriptive_statistics", data)
        self.assertIn("distribution_analysis", data)
        self.assertIn("visualizations", data)

    def test_categorical_target_uses_classification_analysis(self):
        dataframe = pd.DataFrame({
            "feature": [1, 2, 3, 4, 5, 6],
            "label": ["low", "high", "low", "high", "low", "high"],
        })
        result = EDAPipeline(
            dataframe, target="label", output_dir=self.output_dir,
            prefix="classification",
        ).run()

        self.assertEqual(
            result["target_task_detection"]["task_type"], "classification"
        )
        self.assertIsNotNone(result["classification_target_analysis"])
        self.assertIsNone(result["regression_target_analysis"])
        self.assertEqual(
            result["target_analysis"]["details"]["class_distribution"],
            {"low": 3, "high": 3},
        )
        self.assertEqual(result["visualizations"]["target_relationships"], [])

    def test_numeric_binary_target_is_ambiguous_without_task_type(self):
        dataframe = pd.DataFrame({
            "feature": [1, 2, 3, 4, 5, 6],
            "label": [0, 1, 0, 1, 0, 1],
        })
        result = EDAPipeline(
            dataframe, target="label", output_dir=self.output_dir,
            prefix="ambiguous",
        ).run()

        self.assertIsNone(result["target_task_detection"]["task_type"])
        self.assertEqual(result["target_task_detection"]["status"], "ambiguous")
        self.assertFalse(result["target_analysis"]["available"])
        self.assertIsNone(result["regression_target_analysis"])
        self.assertEqual(result["visualizations"]["target_relationships"], [])

    def test_numeric_binary_target_can_be_explicit_classification(self):
        dataframe = pd.DataFrame({
            "feature": [1, 2, 3, 4, 5, 6],
            "label": [0, 1, 0, 1, 0, 1],
        })
        result = EDAPipeline(
            dataframe, target="label", task_type="classification",
            output_dir=self.output_dir, prefix="binary_classification",
        ).run()

        self.assertEqual(
            result["target_task_detection"]["task_type"], "classification"
        )
        self.assertEqual(
            result["classification_target_analysis"]["class_distribution"],
            {"0": 3, "1": 3},
        )
        self.assertEqual(result["visualizations"]["target_relationships"], [])

    def test_invalid_input(self):
        with self.assertRaises(TypeError):
            EDAPipeline([1, 2, 3])

    def test_empty_dataframe(self):
        with self.assertRaises(ValueError):
            EDAPipeline(pd.DataFrame())


if __name__ == "__main__":
    unittest.main()
