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
            prefix="test"
        )

        result = pipeline.run()

        self.assertEqual(result["dataset"]["rows"], 8)
        self.assertEqual(result["dataset"]["columns"], 3)
        self.assertEqual(result["visualizations"]["total_files"], 8)

    def test_report_creation(self):
        pipeline = EDAPipeline(
            self.df,
            target="quality",
            output_dir=self.output_dir,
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

    def test_invalid_input(self):
        with self.assertRaises(TypeError):
            EDAPipeline([1, 2, 3])

    def test_empty_dataframe(self):
        with self.assertRaises(ValueError):
            EDAPipeline(pd.DataFrame())


if __name__ == "__main__":
    unittest.main()
