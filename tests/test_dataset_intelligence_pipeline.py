import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.dataset.intelligence import DatasetIntelligencePipeline


class TestDatasetIntelligencePipeline(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.output_dir = Path(self.temp_dir.name)

        self.df = pd.DataFrame({
            "feature_a": [1, 2, 3, 4, 5, 6, 7, 8],
            "feature_b": [8, 7, 6, 5, 4, 3, 2, 1],
            "label": [
                "low", "high", "low", "high",
                "low", "high", "low", "high",
            ],
        })

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_pipeline_combines_all_analysis_sections(self):
        result = DatasetIntelligencePipeline(
            self.df,
            target="label",
            output_dir=self.output_dir,
        ).run()

        self.assertIn("schema_profile", result)
        self.assertIn("data_quality", result)
        self.assertIn("ml_readiness", result)
        self.assertIn("eda", result)
        self.assertIn("readiness", result)
        self.assertEqual(
            result["readiness"]["status"],
            "READY",
        )
        self.assertIsNotNone(result["readiness_certificate"])

    def test_analysis_report_survives_blocked_readiness(self):
        dataframe = self.df.copy()
        dataframe.loc[1] = dataframe.loc[0]
        dataframe["feature_b"] = 1

        result = DatasetIntelligencePipeline(
            dataframe,
            target="label",
            output_dir=self.output_dir,
        ).run()

        self.assertEqual(
            result["readiness"]["status"],
            "BLOCKED",
        )
        self.assertIsNone(result["readiness_certificate"])
        self.assertIn("schema_profile", result)
        self.assertIn("data_quality", result)
        self.assertIn("eda", result)
        self.assertGreater(
            result["data_quality"]["duplicates"]["duplicate_rows"],
            0,
        )

    def test_pipeline_without_target_skips_readiness_gate(self):
        result = DatasetIntelligencePipeline(
            self.df,
            output_dir=self.output_dir,
        ).run()

        self.assertEqual(
            result["readiness"]["status"],
            "NOT_APPLICABLE",
        )
        self.assertIsNone(result["readiness_certificate"])
        self.assertIn("schema_profile", result)
        self.assertIn("ml_readiness", result)
        self.assertIn("eda", result)

    def test_train_test_overlap_is_reported(self):
        train = self.df.copy()
        train.insert(
            0, "claim_id", [101, 102, 103, 104, 105, 106, 107, 108]
        )

        test = pd.DataFrame({
            "claim_id": [108, 109],
            "feature_a": [9, 10],
            "feature_b": [10, 11],
        })

        result = DatasetIntelligencePipeline(
            train,
            target="label",
            id_column="claim_id",
            test_dataframe=test,
            output_dir=self.output_dir,
        ).run()

        self.assertEqual(
            result["data_quality"]["train_test_id_overlap"]["overlap_count"],
            1,
        )
        self.assertEqual(
            result["readiness"]["status"],
            "BLOCKED",
        )

    def test_report_is_written_as_json(self):
        result = DatasetIntelligencePipeline(
            self.df,
            target="label",
            output_dir=self.output_dir,
            prefix="integration",
        ).run()

        report_path = Path(result["report_path"])
        self.assertTrue(report_path.exists())

        with report_path.open(encoding="utf-8") as file:
            saved = json.load(file)

        self.assertEqual(saved["report_version"], "1.0")
        self.assertIn("readiness", saved)
        self.assertIn("eda", saved)

    def test_invalid_target_is_rejected(self):
        with self.assertRaises(ValueError):
            DatasetIntelligencePipeline(
                self.df,
                target="unknown",
                output_dir=self.output_dir,
            )


if __name__ == "__main__":
    unittest.main()
