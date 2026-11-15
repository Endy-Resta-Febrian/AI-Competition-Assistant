import tempfile
import unittest
from pathlib import Path

from src.dataset.analyzer import DatasetAnalyzer


class TestDatasetAnalyzer(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.csv_path = Path(self.temp_dir.name) / "sample.csv"

        self.csv_path.write_text(
            "feature,category,quality\n"
            "1,A,5\n"
            "2,B,6\n"
            "2,B,6\n"
            ",A,5\n",
            encoding="utf-8"
        )

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_dataset_shape(self):
        analyzer = DatasetAnalyzer(self.csv_path)
        report = analyzer.analyze()

        self.assertEqual(report["shape"]["rows"], 4)
        self.assertEqual(report["shape"]["columns"], 3)

    def test_column_detection(self):
        analyzer = DatasetAnalyzer(self.csv_path)
        report = analyzer.analyze()

        self.assertIn("feature", report["columns"]["numeric"])
        self.assertIn("quality", report["columns"]["numeric"])
        self.assertIn("category", report["columns"]["categorical"])

    def test_missing_values(self):
        analyzer = DatasetAnalyzer(self.csv_path)
        report = analyzer.analyze()

        self.assertEqual(
            sum(report["missing_values"].values()), 1
        )

    def test_duplicate_detection(self):
        analyzer = DatasetAnalyzer(self.csv_path)
        report = analyzer.analyze()

        self.assertEqual(report["duplicate_rows"], 1)

    def test_target_distribution(self):
        analyzer = DatasetAnalyzer(self.csv_path)
        report = analyzer.analyze(target_column="quality")

        self.assertEqual(
            report["target_analysis"]["distribution"]["5"], 2
        )
        self.assertEqual(
            report["target_analysis"]["distribution"]["6"], 2
        )


    def test_schema_profile_is_included_and_preserves_legacy_sections(self):
        analyzer = DatasetAnalyzer(self.csv_path)
        report = analyzer.analyze(target_column="quality")

        self.assertIn("schema_profile", report)
        self.assertEqual(report["schema_profile"]["schema_version"], "1.0")

        columns = {
            item["column"]: item
            for item in report["schema_profile"]["columns"]
        }

        self.assertEqual(columns["quality"]["semantic_role"], "target")
        self.assertEqual(columns["category"]["semantic_role"], "categorical")

        # Legacy report sections remain available.
        self.assertIn("numeric", report["columns"])
        self.assertIn("categorical", report["columns"])
        self.assertIn("numeric_statistics", report)
        self.assertIn("categorical_statistics", report)
        self.assertIn("target_analysis", report)

    def test_schema_profile_accepts_explicit_target_column(self):
        analyzer = DatasetAnalyzer(self.csv_path)
        report = analyzer.analyze(target_column="feature")

        columns = {
            item["column"]: item
            for item in report["schema_profile"]["columns"]
        }

        self.assertEqual(columns["feature"]["semantic_role"], "target")
        self.assertEqual(columns["feature"]["confidence"], 1.0)
        self.assertEqual(
            report["target_analysis"]["column"], "feature"
        )


if __name__ == "__main__":
    unittest.main()
