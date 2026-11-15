import importlib.util
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.dataset.inspector import inspect_directory, inspect_tabular
from src.dataset.analyzer import DatasetAnalyzer


class TestUniversalDatasetInspector(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_inspect_tabular_csv(self):
        path = self.root / "sample.csv"
        path.write_text(
            "age,city\n20,North\n25,South\n",
            encoding="utf-8",
        )

        result = inspect_tabular(path)

        self.assertEqual(result["rows"], 2)
        self.assertEqual(result["columns"], 2)
        self.assertEqual(result["column_names"], ["age", "city"])
        self.assertEqual(result["file"], str(path.resolve()))

    def test_inspect_tabular_rejects_directory(self):
        with self.assertRaises(IsADirectoryError):
            inspect_tabular(self.root)

    def test_inspect_tabular_rejects_missing_file(self):
        with self.assertRaises(FileNotFoundError):
            inspect_tabular(self.root / "missing.csv")

    def test_inspect_tabular_rejects_unsupported_extension(self):
        path = self.root / "notes.txt"
        path.write_text("not a dataset", encoding="utf-8")

        with self.assertRaises(ValueError):
            inspect_tabular(path)

    def test_xlsx_reports_missing_optional_engine(self):
        if importlib.util.find_spec("openpyxl"):
            self.skipTest("openpyxl is installed; missing-engine test skipped.")

        path = self.root / "sample.xlsx"
        path.write_bytes(b"placeholder")

        with self.assertRaises(ImportError) as context:
            inspect_tabular(path)

        self.assertIn("openpyxl", str(context.exception).lower())

    def test_xls_reports_missing_optional_engine(self):
        if importlib.util.find_spec("xlrd"):
            self.skipTest("xlrd is installed; missing-engine test skipped.")

        path = self.root / "sample.xls"
        path.write_bytes(b"placeholder")

        with self.assertRaises(ImportError) as context:
            inspect_tabular(path)

        self.assertIn("xlrd", str(context.exception).lower())

    def test_parquet_reports_missing_optional_engine(self):
        if (
            importlib.util.find_spec("pyarrow")
            or importlib.util.find_spec("fastparquet")
        ):
            self.skipTest("A Parquet engine is installed; test skipped.")

        path = self.root / "sample.parquet"
        path.write_bytes(b"placeholder")

        with self.assertRaises(ImportError):
            inspect_tabular(path)

    def test_directory_scan_is_shallow_by_default(self):
        nested = self.root / "nested"
        nested.mkdir()

        (self.root / "one.csv").write_text("a\n1\n", encoding="utf-8")
        (nested / "two.csv").write_text("b\n2\n", encoding="utf-8")

        result = inspect_directory(self.root)

        self.assertEqual(result["total_supported_files"], 1)
        self.assertEqual(result["files_by_extension"][".csv"], 1)

    def test_directory_recursive_scan_is_opt_in(self):
        nested = self.root / "nested"
        nested.mkdir()

        (self.root / "one.csv").write_text("a\n1\n", encoding="utf-8")
        (nested / "two.csv").write_text("b\n2\n", encoding="utf-8")

        result = inspect_directory(self.root, recursive=True)

        self.assertEqual(result["total_supported_files"], 2)
        self.assertEqual(result["files_by_extension"][".csv"], 2)


class TestUniversalDatasetAnalyzer(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.csv_path = self.root / "sample.csv"

        self.csv_path.write_text(
            "feature,category,quality\n"
            "1,A,5\n"
            "2,B,6\n"
            "3,A,7\n",
            encoding="utf-8",
        )

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_target_is_not_inferred_from_quality_name(self):
        analyzer = DatasetAnalyzer(self.csv_path)
        report = analyzer.analyze()

        self.assertIsNone(report["target_analysis"])

        columns = {
            item["column"]: item
            for item in report["schema_profile"]["columns"]
        }

        self.assertNotEqual(
            columns["quality"]["semantic_role"],
            "target",
        )

    def test_explicit_target_is_analyzed(self):
        analyzer = DatasetAnalyzer(self.csv_path)
        report = analyzer.analyze(target_column="quality")

        self.assertEqual(
            report["target_analysis"]["column"],
            "quality",
        )

        self.assertEqual(
            report["schema_profile"]["columns"][2]["semantic_role"],
            "target",
        )

    def test_invalid_target_is_rejected(self):
        analyzer = DatasetAnalyzer(self.csv_path)

        with self.assertRaises(ValueError):
            analyzer.analyze(target_column="not_a_column")

    def test_mixed_target_values_do_not_crash_distribution(self):
        analyzer = DatasetAnalyzer(self.csv_path)

        analyzer.df["target"] = pd.Series(
            [1, "A", 2],
            dtype=object,
        )

        report = analyzer.analyze(target_column="target")

        distribution = report["target_analysis"]["distribution"]

        self.assertEqual(distribution["1"], 1)
        self.assertEqual(distribution["A"], 1)
        self.assertEqual(distribution["2"], 1)


if __name__ == "__main__":
    unittest.main()
