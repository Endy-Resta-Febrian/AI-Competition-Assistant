import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.nlp.text_loader import TextDataset, load_text_dataset


class TestTextDatasetLoader(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)

    def tearDown(self):
        self.temp_dir.cleanup()

    def create_csv(self, content, filename="sample.csv"):
        path = self.root / filename
        path.write_text(content, encoding="utf-8")
        return path

    def test_load_csv_returns_text_dataset(self):
        path = self.create_csv(
            "review,sentiment\n"
            "This product is very useful and works extremely well,positive\n"
            "The service was disappointing and the quality was poor,negative\n"
        )

        result = load_text_dataset(path, target_column="sentiment")

        self.assertIsInstance(result, TextDataset)
        self.assertEqual(result.target_column, "sentiment")
        self.assertIn("review", result.text_columns)
        self.assertNotIn("sentiment", result.text_columns)
        self.assertEqual(len(result.dataframe), 2)

    def test_explicit_short_text_column(self):
        path = self.create_csv(
            "message,label\n"
            "good,positive\n"
            "bad,negative\n"
        )

        result = load_text_dataset(
            path,
            text_columns=["message"],
            target_column="label",
        )

        self.assertEqual(result.text_columns, ["message"])

    def test_target_is_not_detected_as_text_feature(self):
        path = self.create_csv(
            "review,label\n"
            "This is a sufficiently long review containing useful text,good\n"
            "Another sufficiently long review containing negative feedback,bad\n"
        )

        result = load_text_dataset(path, target_column="label")

        self.assertNotIn("label", result.text_columns)

    def test_missing_file(self):
        with self.assertRaises(FileNotFoundError):
            load_text_dataset(self.root / "missing.csv")

    def test_rejects_directory(self):
        with self.assertRaises(IsADirectoryError):
            load_text_dataset(self.root)

    def test_rejects_unsupported_extension(self):
        path = self.root / "sample.txt"
        path.write_text("some text", encoding="utf-8")

        with self.assertRaises(ValueError):
            load_text_dataset(path)

    def test_rejects_empty_csv(self):
        path = self.root / "empty.csv"
        path.write_text("", encoding="utf-8")

        with self.assertRaises(ValueError):
            load_text_dataset(path)

    def test_rejects_dataset_without_rows(self):
        path = self.create_csv("review,label\n")

        with self.assertRaises(ValueError):
            load_text_dataset(path)

    def test_rejects_missing_target(self):
        path = self.create_csv("review\nsome review text here\n")

        with self.assertRaises(ValueError):
            load_text_dataset(path, target_column="label")

    def test_rejects_missing_text_column(self):
        path = self.create_csv("review,label\nhello,positive\n")

        with self.assertRaises(ValueError):
            load_text_dataset(path, text_columns=["missing"])

    def test_rejects_target_as_text_feature(self):
        path = self.create_csv("review,label\nhello,positive\n")

        with self.assertRaises(ValueError):
            load_text_dataset(
                path,
                text_columns=["label"],
                target_column="label",
            )

    def test_rejects_invalid_text_columns_type(self):
        path = self.create_csv("review,label\nhello,positive\n")

        with self.assertRaises(TypeError):
            load_text_dataset(path, text_columns=123)

    def test_rejects_duplicate_text_columns(self):
        path = self.create_csv("review,label\nhello,positive\n")

        with self.assertRaises(ValueError):
            load_text_dataset(
                path,
                text_columns=["review", "review"],
            )

    def test_schema_profile_is_preserved(self):
        path = self.create_csv(
            "review,label\n"
            "This is a sufficiently long review containing useful text,good\n"
        )

        result = load_text_dataset(path, target_column="label")

        self.assertIn("columns", result.schema_profile)
        self.assertIn("shape", result.schema_profile)
        self.assertEqual(result.schema_profile["shape"]["rows"], 1)

    def test_declared_roles_are_supported(self):
        path = self.create_csv(
            "review,label\n"
            "This is a sufficiently long review containing useful text,good\n"
        )

        result = load_text_dataset(
            path,
            target_column="label",
            declared_roles={"review": "text"},
        )

        self.assertIn("review", result.text_columns)

    def test_source_path_is_absolute(self):
        path = self.create_csv("review,label\nhello,positive\n")

        result = load_text_dataset(path)

        self.assertEqual(result.source_path, str(path.resolve()))



    def test_load_single_column_csv(self):
        path = self.create_csv(
            "review\n"
            "This is a sufficiently long text review for testing\n"
            "Another sufficiently long review for the second row\n"
        )

        result = load_text_dataset(path)

        self.assertEqual(len(result.dataframe), 2)
        self.assertEqual(result.dataframe.shape[1], 1)

    def test_load_semicolon_delimited_csv(self):
        path = self.create_csv(
            "review;label\n"
            "This is a sufficiently long review;positive\n"
            "Another sufficiently long review;negative\n"
        )

        result = load_text_dataset(
            path,
            target_column="label",
        )

        self.assertEqual(result.dataframe.shape, (2, 2))
        self.assertIn("review", result.text_columns)

if __name__ == "__main__":
    unittest.main()
