import json
import tempfile
import unittest
from pathlib import Path

from src.dataset.inspector import inspect_csv, inspect_directory


class TestDatasetInspector(unittest.TestCase):

    def test_inspect_csv(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "sample.csv"
            path.write_text(
                "age,income\n20,3000\n25,4000\n",
                encoding="utf-8"
            )

            result = inspect_csv(path)

            self.assertEqual(result["rows"], 2)
            self.assertEqual(result["columns"], 2)
            self.assertEqual(result["column_names"], ["age", "income"])

    def test_inspect_directory(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            (folder / "one.csv").write_text("a\n1\n", encoding="utf-8")
            (folder / "two.png").write_bytes(b"image")
            (folder / "notes.txt").write_text("ignore", encoding="utf-8")

            result = inspect_directory(folder)

            self.assertEqual(result["total_supported_files"], 2)
            self.assertEqual(result["files_by_extension"][".csv"], 1)
            self.assertEqual(result["files_by_extension"][".png"], 1)


if __name__ == "__main__":
    unittest.main()