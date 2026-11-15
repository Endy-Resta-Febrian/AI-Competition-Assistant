import json
import tempfile
import unittest
from pathlib import Path

from src.notebook.generator import NotebookGenerator


class TestNotebookGenerator(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.base_dir = Path(self.temp_dir.name)
        self.output_dir = self.base_dir / "notebooks"
        self.csv_path = self.base_dir / "sample.csv"

        self.csv_path.write_text(
            "age,experience,income\n"
            "25,2,4000\n"
            "30,5,6000\n"
            "35,8,8000\n",
            encoding="utf-8"
        )

        self.generator = NotebookGenerator(
            output_dir=self.output_dir
        )

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_generate_notebook_successfully(self):
        result = self.generator.generate(
            self.csv_path,
            target="income"
        )

        self.assertTrue(result["success"])
        self.assertTrue(Path(result["notebook_path"]).exists())
        self.assertEqual(result["target"], "income")
        self.assertEqual(result["cell_count"], 24)

    def test_generated_notebook_has_valid_structure(self):
        result = self.generator.generate(
            self.csv_path,
            target="income"
        )

        with open(result["notebook_path"], encoding="utf-8") as file:
            notebook = json.load(file)

        self.assertEqual(notebook["nbformat"], 4)
        self.assertEqual(notebook["nbformat_minor"], 5)
        self.assertIn("kernelspec", notebook["metadata"])
        self.assertEqual(len(notebook["cells"]), 24)

        for cell in notebook["cells"]:
            self.assertIn(
                cell["cell_type"],
                ["markdown", "code"]
            )
            self.assertIn("source", cell)

            if cell["cell_type"] == "code":
                self.assertIsNone(cell["execution_count"])
                self.assertEqual(cell["outputs"], [])

    def test_generated_code_cells_have_valid_python_syntax(self):
        result = self.generator.generate(self.csv_path)

        with open(result["notebook_path"], encoding="utf-8") as file:
            notebook = json.load(file)

        for index, cell in enumerate(notebook["cells"]):
            if cell["cell_type"] == "code":
                source = "".join(cell["source"])
                compile(source, f"notebook_cell_{index}", "exec")


    def test_generated_notebook_contains_complete_regression_pipeline(self):
        result = self.generator.generate(
            self.csv_path,
            target="income"
        )

        with open(result["notebook_path"], encoding="utf-8") as file:
            notebook = json.load(file)

        all_sources = "\\n".join(
            "".join(cell["source"])
            for cell in notebook["cells"]
        )

        required_content = [
            "RegressionPreprocessor",
            "RegressionModelSelector",
            "RegressionFinalEvaluator",
            "Cross Validation and Model Selection",
            "Final Evaluation",
            "prediction_table",
            "Residuals vs Predicted",
            "Hyperparameter tuning belum dilakukan"
        ]

        for content in required_content:
            with self.subTest(content=content):
                self.assertIn(content, all_sources)

        self.assertEqual(
            result["cell_count"],
            len(notebook["cells"])
        )

    def test_missing_dataset_raises_error(self):
        missing_path = self.base_dir / "missing.csv"

        with self.assertRaises(FileNotFoundError):
            self.generator.generate(missing_path)

    def test_non_csv_file_raises_error(self):
        text_path = self.base_dir / "sample.txt"
        text_path.write_text("sample", encoding="utf-8")

        with self.assertRaises(ValueError):
            self.generator.generate(text_path)

    def test_missing_target_raises_error(self):
        with self.assertRaises(ValueError):
            self.generator.generate(
                self.csv_path,
                target="unknown"
            )

    def test_empty_csv_raises_error(self):
        empty_path = self.base_dir / "empty.csv"
        empty_path.write_text("", encoding="utf-8")

        with self.assertRaises(ValueError):
            self.generator.generate(empty_path)


if __name__ == "__main__":
    unittest.main()
