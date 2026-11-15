import unittest
import tempfile
from pathlib import Path

import pandas as pd

from src.eda.visualization import EDAVisualizer


class TestEDAVisualizer(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.output_dir = Path(self.temp_dir.name)

        self.df = pd.DataFrame({
            "alcohol": [8, 9, 10, 11, 12, 13, 14, 10],
            "acidity": [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.5],
            "quality": [3, 4, 5, 5, 6, 6, 7, 8]
        })

        self.engine = EDAVisualizer(
            self.df,
            output_dir=self.output_dir
        )

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_histograms(self):
        files = self.engine.plot_histograms("test")
        self.assertEqual(len(files), 3)
        self.assertTrue(all(Path(file).exists() for file in files))

    def test_boxplots(self):
        files = self.engine.plot_boxplots("test")
        self.assertEqual(len(files), 3)
        self.assertTrue(all(Path(file).exists() for file in files))

    def test_correlation_heatmap(self):
        file = self.engine.plot_correlation_heatmap("test")
        self.assertIsNotNone(file)
        self.assertTrue(Path(file).exists())

    def test_target_distribution(self):
        file = self.engine.plot_target_distribution(
            "quality", "test"
        )
        self.assertTrue(Path(file).exists())

    def test_target_relationships(self):
        files = self.engine.plot_target_relationships(
            "quality", "test"
        )

        self.assertEqual(len(files), 2)
        self.assertTrue(all(Path(file).exists() for file in files))

    def test_nonnumeric_target_relationships(self):
        df = self.df.copy()
        df["category"] = ["A", "B", "A", "B", "A", "B", "A", "B"]

        engine = EDAVisualizer(df, output_dir=self.output_dir)

        files = engine.plot_target_relationships(
            "category", "categorical"
        )

        self.assertEqual(files, [])

    def test_invalid_target(self):
        with self.assertRaises(ValueError):
            self.engine.plot_target_distribution("unknown")

    def test_generate_all(self):
        result = self.engine.generate_all(
            target="quality",
            prefix="complete"
        )

        self.assertEqual(result["total_files"], 10)
        self.assertEqual(len(result["target_relationships"]), 2)

    def test_invalid_input(self):
        with self.assertRaises(TypeError):
            EDAVisualizer([1, 2, 3])


if __name__ == "__main__":
    unittest.main()
