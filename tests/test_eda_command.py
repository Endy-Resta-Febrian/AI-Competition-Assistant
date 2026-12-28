import contextlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.dataset.csv_reader import (
    detect_delimiter,
    read_dataset_csv,
    report_prefix,
)
from src.eda.relationships import (
    analyze_class_relationships,
    analyze_duplicates,
)
from src.eda.visualization import MAX_BARS, EDAVisualizer
from src.notebook.generator import NotebookGenerator
from src.orchestrator.command_arguments import parse_eda
from src.orchestrator.data_commands import DataCommandsMixin


class TemporaryFolder(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        previous = os.getcwd()
        os.chdir(self.root)
        self.addCleanup(os.chdir, previous)

    def write(self, name, text):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return path


class TestCsvReader(TemporaryFolder):
    def test_separators(self):
        for separator in (",", ";", "\t", "|"):
            path = self.write("a.csv", f"x{separator}y\n1{separator}2\n")
            self.assertEqual(detect_delimiter(path), separator)

    def test_comma_file_with_semicolons_in_the_text_stays_comma(self):
        path = self.write("a.csv", '"a;b",note\n1,"p; q"\n2,"r; s"\n')
        self.assertEqual(detect_delimiter(path), ",")

    def test_single_column_file(self):
        frame, delimiter, codes = read_dataset_csv(self.write("a.csv", "x\n1\n2\n"))
        self.assertEqual((list(frame), delimiter, codes), (["x"], ",", []))

    def test_leading_zero_columns_stay_text(self):
        path = self.write(
            "a.csv", "code,gap,age,ratio,zero\n0601,,34,0.5,0\n1101,007,64,1.5,1\n"
        )
        frame, _, codes = read_dataset_csv(path)
        self.assertEqual(codes, ["code", "gap"])
        self.assertEqual(frame["code"].tolist(), ["0601", "1101"])
        self.assertTrue(pd.isna(frame["gap"][0]))
        for column in ("age", "ratio", "zero"):
            self.assertTrue(pd.api.types.is_numeric_dtype(frame[column]))

    def test_numeric_columns_can_be_kept(self):
        path = self.write("a.csv", "code,y\n01,02\n02,03\n")
        frame, _, codes = read_dataset_csv(path, numeric_columns=["y"])
        self.assertEqual(codes, ["code"])
        self.assertEqual(frame["y"].tolist(), [2, 3])

    def test_same_name_in_two_folders_gets_two_prefixes(self):
        a, b = self.root / "a/train.csv", self.root / "b/train.csv"
        self.assertNotEqual(report_prefix(a), report_prefix(b))
        self.assertEqual(report_prefix(a), report_prefix(Path("a/train.csv")))
        self.assertIn("a_train", report_prefix(a))


class TestParseEda(unittest.TestCase):
    def test_task_type(self):
        for text in (
            "my data.csv --target fixed acidity --task-type Regression",
            "my data.csv --task-type regression --target fixed acidity",
        ):
            self.assertEqual(
                parse_eda(text), ("my data.csv", "fixed acidity", "regression")
            )

    def test_wrong_task_type(self):
        for text in (
            "a.csv --target y --task-type",
            "a.csv --target y --task-type clustering",
            "a.csv --task-type regression",
            "a.csv --target y --task-type regression --task-type regression",
        ):
            with self.subTest(text), self.assertRaises(ValueError):
                parse_eda(text)


class TestEdaCommand(TemporaryFolder):
    def run_eda(self, *args, **kwargs):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            DataCommandsMixin().run_eda(*args, **kwargs)
        return output.getvalue()

    def reports(self):
        return [
            json.loads(path.read_text(encoding="utf-8"))
            for path in sorted(Path("reports/eda").glob("*.json"))
        ]

    def test_numeric_target_without_task_type_prints_the_commands(self):
        path = self.write("a.csv", "x,y\n" + "1,0\n2,1\n" * 4)
        output = self.run_eda(str(path), target="y")
        self.assertIn("PERINGATAN: target 'y' belum dianalisis", output)
        self.assertIn("--target y --task-type classification", output)

    def test_numeric_target_with_task_type_is_analyzed(self):
        path = self.write("a.csv", "x,y\n" + "1,0\n2,1\n" * 4)
        output = self.run_eda(str(path), target="y", task_type="classification")
        self.assertNotIn("PERINGATAN", output)
        self.assertEqual(
            self.reports()[0]["target_analysis"]["details"]["class_distribution"],
            {"0": 4, "1": 4},
        )

    def test_two_files_with_one_name_keep_two_reports(self):
        self.run_eda(str(self.write("a/train.csv", "x\n1\n2\n")))
        self.run_eda(str(self.write("b/train.csv", "x,z\n1,2\n2,3\n")))
        self.assertEqual(
            [item["dataset"]["columns"] for item in self.reports()], [1, 2]
        )

    def test_notebook_finds_the_report_of_a_semicolon_file(self):
        path = self.write("d/wine.csv", '"a";"b"\n1;2\n2;3\n')
        self.run_eda(str(path))
        with patch.object(
            NotebookGenerator, "_load_eda_report",
            side_effect=NotebookGenerator._load_eda_report,
        ) as loader:
            notebook = NotebookGenerator("out").generate(path, target="b")
        self.assertIn(report_prefix(path), str(loader.call_args[0][0]))
        self.assertTrue(loader.call_args[0][0].is_file())
        self.assertIn("sep=';'", Path(notebook["notebook_path"]).read_text(encoding="utf-8"))


class TestReadableCharts(TemporaryFolder):
    def test_heatmap_numbers_only_for_few_columns(self):
        rng = np.random.default_rng(0)
        for columns, annotated in ((4, True), (40, False)):
            frame = pd.DataFrame(rng.normal(size=(30, columns))).add_prefix("c")
            frame["constant"] = 0
            with patch("src.eda.visualization.sns.heatmap") as heatmap:
                EDAVisualizer(frame, "out").plot_correlation_heatmap()
            self.assertEqual(heatmap.call_args.kwargs["annot"], annotated)
            self.assertNotIn("constant", heatmap.call_args.args[0])

    def target_chart(self, values, task_type=None):
        """The labels of the bars, or None for a histogram."""
        engine = EDAVisualizer(pd.DataFrame({"y": values}), "out")
        with patch("src.eda.visualization.sns.histplot") as histogram, patch(
            "src.eda.visualization.sns.barplot"
        ) as bars:
            engine.plot_target_distribution("y", target_task_type=task_type)
        self.assertNotEqual(histogram.called, bars.called)
        return bars.call_args.kwargs["x"] if bars.called else None

    def test_continuous_target_is_a_histogram(self):
        values = np.linspace(0, 1, 500)
        self.assertIsNone(self.target_chart(values, "regression"))
        self.assertIsNone(self.target_chart(values))

    def test_classes_are_bars_in_number_order(self):
        self.assertEqual(self.target_chart([10, 2, 1, 2]), ["1", "2", "10"])

    def test_many_classes_show_the_most_frequent(self):
        labels = self.target_chart(
            [f"k{i}" for i in range(100)] + ["k99"], "classification"
        )
        self.assertEqual(len(labels), MAX_BARS)
        self.assertIn("k99", labels)


class TestDuplicates(unittest.TestCase):
    def test_exact_duplicates(self):
        found = analyze_duplicates(pd.DataFrame({"a": [1, 1, 2], "b": [3, 3, 3]}))
        self.assertEqual(found["exact"], {"count": 1, "percentage": 33.33})
        self.assertIsNone(found["ignoring_identifiers"])

    def test_an_identifier_does_not_hide_duplicates(self):
        found = analyze_duplicates(
            pd.DataFrame({"id": ["p", "q", "r"], "a": [1, 1, 2]})
        )
        self.assertEqual(found["exact"]["count"], 0)
        self.assertEqual(found["identifier_columns"], ["id"])
        self.assertEqual(found["ignoring_identifiers"]["count"], 1)

    def test_unique_measurements_are_not_identifiers(self):
        found = analyze_duplicates(pd.DataFrame({"x": [0.1, 0.2], "a": [1, 1]}))
        self.assertEqual(found["identifier_columns"], [])


class TestClassRelationships(TemporaryFolder):
    def setUp(self):
        super().setUp()
        rng = np.random.default_rng(0)
        y = rng.integers(0, 2, 600)
        self.frame = pd.DataFrame({
            "id": [f"r{i}" for i in range(600)],
            "same": np.where(y == 1, "yes", "no"),
            "shifted": rng.normal(size=600) + 2 * y,
            "noise": rng.normal(size=600),
            "many_codes": rng.integers(0, 60, 600).astype(str),
            "constant": 1,
            "y": y,
        })

    def test_strengths(self):
        found = analyze_class_relationships(self.frame, "y")
        self.assertEqual(list(found)[:2], ["same", "shifted"])
        self.assertAlmostEqual(found["same"]["strength"], 1, places=2)
        # Eta of two classes is the absolute correlation with 0/1.
        self.assertAlmostEqual(
            found["shifted"]["strength"],
            abs(self.frame["shifted"].corr(self.frame["y"])),
        )
        self.assertLess(found["noise"]["strength"], 0.15)
        self.assertLess(found["many_codes"]["strength"], 0.15)
        for column in ("id", "constant"):
            self.assertIsNone(found[column]["strength"])
            self.assertIsNotNone(found[column]["warning"])

    def test_missing_and_infinite_values(self):
        self.frame.loc[:9, "shifted"] = np.nan
        self.frame.loc[10, "shifted"] = np.inf
        self.frame.loc[20:29, "same"] = None
        found = analyze_class_relationships(self.frame, "y")
        self.assertEqual(found["shifted"]["sample_size"], 589)
        self.assertGreater(found["shifted"]["strength"], 0.5)

    def test_charts(self):
        engine = EDAVisualizer(self.frame, "out")
        categories = engine.plot_categories(target="y")
        self.assertEqual(
            [Path(path).name for path in categories],
            ["dataset_same_categories.png", "dataset_many_codes_categories.png"],
        )
        found = analyze_class_relationships(self.frame, "y")
        charts = engine.plot_class_relationships("y", found)
        names = [Path(path).name for path in charts]
        self.assertEqual(
            names[:2], ["dataset_y_by_same.png", "dataset_y_by_shifted.png"]
        )
        self.assertNotIn("dataset_y_by_id.png", names)
        for path in categories + charts:
            self.assertTrue(Path(path).is_file())

    def test_true_false_target_and_features(self):
        target = self.frame["y"] == 1
        frame = pd.DataFrame({
            "planet": np.where(target, "Mars", "Earth"),
            "asleep": target.astype(object),
            "deck": np.where(target, "A", np.where(self.frame["noise"] > 0, "B", "C")),
            "Transported": target,
        })
        frame.loc[:9, "asleep"] = None
        found = analyze_class_relationships(frame, "Transported")
        drawn = {}

        def keep(fig, name):
            drawn[name] = [
                [bar.get_height() for bar in group]
                for group in fig.axes[0].containers
            ]
            return name

        engine = EDAVisualizer(frame, "out")
        with patch.object(engine, "_save", side_effect=keep):
            engine.plot_class_relationships("Transported", found)
        self.assertEqual(drawn, {
            # One list per class (False, True), one height per category.
            "dataset_Transported_by_planet.png": [[1, 0], [0, 1]],
            "dataset_Transported_by_asleep.png": [[1, 0], [0, 1]],
            "dataset_Transported_by_deck.png": [[0, 1, 1], [1, 0, 0]],
        })

    def test_mostly_zero_counts_show_the_mean_per_class(self):
        y = np.arange(600) % 2
        frame = pd.DataFrame({"y": y, "count": 0})
        frame.loc[:47, "count"] = np.arange(48) % 12 * (1 + y[:48])
        engine = EDAVisualizer(frame, "out")
        with patch("matplotlib.axes.Axes.boxplot") as boxes:
            charts = engine.plot_class_relationships(
                "y", {"count": {"strength": 0.1}}
            )
        boxes.assert_not_called()
        self.assertEqual(len(charts), 1)

    def test_command_reports_duplicates_and_strongest_features(self):
        path = self.root / "a.csv"
        self.frame.to_csv(path, index=False)
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            DataCommandsMixin().run_eda(str(path), "y", "classification")
        self.assertIn("Duplikat      : 0 baris", output.getvalue())
        self.assertIn("tanpa kolom ID (id)", output.getvalue())
        self.assertIn("  same: 1.00", output.getvalue())


if __name__ == "__main__":
    unittest.main()
