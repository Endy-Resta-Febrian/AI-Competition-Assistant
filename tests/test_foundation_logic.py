"""Ordinary tables must train, and a copied answer must not."""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from src.cleaning.classification_preprocessing import ClassificationPreprocessor
from src.competition.spec import CompetitionSpec, DatasetMapping
from src.competition.universal_workflow import UniversalCompetitionWorkflow
from src.competition.workflow_contracts import WorkflowStatus
from src.dataset.automatic_features import choose_features
from src.dataset.leakage import find_target_copies
from src.dataset.readiness_gate import UniversalDatasetReadinessGate
from src.orchestrator.app import CompetitionAssistant
from src.submission.engine import SubmissionEngine
from src.training.classification_trainer import (
    ClassificationTrainer,
    numeric_column,
)

ROWS = 240


def houses(seed=1):
    rng = np.random.default_rng(seed)
    table = pd.DataFrame({
        "Id": np.arange(1, ROWS + 1),
        "area": rng.uniform(50, 200, ROWS).round(3),
        "rooms": rng.integers(1, 8, ROWS),
        "city": rng.choice(["Bandung", "Jakarta"], ROWS),
    })
    table["price"] = (
        table["area"] * 1000 + table["rooms"] * 5000
        + rng.normal(0, 9000, ROWS)
    )
    return table


class TestLeakage(unittest.TestCase):
    def levels(self, frame, target, task):
        return {
            item["column"]: item["level"]
            for item in find_target_copies(frame, target, task)
        }

    def test_copies_of_a_number_are_proven_whatever_their_name(self):
        table = houses()
        table["harga_beli"] = table["price"].round(-4)
        table["skala_lain"] = np.log(table["price"])
        self.assertEqual(
            self.levels(table, "price", "regression"),
            {"harga_beli": "proven", "skala_lain": "proven"},
        )

    def test_a_renamed_class_is_proven_and_a_strong_feature_is_not(self):
        rng = np.random.default_rng(2)
        target = rng.integers(0, 2, ROWS)
        strong = target.copy()
        strong[:3] = 1 - strong[:3]
        table = pd.DataFrame({
            "lulus": np.where(target == 1, "ya", "tidak"),
            "strong": strong,
            "target": target,
        })
        self.assertEqual(
            self.levels(table, "target", "classification"), {"lulus": "proven"}
        )

    def test_the_gate_blocks_a_copy_until_it_is_reviewed(self):
        table = houses().drop(columns=["Id", "city"])
        table["harga_beli"] = table["price"].round(-4)
        options = {"target_column": "price", "task_type": "regression"}
        gate = UniversalDatasetReadinessGate()
        result = gate.evaluate(table, **options)
        self.assertEqual(
            result.checks["potential_leakage"]["status"], "BLOCKED"
        )
        self.assertFalse(result.ready)
        reviewed = gate.evaluate(
            table, reviewed_findings={"potential_leakage": "Sah."}, **options
        )
        self.assertTrue(reviewed.ready)


class TestAutomaticFeatures(unittest.TestCase):
    def test_every_column_gets_a_role_or_a_reason(self):
        table = houses().assign(
            nomor=np.arange(ROWS),
            catatan=[f"rumah {i}" for i in range(ROWS)],
            tetap=1,
            store_id=np.arange(ROWS) % 4,
            salinan=lambda frame: frame["price"] * 2,
        )
        roles, left_out = choose_features(table, "price", "regression")
        self.assertEqual(roles["numerical"], ["area", "rooms"])
        self.assertEqual(roles["categorical"], ["city", "store_id"])
        self.assertEqual(
            set(left_out), {"Id", "nomor", "catatan", "tetap", "salinan"}
        )

    def test_a_table_without_features_is_refused(self):
        with self.assertRaisesRegex(ValueError, "kolom ID"):
            choose_features(houses()[["Id", "price"]], "price", "regression")


class TestRegressionCommand(unittest.TestCase):
    def test_an_ordinary_table_trains_and_reports_what_it_found(self):
        table = houses()
        table.loc[0, "area"] = 2000.5
        table["harga_beli"] = table["price"].round(-4)
        table = pd.concat([table, table.iloc[:1]])
        assistant = CompetitionAssistant.__new__(CompetitionAssistant)
        shown = io.StringIO()
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "rumah.csv"
            table.to_csv(path, index=False, sep=";")
            with redirect_stdout(shown):
                result = assistant.run_regression(str(path), "price")
        text = shown.getvalue()
        self.assertGreater(result.test_samples, 0)
        self.assertIn("Tidak dipakai : harga_beli (membocorkan target", text)
        self.assertIn("Peringatan    : outliers: area", text)
        self.assertIn("Peringatan    : duplicate_rows: 1 baris", text)


class TestOrderedCategories(unittest.TestCase):
    def test_catboost_learns_from_an_ordered_text_column(self):
        rng = np.random.default_rng(0)
        level = pd.Categorical(
            rng.choice(["low", "mid", "high"], ROWS),
            ["low", "mid", "high"], ordered=True,
        )
        table = pd.DataFrame({"level": level, "noise": rng.random(ROWS)})
        table["target"] = (level.codes + rng.normal(0, 0.4, ROWS) > 1).astype(int)
        prepared = ClassificationPreprocessor().prepare(
            table, "target",
            feature_roles={
                "numerical": ["noise"], "categorical": [], "ordinal": ["level"],
            },
        )
        trained = ClassificationTrainer().train(prepared)
        importance = trained.models["catboost"].get_feature_importance()
        self.assertGreater(importance[0], importance[1])

    def test_categories_become_ranks_and_other_text_is_refused(self):
        values = pd.Series(pd.Categorical(
            ["b", None, "a"], ["a", "b"], ordered=True
        ))
        self.assertEqual(numeric_column(values).fillna(-9).tolist(), [1, -9, 0])
        with self.assertRaisesRegex(ValueError, "bukan angka"):
            numeric_column(pd.Series(["1", "dua"], name="x"))


class BinaryCompetition(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        rng = np.random.default_rng(3)
        self.expected = np.arange(30) % 2

        def table(group, first):
            return pd.DataFrame({
                "record_id": np.arange(first, first + len(group)),
                "signal": group * 3.0 + rng.normal(0, 0.7, len(group)),
            })

        group = np.arange(ROWS // 2) % 2
        table(group, 1000).assign(target=group).to_csv(
            self.root / "train.csv", index=False
        )
        table(self.expected, 5000).to_csv(self.root / "test.csv", index=False)
        pd.DataFrame({
            "record_id": np.arange(5000, 5030), "target": 0,
        }).to_csv(self.root / "sample.csv", index=False)

    def spec(self, metric):
        return CompetitionSpec(
            name="Synthetic binary", task_type="classification",
            target_column="target", id_column="record_id",
            evaluation_metric=metric, prediction_column="target",
            dataset=DatasetMapping(
                train_path=str(self.root / "train.csv"),
                test_path=str(self.root / "test.csv"),
                sample_submission_path=str(self.root / "sample.csv"),
                id_column="record_id", target_column="target",
                numerical_columns=["signal"],
            ),
            metadata={"positive_label": 1},
        )

    def run_flow(self, metric):
        spec = self.spec(metric)
        result = UniversalCompetitionWorkflow(
            spec_path="spec.json", spec_loader=lambda _path: spec,
            run_id_factory=lambda: metric,
            submission_engine=SubmissionEngine(output_dir=self.root / "out"),
        ).run()
        self.assertEqual(
            result.status, WorkflowStatus.COMPLETED, msg=str(result.errors)
        )
        return result

    def test_label_metrics_write_classes_without_a_byte_order_mark(self):
        for metric in ("accuracy", "f1"):
            with self.subTest(metric=metric):
                result = self.run_flow(metric)
                self.assertGreater(
                    result.final_evaluation_result.metrics[metric], 0.8
                )
                raw = Path(result.submission_path).read_bytes()
                self.assertTrue(raw.startswith(b"record_id,"))
                written = pd.read_csv(result.submission_path)["target"]
                self.assertEqual(set(written), {0, 1})
                self.assertGreater((written == self.expected).mean(), 0.8)

    def test_auc_needs_no_audit_fraction_and_writes_probabilities(self):
        result = self.run_flow("roc_auc")
        written = pd.read_csv(result.submission_path)["target"]
        self.assertGreater(written.nunique(), 2)

    def test_the_command_uses_the_metric_of_the_specification(self):
        path = self.root / "spec.json"
        path.write_text(
            json.dumps(self.spec("accuracy").to_dict()), encoding="utf-8"
        )
        assistant = CompetitionAssistant.__new__(CompetitionAssistant)
        shown = io.StringIO()
        with redirect_stdout(shown):
            result = assistant.run_competition(str(path))
        self.addCleanup(Path(result.submission_path).unlink)
        self.assertIn("Selection metric : accuracy", shown.getvalue())


if __name__ == "__main__":
    unittest.main()
