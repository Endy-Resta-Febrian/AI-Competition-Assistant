"""The cut between classes for F1 metrics in /code, and CatBoost for numbers."""

import json
import unittest
from unittest import mock

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from src.code_assistant import cutoff, improve, kit
from tests.test_code_command import Folder


def rare(rows, seed=0, classes=2):
    """A class that is rare and hard to tell apart."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(rows, 3))
    y = (x[:, 0] + rng.normal(0, 1.2, rows) > 2).astype(int)
    if classes == 3:
        y = np.where(x[:, 1] + rng.normal(0, 1.2, rows) > 2, 2, y)
    return pd.DataFrame(x, columns=list("abc")).assign(kelas=np.array(["biasa", "langka", "lain"])[y])


class Learn(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        second = rng.beta(1, 4, 5000)
        self.raw = np.column_stack([1 - second, second])
        self.y = (rng.random(5000) < second).astype(int)

    def test_two_classes_against_every_cut(self):
        for metric, average in (("f1", "binary"), ("macro_f1", "macro"), ("weighted_f1", "weighted")):
            factors = cutoff.learn(self.y, self.raw, metric)
            cut = cutoff.cut_of(factors)
            chosen = cutoff.scale(self.raw, factors).argmax(axis=1)
            np.testing.assert_array_equal(chosen, (self.raw[:, 1] > cut).astype(int))
            best = max(f1_score(self.y, self.raw[:, 1] > c, average=average) for c in np.arange(0.02, 0.98, 0.02))
            with self.subTest(metric):
                self.assertLess(cut, 0.5)
                self.assertGreater(f1_score(self.y, chosen, average=average), best - 0.01)

    def test_nothing_changes_without_a_gain(self):
        sure = np.eye(2)[self.y] * 0.9 + 0.05
        np.testing.assert_array_equal(cutoff.learn(self.y, sure, "macro_f1"), [1, 1])
        np.testing.assert_allclose(cutoff.scale(np.array([[0.0, 1.0], [0.3, 0.7]]), np.ones(2)), [[0, 1], [0.3, 0.7]])

    def test_a_fold_does_not_choose_its_own_cut(self):
        first, last = (self.y[:2500], self.raw[:2500]), (self.y[2500:], self.raw[2500:])
        each, _ = cutoff.per_fold([first[0], last[0]], [first[1], last[1]], "f1")
        np.testing.assert_array_equal(each[0], cutoff.learn(*last, "f1"))
        np.testing.assert_array_equal(each[1], cutoff.learn(*first, "f1"))


class InTheScript(Folder):
    def train(self, frame, target="kelas", **options):
        self.configure(tables={}, target=target)
        self.result = self.quiet(kit.cross_validate, frame, target, **options)
        return self.printed.getvalue()

    def summary(self):
        return json.loads((self.root / "out" / "validation_summary.json").read_text(encoding="utf-8"))

    def test_it_helps_on_new_rows(self):
        for classes in (2, 3):
            with self.subTest(classes):
                printed = self.train(rare(1500, 1, classes), models=["logistic_regression"], metric="macro_f1", folds=4)
                self.assertIn("Ambang keputusan logistic_regression", printed)
                self.assertEqual(self.result.best_model, "logistic_regression+ambang")
                new = rare(4000, 2, classes)
                scores = [f1_score(new["kelas"], self.result.fit(name).predict(new), average="macro")
                          for name in (None, "logistic_regression")]
                self.assertGreater(scores[0], scores[1] + 0.03)
                self.assertEqual(len(self.summary()["class_factors"]), classes)
                rows = self.result.table.set_index("model")
                self.assertAlmostEqual(*rows["log_loss"])           # only the chosen class changes
                pd.testing.assert_frame_equal(self.result.fit().predict_proba(new), self.result.fit("logistic_regression").predict_proba(new))

    def test_other_metrics_keep_the_usual_cut(self):
        for metric in ("accuracy", "roc_auc"):
            self.assertNotIn("Ambang", self.train(rare(500), models=["logistic_regression"], metric=metric, folds=3))
        self.assertNotIn("class_factors", self.summary())

    def test_after_tuning(self):
        self.train(rare(1200, 3), models=["logistic_regression", "lightgbm"], metric="f1", folds=3)
        before = self.result.score
        self.quiet(self.result.improve, minutes=0.05)
        self.assertGreaterEqual(self.result.score, before)
        self.assertLessEqual(sum(self.result.table["model"].str.startswith("disetel")), 2)
        self.assertEqual(self.summary()["model"], self.result.best_model)
        self.assertEqual(len(self.result.fit().predict(rare(50))), 50)

    def test_a_worse_second_tuning_leaves_the_first_one(self):
        self.train(rare(900, 3), models=["logistic_regression"], metric="f1", folds=3)
        run = self.result._runs["logistic_regression"]
        for value in (0.9, 0.2):
            found = improve.Improved([(value, run)], [{"f1": value}] * 3, 1, 1.0, [np.full_like(raw, 0.5) for raw in run.raw])
            with mock.patch.object(kit, "improve", return_value=found):
                self.quiet(self.result.improve)
        self.assertEqual((self.result.best_model, self.result.score), ("disetel", 0.9))
        self.assertEqual(self.result._recipes["disetel"], [(0.9, run)])

    def test_catboost_for_numbers(self):
        frame = rare(300).drop(columns="kelas").assign(kota=np.resize(["x", "y", None], 300))
        frame["harga"] = np.exp(frame["a"]) * 10 + frame["b"]
        self.train(frame, "harga", models=["catboost", "ridge"], metric="rmse", folds=3)
        self.assertEqual(self.result.best_model, "catboost")
        self.quiet(self.result.improve, minutes=0.05)
        self.assertTrue(np.isfinite(self.result.fit("catboost").predict(frame)).all())
        self.assertIn("catboost", kit._models("regression", None, 0))


if __name__ == "__main__":
    unittest.main()
