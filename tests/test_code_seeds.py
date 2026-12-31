"""Averaging the best model over several seeds in /code."""

import json
import time
import unittest
from types import SimpleNamespace

import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import LinearRegression, Ridge

from src.code_assistant import kit, seeds
from src.code_assistant.improve import Run
from tests.test_code_command import Folder


def data(rows=240, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(rows, 4))
    return pd.DataFrame(x, columns=list("abcd")).assign(harga=np.sin(x[:, 0] * 2) * 3 + x[:, 1] + rng.normal(0, 1, rows))


def forest():
    return ExtraTreesRegressor(5, max_features=0.5, random_state=0)


class Average(unittest.TestCase):
    def setUp(self):
        self.asked = []

        def run_fold(name, model, fold):
            self.asked.append((name, fold, model.get_params().get("random_state")))
            return np.full(2, 10.0 * fold) if name == "ridge" else np.full(2, float(model.random_state))
        self.problem = SimpleNamespace(run_fold=run_fold)
        self.forest = Run("forest", forest(), raw=[np.zeros(2), np.zeros(2)])
        self.ridge = Run("ridge", Ridge(random_state=0), raw=[np.zeros(2), np.full(2, 10.0)])

    def average(self, recipe, count=3, deadline=None):
        deadline = time.monotonic() + 60 if deadline is None else deadline
        return seeds.average(self.problem, [recipe] * 2, recipe, count, deadline, 0)

    def test_only_the_random_part_is_repeated(self):
        recipe, raw, done = self.average([(0.5, self.forest), (0.5, self.ridge)])
        self.assertEqual(done, 3)
        self.assertEqual([(run.name, run.model.random_state) for _, run in recipe], [("forest", 0), ("forest", 1), ("forest", 2), ("ridge", 0)])
        np.testing.assert_allclose([weight for weight, _ in recipe], [1 / 6, 1 / 6, 1 / 6, 0.5])
        np.testing.assert_allclose(raw, [[0.5, 0.5], [5.5, 5.5]])        # mean of the seeds 0, 1, 2 and the ridge
        self.assertEqual([a for a in self.asked if a[0] == "ridge"], [("ridge", 0, 1)])

    def test_nothing_to_average(self):
        self.assertIsNone(self.average([(1.0, self.ridge)]))
        self.assertIsNone(self.average([(1.0, Run("linear", LinearRegression(), raw=[np.zeros(2)] * 2))]))
        self.asked.clear()
        self.assertEqual(self.average([(1.0, self.forest)], count=1)[2], 1)
        self.assertEqual(self.average([(1.0, self.forest)], deadline=time.monotonic())[2], 1)
        self.assertEqual(self.asked, [])

    def test_a_seed_inside_another_model(self):
        model = TransformedTargetRegressor(forest())
        self.assertEqual(seeds.with_seed(model, 7).regressor.random_state, 7)
        self.assertEqual(model.regressor.random_state, 0)


class InTheScript(Folder):
    def train(self, frame, models, **options):
        self.configure(tables={}, target="harga")
        self.result = self.quiet(kit.cross_validate, frame, "harga", models=models, folds=3, **options)
        return self.result

    def summary(self):
        return json.loads((self.root / "out" / "validation_summary.json").read_text(encoding="utf-8"))

    def test_the_average_scores_better_and_is_trained_again(self):
        result = self.train(data(), {"hutan": forest()})
        single = result.score
        self.quiet(result.improve, minutes=1)
        self.assertEqual(result.best_model, "hutan+seed")
        self.assertLess(result.score, single)
        self.assertIn("Rata-rata 5 seed: rmse", self.printed.getvalue())
        self.assertEqual((self.summary()["model"], self.summary()["seeds"]), ("hutan+seed", 5))
        self.assertAlmostEqual(self.summary()["metrics"]["rmse"], result.score)
        new, model = data(2000, 1), result.fit()
        self.assertEqual(len(model._members), 5)
        error = [np.sqrt(np.mean((m.predict(new) - new["harga"]) ** 2)) for m in (model, result.fit("hutan"))]
        self.assertLess(error[0], error[1])
        self.quiet(result.improve, minutes=1)           # not averaged twice
        self.assertEqual(list(result.table["model"]), ["hutan+seed", "hutan"])

    def test_without_time(self):
        result = self.train(data(), {"hutan": forest()})
        result._runs["hutan"].seconds = 100.0
        self.quiet(result.improve, minutes=1)
        self.assertEqual(result.best_model, "hutan")
        self.assertIn("dilewati karena waktunya kurang", self.printed.getvalue())

    def test_a_worse_average_is_not_used(self):
        result = self.train(data(), {"hutan": forest()})
        for run in result._runs.values():
            run.measured[:] = [{**fold, "rmse": 0.01} for fold in run.measured]
        before = list(result._recipes)
        self.quiet(result.improve, minutes=1)
        self.assertEqual((result.best_model, list(result._recipes)), ("hutan", before))
        self.assertIn("tidak dipakai", self.printed.getvalue())
        self.assertNotIn("seeds", self.summary())

    def test_after_tuning_and_the_cut(self):
        frame = data(700, 2)
        frame["harga"] = np.where(frame["harga"] > 3, "mahal", "biasa")
        result = self.train(frame, ["lightgbm", "catboost"], metric="f1")
        self.quiet(result.improve, minutes=0.15)
        self.assertEqual(self.summary()["model"], result.best_model)
        self.assertAlmostEqual(self.summary()["metrics"]["f1"], result.score)
        chances = result.fit().predict_proba(frame)
        np.testing.assert_allclose(chances.sum(axis=1), 1)

    def test_the_number_of_seeds(self):
        result = self.train(data(), {"hutan": forest()})
        for wrong in (0, 21, 2.5, True, "5"):
            with self.subTest(wrong), self.assertRaisesRegex(ValueError, "seeds"):
                result.improve(seeds=wrong)
        self.quiet(result.improve, minutes=1, seeds=1)
        self.assertEqual(result.best_model, "hutan")


if __name__ == "__main__":
    unittest.main()
