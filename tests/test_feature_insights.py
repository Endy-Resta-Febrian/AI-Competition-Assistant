import contextlib
import io
import unittest

import numpy as np
import pandas as pd

from src.features import insights
from src.features.insights import summarize_features
from src.orchestrator.data_commands import _print_feature_insights


def table(rows=400):
    random = np.random.default_rng(0)
    a, b = random.normal(size=rows), random.normal(size=rows)
    return pd.DataFrame({"a": a, "twin": 2 * a + random.normal(size=rows) * 0.01, "b": b,
                         "group": random.choice(list("xyz"), rows), "noise": random.normal(size=rows)}), random


class TestFeatureInsights(unittest.TestCase):
    def test_regression(self):
        frame, _ = table()
        frame["y"] = 3 * frame["a"] + frame["a"] * frame["b"]
        before = frame.copy()
        found = summarize_features(frame, "y", "regression")
        pd.testing.assert_frame_equal(frame, before)
        self.assertIn(found["relationships"][0]["feature"], {"a", "twin"})
        self.assertEqual([set(p["features"]) for p in found["repeated_information"]], [{"a", "twin"}])
        pairs = [set(p["features"]) for p in found["interactions"]]
        self.assertIn({"a", "b"}, pairs)
        self.assertNotIn({"a", "twin"}, pairs)
        shown = io.StringIO()
        with contextlib.redirect_stdout(shown):
            _print_feature_insights(found, "y", True)
        self.assertIn("a dan twin: 1.00", shown.getvalue())
        self.assertNotIn("noise", shown.getvalue())

    def test_classification_interaction_has_an_effect_size(self):
        frame, random = table(800)
        chance = 1 / (1 + np.exp(-2 * frame["a"] * frame["b"]))
        frame["y"] = np.where(random.random(800) < chance, "ya", "tidak")
        found = summarize_features(frame.drop(columns="twin"), "y", "classification")
        self.assertEqual(set(found["interactions"][0]["features"]), {"a", "b"})
        self.assertGreater(found["interactions"][0]["effect_size"], 0.05)

    def test_missing_values_do_not_stop_the_interactions(self):
        rng = np.random.default_rng(0)
        frame = pd.DataFrame({"a": rng.normal(size=400), "group": rng.choice(["x", "y"], 400)})
        frame["y"] = frame["a"] * np.where(frame["group"] == "x", 2, -2) + rng.normal(0, 0.3, 400)
        frame.loc[::9, "a"] = np.nan
        frame.loc[::11, "group"] = None
        found = summarize_features(frame, "y", "regression")
        self.assertEqual(found["notes"], [])
        self.assertEqual(set(found["interactions"][0]["features"]), {"a", "group"})

    def test_without_target_and_with_numbered_columns(self):
        frame, _ = table()
        frame.columns = range(frame.shape[1])
        found = summarize_features(frame)
        self.assertEqual(found["repeated_information"][0]["features"], ["0", "1"])
        self.assertEqual((found["relationships"], found["interactions"]), ([], []))

    def test_large_table_is_sampled_and_says_so(self):
        frame, _ = table(300)
        old, insights.MAX_ROWS = insights.MAX_ROWS, 100
        try:
            found = summarize_features(frame)
        finally:
            insights.MAX_ROWS = old
        self.assertEqual(found["rows_used"], 100)
        self.assertIn("100 dari 300", found["notes"][0])

    def test_a_tiny_or_odd_table_does_not_stop_the_eda(self):
        for frame in (pd.DataFrame({"x": [1, 2], "y": [0, 1]}), pd.DataFrame({"x": [None, None], "y": [1, 1]}),
                      pd.DataFrame({"y": [1.5, 2.5, 3.5]})):
            self.assertIsInstance(summarize_features(frame, "y", "classification")["notes"], list)
