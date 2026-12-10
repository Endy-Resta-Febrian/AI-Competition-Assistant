"""Phase 7.4 - unit tests for the audio baseline (synthetic feature tables)."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.audio.audio_baseline import (
    DEFAULT_MODELS,
    SUPPORTED_METRICS,
    AudioBaselineClassifier,
    AudioBaselineConfig,
    aggregate_segment_scores,
    evaluate_audio_predictions,
    lightgbm_available,
    load_feature_table,
    run_audio_baseline,
    run_audio_baselines,
    save_audio_baseline_artifacts,
)


FEATURES = ["centroid", "mfcc_0", "noise"]


def make_table(seed=0, per_class=(12, 5, 4), segments=2, classes=("low", "mid", "high")):
    """Three well separated classes, ``segments`` rows per file."""
    rng = np.random.default_rng(seed)
    centers = {"low": 0.0, "mid": 4.0, "high": 8.0}
    rows = []
    for split, count in zip(("train", "valid", "test"), per_class):
        for label in classes:
            for index in range(count):
                for segment in range(segments):
                    rows.append({
                        "row": f"{split}_{label}_{index}",
                        "segment": str(segment),
                        "split": split,
                        "label": "" if split == "test" else label,
                        "relative_path": f"{split}/{label}/{index}.wav",
                        "centroid": centers[label] + rng.normal(0, 0.5),
                        "mfcc_0": -centers[label] * 2 + rng.normal(0, 1.0),
                        "noise": rng.normal(0, 1.0),
                    })
    return pd.DataFrame(rows)


class ConfigTest(unittest.TestCase):
    def test_defaults_and_dict(self):
        config = AudioBaselineConfig()
        data = config.to_dict()
        self.assertEqual(data["model"], "logistic_regression")
        self.assertEqual(data["seed"], 42)
        self.assertTrue(data["scale_features"])
        self.assertEqual(AudioBaselineConfig.from_dict(data), config)
        json.dumps(data)

    def test_invalid_values(self):
        bad = [
            {"model": "xgboost"},
            {"seed": -1},
            {"seed": True},
            {"class_weight": "auto"},
            {"C": 0},
            {"C": float("nan")},
            {"max_iter": 0},
            {"n_estimators": 0},
            {"max_depth": 0},
            {"num_leaves": 1},
            {"learning_rate": -0.1},
        ]
        for kwargs in bad:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    AudioBaselineConfig(**kwargs)
        with self.assertRaises(TypeError):
            AudioBaselineConfig(scale_features="yes")


class ClassifierTest(unittest.TestCase):
    def setUp(self):
        table = make_table()
        self.train = table[table["split"] == "train"]
        self.valid = table[table["split"] == "valid"]

    def test_fit_predict_and_state(self):
        for model in ("majority", "logistic_regression", "linear_svc", "random_forest"):
            with self.subTest(model=model):
                classifier = AudioBaselineClassifier(
                    FEATURES, AudioBaselineConfig(model=model, n_estimators=30))
                classifier.fit(self.train)
                self.assertEqual(classifier.classes_, ["high", "low", "mid"])
                scores = classifier.scores(self.valid)
                self.assertEqual(scores.shape, (len(self.valid), 3))
                predictions = classifier.predict(self.valid)
                self.assertEqual(len(predictions), len(self.valid))
                state = classifier.get_state()
                self.assertEqual(state["fit_split"], "train")
                self.assertEqual(state["fit_rows"], len(self.train))
                json.dumps(state)
                if model == "linear_svc":
                    self.assertEqual(state["score_type"], "decision_function")
                else:
                    self.assertEqual(state["score_type"], "probability")
                    np.testing.assert_allclose(scores.sum(axis=1), 1.0, atol=1e-9)

    def test_scaler_fitted_on_train_only(self):
        classifier = AudioBaselineClassifier(FEATURES).fit(self.train)
        scaler = classifier.pipeline_.named_steps["scaler"]
        np.testing.assert_allclose(scaler.mean_, self.train[FEATURES].to_numpy().mean(axis=0))
        everything = pd.concat([self.train, self.valid])[FEATURES].to_numpy().mean(axis=0)
        self.assertFalse(np.allclose(scaler.mean_, everything))

    def test_prediction_ignores_label_column(self):
        classifier = AudioBaselineClassifier(FEATURES).fit(self.train)
        changed = self.valid.copy()
        changed["label"] = "high"
        np.testing.assert_array_equal(classifier.scores(self.valid), classifier.scores(changed))
        without = self.valid.drop(columns=["label"])
        np.testing.assert_array_equal(classifier.predict(self.valid), classifier.predict(without))

    def test_fit_errors(self):
        classifier = AudioBaselineClassifier(FEATURES)
        with self.assertRaises(RuntimeError):
            classifier.predict(self.valid)
        with self.assertRaises(ValueError):
            classifier.fit(self.train.iloc[0:0])
        with self.assertRaises(ValueError):
            classifier.fit(self.train[self.train["label"] == "low"])
        missing = self.train.copy()
        missing.loc[missing.index[0], "label"] = ""
        with self.assertRaises(ValueError):
            classifier.fit(missing)
        broken = self.train.copy()
        broken.loc[broken.index[0], "centroid"] = np.nan
        with self.assertRaises(ValueError):
            classifier.fit(broken)
        with self.assertRaises(ValueError):
            AudioBaselineClassifier(["not_there"]).fit(self.train)
        with self.assertRaises(ValueError):
            AudioBaselineClassifier(FEATURES + ["label"]).fit(self.train)
        with self.assertRaises(TypeError):
            AudioBaselineClassifier(FEATURES, config={"model": "majority"})

    @unittest.skipUnless(lightgbm_available(), "lightgbm not installed")
    def test_lightgbm_deterministic(self):
        config = AudioBaselineConfig(model="lightgbm", n_estimators=40, seed=7)
        first = AudioBaselineClassifier(FEATURES, config).fit(self.train).scores(self.valid)
        second = AudioBaselineClassifier(FEATURES, config).fit(self.train).scores(self.valid)
        np.testing.assert_array_equal(first, second)
        self.assertEqual(first.shape, (len(self.valid), 3))


class AggregationAndMetricsTest(unittest.TestCase):
    def test_aggregate_segment_scores(self):
        keys = ["a", "b", "a", "b", "c"]
        scores = np.array([[0.9, 0.1], [0.2, 0.8], [0.3, 0.7], [0.4, 0.6], [0.5, 0.5]])
        order, means, counts = aggregate_segment_scores(keys, scores, ["x", "y"])
        self.assertEqual(order, ["a", "b", "c"])
        np.testing.assert_allclose(means, [[0.6, 0.4], [0.3, 0.7], [0.5, 0.5]])
        self.assertEqual(counts.tolist(), [2, 2, 1])
        with self.assertRaises(ValueError):
            aggregate_segment_scores(keys, scores, ["x"])

    def test_evaluate_metrics_report_and_matrix(self):
        y_true = ["a", "a", "b", "b", "c"]
        y_pred = ["a", "b", "b", "b", "a"]
        result = evaluate_audio_predictions(y_true, y_pred, metrics=SUPPORTED_METRICS,
                                            labels=["a", "b", "c"])
        self.assertAlmostEqual(result["metrics"]["accuracy"], 0.6)
        self.assertEqual(set(result["metrics"]), set(SUPPORTED_METRICS))
        self.assertEqual(result["per_class"]["c"]["support"], 1)
        self.assertEqual(result["per_class"]["c"]["recall"], 0.0)
        self.assertEqual(result["confusion_matrix"]["matrix"],
                         [[1, 1, 0], [0, 2, 0], [1, 0, 0]])
        only = evaluate_audio_predictions(y_true, y_pred, metrics="macro_f1")
        self.assertEqual(list(only["metrics"]), ["macro_f1"])

    def test_evaluate_errors(self):
        with self.assertRaises(ValueError):
            evaluate_audio_predictions(["a"], ["a"], metrics=["auc"])
        with self.assertRaises(ValueError):
            evaluate_audio_predictions(["a"], ["a", "b"])
        with self.assertRaises(ValueError):
            evaluate_audio_predictions([], [])
        with self.assertRaises(ValueError):
            evaluate_audio_predictions(["a", ""], ["a", "a"])


class RunBaselineTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.table = make_table()

    def test_file_level_run(self):
        result = run_audio_baseline(self.table, FEATURES,
                                    metrics=("macro_f1", "accuracy", "balanced_accuracy"))
        report = result.report
        self.assertEqual(report["phase"], "7.4")
        self.assertEqual(report["evaluation_level"], "file")
        self.assertEqual(report["seed"], 42)
        self.assertEqual(report["primary_metric"]["name"], "macro_f1")
        self.assertEqual(report["rows"]["valid"], 15)
        self.assertEqual(report["segments"]["valid"], 30)
        self.assertEqual(len(result.valid_predictions), 15)
        self.assertTrue((result.valid_predictions["segments"] == 2).all())
        self.assertGreaterEqual(report["validation"]["metrics"]["accuracy"], 0.9)
        self.assertEqual(report["leakage_guards"]["fit_on"], "train")
        self.assertEqual(report["leakage_guards"]["scaler_fit_on"], "train")
        self.assertFalse(report["test"]["labels_used"])
        self.assertEqual(report["test"]["rows"], 12)
        self.assertNotIn("label", result.test_predictions.columns)
        self.assertIn("relative_path", result.test_predictions.columns)
        self.assertIn("disclaimer", report)
        json.dumps(report)

    def test_segment_level_run(self):
        result = run_audio_baseline(self.table, FEATURES, level="segment")
        self.assertEqual(len(result.valid_predictions), 30)
        self.assertIsNone(result.report["score_aggregation"])
        with self.assertRaises(ValueError):
            run_audio_baseline(self.table, FEATURES, level="clip")

    def test_test_labels_never_used(self):
        leaked = self.table.copy()
        is_test = leaked["split"] == "test"
        leaked.loc[is_test, "label"] = "low"
        leaked.loc[is_test, "centroid"] = leaked.loc[is_test, "centroid"]
        clean = run_audio_baseline(self.table, FEATURES)
        dirty = run_audio_baseline(leaked, FEATURES)
        pd.testing.assert_frame_equal(clean.test_predictions, dirty.test_predictions)
        self.assertEqual(dirty.report["test"]["labels_blanked"], 24)
        self.assertTrue(any("blanked" in item for item in dirty.report["warnings"]))

    def test_valid_and_test_features_do_not_change_the_model(self):
        shifted = self.table.copy()
        mask = shifted["split"] != "train"
        shifted.loc[mask, FEATURES] = shifted.loc[mask, FEATURES] * 100.0
        base = run_audio_baseline(self.table, FEATURES)
        other = run_audio_baseline(shifted, FEATURES)
        scaler_a = base.classifier.pipeline_.named_steps["scaler"]
        scaler_b = other.classifier.pipeline_.named_steps["scaler"]
        np.testing.assert_array_equal(scaler_a.mean_, scaler_b.mean_)
        np.testing.assert_array_equal(
            base.classifier.pipeline_.named_steps["model"].coef_,
            other.classifier.pipeline_.named_steps["model"].coef_)

    def test_warnings_and_errors(self):
        table = self.table.copy()
        table.loc[(table["split"] == "train") & (table["label"] == "mid"), "split"] = "drop"
        table = table[table["split"] != "drop"]
        result = run_audio_baseline(table, FEATURES)
        self.assertTrue(any("not present in train" in w for w in result.report["warnings"]))
        no_valid = self.table[self.table["split"] != "valid"]
        with self.assertRaises(ValueError):
            run_audio_baseline(no_valid, FEATURES)
        no_train = self.table[self.table["split"] != "train"]
        with self.assertRaises(ValueError):
            run_audio_baseline(no_train, FEATURES)
        with self.assertRaises(ValueError):
            run_audio_baseline(self.table, FEATURES, metrics=["auc"])
        conflict = self.table.copy()
        first_valid = conflict.index[conflict["split"] == "valid"][0]
        conflict.loc[first_valid, "label"] = "zzz"
        with self.assertRaises(ValueError):
            run_audio_baseline(conflict, FEATURES)

    def test_small_class_warning(self):
        table = make_table(per_class=(2, 2, 1))
        result = run_audio_baseline(table, FEATURES)
        self.assertTrue(any("fewer than" in w for w in result.report["warnings"]))


class CompareModelsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.table = make_table(seed=3)
        cls.results, cls.comparison = run_audio_baselines(
            cls.table, FEATURES, metrics=("macro_f1", "accuracy"), seed=11)

    def test_ranking_reference_and_recommendation(self):
        comparison = self.comparison
        models = [entry["model"] for entry in comparison["ranking"]]
        expected = {"majority", "logistic_regression", "linear_svc", "random_forest"}
        if lightgbm_available():
            expected.add("lightgbm")
            self.assertEqual(comparison["skipped_models"], [])
        self.assertEqual(set(models), expected)
        self.assertEqual(comparison["primary_metric"], "macro_f1")
        values = [entry["metrics"]["macro_f1"] for entry in comparison["ranking"]]
        self.assertEqual(values, sorted(values, reverse=True))
        self.assertEqual(comparison["ranking"][-1]["model"], "majority")
        recommendation = comparison["recommendation"]
        self.assertTrue(recommendation["beats_reference"])
        self.assertNotEqual(recommendation["model"], "majority")
        self.assertTrue(all(r.report["seed"] == 11 for r in self.results))
        json.dumps(comparison)

    def test_no_recommendation_when_features_carry_no_signal(self):
        table = make_table(seed=5)
        table[FEATURES] = 1.0
        _, comparison = run_audio_baselines(
            table, FEATURES, models=("logistic_regression",), metrics=("accuracy",))
        recommendation = comparison["recommendation"]
        self.assertFalse(recommendation["beats_reference"])
        self.assertIn("No model beats", recommendation["reason"])
        self.assertAlmostEqual(recommendation["reference_value"], 1 / 3)

    def test_model_selection_options(self):
        _, comparison = run_audio_baselines(self.table, FEATURES, models="random_forest",
                                            include_reference=False)
        self.assertEqual([e["model"] for e in comparison["ranking"]], ["random_forest"])
        with self.assertRaises(ValueError):
            run_audio_baselines(self.table, FEATURES, models=("svm_rbf",))
        with self.assertRaises(ValueError):
            run_audio_baselines(self.table, FEATURES, metrics=("accuracy",),
                                primary_metric="macro_f1")
        self.assertIn("lightgbm", DEFAULT_MODELS)

    def test_deterministic_with_seed(self):
        again, comparison = run_audio_baselines(
            self.table, FEATURES, metrics=("macro_f1", "accuracy"), seed=11)
        self.assertEqual(comparison["ranking"], self.comparison["ranking"])
        for first, second in zip(self.results, again):
            pd.testing.assert_frame_equal(first.test_predictions, second.test_predictions)

    def test_save_artifacts_never_overwrites(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "baseline"
            paths = save_audio_baseline_artifacts(self.results, self.comparison, output)
            saved = json.loads((output / "comparison.json").read_text(encoding="utf-8"))
            self.assertEqual(saved["primary_metric"], "macro_f1")
            report = json.loads((output / "logistic_regression" / "baseline_report.json")
                                .read_text(encoding="utf-8"))
            self.assertEqual(report["model"], "logistic_regression")
            test_csv = pd.read_csv(output / "logistic_regression" / "test_predictions.csv")
            self.assertNotIn("label", test_csv.columns)
            self.assertIn("comparison", paths)
            with self.assertRaises(FileExistsError):
                save_audio_baseline_artifacts(self.results, self.comparison, output)


class LoadFeatureTableTest(unittest.TestCase):
    def test_load_and_errors(self):
        table = make_table(per_class=(3, 2, 1), segments=1)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            table.to_csv(folder / "features.csv", index=False)
            (folder / "feature_names.json").write_text(json.dumps(FEATURES), encoding="utf-8")
            loaded, names, state = load_feature_table(folder)
            self.assertEqual(names, FEATURES)
            self.assertEqual(state, {})
            self.assertTrue(all(isinstance(v, str) for v in loaded["label"]))
            self.assertTrue((loaded.loc[loaded["split"] == "test", "label"] == "").all())
            self.assertEqual(loaded["centroid"].dtype, np.float64)
            (folder / "feature_names.json").write_text(json.dumps(["x"]), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_feature_table(folder)
            with self.assertRaises(FileNotFoundError):
                load_feature_table(folder / "missing")


if __name__ == "__main__":
    unittest.main()
