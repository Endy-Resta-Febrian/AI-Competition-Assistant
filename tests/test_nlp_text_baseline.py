import json
import random
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.nlp.text_baseline import (
    DEFAULT_METRICS,
    DISCLAIMER,
    SUPPORTED_METRICS,
    TextBaselineClassifier,
    TextBaselineConfig,
    TextBaselineResult,
    combine_text_columns,
    evaluate_text_predictions,
    run_text_baseline,
    run_text_baselines,
    save_text_baseline_artifacts,
)
from src.nlp.text_loader import TextDataset
from src.nlp.text_preprocessor import prepare_text_dataset


VOCAB = {
    "pos": ["bagus", "mantap", "puas", "cepat"],
    "neg": ["buruk", "rusak", "kecewa", "lambat"],
    "net": ["biasa", "standar", "cukup", "lumayan"],
}


def synthetic_frame(rows_per_class=20, seed=0, classes=("pos", "neg", "net")):
    """Small synthetic data; each class has its own keywords."""
    rng = random.Random(seed)
    rows = []
    for label in classes:
        words = VOCAB[label]
        for number in range(rows_per_class):
            rows.append(
                {
                    "id": f"{label}-{number}",
                    "title": f"ulasan {rng.choice(words)}",
                    "text": f"produk ini {rng.choice(words)} sekali kode{number}",
                    "label": label,
                }
            )
    return pd.DataFrame(rows)


def split_frame(frame, valid_every=4):
    valid_mask = np.arange(len(frame)) % valid_every == 0
    return frame.loc[~valid_mask].copy(), frame.loc[valid_mask].copy()


def make_dataset(frame, text_columns=("text",), target="label"):
    return TextDataset(
        dataframe=frame,
        text_columns=list(text_columns),
        target_column=target,
        schema_profile={},
        source_path="in-memory",
    )


class TestConfig(unittest.TestCase):

    def test_defaults(self):
        config = TextBaselineConfig()
        self.assertEqual(config.model, "logistic_regression")
        self.assertFalse(config.use_char_ngrams)
        data = config.to_dict()
        self.assertEqual(data["word_ngram_range"], [1, 2])
        self.assertEqual(data["seed"], 42)
        json.dumps(data)

    def test_invalid_values(self):
        bad = [
            {"model": "random_forest"},
            {"word_ngram_range": (2, 1)},
            {"word_ngram_range": [1, 2]},
            {"char_ngram_range": (0, 3)},
            {"min_df": 0},
            {"max_df": 1.5},
            {"max_features": 0},
            {"C": 0},
            {"C": float("nan")},
            {"class_weight": "auto"},
            {"max_iter": 0},
            {"seed": -1},
            {"seed": True},
        ]
        for kwargs in bad:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    TextBaselineConfig(**kwargs)
        with self.assertRaises(TypeError):
            TextBaselineConfig(use_char_ngrams="yes")


class TestCombineTextColumns(unittest.TestCase):

    def test_joins_and_handles_missing(self):
        frame = pd.DataFrame(
            {"a": ["halo", None, np.nan, "x"], "b": ["dunia", "saja", None, 5]}
        )
        self.assertEqual(
            combine_text_columns(frame, ["a", "b"]),
            ["halo dunia", "saja", "", "x"],
        )

    def test_missing_column(self):
        with self.assertRaises(ValueError):
            combine_text_columns(pd.DataFrame({"a": ["x"]}), ["b"])


class TestClassifier(unittest.TestCase):

    def setUp(self):
        self.train, self.valid = split_frame(synthetic_frame())

    def test_fit_predict_both_models(self):
        for model in ("logistic_regression", "linear_svc"):
            with self.subTest(model=model):
                classifier = TextBaselineClassifier(
                    ["text"], TextBaselineConfig(model=model)
                )
                classifier.fit(self.train, "label")
                predictions = classifier.predict(self.valid)
                self.assertEqual(len(predictions), len(self.valid))
                self.assertEqual(sorted(classifier.classes_), ["neg", "net", "pos"])
                accuracy = np.mean(predictions == self.valid["label"].to_numpy())
                self.assertGreaterEqual(accuracy, 0.75)

    def test_vocabulary_learned_from_train_only(self):
        valid = self.valid.copy()
        valid["text"] = valid["text"] + " kataunikvalid"
        classifier = TextBaselineClassifier(["text"]).fit(self.train, "label")
        classifier.predict(valid)
        vocabulary = classifier.pipeline_.named_steps["features"].transformer_list[0][1].vocabulary_
        self.assertNotIn("kataunikvalid", vocabulary)
        self.assertEqual(classifier.fit_rows_, len(self.train))
        self.assertEqual(classifier.get_state()["fit_split"], "train")

    def test_predict_ignores_label_column(self):
        classifier = TextBaselineClassifier(["text"]).fit(self.train, "label")
        with_labels = self.valid.copy()
        shuffled = with_labels.copy()
        shuffled["label"] = "salah"
        without = with_labels.drop(columns=["label"])
        first = classifier.predict(with_labels)
        np.testing.assert_array_equal(first, classifier.predict(shuffled))
        np.testing.assert_array_equal(first, classifier.predict(without))

    def test_char_ngrams_add_features(self):
        word = TextBaselineClassifier(["text"]).fit(self.train, "label")
        both = TextBaselineClassifier(
            ["text"], TextBaselineConfig(use_char_ngrams=True)
        ).fit(self.train, "label")
        self.assertNotIn("char", word.feature_counts())
        counts = both.feature_counts()
        self.assertGreater(counts["char"], 0)
        self.assertEqual(counts["total"], counts["word"] + counts["char"])

    def test_multiple_text_columns(self):
        classifier = TextBaselineClassifier(["title", "text"]).fit(self.train, "label")
        self.assertEqual(len(classifier.predict(self.valid)), len(self.valid))

    def test_deterministic_with_seed(self):
        for model in ("logistic_regression", "linear_svc"):
            config = TextBaselineConfig(model=model, seed=7, use_char_ngrams=True)
            first = TextBaselineClassifier(["text"], config).fit(self.train, "label")
            second = TextBaselineClassifier(["text"], config).fit(self.train, "label")
            np.testing.assert_allclose(
                first.decision_scores(self.valid), second.decision_scores(self.valid)
            )

    def test_does_not_modify_input(self):
        before = self.train.copy(deep=True)
        TextBaselineClassifier(["text"]).fit(self.train, "label")
        pd.testing.assert_frame_equal(before, self.train)

    def test_fit_errors(self):
        classifier = TextBaselineClassifier(["text"])
        with self.assertRaises(ValueError):
            classifier.fit(self.train, "missing")
        with self.assertRaises(ValueError):
            classifier.fit(self.train[self.train["label"] == "pos"], "label")
        with_nan = self.train.copy()
        with_nan.loc[with_nan.index[0], "label"] = None
        with self.assertRaises(ValueError):
            classifier.fit(with_nan, "label")
        empty_texts = self.train.copy()
        empty_texts["text"] = ""
        with self.assertRaises(ValueError):
            classifier.fit(empty_texts, "label")
        with self.assertRaises(ValueError):
            TextBaselineClassifier(["label"]).fit(self.train, "label")
        with self.assertRaises(RuntimeError):
            TextBaselineClassifier(["text"]).predict(self.valid)
        with self.assertRaises(TypeError):
            TextBaselineClassifier(["text"], config={"model": "linear_svc"})

    def test_top_features(self):
        multi = TextBaselineClassifier(["text"]).fit(self.train, "label")
        top = multi.top_features(per_class=2)
        self.assertEqual(set(top), {"pos", "neg", "net"})
        self.assertTrue(all(len(items) == 2 for items in top.values()))
        binary_train = self.train[self.train["label"] != "net"]
        binary = TextBaselineClassifier(["text"]).fit(binary_train, "label")
        self.assertEqual(set(binary.top_features(per_class=3)), {"pos", "neg"})


class TestEvaluation(unittest.TestCase):

    def test_metrics_match_manual_values(self):
        y_true = ["a", "a", "b", "b", "c", "c"]
        y_pred = ["a", "b", "b", "b", "c", "a"]
        result = evaluate_text_predictions(y_true, y_pred, metrics=SUPPORTED_METRICS)
        metrics = result["metrics"]
        self.assertAlmostEqual(metrics["accuracy"], 4 / 6)
        f1_a = 2 * 0.5 * 0.5 / (0.5 + 0.5)
        f1_b = 2 * (2 / 3) * 1.0 / ((2 / 3) + 1.0)
        f1_c = 2 * 1.0 * 0.5 / (1.0 + 0.5)
        self.assertAlmostEqual(metrics["macro_f1"], (f1_a + f1_b + f1_c) / 3)
        self.assertAlmostEqual(metrics["weighted_f1"], (f1_a + f1_b + f1_c) / 3)
        self.assertEqual(result["per_class"]["b"]["support"], 2)
        self.assertAlmostEqual(result["per_class"]["c"]["recall"], 0.5)
        matrix = result["confusion_matrix"]
        self.assertEqual(matrix["labels"], ["a", "b", "c"])
        self.assertEqual(matrix["matrix"], [[1, 1, 0], [0, 2, 0], [1, 0, 1]])
        json.dumps(result)

    def test_selected_metrics_only(self):
        result = evaluate_text_predictions([1, 0, 1], [1, 1, 1], metrics="accuracy")
        self.assertEqual(list(result["metrics"]), ["accuracy"])
        self.assertEqual(result["confusion_matrix"]["labels"], [0, 1])

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            evaluate_text_predictions(["a"], ["a"], metrics=["roc_auc"])
        with self.assertRaises(ValueError):
            evaluate_text_predictions(["a"], ["a", "b"])
        with self.assertRaises(ValueError):
            evaluate_text_predictions([], [])
        with self.assertRaises(ValueError):
            evaluate_text_predictions(["a", None], ["a", "a"])
        with self.assertRaises(ValueError):
            evaluate_text_predictions(["a"], ["a"], metrics=[])


class TestRunBaseline(unittest.TestCase):

    def setUp(self):
        self.frame = synthetic_frame(rows_per_class=24)
        self.test = pd.DataFrame(
            {
                "id": ["t1", "t2", "t3", "t4"],
                "title": ["a", "b", "c", "d"],
                "text": ["sangat bagus mantap", "rusak dan kecewa", None, "biasa saja"],
                "label": ["neg", "pos", "pos", "neg"],
            }
        )

    def test_with_prepared_data(self):
        dataset = make_dataset(self.frame)
        prepared = prepare_text_dataset(dataset, test_dataset=self.test, seed=11)
        result = run_text_baseline(
            prepared,
            TextBaselineConfig(use_char_ngrams=True, seed=3),
            metrics=["macro_f1", "accuracy"],
            id_column="id",
        )
        self.assertIsInstance(result, TextBaselineResult)
        report = result.report
        self.assertEqual(report["phase"], "6.5")
        self.assertEqual(report["seed"], 3)
        self.assertEqual(report["config"]["seed"], 3)
        self.assertEqual(report["preprocessing"]["seed"], 11)
        self.assertEqual(report["primary_metric"]["name"], "macro_f1")
        self.assertEqual(set(report["validation"]["metrics"]), {"macro_f1", "accuracy"})
        self.assertEqual(report["rows"]["train"], len(prepared.train))
        self.assertEqual(report["rows"]["valid"], len(prepared.valid))
        self.assertEqual(report["model_state"]["fit_rows"], len(prepared.train))
        self.assertFalse(report["leakage_guards"]["test_labels_used"])
        self.assertFalse(report["test"]["labels_used"])
        self.assertEqual(report["test"]["empty_text_rows"], 1)
        self.assertEqual(report["disclaimer"], DISCLAIMER)
        self.assertEqual(len(result.test_predictions), len(self.test))
        self.assertEqual(list(result.test_predictions.columns), ["id", "prediction"])
        self.assertNotIn("label", result.test_predictions.columns)
        self.assertIn("correct", result.valid_predictions.columns)
        self.assertEqual(
            result.test_predictions.loc[0, "prediction"], "pos"
        )
        json.dumps(report)

    def test_test_labels_do_not_change_predictions(self):
        train, valid = split_frame(self.frame)
        flipped = self.test.copy()
        flipped["label"] = "net"
        first = run_text_baseline(
            train=train, valid=valid, test=self.test,
            text_columns=["text"], target_column="label",
        )
        second = run_text_baseline(
            train=train, valid=valid, test=flipped,
            text_columns=["text"], target_column="label",
        )
        pd.testing.assert_frame_equal(first.test_predictions, second.test_predictions)
        self.assertEqual(first.report["test"]["dropped_columns"], ["label"])
        self.assertTrue(any("dropped" in item for item in first.report["warnings"]))
        self.assertEqual(list(self.test["label"]), ["neg", "pos", "pos", "neg"])

    def test_reproducible_report(self):
        train, valid = split_frame(self.frame)
        kwargs = dict(train=train, valid=valid, text_columns=["text"], target_column="label")
        first = run_text_baseline(config=TextBaselineConfig(model="linear_svc"), **kwargs)
        second = run_text_baseline(config=TextBaselineConfig(model="linear_svc"), **kwargs)
        self.assertEqual(first.report["validation"], second.report["validation"])
        pd.testing.assert_frame_equal(first.valid_predictions, second.valid_predictions)

    def test_unseen_valid_label_warning(self):
        train, valid = split_frame(self.frame)
        valid = valid.copy()
        valid.loc[valid.index[0], "label"] = "baru"
        result = run_text_baseline(
            train=train, valid=valid, text_columns=["text"], target_column="label"
        )
        self.assertTrue(any("not present in train" in item for item in result.report["warnings"]))
        self.assertIn("baru", result.report["validation"]["confusion_matrix"]["labels"])
        self.assertEqual(result.report["validation"]["per_class"]["baru"]["recall"], 0.0)

    def test_small_class_warning_and_integer_labels(self):
        frame = synthetic_frame(rows_per_class=6, classes=("pos", "neg"))
        frame["label"] = (frame["label"] == "pos").astype(int)
        train, valid = split_frame(frame, valid_every=3)
        result = run_text_baseline(
            train=train, valid=valid, text_columns=["text"], target_column="label"
        )
        self.assertEqual(result.report["classes"], [0, 1])
        self.assertTrue(any("fewer than" in item for item in result.report["warnings"]))
        json.dumps(result.report)

    def test_input_errors(self):
        train, valid = split_frame(self.frame)
        dataset = make_dataset(self.frame)
        prepared = prepare_text_dataset(dataset)
        with self.assertRaises(ValueError):
            run_text_baseline(prepared, train=train)
        with self.assertRaises(TypeError):
            run_text_baseline(prepared={"train": train})
        with self.assertRaises(ValueError):
            run_text_baseline(train=train, text_columns=["text"], target_column="label")
        with self.assertRaises(ValueError):
            run_text_baseline(train=train, valid=valid, text_columns=["text"])
        with self.assertRaises(ValueError):
            run_text_baseline(
                train=train, valid=valid, text_columns=["text"],
                target_column="label", metrics=["auc"],
            )
        with self.assertRaises(ValueError):
            run_text_baseline(
                train=train, valid=valid, text_columns=["text"],
                target_column="label", id_column="nope",
            )
        valid_nan = valid.copy()
        valid_nan.loc[valid_nan.index[0], "label"] = None
        with self.assertRaises(ValueError):
            run_text_baseline(
                train=train, valid=valid_nan, text_columns=["text"], target_column="label"
            )

    def test_compare_baselines(self):
        dataset = make_dataset(self.frame)
        prepared = prepare_text_dataset(dataset)
        results, comparison = run_text_baselines(
            prepared, metrics=["weighted_f1", "accuracy"]
        )
        self.assertEqual(len(results), 2)
        self.assertEqual(comparison["primary_metric"], "weighted_f1")
        self.assertEqual(comparison["selection_split"], "valid")
        models = {item["model"] for item in comparison["ranking"]}
        self.assertEqual(models, {"logistic_regression", "linear_svc"})
        scores = [item["metrics"]["weighted_f1"] for item in comparison["ranking"]]
        self.assertEqual(scores, sorted(scores, reverse=True))
        with self.assertRaises(ValueError):
            run_text_baselines(prepared, metrics=["accuracy"], primary_metric="macro_f1")
        json.dumps(comparison)

    def test_save_artifacts(self):
        dataset = make_dataset(self.frame)
        prepared = prepare_text_dataset(dataset, test_dataset=self.test)
        result = run_text_baseline(prepared, id_column="id")
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "baseline"
            paths = save_text_baseline_artifacts(result, output)
            self.assertEqual(
                set(paths), {"report", "valid_predictions", "test_predictions"}
            )
            loaded = json.loads(Path(paths["report"]).read_text(encoding="utf-8"))
            self.assertEqual(loaded["seed"], 42)
            self.assertIn("confusion_matrix", loaded["validation"])
            test_csv = pd.read_csv(paths["test_predictions"])
            self.assertEqual(len(test_csv), len(self.test))
            with self.assertRaises(FileExistsError):
                save_text_baseline_artifacts(result, output)
        with self.assertRaises(TypeError):
            save_text_baseline_artifacts({}, "unused")

    def test_default_metrics_constant(self):
        self.assertEqual(DEFAULT_METRICS, ("accuracy", "macro_f1", "weighted_f1"))


if __name__ == "__main__":
    unittest.main()
