import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.nlp.text_evaluation import (
    SUPPORTED_EVALUATION_METRICS,
    TextSubmissionConfig,
    build_text_submission,
    evaluate_text_metrics,
    majority_class_reference,
    recommend_text_model,
    resolve_metric_name,
    resolve_metric_names,
    save_text_submission,
    validate_text_submission,
)


class MetricResolutionTests(unittest.TestCase):
    def test_aliases_map_to_supported_names(self):
        self.assertEqual(resolve_metric_name("F1-Macro"), "macro_f1")
        self.assertEqual(resolve_metric_name("qwk"), "quadratic_weighted_kappa")
        self.assertEqual(resolve_metric_name("accuracy"), "accuracy")
        self.assertEqual(resolve_metric_name("Matthews_CorrCoef"), "mcc")

    def test_unknown_metric_is_rejected(self):
        with self.assertRaises(ValueError):
            resolve_metric_name("roc_auc")
        with self.assertRaises(ValueError):
            resolve_metric_name("")

    def test_names_are_deduplicated_in_order(self):
        self.assertEqual(
            resolve_metric_names(["f1_macro", "macro_f1", "acc"]),
            ["macro_f1", "accuracy"],
        )
        self.assertEqual(resolve_metric_names("mcc"), ["mcc"])


class EvaluateMetricsTests(unittest.TestCase):
    def test_perfect_predictions(self):
        y = ["a", "b", "a", "b"]
        result = evaluate_text_metrics(y, y, ["macro_f1", "mcc", "cohen_kappa"])
        self.assertEqual(list(result["metrics"]), ["macro_f1", "mcc", "cohen_kappa"])
        for value in result["metrics"].values():
            self.assertAlmostEqual(value, 1.0)
        self.assertEqual(result["metric_direction"], "maximize")
        self.assertIn("confusion_matrix", result)

    def test_extra_metric_only_still_returns_report(self):
        result = evaluate_text_metrics(["a", "b", "b"], ["a", "a", "b"], ["mcc"])
        self.assertEqual(list(result["metrics"]), ["mcc"])
        self.assertIn("per_class", result)

    def test_constant_prediction_mcc_is_zero_not_nan(self):
        result = evaluate_text_metrics(["a", "b", "a"], ["a", "a", "a"], ["mcc"])
        self.assertEqual(result["metrics"]["mcc"], 0.0)

    def test_quadratic_weighted_kappa_numeric_labels(self):
        result = evaluate_text_metrics([1, 2, 3, 4], [1, 2, 3, 4], ["qwk"])
        self.assertAlmostEqual(result["metrics"]["quadratic_weighted_kappa"], 1.0)
        near = evaluate_text_metrics([1, 2, 3, 4], [1, 2, 4, 3], ["qwk"])
        far = evaluate_text_metrics([1, 2, 3, 4], [4, 3, 2, 1], ["qwk"])
        self.assertGreater(
            near["metrics"]["quadratic_weighted_kappa"],
            far["metrics"]["quadratic_weighted_kappa"],
        )

    def test_quadratic_weighted_kappa_rejects_text_labels(self):
        with self.assertRaises(ValueError):
            evaluate_text_metrics(["a", "b"], ["a", "b"], ["qwk"])

    def test_all_supported_metrics_compute(self):
        result = evaluate_text_metrics(
            [0, 1, 2, 1, 0], [0, 1, 1, 1, 0], list(SUPPORTED_EVALUATION_METRICS)
        )
        self.assertEqual(set(result["metrics"]), set(SUPPORTED_EVALUATION_METRICS))

    def test_majority_reference(self):
        reference = majority_class_reference(
            ["a", "a", "b"], ["a", "b", "b", "a"], ["accuracy"]
        )
        self.assertEqual(reference["predicted_label"], "a")
        self.assertAlmostEqual(reference["metrics"]["accuracy"], 0.5)


def _candidate(name, family, score):
    return {"name": name, "family": family, "metrics": {"macro_f1": score}}


class RecommendationTests(unittest.TestCase):
    def test_best_score_wins(self):
        result = recommend_text_model(
            [_candidate("lr", "baseline", 0.7), _candidate("svc", "baseline", 0.8)],
            "macro_f1",
        )
        self.assertEqual(result["recommended"]["name"], "svc")
        self.assertEqual(result["ranking"][0]["name"], "svc")

    def test_small_transformer_gain_prefers_baseline(self):
        result = recommend_text_model(
            [_candidate("lr", "baseline", 0.80), _candidate("tr", "transformer", 0.805)],
            "macro_f1",
            min_improvement=0.01,
        )
        self.assertEqual(result["recommended"]["name"], "lr")
        self.assertIn("simpler", result["reason"])

    def test_large_transformer_gain_wins(self):
        result = recommend_text_model(
            [_candidate("lr", "baseline", 0.70), _candidate("tr", "transformer", 0.80)],
            "macro_f1",
            min_improvement=0.01,
        )
        self.assertEqual(result["recommended"]["name"], "tr")

    def test_tie_goes_to_simpler_family(self):
        result = recommend_text_model(
            [_candidate("tr", "transformer", 0.8), _candidate("lr", "baseline", 0.8)],
            "macro_f1",
            min_improvement=0.0,
        )
        self.assertEqual(result["recommended"]["name"], "lr")

    def test_caution_when_not_better_than_majority(self):
        reference = {"metrics": {"macro_f1": 0.9}}
        result = recommend_text_model(
            [_candidate("lr", "baseline", 0.5)], "macro_f1",
            reference=reference, valid_rows=10,
        )
        text = " ".join(result["cautions"])
        self.assertIn("majority-class", text)
        self.assertIn("10 validation rows", text)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            recommend_text_model([], "macro_f1")
        with self.assertRaises(ValueError):
            recommend_text_model([_candidate("x", "other", 0.5)], "macro_f1")
        with self.assertRaises(ValueError):
            recommend_text_model([_candidate("x", "baseline", 0.5)], "accuracy")
        with self.assertRaises(ValueError):
            recommend_text_model([_candidate("x", "baseline", 0.5)], "macro_f1", min_improvement=-1)


class SubmissionTests(unittest.TestCase):
    def setUp(self):
        self.test = pd.DataFrame({"id": [10, 11, 12], "text": ["a", "b", "c"]}, index=[5, 6, 7])
        self.config = TextSubmissionConfig(id_column="id", target_column="label")

    def test_build_from_list(self):
        submission, report = build_text_submission(self.test, ["x", "y", "x"], self.config)
        self.assertEqual(list(submission.columns), ["id", "label"])
        self.assertEqual(submission["id"].tolist(), [10, 11, 12])
        self.assertEqual(report["rows"], 3)
        self.assertFalse(report["test_labels_used"])
        self.assertTrue(report["validation"]["valid"])

    def test_build_from_prediction_frame_checks_index(self):
        predictions = pd.DataFrame({"prediction": ["x", "y", "z"]}, index=[5, 6, 7])
        submission, _ = build_text_submission(self.test, predictions, self.config)
        self.assertEqual(submission["label"].tolist(), ["x", "y", "z"])
        wrong = pd.DataFrame({"prediction": ["x", "y", "z"]}, index=[0, 1, 2])
        with self.assertRaises(ValueError):
            build_text_submission(self.test, wrong, self.config)

    def test_row_count_mismatch(self):
        with self.assertRaises(ValueError):
            build_text_submission(self.test, ["x", "y"], self.config)

    def test_missing_prediction(self):
        with self.assertRaises(ValueError):
            build_text_submission(self.test, ["x", None, "y"], self.config)

    def test_duplicate_and_missing_ids(self):
        duplicated = pd.DataFrame({"id": [1, 1], "text": ["a", "b"]})
        with self.assertRaises(ValueError):
            build_text_submission(duplicated, ["x", "y"], self.config)
        missing = pd.DataFrame({"id": [1, None], "text": ["a", "b"]})
        with self.assertRaises(ValueError):
            build_text_submission(missing, ["x", "y"], self.config)
        no_id = pd.DataFrame({"text": ["a"]})
        with self.assertRaises(ValueError):
            build_text_submission(no_id, ["x"], self.config)

    def test_label_mapping_and_output_names(self):
        config = TextSubmissionConfig(
            id_column="id", target_column="sentiment", output_id_column="ID",
            label_mapping={"neg": 0, "pos": 1}, allowed_labels=(0, 1),
        )
        submission, _ = build_text_submission(self.test, ["pos", "neg", "pos"], config)
        self.assertEqual(list(submission.columns), ["ID", "sentiment"])
        self.assertEqual(submission["sentiment"].tolist(), [1, 0, 1])
        with self.assertRaises(ValueError):
            build_text_submission(self.test, ["pos", "neutral", "pos"], config)

    def test_allowed_labels_enforced(self):
        config = TextSubmissionConfig(id_column="id", target_column="label", allowed_labels=("x",))
        with self.assertRaises(ValueError):
            build_text_submission(self.test, ["x", "y", "x"], config)

    def test_sample_submission_order_and_columns(self):
        sample = pd.DataFrame({"label": ["?", "?", "?"], "id": [12, 10, 11]})
        submission, report = build_text_submission(
            self.test, ["x", "y", "z"], self.config, sample_submission=sample
        )
        self.assertEqual(list(submission.columns), ["label", "id"])
        self.assertEqual(submission["id"].tolist(), [12, 10, 11])
        self.assertEqual(submission["label"].tolist(), ["z", "x", "y"])
        self.assertTrue(report["reordered_to_sample"])

    def test_sample_submission_mismatch(self):
        bad_ids = pd.DataFrame({"id": [10, 11, 99], "label": ["?"] * 3})
        with self.assertRaises(ValueError):
            build_text_submission(self.test, ["x"] * 3, self.config, sample_submission=bad_ids)
        bad_rows = pd.DataFrame({"id": [10, 11], "label": ["?"] * 2})
        with self.assertRaises(ValueError):
            build_text_submission(self.test, ["x"] * 3, self.config, sample_submission=bad_rows)
        bad_columns = pd.DataFrame({"id": [10, 11, 12], "target": ["?"] * 3})
        with self.assertRaises(ValueError):
            build_text_submission(self.test, ["x"] * 3, self.config, sample_submission=bad_columns)

    def test_validate_detects_id_mismatch(self):
        submission = pd.DataFrame({"id": [1, 2], "label": ["a", "b"]})
        with self.assertRaises(ValueError):
            validate_text_submission(submission, [1, 3], self.config)
        with self.assertRaises(ValueError):
            validate_text_submission(submission, [1, 2, 3], self.config)

    def test_config_validation(self):
        with self.assertRaises(ValueError):
            TextSubmissionConfig(id_column="", target_column="label")
        with self.assertRaises(ValueError):
            TextSubmissionConfig(id_column="id", target_column="id")
        with self.assertRaises(ValueError):
            TextSubmissionConfig(id_column="id", target_column="label", separator=";;")

    def test_save_never_overwrites(self):
        submission, _ = build_text_submission(self.test, ["x", "y", "x"], self.config)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sub" / "submission.csv"
            save_text_submission(submission, path, self.config)
            reread = pd.read_csv(path)
            self.assertEqual(len(reread), 3)
            with self.assertRaises(FileExistsError):
                save_text_submission(submission, path, self.config)
            with self.assertRaises(ValueError):
                save_text_submission(submission, Path(tmp) / "submission.txt", self.config)


if __name__ == "__main__":
    unittest.main()
