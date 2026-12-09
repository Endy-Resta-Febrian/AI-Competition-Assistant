import unittest

import pandas as pd

from src.nlp.text_loader import TextDataset
from src.nlp.text_readiness import TextTaskReadinessEngine


def make_dataset(
    texts=None,
    labels=None,
    splits=None,
    text_columns=None,
    target="label",
):
    if texts is None:
        texts = ["good product", "bad product", "great item", "poor item"]

    data = {"text": texts}

    if labels is not None:
        data["label"] = labels
    elif target is not None:
        data["label"] = ["positive", "negative", "positive", "negative"][:len(texts)]

    if splits is not None:
        data["split"] = splits

    df = pd.DataFrame(data)

    return TextDataset(
        dataframe=df,
        text_columns=["text"] if text_columns is None else text_columns,
        target_column=target,
        schema_profile={},
        source_path="synthetic.csv",
    )


class TestTextTaskReadinessEngine(unittest.TestCase):

    def setUp(self):
        self.engine = TextTaskReadinessEngine()

    def test_valid_dataset(self):
        result = self.engine.evaluate(make_dataset())
        self.assertEqual(result["status"], "NEEDS_REVIEW")
        self.assertEqual(
            result["summary"]["split_assessment"],
            "not_assessed",
        )

    def test_empty_text_columns(self):
        result = self.engine.evaluate(make_dataset(text_columns=[]))
        self.assertEqual(result["status"], "BLOCKED")

    def test_missing_text_column(self):
        result = self.engine.evaluate(make_dataset(text_columns=["missing"]))
        self.assertEqual(result["status"], "BLOCKED")

    def test_numeric_column_rejected(self):
        df = pd.DataFrame({
            "text": [1, 2, 3, 4],
            "label": ["a", "b", "a", "b"],
        })
        dataset = TextDataset(df, ["text"], "label", {}, "numeric.csv")
        result = self.engine.evaluate(dataset)
        self.assertEqual(result["status"], "BLOCKED")

    def test_empty_text(self):
        dataset = make_dataset(
            texts=["", "valid text", "another text", "last text"]
        )
        result = self.engine.evaluate(dataset)
        self.assertEqual(result["summary"]["empty_text_rows"], 1)

    def test_whitespace_only_text(self):
        dataset = make_dataset(
            texts=["   ", "valid text", "another text", "last text"]
        )
        result = self.engine.evaluate(dataset)
        self.assertEqual(result["summary"]["empty_text_rows"], 1)

    def test_all_text_empty_blocks(self):
        dataset = make_dataset(texts=["", " ", "  ", ""])
        result = self.engine.evaluate(dataset)
        self.assertEqual(result["status"], "BLOCKED")

    def test_target_unavailable(self):
        dataset = make_dataset(target=None)
        result = self.engine.evaluate(dataset)
        self.assertEqual(result["status"], "BLOCKED")

    def test_target_column_missing(self):
        df = pd.DataFrame({"text": ["a", "b"]})
        dataset = TextDataset(df, ["text"], "label", {}, "missing.csv")
        result = self.engine.evaluate(dataset)
        self.assertEqual(result["status"], "BLOCKED")

    def test_target_missing_values_fail(self):
        dataset = make_dataset(
            texts=["a", "b", "c", "d"],
            labels=["yes", None, "no", "yes"],
        )
        result = self.engine.evaluate(dataset)
        self.assertEqual(result["summary"]["target_missing_rows"], 1)
        self.assertEqual(result["status"], "BLOCKED")

    def test_single_class_fails(self):
        dataset = make_dataset(
            labels=["yes", "yes", "yes", "yes"]
        )
        result = self.engine.evaluate(dataset)
        self.assertEqual(result["status"], "BLOCKED")

    def test_minimum_samples_warning(self):
        dataset = make_dataset(
            texts=["a", "b", "c", "d"],
            labels=["yes", "no", "no", "no"],
        )
        result = self.engine.evaluate(dataset)
        check = next(
            c for c in result["checks"]
            if c["name"] == "minimum_samples_per_class"
        )
        self.assertEqual(check["status"], "WARNING")

    def test_class_imbalance_warning(self):
        dataset = make_dataset(
            texts=[f"text {i}" for i in range(12)],
            labels=["major"] * 11 + ["minor"],
        )
        result = self.engine.evaluate(dataset)
        check = next(
            c for c in result["checks"]
            if c["name"] == "class_imbalance"
        )
        self.assertEqual(check["status"], "WARNING")

    def test_duplicate_text_warning(self):
        dataset = make_dataset(
            texts=["same", "same", "different", "another"],
            labels=["a", "b", "a", "b"],
        )
        result = self.engine.evaluate(dataset)
        self.assertEqual(result["summary"]["duplicate_text_rows"], 1)
        self.assertEqual(result["status"], "NEEDS_REVIEW")

    def test_duplicate_normalization(self):
        dataset = make_dataset(
            texts=["Same text", " same   text ", "other", "last"],
            labels=["a", "b", "a", "b"],
        )
        result = self.engine.evaluate(dataset)
        self.assertEqual(result["summary"]["duplicate_text_rows"], 1)

    def test_direct_target_leakage(self):
        dataset = make_dataset(
            texts=["positive", "negative", "good item", "bad item"],
            labels=["positive", "negative", "positive", "negative"],
        )
        result = self.engine.evaluate(dataset)
        check = next(
            c for c in result["checks"]
            if c["name"] == "target_leakage"
        )
        self.assertEqual(check["status"], "WARNING")

    def test_label_word_inside_sentence_not_leakage(self):
        dataset = make_dataset(
            texts=[
                "this is a positive review",
                "this is a negative review",
                "another positive example",
                "another negative example",
            ],
            labels=["positive", "negative", "positive", "negative"],
        )
        result = self.engine.evaluate(dataset)
        check = next(
            c for c in result["checks"]
            if c["name"] == "target_leakage"
        )
        self.assertEqual(check["status"], "PASS")

    def test_split_not_assessed(self):
        result = self.engine.evaluate(make_dataset())
        self.assertEqual(
            result["summary"]["split_assessment"],
            "not_assessed",
        )

    def test_valid_split(self):
        dataset = make_dataset(
            texts=["a", "b", "c", "d"],
            labels=["yes", "no", "yes", "no"],
            splits=["training", "training", "validation", "validation"],
        )
        result = self.engine.evaluate(dataset, split_column="split")
        self.assertEqual(result["summary"]["split_counts"]["train"], 2)
        self.assertEqual(result["summary"]["split_counts"]["validation"], 2)

    def test_split_without_training(self):
        dataset = make_dataset(
            splits=["validation", "validation", "testing", "testing"]
        )
        result = self.engine.evaluate(dataset, split_column="split")
        self.assertEqual(result["status"], "BLOCKED")

    def test_class_missing_from_training(self):
        dataset = make_dataset(
            texts=["a", "b", "c", "d"],
            labels=["yes", "yes", "no", "no"],
            splits=["train", "train", "validation", "validation"],
        )
        result = self.engine.evaluate(dataset, split_column="split")
        check = next(
            c for c in result["checks"]
            if c["name"] == "training_class_coverage"
        )
        self.assertEqual(check["status"], "FAIL")

    def test_class_missing_from_validation(self):
        dataset = make_dataset(
            texts=["a", "b", "c", "d"],
            labels=["yes", "no", "yes", "yes"],
            splits=["train", "train", "validation", "validation"],
        )
        result = self.engine.evaluate(dataset, split_column="split")
        check = next(
            c for c in result["checks"]
            if c["name"] == "validation_class_coverage"
        )
        self.assertEqual(check["status"], "WARNING")

    def test_unknown_split_values_reported(self):
        dataset = make_dataset(
            splits=["train", "train", "validation", "mystery"]
        )
        result = self.engine.evaluate(dataset, split_column="split")
        check = next(
            c for c in result["checks"]
            if c["name"] == "split_values"
        )
        self.assertEqual(check["status"], "WARNING")
        self.assertIn("mystery", check["details"]["unknown_split_values"])

    def test_missing_split_column(self):
        result = self.engine.evaluate(
            make_dataset(),
            split_column="not_found",
        )
        self.assertEqual(result["status"], "BLOCKED")

    def test_test_rows_may_have_missing_target(self):
        dataset = make_dataset(
            texts=["a", "b", "c", "d"],
            labels=["yes", "no", None, None],
            splits=["train", "train", "test", "testing"],
        )
        result = self.engine.evaluate(dataset, split_column="split")
        self.assertEqual(result["summary"]["target_missing_rows"], 0)

    def test_invalid_dataset_type(self):
        with self.assertRaises(TypeError):
            self.engine.evaluate(pd.DataFrame())

    def test_invalid_split_column(self):
        with self.assertRaises(ValueError):
            self.engine.evaluate(make_dataset(), split_column=" ")

    def test_invalid_constructor_minimum(self):
        for value in [0, -1, True, 1.5]:
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    TextTaskReadinessEngine(
                        minimum_samples_per_class=value
                    )

    def test_invalid_constructor_imbalance(self):
        for value in [1, 0, True, float("inf"), float("nan")]:
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    TextTaskReadinessEngine(
                        severe_imbalance_ratio=value
                    )

    def test_result_structure_and_traceability(self):
        result = self.engine.evaluate(make_dataset())

        required = {
            "schema_version",
            "task_type",
            "status",
            "checks",
            "summary",
            "blocking_reasons",
            "review_reasons",
            "recommendations",
            "training_readiness",
        }
        self.assertTrue(required.issubset(result))
        self.assertEqual(result["task_type"], "text_classification")

        for check in result["checks"]:
            self.assertTrue(
                {"name", "status", "message", "details"}.issubset(check)
            )
            self.assertIn(check["status"], {"PASS", "WARNING", "FAIL"})

    def test_dataframe_is_not_modified(self):
        dataset = make_dataset()
        before = dataset.dataframe.copy(deep=True)

        self.engine.evaluate(dataset)

        pd.testing.assert_frame_equal(dataset.dataframe, before)


    def test_test_only_class_excluded_from_training_distribution(self):
        dataset = make_dataset(
            texts=["a", "b", "c", "d"],
            labels=["yes", "no", "yes", "rare"],
            splits=["train", "train", "validation", "test"],
        )

        result = self.engine.evaluate(dataset, split_column="split")

        self.assertEqual(result["summary"]["class_count"], 2)
        self.assertNotIn("builtins.str:'rare'", result["summary"]["class_counts"])

    def test_numeric_and_string_labels_are_distinct_classes(self):
        df = pd.DataFrame({
            "text": ["a", "b", "c", "d"],
            "label": [1, "1", 1, "1"],
            "split": ["train", "train", "validation", "validation"],
        })
        dataset = TextDataset(df, ["text"], "label", {}, "typed.csv")

        result = self.engine.evaluate(dataset, split_column="split")

        self.assertEqual(result["summary"]["class_count"], 2)

    def test_multiple_text_columns_missing_empty_and_valid_rows(self):
        df = pd.DataFrame({
            "text_a": [None, "   ", "valid", None],
            "text_b": [None, None, None, "another"],
            "label": ["a", "b", "a", "b"],
        })
        dataset = TextDataset(
            df,
            ["text_a", "text_b"],
            "label",
            {},
            "multi_text.csv",
        )

        result = self.engine.evaluate(dataset)

        summary = result["summary"]
        self.assertEqual(summary["missing_text_rows"], 1)
        self.assertEqual(summary["empty_text_rows"], 1)
        self.assertEqual(summary["valid_text_rows"], 2)


if __name__ == "__main__":
    unittest.main()
