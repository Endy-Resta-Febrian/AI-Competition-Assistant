import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.nlp.text_loader import TextDataset, load_text_dataset
from src.nlp.text_profiler import (
    TextProfiler,
    detect_language,
    normalize_text,
    profile_text_dataset,
)


def make_dataset(dataframe, text_columns, target_column=None):
    return TextDataset(
        dataframe=dataframe,
        text_columns=list(text_columns),
        target_column=target_column,
        schema_profile={},
        source_path="in-memory",
    )


class TestDetectLanguage(unittest.TestCase):

    def test_indonesian(self):
        self.assertEqual(
            detect_language("Barang ini sangat bagus dan pengiriman cepat"),
            "id",
        )

    def test_english(self):
        self.assertEqual(
            detect_language("The product is great and it works very well"),
            "en",
        )

    def test_unknown_without_stopwords(self):
        self.assertEqual(detect_language("xyzzy qwerty"), "unknown")

    def test_empty_and_non_string(self):
        self.assertEqual(detect_language("   "), "empty")
        self.assertEqual(detect_language(None), "empty")

    def test_mixed_when_tie(self):
        self.assertEqual(detect_language("the yang"), "mixed")

    def test_non_latin_script(self):
        result = detect_language("\u042d\u0442\u043e \u043e\u0447\u0435\u043d\u044c \u0445\u043e\u0440\u043e\u0448\u0438\u0439 \u0442\u043e\u0432\u0430\u0440")
        self.assertTrue(result.startswith("non_latin:"))
        self.assertIn("cyrillic", result)

    def test_unknown_for_digits_only(self):
        self.assertEqual(detect_language("12345 !!!"), "unknown")


class TestNormalizeText(unittest.TestCase):

    def test_case_and_whitespace(self):
        self.assertEqual(
            normalize_text("  Hello\t  WORLD \n"),
            "hello world",
        )


class TestTextProfiler(unittest.TestCase):

    def setUp(self):
        self.dataframe = pd.DataFrame({
            "review": [
                "Barang ini sangat bagus dan pengiriman cepat",
                "barang ini sangat BAGUS dan  pengiriman cepat",
                "The product is great and it works very well",
                "",
                None,
                "ok",
                "Kualitas buruk dan tidak sesuai dengan deskripsi",
                "Visit https://example.com for <b>more</b> info",
            ],
            "label": [
                "positive",
                "negative",
                "positive",
                "positive",
                "positive",
                "positive",
                "negative",
                None,
            ],
        })
        self.dataset = make_dataset(self.dataframe, ["review"], "label")

    def profile(self, **options):
        return profile_text_dataset(self.dataset, **options)

    def test_report_is_json_serializable(self):
        report = self.profile()
        json.dumps(report)
        self.assertEqual(report["row_count"], 8)
        self.assertEqual(report["text_columns"], ["review"])
        self.assertEqual(report["target_column"], "label")

    def test_does_not_modify_dataframe(self):
        before = self.dataframe.copy(deep=True)
        self.profile()
        pd.testing.assert_frame_equal(self.dataframe, before)

    def test_missing_and_empty_counts(self):
        column = self.profile()["columns"][0]
        self.assertEqual(column["total_rows"], 8)
        self.assertEqual(column["missing_count"], 1)
        self.assertEqual(column["empty_count"], 1)
        self.assertEqual(column["non_empty_count"], 6)
        self.assertAlmostEqual(column["missing_ratio"], 1 / 8)

    def test_length_statistics(self):
        dataframe = pd.DataFrame({"text": ["a b", "a b c d", "abcdef"]})
        report = profile_text_dataset(make_dataset(dataframe, ["text"]))
        column = report["columns"][0]

        self.assertEqual(column["char_length"]["count"], 3)
        self.assertEqual(column["char_length"]["min"], 3)
        self.assertEqual(column["char_length"]["max"], 7)
        self.assertAlmostEqual(column["char_length"]["mean"], 16 / 3)
        self.assertEqual(column["word_count"]["min"], 1)
        self.assertEqual(column["word_count"]["max"], 4)
        self.assertAlmostEqual(column["word_count"]["median"], 2.0)

    def test_short_texts(self):
        column = self.profile(short_text_words=3)["columns"][0]
        self.assertEqual(column["short_text_count"], 1)

    def test_exact_and_normalized_duplicates(self):
        dataframe = pd.DataFrame({
            "text": ["Hello world", "Hello world", "hello   WORLD", "Other"],
        })
        column = profile_text_dataset(
            make_dataset(dataframe, ["text"])
        )["columns"][0]
        duplicates = column["duplicates"]

        self.assertEqual(duplicates["exact_duplicate_rows"], 1)
        self.assertEqual(duplicates["normalized_duplicate_rows"], 2)
        self.assertEqual(duplicates["duplicate_group_count"], 1)
        self.assertEqual(duplicates["unique_normalized_texts"], 2)
        self.assertEqual(duplicates["top_duplicates"][0]["count"], 3)

    def test_conflicting_label_duplicates(self):
        conflicts = self.profile()["columns"][0]["duplicates"][
            "conflicting_label_groups"
        ]
        self.assertEqual(conflicts["group_count"], 1)
        self.assertEqual(conflicts["row_count"], 2)
        self.assertEqual(
            conflicts["examples"][0]["labels"],
            ["negative", "positive"],
        )

    def test_no_conflicts_without_target(self):
        dataset = make_dataset(self.dataframe, ["review"])
        report = profile_text_dataset(dataset)
        conflicts = report["columns"][0]["duplicates"][
            "conflicting_label_groups"
        ]
        self.assertEqual(conflicts["group_count"], 0)
        self.assertIsNone(report["target"])

    def test_noise_detection(self):
        noise = self.profile()["columns"][0]["noise"]
        self.assertEqual(noise["url_rows"], 1)
        self.assertEqual(noise["html_tag_rows"], 1)

    def test_language_distribution(self):
        language = self.profile()["columns"][0]["language"]
        self.assertEqual(language["dominant"], "id")
        self.assertIn("en", language["distribution"])
        self.assertFalse(language["sampled"])
        self.assertEqual(language["sample_size"], 6)

    def test_language_sampling_is_bounded(self):
        dataframe = pd.DataFrame({
            "text": [f"the item number {i} is good" for i in range(30)],
        })
        report = profile_text_dataset(
            make_dataset(dataframe, ["text"]),
            language_sample_size=10,
        )
        language = report["columns"][0]["language"]
        self.assertTrue(language["sampled"])
        self.assertEqual(language["sample_size"], 10)

    def test_label_distribution_and_imbalance(self):
        target = self.profile(imbalance_threshold=2.0)["target"]
        self.assertEqual(target["missing_count"], 1)
        self.assertEqual(target["unique_count"], 2)
        self.assertEqual(target["majority_class"], "positive")
        self.assertEqual(target["minority_class"], "negative")
        self.assertAlmostEqual(target["imbalance_ratio"], 2.5)
        self.assertTrue(target["is_imbalanced"])
        counts = {item["label"]: item["count"] for item in target["distribution"]}
        self.assertEqual(counts, {"positive": 5, "negative": 2})

    def test_balanced_target(self):
        target = self.profile(imbalance_threshold=3.0)["target"]
        self.assertFalse(target["is_imbalanced"])

    def test_single_class_warning(self):
        dataframe = pd.DataFrame({
            "text": ["satu dua", "tiga empat"],
            "label": ["a", "a"],
        })
        report = profile_text_dataset(
            make_dataset(dataframe, ["text"], "label")
        )
        codes = {warning["code"] for warning in report["warnings"]}
        self.assertIn("single_class_target", codes)
        self.assertIsNone(report["target"]["imbalance_ratio"])

    def test_continuous_target_skips_distribution(self):
        dataframe = pd.DataFrame({
            "text": [f"text number {i}" for i in range(60)],
            "score": [float(i) / 7 for i in range(60)],
        })
        report = profile_text_dataset(
            make_dataset(dataframe, ["text"], "score")
        )
        self.assertFalse(report["target"]["is_classification_like"])
        self.assertEqual(report["target"]["distribution"], [])
        codes = {warning["code"] for warning in report["warnings"]}
        self.assertIn("target_not_classification_like", codes)

    def test_warning_codes(self):
        codes = {
            warning["code"]
            for warning in self.profile(imbalance_threshold=2.0)["warnings"]
        }
        for expected in (
            "missing_or_empty_text",
            "duplicate_texts",
            "conflicting_label_duplicates",
            "short_texts",
            "html_tags",
            "multiple_languages",
            "missing_labels",
            "class_imbalance",
        ):
            self.assertIn(expected, codes)

    def test_non_string_values_are_counted(self):
        dataframe = pd.DataFrame({"text": ["hello there", 5, "again"]})
        column = profile_text_dataset(
            make_dataset(dataframe, ["text"])
        )["columns"][0]
        self.assertEqual(column["non_string_count"], 1)
        self.assertEqual(column["non_empty_count"], 2)

    def test_all_missing_column(self):
        dataframe = pd.DataFrame({"text": [None, None]}, dtype="object")
        column = profile_text_dataset(
            make_dataset(dataframe, ["text"])
        )["columns"][0]
        self.assertEqual(column["missing_count"], 2)
        self.assertEqual(column["char_length"]["count"], 0)
        self.assertIsNone(column["char_length"]["mean"])
        self.assertIsNone(column["language"]["dominant"])

    def test_vocabulary(self):
        dataframe = pd.DataFrame({"text": ["Good good bad", "good"]})
        vocabulary = profile_text_dataset(
            make_dataset(dataframe, ["text"]), top_k=1
        )["columns"][0]["vocabulary"]
        self.assertEqual(vocabulary["token_count"], 4)
        self.assertEqual(vocabulary["unique_tokens"], 2)
        self.assertEqual(
            vocabulary["top_tokens"],
            [{"token": "good", "count": 3}],
        )

    def test_preview_is_truncated(self):
        long_text = "word " * 100
        dataframe = pd.DataFrame({"text": [long_text, long_text]})
        column = profile_text_dataset(
            make_dataset(dataframe, ["text"]), preview_chars=20
        )["columns"][0]
        preview = column["duplicates"]["top_duplicates"][0]["text_preview"]
        self.assertLessEqual(len(preview), 20)
        self.assertTrue(preview.endswith("..."))

    def test_explicit_text_columns_override(self):
        dataframe = pd.DataFrame({
            "title": ["a title here", "another title"],
            "body": ["some body text", "more body text"],
        })
        dataset = make_dataset(dataframe, ["body"])
        report = profile_text_dataset(dataset, text_columns="title")
        self.assertEqual(report["text_columns"], ["title"])


class TestTextProfilerValidation(unittest.TestCase):

    def setUp(self):
        self.dataframe = pd.DataFrame({
            "text": ["hello world", "another text"],
            "label": ["a", "b"],
        })
        self.dataset = make_dataset(self.dataframe, ["text"], "label")

    def test_rejects_non_text_dataset(self):
        with self.assertRaises(TypeError):
            TextProfiler(self.dataframe)

    def test_rejects_no_text_columns(self):
        dataset = make_dataset(self.dataframe, [], "label")
        with self.assertRaises(ValueError):
            TextProfiler(dataset)

    def test_rejects_missing_column(self):
        with self.assertRaises(ValueError):
            TextProfiler(self.dataset, text_columns=["missing"])

    def test_rejects_duplicate_columns(self):
        with self.assertRaises(ValueError):
            TextProfiler(self.dataset, text_columns=["text", "text"])

    def test_rejects_target_as_text(self):
        with self.assertRaises(ValueError):
            TextProfiler(self.dataset, text_columns=["label"])

    def test_rejects_invalid_text_columns_type(self):
        with self.assertRaises(TypeError):
            TextProfiler(self.dataset, text_columns=5)

    def test_rejects_invalid_numeric_options(self):
        for options in (
            {"top_k": 0},
            {"top_k": True},
            {"short_text_words": -1},
            {"language_sample_size": 1.5},
            {"imbalance_threshold": 0.5},
            {"imbalance_threshold": "3"},
        ):
            with self.subTest(options=options):
                with self.assertRaises(ValueError):
                    TextProfiler(self.dataset, **options)


class TestTextProfilerWithLoader(unittest.TestCase):

    def test_profile_loaded_csv(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "reviews.csv"
            path.write_text(
                "review,sentiment\n"
                "Barang ini sangat bagus dan pengiriman cepat sekali,positive\n"
                "Kualitas buruk dan tidak sesuai dengan deskripsi,negative\n"
                "Barang ini sangat bagus dan pengiriman cepat sekali,positive\n",
                encoding="utf-8",
            )
            original_bytes = path.read_bytes()

            dataset = load_text_dataset(
                path,
                text_columns=["review"],
                target_column="sentiment",
            )
            report = profile_text_dataset(dataset)

            self.assertEqual(path.read_bytes(), original_bytes)

        column = report["columns"][0]
        self.assertEqual(column["duplicates"]["exact_duplicate_rows"], 1)
        self.assertEqual(column["language"]["dominant"], "id")
        self.assertEqual(report["target"]["majority_class"], "positive")


if __name__ == "__main__":
    unittest.main()
