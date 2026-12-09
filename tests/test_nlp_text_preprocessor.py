import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.nlp.text_loader import TextDataset, load_text_dataset
from src.nlp.text_preprocessor import (
    PreparedTextData,
    PreprocessingAuditLog,
    TextCleaningConfig,
    TextPreprocessor,
    clean_text,
    make_duplicate_groups,
    prepare_text_dataset,
    quarantine_empty_texts,
    save_preprocessing_artifacts,
    split_train_valid,
)


def make_dataset(dataframe, text_columns, target_column=None):
    return TextDataset(
        dataframe=dataframe,
        text_columns=list(text_columns),
        target_column=target_column,
        schema_profile={},
        source_path="in-memory",
    )


def labeled_frame(rows_per_class=20, duplicates=0):
    texts = []
    labels = []
    for label in ("pos", "neg"):
        for number in range(rows_per_class):
            texts.append(f"Review {label} number {number} barang bagus")
            labels.append(label)
    for number in range(duplicates):
        texts.append("Produk sama persis")
        labels.append("pos" if number % 2 == 0 else "neg")
    return pd.DataFrame({"review": texts, "label": labels})


class TestCleaningConfig(unittest.TestCase):

    def test_defaults_are_valid(self):
        config = TextCleaningConfig()
        self.assertFalse(config.lowercase)
        self.assertEqual(config.url_mode, "replace")
        self.assertIsInstance(config.to_dict(), dict)

    def test_invalid_values(self):
        with self.assertRaises(ValueError):
            TextCleaningConfig(url_mode="drop")
        with self.assertRaises(ValueError):
            TextCleaningConfig(unicode_normalization="NFD")
        with self.assertRaises(ValueError):
            TextCleaningConfig(min_token_frequency=0)
        with self.assertRaises(ValueError):
            TextCleaningConfig(max_vocab_size=0)
        with self.assertRaises(TypeError):
            TextCleaningConfig(lowercase="yes")
        with self.assertRaises(ValueError):
            TextCleaningConfig(oov_token="  ")


class TestCleanText(unittest.TestCase):

    def test_whitespace_collapsed(self):
        cleaned, rules = clean_text("  halo \n\t dunia  ")
        self.assertEqual(cleaned, "halo dunia")
        self.assertEqual(rules, ["whitespace_normalized"])

    def test_html_tags_and_entities(self):
        cleaned, rules = clean_text("<p>Bagus &amp; murah</p><br/>")
        self.assertEqual(cleaned, "Bagus & murah")
        self.assertIn("html_removed", rules)
        self.assertIn("html_entities_unescaped", rules)

    def test_script_block_removed(self):
        cleaned, _ = clean_text("ok <script>alert(1)</script> sip")
        self.assertEqual(cleaned, "ok sip")

    def test_url_replace_remove_keep(self):
        text = "cek https://contoh.com/a?b=1 dan www.x.id ya"
        replaced, rules = clean_text(text)
        self.assertEqual(replaced, "cek [URL] dan [URL] ya")
        self.assertIn("url_replaced", rules)
        removed, _ = clean_text(text, TextCleaningConfig(url_mode="remove"))
        self.assertEqual(removed, "cek dan ya")
        kept, _ = clean_text(text, TextCleaningConfig(url_mode="keep"))
        self.assertIn("https://contoh.com/a?b=1", kept)

    def test_lowercase_optional_and_url_token_stable(self):
        text = "Mantap SEKALI http://a.b"
        same_case, _ = clean_text(text)
        self.assertEqual(same_case, "Mantap SEKALI [URL]")
        lower, rules = clean_text(text, TextCleaningConfig(lowercase=True))
        self.assertEqual(lower, "mantap sekali [URL]")
        self.assertIn("lowercased", rules)

    def test_unicode_and_zero_width(self):
        cleaned, rules = clean_text("caf\u0065\u0301 \uff21\u200bB")
        self.assertEqual(cleaned, "caf\u00e9 AB")
        self.assertIn("unicode_normalized", rules)
        self.assertIn("zero_width_removed", rules)

    def test_no_rules_when_unchanged(self):
        cleaned, rules = clean_text("sudah bersih")
        self.assertEqual(cleaned, "sudah bersih")
        self.assertEqual(rules, [])

    def test_non_string_rejected(self):
        with self.assertRaises(TypeError):
            clean_text(None)


class TestAuditLog(unittest.TestCase):

    def test_record_summary_dataframe_and_jsonl(self):
        log = PreprocessingAuditLog()
        log.record("clean", "text_changed", split="train", row_index=np.int64(3),
                   column="review", reason="html_removed",
                   details={"chars_before": np.int64(10)})
        log.record("quarantine", "row_quarantined", row_index=5)
        self.assertEqual(len(log), 2)
        self.assertEqual(log.events[0]["row_index"], 3)
        self.assertEqual(
            log.summary(),
            {"clean:text_changed": 1, "quarantine:row_quarantined": 1},
        )
        frame = log.to_dataframe()
        self.assertEqual(list(frame.columns), list(log.COLUMNS))
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "audit.jsonl"
            log.write_jsonl(path)
            lines = path.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 2)
            self.assertEqual(json.loads(lines[0])["event_id"], 1)
            with self.assertRaises(FileExistsError):
                log.write_jsonl(path)

    def test_events_are_copies(self):
        log = PreprocessingAuditLog()
        log.record("a", "b")
        log.events[0]["step"] = "changed"
        self.assertEqual(log.events[0]["step"], "a")


class TestQuarantine(unittest.TestCase):

    def setUp(self):
        self.frame = pd.DataFrame({
            "review": ["bagus", None, "   ", "<br>", "oke", 12],
            "label": ["pos", "neg", "pos", "neg", None, "pos"],
        })

    def test_empty_rows_quarantined_not_deleted(self):
        original = self.frame.copy(deep=True)
        log = PreprocessingAuditLog()
        result = quarantine_empty_texts(
            self.frame, ["review"], audit_log=log
        )
        pd.testing.assert_frame_equal(self.frame, original)
        self.assertEqual(sorted(result.reasons), [1, 2, 3, 5])
        self.assertEqual(result.reasons[1], "review:missing")
        self.assertEqual(result.reasons[2], "review:blank")
        self.assertEqual(result.reasons[3], "review:empty_after_cleaning")
        self.assertEqual(result.reasons[5], "review:non_string")
        self.assertEqual(len(result.kept) + len(result.quarantined), 6)
        self.assertIn("quarantine_reason", result.quarantined.columns)
        self.assertEqual(len(log), 4)

    def test_missing_label_quarantined_with_target(self):
        result = quarantine_empty_texts(
            self.frame, ["review"], target_column="label"
        )
        self.assertEqual(result.reasons[4], "label:missing_label")
        self.assertEqual(list(result.kept.index), [0])
        self.assertEqual(result.reason_counts()["missing_label"], 1)

    def test_policy_all_vs_any(self):
        frame = pd.DataFrame({
            "title": ["", "judul", ""],
            "body": ["isi", "", ""],
        })
        all_result = quarantine_empty_texts(frame, ["title", "body"])
        self.assertEqual(list(all_result.reasons), [2])
        any_result = quarantine_empty_texts(
            frame, ["title", "body"], policy="any"
        )
        self.assertEqual(sorted(any_result.reasons), [0, 1, 2])

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            quarantine_empty_texts(self.frame, ["missing"])
        with self.assertRaises(ValueError):
            quarantine_empty_texts(self.frame, ["review"], policy="some")
        duplicated = pd.DataFrame({"review": ["a", "b"]}, index=[0, 0])
        with self.assertRaises(ValueError):
            quarantine_empty_texts(duplicated, ["review"])


class TestSplit(unittest.TestCase):

    def test_reproducible_with_seed(self):
        frame = labeled_frame()
        first = split_train_valid(frame, ["review"], "label", seed=7)
        second = split_train_valid(frame, ["review"], "label", seed=7)
        other = split_train_valid(frame, ["review"], "label", seed=8)
        self.assertEqual(first.valid_index, second.valid_index)
        self.assertNotEqual(first.valid_index, other.valid_index)
        self.assertEqual(first.seed, 7)
        self.assertEqual(first.to_dict()["seed"], 7)

    def test_stratified_without_duplicates(self):
        frame = labeled_frame()
        result = split_train_valid(frame, ["review"], "label", valid_size=0.25)
        self.assertTrue(result.stratified)
        self.assertFalse(result.grouped)
        self.assertEqual(result.strategy, "stratified_shuffle_split")
        self.assertEqual(result.class_distribution["valid"], {"pos": 5, "neg": 5})
        self.assertFalse(set(result.train_index) & set(result.valid_index))
        self.assertEqual(len(result.train_index) + len(result.valid_index), 40)

    def test_duplicates_stay_in_same_split(self):
        frame = labeled_frame(duplicates=6)
        frame.loc[len(frame)] = ["  produk SAMA persis ", "pos"]
        result = split_train_valid(frame, ["review"], "label", seed=3)
        self.assertTrue(result.grouped)
        self.assertTrue(result.stratified)
        self.assertEqual(result.strategy, "stratified_group_kfold_first_fold")
        self.assertEqual(result.groups_crossing_splits, 0)
        self.assertEqual(result.duplicate_rows_grouped, 6)
        groups = make_duplicate_groups(frame, ["review"])
        dup_group = groups.iloc[40]
        members = set(groups[groups == dup_group].index)
        self.assertEqual(len(members), 7)
        self.assertTrue(
            members <= set(result.train_index)
            or members <= set(result.valid_index)
        )

    def test_group_without_target(self):
        frame = labeled_frame(duplicates=4).drop(columns=["label"])
        result = split_train_valid(frame, ["review"])
        self.assertEqual(result.strategy, "group_shuffle_split")
        self.assertFalse(result.stratified)
        self.assertEqual(result.groups_crossing_splits, 0)

    def test_regression_target_not_stratified(self):
        frame = labeled_frame()
        frame["label"] = np.linspace(0.1, 9.7, len(frame))
        result = split_train_valid(frame, ["review"], "label")
        self.assertFalse(result.stratified)
        self.assertIn(
            "stratify_skipped_non_classification_target", result.warnings
        )
        with self.assertRaises(ValueError):
            split_train_valid(frame, ["review"], "label", stratify=True)

    def test_rare_class_falls_back_or_raises(self):
        frame = labeled_frame()
        frame.loc[len(frame)] = ["satu-satunya kelas langka", "rare"]
        result = split_train_valid(frame, ["review"], "label")
        self.assertFalse(result.stratified)
        self.assertIn("stratify_skipped_rare_class", result.warnings)
        with self.assertRaises(ValueError):
            split_train_valid(frame, ["review"], "label", stratify=True)

    def test_ungrouped_reports_crossing_duplicates(self):
        frame = labeled_frame(duplicates=10)
        result = split_train_valid(
            frame, ["review"], "label", group_duplicates=False, seed=1
        )
        self.assertFalse(result.grouped)
        if result.groups_crossing_splits:
            self.assertIn("duplicate_texts_cross_splits", result.warnings)

    def test_manifest(self):
        frame = labeled_frame()
        result = split_train_valid(frame, ["review"], "label")
        manifest = result.manifest()
        self.assertEqual(len(manifest), 40)
        self.assertEqual(set(manifest["split"]), {"train", "valid"})

    def test_invalid_arguments(self):
        frame = labeled_frame()
        for size in (0, 1, 1.5, True):
            with self.assertRaises(ValueError):
                split_train_valid(frame, ["review"], valid_size=size)
        with self.assertRaises(TypeError):
            split_train_valid(frame, ["review"], seed="42")
        with self.assertRaises(ValueError):
            split_train_valid(frame, ["review"], stratify="yes")
        with self.assertRaises(ValueError):
            split_train_valid(frame, ["review"], stratify=True)
        with self.assertRaises(ValueError):
            split_train_valid(frame.head(1), ["review"])
        same = pd.DataFrame({"review": ["x", "X ", "x"]})
        with self.assertRaises(ValueError):
            split_train_valid(same, ["review"])


class TestTextPreprocessor(unittest.TestCase):

    def setUp(self):
        self.train = pd.DataFrame({
            "review": ["Bagus sekali", "bagus <b>murah</b>", "jelek"],
            "label": ["pos", "pos", "neg"],
        })
        self.test = pd.DataFrame({
            "review": ["bagus dan aneh", None, "   "],
        })

    def test_transform_before_fit_raises(self):
        with self.assertRaises(RuntimeError):
            TextPreprocessor("review").transform(self.test, "test")

    def test_fit_does_not_need_labels(self):
        preprocessor = TextPreprocessor(["review"])
        preprocessor.fit(self.train[["review"]])
        self.assertTrue(preprocessor.is_fitted)
        self.assertEqual(preprocessor.vocabulary_["bagus"], 2)
        self.assertNotIn("pos", preprocessor.vocabulary_)
        self.assertNotIn("aneh", preprocessor.vocabulary_)

    def test_transform_returns_copy_and_keeps_rows(self):
        original = self.test.copy(deep=True)
        preprocessor = TextPreprocessor("review").fit(self.train)
        log = PreprocessingAuditLog()
        output = preprocessor.transform(self.test, "test", log)
        pd.testing.assert_frame_equal(self.test, original)
        self.assertEqual(len(output), 3)
        self.assertEqual(output.loc[2, "review"], "")
        self.assertTrue(pd.isna(output.loc[1, "review"]))
        stats = preprocessor.last_transform_stats_["review"]
        self.assertEqual(stats["oov_tokens"], 2)
        self.assertEqual(stats["empty_after_cleaning"], 1)
        self.assertEqual(log.events[0]["split"], "test")

    def test_vocabulary_learned_from_train_only(self):
        preprocessor = TextPreprocessor("review").fit(self.train)
        before = dict(preprocessor.vocabulary_)
        preprocessor.transform(self.test, "test")
        self.assertEqual(preprocessor.vocabulary_, before)

    def test_oov_replacement_and_vocab_limits(self):
        config = TextCleaningConfig(
            lowercase=True, oov_token="[UNK]", min_token_frequency=2
        )
        preprocessor = TextPreprocessor("review", config).fit(self.train)
        self.assertEqual(preprocessor.vocabulary_, {"bagus": 2})
        output = preprocessor.transform(self.test, "test")
        self.assertEqual(output.loc[0, "review"], "bagus [UNK] [UNK]")
        limited = TextPreprocessor(
            "review", TextCleaningConfig(max_vocab_size=1)
        ).fit(self.train)
        self.assertEqual(list(limited.vocabulary_), ["bagus"])

    def test_fit_transform_and_state(self):
        preprocessor = TextPreprocessor("review")
        output = preprocessor.fit_transform(self.train)
        self.assertEqual(output.loc[1, "review"], "bagus murah")
        state = preprocessor.get_state()
        self.assertEqual(state["fit_rows"], 3)
        json.dumps(state)

    def test_invalid(self):
        with self.assertRaises(TypeError):
            TextPreprocessor("review", config={"lowercase": True})
        preprocessor = TextPreprocessor("review").fit(self.train)
        with self.assertRaises(ValueError):
            preprocessor.transform(self.test, "holdout")
        with self.assertRaises(ValueError):
            TextPreprocessor("review").fit(self.train.iloc[0:0])
        with self.assertRaises(ValueError):
            TextPreprocessor("other").fit(self.train)


class TestPrepareTextDataset(unittest.TestCase):

    def make_frames(self):
        train = labeled_frame(rows_per_class=15, duplicates=4)
        train.loc[len(train)] = ["   ", "pos"]
        train.loc[len(train)] = ["<p></p>", "neg"]
        train.loc[len(train)] = ["tanpa label http://a.b", None]
        test = pd.DataFrame({
            "review": ["Review pos number 1 barang bagus", "", "baru"],
            "label": ["SECRET", "SECRET", "SECRET"],
        })
        return train, test

    def test_end_to_end_without_leakage(self):
        train_frame, test_frame = self.make_frames()
        train_copy = train_frame.copy(deep=True)
        test_copy = test_frame.copy(deep=True)
        prepared = prepare_text_dataset(
            make_dataset(train_frame, ["review"], "label"),
            test_dataset=test_frame,
            seed=11,
        )
        self.assertIsInstance(prepared, PreparedTextData)
        pd.testing.assert_frame_equal(train_frame, train_copy)
        pd.testing.assert_frame_equal(test_frame, test_copy)

        self.assertEqual(len(prepared.quarantined), 3)
        self.assertEqual(
            len(prepared.train) + len(prepared.valid)
            + len(prepared.quarantined),
            len(train_frame),
        )
        self.assertFalse(
            set(prepared.train.index) & set(prepared.valid.index)
        )
        self.assertNotIn("label", prepared.test.columns)
        self.assertEqual(len(prepared.test), 3)
        self.assertEqual(prepared.split.groups_crossing_splits, 0)

        report = prepared.report
        json.dumps(report)
        self.assertEqual(report["seed"], 11)
        self.assertTrue(report["originals_unchanged"])
        self.assertEqual(report["rows"]["quarantined"], 3)
        self.assertEqual(report["test"]["ignored_columns"], ["label"])
        self.assertEqual(report["test"]["empty_rows_kept"], 1)
        self.assertEqual(report["test"]["rows_with_text_seen_in_train"], 1)
        self.assertEqual(
            report["preprocessor"]["fit_rows"], len(prepared.train)
        )

        actions = {event["action"] for event in prepared.audit_log.events}
        for action in (
            "pipeline_started",
            "row_quarantined",
            "train_valid_split",
            "fitted_on_train_only",
            "test_target_ignored",
            "test_row_flagged_kept",
            "originals_unchanged_verified",
        ):
            self.assertIn(action, actions)

    def test_vocabulary_excludes_valid_and_test_only_tokens(self):
        train_frame, test_frame = self.make_frames()
        test_frame.loc[0, "review"] = "kataunikhanyaditest"
        prepared = prepare_text_dataset(
            make_dataset(train_frame, ["review"], "label"),
            test_dataset=test_frame,
        )
        vocabulary = prepared.preprocessor.vocabulary_
        self.assertNotIn("kataunikhanyaditest", vocabulary)
        self.assertNotIn("secret", vocabulary)
        train_tokens = set()
        for text in prepared.train["review"]:
            train_tokens.update(word.casefold() for word in text.split())
        self.assertTrue(set(vocabulary) <= train_tokens | {"url"})

    def test_test_labels_never_read(self):
        train_frame, test_frame = self.make_frames()
        first = prepare_text_dataset(
            make_dataset(train_frame, ["review"], "label"),
            test_dataset=test_frame,
        )
        changed = test_frame.copy()
        changed["label"] = ["pos", "neg", "pos"]
        second = prepare_text_dataset(
            make_dataset(train_frame, ["review"], "label"),
            test_dataset=changed,
        )
        pd.testing.assert_frame_equal(first.test, second.test)
        self.assertEqual(first.split.valid_index, second.split.valid_index)

    def test_without_target_and_with_loader(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "texts.csv"
            pd.DataFrame({
                "review": [f"kalimat nomor {i}" for i in range(10)],
                "sentiment": ["pos", "neg"] * 5,
            }).to_csv(path, index=False)
            before = path.read_bytes()
            dataset = load_text_dataset(
                path, text_columns="review", target_column="sentiment"
            )
            prepared = prepare_text_dataset(dataset, valid_size=0.2, seed=5)
            self.assertEqual(path.read_bytes(), before)
            self.assertEqual(len(prepared.valid), 2)
            self.assertIsNone(prepared.test)

            unlabeled = make_dataset(dataset.dataframe[["review"]], ["review"])
            prepared_unlabeled = prepare_text_dataset(unlabeled)
            self.assertIsNone(prepared_unlabeled.report["target_column"])

    def test_save_artifacts_never_overwrites(self):
        train_frame, test_frame = self.make_frames()
        prepared = prepare_text_dataset(
            make_dataset(train_frame, ["review"], "label"),
            test_dataset=test_frame,
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            paths = save_preprocessing_artifacts(prepared, temp_dir)
            for path in paths.values():
                self.assertTrue(Path(path).is_file())
            report = json.loads(
                Path(paths["report"]).read_text(encoding="utf-8")
            )
            self.assertEqual(report["seed"], 42)
            quarantine = pd.read_csv(paths["quarantine"])
            self.assertEqual(len(quarantine), 3)
            with self.assertRaises(FileExistsError):
                save_preprocessing_artifacts(prepared, temp_dir)

    def test_invalid_inputs(self):
        train_frame, _ = self.make_frames()
        with self.assertRaises(TypeError):
            prepare_text_dataset(train_frame)
        dataset = make_dataset(train_frame, ["review"], "label")
        with self.assertRaises(TypeError):
            prepare_text_dataset(dataset, test_dataset=["a"])
        with self.assertRaises(ValueError):
            prepare_text_dataset(
                dataset, test_dataset=pd.DataFrame({"other": ["a"]})
            )
        with self.assertRaises(ValueError):
            prepare_text_dataset(dataset, text_columns=["label"])
        tiny = make_dataset(
            pd.DataFrame({"review": ["", "ok"], "label": ["a", "b"]}),
            ["review"],
            "label",
        )
        with self.assertRaises(ValueError):
            prepare_text_dataset(tiny)


if __name__ == "__main__":
    unittest.main()
