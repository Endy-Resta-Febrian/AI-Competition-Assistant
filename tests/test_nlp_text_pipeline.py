import hashlib
import importlib.util
import io
import json
import random
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

import pandas as pd

from src.competition.spec import CompetitionSpec
from src.nlp.text_baseline import TextBaselineClassifier
from src.nlp.text_evaluation import TextSubmissionConfig
from src.nlp.text_pipeline import (
    STATUS_BLOCKED,
    STATUS_COMPLETED,
    TextPipelineConfig,
    format_text_pipeline_summary,
    main,
    run_text_pipeline,
    save_text_pipeline_artifacts,
)
from src.nlp.text_transformer import TextTransformerConfig, TransformerDependencyError


HAS_TORCH = importlib.util.find_spec("torch") is not None

POSITIVE = ["bagus sekali produk ini", "saya suka layanan cepat", "kualitas mantap", "puas dengan pembelian"]
NEGATIVE = ["jelek dan rusak", "kecewa pengiriman lambat", "buruk sekali", "barang cacat parah"]
SUFFIX = ["hari ini", "kemarin", "toko a", "toko b", "lagi"]


def _write_data(folder, rows=80, test_rows=20, test_with_labels=False, train_ids=True):
    rng = random.Random(0)
    train = []
    for index in range(rows):
        label = "pos" if index % 2 == 0 else "neg"
        text = rng.choice(POSITIVE if label == "pos" else NEGATIVE) + " " + rng.choice(SUFFIX)
        row = {"text": text, "label": label}
        if train_ids:
            row = {"id": f"r{index}", **row}
        train.append(row)
    test = []
    for index in range(test_rows):
        row = {"id": f"t{index}", "text": rng.choice(POSITIVE + NEGATIVE) + " " + rng.choice(SUFFIX)}
        if test_with_labels:
            row["label"] = "WRONG"
        test.append(row)
    train_path = Path(folder) / "train.csv"
    test_path = Path(folder) / "test.csv"
    pd.DataFrame(train).to_csv(train_path, index=False)
    pd.DataFrame(test).to_csv(test_path, index=False)
    return train_path, test_path


def _digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _config(**overrides):
    values = {
        "target_column": "label",
        "text_columns": ("text",),
        "id_column": "id",
        "metrics": ("macro_f1", "accuracy"),
        "submission": TextSubmissionConfig(id_column="id", target_column="label"),
    }
    values.update(overrides)
    return TextPipelineConfig(**values)


class PipelineConfigTests(unittest.TestCase):
    def test_metrics_resolved_and_primary_added(self):
        config = TextPipelineConfig(target_column="y", metrics=("f1_macro",), primary_metric="mcc")
        self.assertEqual(config.primary_metric, "mcc")
        self.assertEqual(config.metrics, ("mcc", "macro_f1"))

    def test_invalid_options(self):
        with self.assertRaises(ValueError):
            TextPipelineConfig(target_column="y", metrics=("roc_auc",))
        with self.assertRaises(ValueError):
            TextPipelineConfig(target_column="y", baseline_models=("xgboost",))
        with self.assertRaises(ValueError):
            TextPipelineConfig(target_column="y", baseline_options={"seed": 1})
        with self.assertRaises(ValueError):
            TextPipelineConfig(target_column="y", id_column="y")
        with self.assertRaises(ValueError):
            TextPipelineConfig(target_column="y", valid_size=1.5)
        with self.assertRaises(ValueError):
            TextPipelineConfig(
                target_column="y", id_column="id",
                submission=TextSubmissionConfig(id_column="other", target_column="y"),
            )

    def test_from_competition_spec(self):
        spec = CompetitionSpec(
            name="demo", task_type="classification", target_column="label",
            id_column="id", evaluation_metric="F1-Macro", prediction_column="sentiment",
        )
        config = TextPipelineConfig.from_competition_spec(spec, text_columns=("text",))
        self.assertEqual(config.primary_metric, "macro_f1")
        self.assertEqual(config.submission.target_column, "sentiment")
        self.assertEqual(config.id_column, "id")
        minimize = CompetitionSpec(
            name="demo", target_column="label", evaluation_metric="log_loss",
            metric_direction="minimize",
        )
        with self.assertRaises(ValueError):
            TextPipelineConfig.from_competition_spec(minimize)


class PipelineRunTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.folder = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_end_to_end_with_submission(self):
        train, test = _write_data(self.folder)
        result = run_text_pipeline(train, _config(), test=test)
        self.assertEqual(result.status, STATUS_COMPLETED)
        report = result.report
        names = [step["step"] for step in report["steps"]]
        self.assertEqual(
            names,
            ["load", "profile", "readiness", "preprocess", "baseline", "transformer",
             "comparison", "recommendation", "refit_final_model", "submission"],
        )
        self.assertEqual(report["steps"][5]["status"], "skipped")
        self.assertEqual(len(report["candidates"]), 2)
        self.assertIn(report["recommendation"]["recommended"]["name"],
                      ["tfidf_logistic_regression", "tfidf_linear_svc"])
        self.assertEqual(len(result.submission), 20)
        self.assertEqual(result.submission["id"].tolist(), [f"t{i}" for i in range(20)])
        self.assertFalse(report["leakage_guards"]["test_labels_used"])
        self.assertIn("majority_reference", report)
        json.dumps(report)

    def test_final_model_is_refitted_on_all_labelled_rows(self):
        train, test = _write_data(self.folder)
        frame = pd.read_csv(train)
        frame["text"] += [f" nomor{i}" for i in range(len(frame))]        # no duplicates
        frame.to_csv(train, index=False)
        fitted = []
        original = TextBaselineClassifier.fit

        def spy(classifier, rows, target):
            fitted.append((classifier.config.model, len(rows)))
            return original(classifier, rows, target)

        with mock.patch.object(TextBaselineClassifier, "fit", spy):
            result = run_text_pipeline(train, _config(), test=test)
        chosen = result.report["recommendation"]["recommended"]["name"]
        self.assertEqual([rows for _, rows in fitted], [64, 64, 80])
        self.assertEqual("tfidf_" + fitted[-1][0], chosen)
        final = result.report["final_model"]
        self.assertEqual((final["model"], final["fit_on"], final["fit_rows"]), (chosen, "train + valid", 80))
        self.assertEqual(result.submission["label"].tolist(),
                         result.final_test_predictions["prediction"].tolist())
        self.assertIn("fitted on train + valid (80 rows)", format_text_pipeline_summary(result.report))
        saved = save_text_pipeline_artifacts(result, self.folder / "out")
        self.assertEqual(len(pd.read_csv(saved["test_predictions"])), 20)

    def test_refit_can_be_switched_off(self):
        train, test = _write_data(self.folder)
        result = run_text_pipeline(train, _config(refit="train"), test=test)
        chosen = result.report["recommendation"]["recommended"]["name"]
        self.assertEqual(result.report["final_model"]["fit_on"], "train")
        self.assertIs(result.final_test_predictions, result.test_predictions[chosen])
        with self.assertRaises(ValueError):
            _config(refit="all")

    def test_failed_refit_keeps_the_train_only_model(self):
        train, test = _write_data(self.folder)
        with mock.patch("src.nlp.text_pipeline._refit_final_model", side_effect=MemoryError("full")):
            result = run_text_pipeline(train, _config(), test=test)
        self.assertEqual(result.status, STATUS_COMPLETED)
        self.assertEqual(result.report["final_model"]["fit_on"], "train")
        self.assertEqual(len(result.submission), 20)
        self.assertTrue(any("refit on train + valid failed" in w for w in result.report["warnings"]))

    @unittest.skipUnless(HAS_TORCH, "PyTorch is not installed")
    def test_transformer_can_be_the_refitted_model(self):
        train, test = _write_data(self.folder)
        config = _config(run_transformer=True, transformer=TextTransformerConfig(
            epochs=1, device="cpu", early_stopping_patience=None))
        name = f"transformer_{config.transformer.model_id}"
        choice = {"recommended": {"name": name}, "reason": "", "ranking": [], "cautions": []}
        with mock.patch("src.nlp.text_pipeline.recommend_text_model", return_value=choice):
            result = run_text_pipeline(train, config, test=test)
        self.assertEqual(result.report["final_model"]["fit_on"], "train + valid", result.report["warnings"])
        self.assertEqual(len(result.submission), 20)

    def test_test_labels_are_ignored(self):
        folder_a = self.folder / "a"
        folder_b = self.folder / "b"
        folder_a.mkdir()
        folder_b.mkdir()
        train_a, test_a = _write_data(folder_a)
        train_b, test_b = _write_data(folder_b, test_with_labels=True)
        clean = run_text_pipeline(train_a, _config(), test=test_a)
        labelled = run_text_pipeline(train_b, _config(), test=test_b)
        self.assertEqual(
            clean.submission["label"].tolist(), labelled.submission["label"].tolist()
        )
        self.assertNotIn("WRONG", labelled.submission["label"].tolist())
        self.assertTrue(any("ignored" in w for w in labelled.report["warnings"]))

    def test_original_files_unchanged(self):
        train, test = _write_data(self.folder)
        before = (_digest(train), _digest(test))
        run_text_pipeline(train, _config(), test=test)
        self.assertEqual(before, (_digest(train), _digest(test)))

    def test_reproducible_with_same_seed(self):
        train, test = _write_data(self.folder)
        first = run_text_pipeline(train, _config(), test=test)
        second = run_text_pipeline(train, _config(), test=test)
        self.assertEqual(
            [c["metrics"] for c in first.report["candidates"]],
            [c["metrics"] for c in second.report["candidates"]],
        )
        self.assertEqual(first.submission.values.tolist(), second.submission.values.tolist())

    def test_blocked_on_continuous_target(self):
        path = self.folder / "reg.csv"
        pd.DataFrame(
            {"text": [f"kalimat nomor {i}" for i in range(30)], "label": [i * 0.37 for i in range(30)]}
        ).to_csv(path, index=False)
        result = run_text_pipeline(path, _config(submission=None, id_column=None))
        self.assertEqual(result.status, STATUS_BLOCKED)
        self.assertEqual(result.report["readiness"]["issues"][0]["check"], "task_type")
        self.assertEqual(result.baseline_results, {})

    def test_blocked_on_single_class(self):
        path = self.folder / "one.csv"
        pd.DataFrame({"text": [f"teks {i}" for i in range(20)], "label": ["a"] * 20}).to_csv(path, index=False)
        result = run_text_pipeline(path, _config(submission=None, id_column=None))
        self.assertEqual(result.status, STATUS_BLOCKED)
        self.assertIn("BLOCKED classes", format_text_pipeline_summary(result.report))

    def test_blocked_when_submission_has_no_test(self):
        train, _ = _write_data(self.folder)
        result = run_text_pipeline(train, _config())
        self.assertEqual(result.status, STATUS_BLOCKED)
        self.assertEqual(result.report["readiness"]["issues"][0]["check"], "submission")

    def test_no_submission_config_skips_step(self):
        train, test = _write_data(self.folder)
        result = run_text_pipeline(train, _config(submission=None), test=test)
        self.assertEqual(result.report["steps"][-1]["status"], "skipped")
        self.assertIsNone(result.submission)

    def test_id_missing_in_train_still_builds_submission(self):
        train, test = _write_data(self.folder, train_ids=False)
        result = run_text_pipeline(train, _config(), test=test)
        self.assertEqual(result.status, STATUS_COMPLETED)
        self.assertEqual(result.submission["id"].tolist(), [f"t{i}" for i in range(20)])
        self.assertTrue(any("not in every split" in w for w in result.report["warnings"]))

    def test_transformer_dependency_missing_is_skipped(self):
        train, test = _write_data(self.folder)
        with mock.patch(
            "src.nlp.text_pipeline.run_text_transformer",
            side_effect=TransformerDependencyError("torch missing"),
        ):
            result = run_text_pipeline(train, _config(run_transformer=True), test=test)
        step = [s for s in result.report["steps"] if s["step"] == "transformer"][0]
        self.assertEqual(step["status"], "skipped")
        self.assertEqual(result.status, STATUS_COMPLETED)
        self.assertEqual(len(result.report["candidates"]), 2)

    def test_transformer_failure_keeps_baseline(self):
        train, test = _write_data(self.folder)
        with mock.patch(
            "src.nlp.text_pipeline.run_text_transformer",
            side_effect=MemoryError("too big"),
        ):
            result = run_text_pipeline(train, _config(run_transformer=True), test=test)
        step = [s for s in result.report["steps"] if s["step"] == "transformer"][0]
        self.assertEqual(step["status"], "failed")
        self.assertIsNotNone(result.submission)

    @unittest.skipUnless(HAS_TORCH, "torch is not installed")
    def test_transformer_scratch_runs_and_is_compared(self):
        train, test = _write_data(self.folder)
        config = _config(
            run_transformer=True,
            transformer=TextTransformerConfig(epochs=1, device="cpu", embedding_dim=16,
                                              num_heads=2, feedforward_dim=32, num_layers=1),
        )
        result = run_text_pipeline(train, config, test=test)
        names = [c["name"] for c in result.report["candidates"]]
        self.assertIn("transformer_scratch_tiny", names)
        self.assertEqual(len(result.report["baseline_vs_transformer"]), 1)
        self.assertEqual(len(result.submission), 20)

    def test_sample_submission_order(self):
        train, test = _write_data(self.folder)
        sample = self.folder / "sample.csv"
        pd.DataFrame({"id": [f"t{i}" for i in reversed(range(20))], "label": ["?"] * 20}).to_csv(
            sample, index=False
        )
        result = run_text_pipeline(train, _config(), test=test, sample_submission=sample)
        self.assertEqual(result.submission["id"].tolist()[0], "t19")
        self.assertTrue(result.report["submission"]["reordered_to_sample"])

    def test_save_artifacts(self):
        train, test = _write_data(self.folder)
        result = run_text_pipeline(train, _config(), test=test)
        out = self.folder / "out"
        paths = save_text_pipeline_artifacts(result, out, run_name="run1")
        for key in ("report", "summary", "submission"):
            self.assertTrue(Path(paths[key]).is_file(), key)
        saved = json.loads(Path(paths["report"]).read_text(encoding="utf-8"))
        self.assertEqual(saved["status"], STATUS_COMPLETED)
        self.assertEqual(len(pd.read_csv(paths["submission"])), 20)
        with self.assertRaises(FileExistsError):
            save_text_pipeline_artifacts(result, out, run_name="run1")

    def test_command_line(self):
        train, test = _write_data(self.folder)
        out = self.folder / "cli"
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            code = main([
                "--train", str(train), "--target", "label", "--test", str(test),
                "--text-columns", "text", "--id-column", "id", "--metric", "f1_macro",
                "--submission-target-column", "label", "--output-dir", str(out),
            ])
        self.assertEqual(code, 0)
        self.assertIn("Recommended", buffer.getvalue())
        runs = list(out.iterdir())
        self.assertEqual(len(runs), 1)
        self.assertTrue((runs[0] / "submission.csv").is_file())

    def test_command_line_blocked_returns_one(self):
        path = self.folder / "one.csv"
        pd.DataFrame({"text": [f"teks {i}" for i in range(20)], "label": ["a"] * 20}).to_csv(path, index=False)
        with redirect_stdout(io.StringIO()):
            code = main(["--train", str(path), "--target", "label", "--text-columns", "text",
                         "--output-dir", str(self.folder / "cli")])
        self.assertEqual(code, 1)


if __name__ == "__main__":
    unittest.main()
