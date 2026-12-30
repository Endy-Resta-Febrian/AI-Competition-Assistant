import importlib.util
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

from src.multimodal import multimodal_pipeline as mmp
from src.multimodal.multimodal_features import (
    MultimodalFeatureConfig,
    extract_multimodal_features,
)
from src.multimodal.multimodal_neural import MultimodalNeuralDependencyError
from src.multimodal.multimodal_pipeline import (
    MultimodalPipelineConfig,
    MultimodalPipelineError,
    detect_multimodal_source,
    load_multimodal_pipeline_report,
    main,
    missing_combination_errors,
    per_modality_scores,
    route_multimodal_dataset,
    run_multimodal_pipeline,
)
from tests.test_multimodal_features import build_prepared
from tests.test_multimodal_fusion import write_feature_folder

LOADER = {
    "modality_columns": {"text": "caption", "image": "image",
                         "audio": "audio", "video": "video",
                         "tabular": ["age", "colour"]},
    "id_column": "id", "label_column": "label", "split_column": "split",
}


def fast(**kwargs):
    values = {"fusion_models": ("logistic_regression",), "neural": "off",
              "image_size": 16, "video_num_frames": 4}
    values.update(kwargs)
    return MultimodalPipelineConfig(**values)


def snapshot(root):
    return {p.relative_to(root).as_posix(): p.read_bytes()
            for p in sorted(root.rglob("*")) if p.is_file()}


class ConfigAndHelpersTest(unittest.TestCase):
    def test_config(self):
        config = MultimodalPipelineConfig(primary_metric="f1_macro")
        self.assertEqual(config.primary_metric, "macro_f1")
        self.assertEqual(config.metrics[0], "macro_f1")
        json.dumps(config.to_dict())
        for kwargs in ({"neural": "maybe"}, {"missing_test": "skip"},
                       {"min_improvement": -1}, {"id_source": "uuid"},
                       {"primary_metric": "auc"},
                       {"fusion_models": ("knn",)},
                       {"neural_fusions": ("lstm",)}, {"device": "tpu"},
                       {"submission_id_column": "x",
                        "submission_target_column": "x"}):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(MultimodalPipelineError):
                    MultimodalPipelineConfig(**kwargs)

    def test_error_tables(self):
        frame = pd.DataFrame({
            "label": ["a", "b", "a", "b", "a"],
            "prediction": ["a", "b", "b", "b", "a"],
            "available_modalities": ["text+image", "text+image", "image",
                                     "image", "none"]})
        table = missing_combination_errors(frame)
        self.assertEqual(table["available_modalities"].tolist(),
                         ["image", "text+image", "none"])
        row = table.set_index("available_modalities").loc["image"]
        self.assertEqual(row["errors"], 1)
        self.assertEqual(row["accuracy"], 0.5)
        results = pd.DataFrame({
            "experiment": ["early:logistic_regression", "only_model:text",
                           "only:text", "drop:text", "missing:text"],
            "macro_f1": [0.9, 0.8, 0.85, 0.5, 0.4]})
        scores = per_modality_scores(results, "macro_f1").iloc[0]
        self.assertEqual(scores["modality"], "text")
        self.assertAlmostEqual(scores["drop_delta"], 0.4)
        self.assertEqual(scores["blanked_on_valid_macro_f1"], 0.4)


class PipelineRawTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.base = Path(cls.tmp.name)
        cls.prepared = build_prepared(cls.base)
        cls.manifest = cls.base / "data" / "manifest.csv"

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_detection_and_routing(self):
        self.assertEqual(detect_multimodal_source(self.manifest), "raw")
        self.assertEqual(detect_multimodal_source(self.prepared), "prepared")
        with self.assertRaises(MultimodalPipelineError):
            detect_multimodal_source(self.base / "missing.json")
        route = route_multimodal_dataset(self.manifest, **LOADER)
        self.assertTrue(route["multimodal"])
        self.assertEqual(route["labels"], ["cat", "dog"])
        single = route_multimodal_dataset(
            self.manifest, modality_columns={"audio": "audio"},
            id_column="id", label_column="label", split_column="split")
        self.assertFalse(single["multimodal"])
        self.assertIn("Stage 7", single["recommended_pipeline"])
        prepared = route_multimodal_dataset(self.prepared)
        self.assertEqual(prepared["source_kind"], "prepared")
        self.assertIn("video", prepared["modalities"])

    def test_raw_manifest_to_submission(self):
        before = snapshot(self.base / "data")
        sample = pd.DataFrame({"sample": ["s11", "s10"],
                               "class": ["x", "x"]})
        result = run_multimodal_pipeline(
            self.manifest, self.base / "run", fast(
                label_mapping={"cat": "0", "dog": "1"}),
            sample_submission=sample, **LOADER)
        self.assertEqual(snapshot(self.base / "data"), before)
        self.assertEqual(result.status, mmp.STATUS_COMPLETED)
        report = result.report
        self.assertEqual(report["source_kind"], "raw")
        self.assertFalse(report["neural"]["ran"])
        self.assertEqual(report["chosen_family"], "baseline")
        self.assertFalse(report["test_labels_used"])
        self.assertEqual(report["fitted_on"], "train + valid")
        self.assertEqual(list(result.submission.columns), ["sample", "class"])
        self.assertEqual(result.submission["sample"].tolist(), ["s11", "s10"])
        self.assertTrue(set(result.submission["class"]) <= {"0", "1"})
        out = Path(result.output_dir)
        for name in ("pipeline_report.json", "summary.txt", "evaluation.json",
                     "confusion_matrix.csv", "per_class_metrics.csv",
                     "per_modality_metrics.csv",
                     "missing_combination_errors.csv",
                     "valid_predictions.csv", "valid_errors.csv",
                     "test_predictions.csv", "submission.csv",
                     "submission_report.json"):
            self.assertTrue((out / name).is_file(), name)
        for folder in ("prepared", "features", "fusion"):
            self.assertTrue((out / folder).is_dir(), folder)
        self.assertFalse((out / "neural").exists())
        reread = pd.read_csv(out / "submission.csv", dtype=str)
        self.assertEqual(reread.columns.tolist(), ["sample", "class"])
        loaded = load_multimodal_pipeline_report(out)
        self.assertEqual(loaded["chosen_strategy"], report["chosen_strategy"])
        self.assertIn("Multimodal pipeline (Phase 9.6)",
                      (out / "summary.txt").read_text(encoding="utf-8"))
        with self.assertRaises(FileExistsError):
            run_multimodal_pipeline(self.manifest, out, fast(), **LOADER)

    def test_prepared_source_and_missing_test_fallback(self):
        prepared = self.base / "prepared_copy"
        prepared.mkdir()
        for path in self.prepared.rglob("*"):
            target = prepared / path.relative_to(self.prepared)
            if path.is_dir():
                target.mkdir(exist_ok=True)
            else:
                target.write_bytes(path.read_bytes())
        manifest = pd.read_csv(prepared / "split_manifest.csv", dtype=str)
        ghost = pd.DataFrame([{"sample_id": "ghost", "original_split": "test",
                               "split": "test", "group_id": "g",
                               "kept": "True"}])
        pd.concat([manifest, ghost]).to_csv(prepared / "split_manifest.csv",
                                            index=False)
        result = run_multimodal_pipeline(prepared, self.base / "run_p",
                                         fast())
        test = result.test_predictions.set_index("sample_id")
        self.assertTrue(test.loc["ghost", "fallback"])
        self.assertFalse(test.loc["s10", "fallback"])
        self.assertEqual(result.report["test_fallback_rows"], 1)
        self.assertIn("test_fallback_majority:1", result.report["warnings"])
        self.assertEqual(len(result.submission), 3)
        with self.assertRaises(MultimodalPipelineError):
            run_multimodal_pipeline(prepared, self.base / "run_e",
                                    fast(missing_test="error"))
        with self.assertRaises(MultimodalPipelineError):
            run_multimodal_pipeline(prepared, prepared / "inside", fast())
        with self.assertRaises(MultimodalPipelineError):
            run_multimodal_pipeline(prepared, self.base / "run_k", fast(),
                                    id_column="id")


class PipelineFeaturesTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)
        self.features = write_feature_folder(self.base / "features")

    def tearDown(self):
        self.tmp.cleanup()

    def refit_every_strategy(self, names, **options):
        table, _, _ = mmp.load_multimodal_features(self.features)
        split = table["split"].str.lower()
        test_ids = table.loc[split == "test", "sample_id"].tolist()
        for name in names:
            with self.subTest(strategy=name):
                folder = self.base / f"model_{name.replace(':', '_')}"
                frame, rows = mmp._refit_final_model(fast(**options), self.features, table, name, folder)
                self.assertEqual(rows, int(split.isin(["train", "valid"]).sum()))
                self.assertEqual(frame["sample_id"].tolist(), test_ids)
                self.assertTrue(np.allclose(frame.filter(like="prob_").sum(axis=1), 1, atol=1e-4))
                self.assertEqual(folder.is_dir(), name.startswith("neural:"))

    def test_refit_of_classical_strategies(self):
        self.refit_every_strategy(["early:logistic_regression", "late_mean", "late_weighted", "late_stacking"])

    @unittest.skipUnless(mmp.torch_available(), "PyTorch is not installed")
    def test_refit_of_a_neural_strategy(self):
        self.refit_every_strategy(["neural:concat"], epochs=2)

    def test_refit_options_and_failure(self):
        result = run_multimodal_pipeline(self.features, self.base / "all", fast())
        only = run_multimodal_pipeline(self.features, self.base / "train", fast(refit="train"))
        self.assertGreater(result.report["final_model"]["fit_rows"], only.report["final_model"]["fit_rows"])
        self.assertEqual(only.report["fitted_on"], "train")
        self.assertEqual(result.report["valid_evaluation"], only.report["valid_evaluation"])
        with mock.patch.object(mmp, "_refit_final_model", side_effect=MemoryError("full")):
            failed = run_multimodal_pipeline(self.features, self.base / "failed", fast())
        self.assertEqual(failed.report["fitted_on"], "train")
        self.assertTrue(any(w.startswith("refit_failed") for w in failed.report["warnings"]))
        pd.testing.assert_frame_equal(failed.submission, only.submission)
        with self.assertRaises(MultimodalPipelineError):
            fast(refit="all")

    def test_features_source_evaluation_and_neural_modes(self):
        result = run_multimodal_pipeline(self.features, self.base / "run",
                                         fast())
        report = result.report
        self.assertEqual(report["source_kind"], "features")
        self.assertGreater(report["valid_evaluation"]["macro_f1"], 0.6)
        combos = {r["available_modalities"]: r["rows"]
                  for r in report["missing_combinations"]}
        self.assertEqual(sum(combos.values()), 18)
        self.assertIn("text+image+audio+tabular", combos)
        modalities = {r["modality"] for r in report["per_modality"]}
        self.assertEqual(modalities, {"text", "image", "audio", "tabular"})
        valid = result.valid_predictions
        self.assertIn("available_modalities", valid.columns)
        self.assertEqual(len(result.submission), 12)
        names = [c["name"] for c in report["selection"]["ranking"]]
        self.assertIn("late_stacking", names)

        with mock.patch.object(mmp, "torch_available", return_value=False):
            auto = run_multimodal_pipeline(self.features, self.base / "auto",
                                           fast(neural="auto"))
        self.assertIn("neural_skipped:pytorch_not_installed",
                      auto.report["warnings"])

        def missing():
            raise MultimodalNeuralDependencyError("no torch")

        with mock.patch.object(mmp, "torch_available", return_value=False), \
                mock.patch("src.multimodal.multimodal_neural._import_torch",
                           missing):
            with self.assertRaises(MultimodalNeuralDependencyError):
                run_multimodal_pipeline(self.features, self.base / "on",
                                        fast(neural="on"))
            self.assertFalse((self.base / "on").exists())

    def test_no_test_split(self):
        def no_test(frame, manifest):
            return frame[frame["split"] != "test"], manifest

        folder = write_feature_folder(self.base / "nt", edit=no_test)
        result = run_multimodal_pipeline(folder, self.base / "run_nt", fast())
        self.assertEqual(result.status, mmp.STATUS_NO_TEST)
        self.assertIsNone(result.submission)
        self.assertFalse((self.base / "run_nt" / "submission.csv").exists())

    def test_cli(self):
        stdout = io.StringIO()
        with redirect_stdout(stdout):
            code = main([str(self.features), "--output",
                         str(self.base / "cli"), "--models",
                         "logistic_regression", "--neural", "off",
                         "--submission-target-column", "target"])
        self.assertEqual(code, 0)
        self.assertIn("Phase 9.6", stdout.getvalue())
        submission = pd.read_csv(self.base / "cli" / "submission.csv")
        self.assertEqual(submission.columns.tolist(), ["id", "target"])
        stderr = io.StringIO()
        with redirect_stderr(stderr):
            code = main([str(self.features), "--output",
                         str(self.base / "cli")])
        self.assertEqual(code, 1)
        self.assertIn("not empty", stderr.getvalue())


@unittest.skipUnless(importlib.util.find_spec("torch") is not None,
                     "PyTorch not installed")
class PipelineNeuralTest(unittest.TestCase):
    def test_neural_candidate_is_compared(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            features = write_feature_folder(base / "features")
            result = run_multimodal_pipeline(
                features, base / "run",
                fast(neural="on", neural_fusions=("gated",), epochs=20,
                     device="cpu"))
            report = result.report
            self.assertTrue(report["neural"]["ran"])
            families = {c["family"] for c in report["selection"]["ranking"]}
            self.assertEqual(families, {"baseline", "neural"})
            self.assertTrue((base / "run" / "neural" /
                             "comparison_with_9_4.csv").is_file())
            self.assertEqual(len(result.submission), 12)


class FeaturesFromPhase93Test(unittest.TestCase):
    def test_reuses_existing_phase_9_3_folder(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            prepared = build_prepared(base)
            extract_multimodal_features(
                prepared, base / "f93",
                MultimodalFeatureConfig(modalities=("text", "tabular")))
            before = snapshot(base / "f93")
            result = run_multimodal_pipeline(base / "f93", base / "run",
                                             fast())
            self.assertEqual(snapshot(base / "f93"), before)
            self.assertEqual(sorted(result.report["modalities"]),
                             ["tabular", "text"])


if __name__ == "__main__":
    unittest.main()
