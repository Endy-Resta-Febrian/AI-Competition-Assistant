"""Phase 7.6 - end-to-end audio pipeline, model selection and CLI.

Synthetic tones only: these tests check the execution path, leakage
guards and file outputs, not real-world accuracy. The neural tests are
skipped when PyTorch is not installed.
"""

import contextlib
import io
import json
import tempfile
import unittest
import wave
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

from src.audio import audio_neural, audio_pipeline
from src.audio.audio_features import AudioFeatureConfig, extract_audio_features
from src.audio.audio_neural import AudioNeuralConfig, AudioNeuralDependencyError, torch_available
from src.audio.audio_pipeline import (
    AudioPipelineConfig,
    detect_audio_source,
    format_audio_pipeline_summary,
    load_audio_pipeline_model,
    resolve_audio_metric,
    run_audio_pipeline,
    select_audio_model,
)
from src.audio.audio_preprocessor import AudioPreprocessingConfig, prepare_audio_dataset
from src.audio.audio_submission import AudioSubmissionConfig

TORCH = torch_available()
CLASSES = {"low": 250.0, "mid": 1000.0, "high": 3000.0}
PREPROCESS = AudioPreprocessingConfig(target_sample_rate=8000, target_duration_seconds=0.4)
FEATURES = AudioFeatureConfig(n_fft=256, hop_length=128, n_mels=24, n_mfcc=10)
FAST_NEURAL = AudioNeuralConfig(device="cpu", epochs=25, batch_size=8, channels=(8, 16), seed=1)
_TMP = None
BASE = None


def write_tone(path, frequency, seed, duration=0.4, sample_rate=8000):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    t = np.arange(int(duration * sample_rate)) / sample_rate
    signal = 0.3 * np.sin(2 * np.pi * frequency * t) + 0.03 * rng.standard_normal(t.size)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes((np.clip(signal, -1, 1) * 32767).astype("<i2").tobytes())


def make_dataset(root, with_test=True):
    seed = 0
    for label, frequency in CLASSES.items():
        for index in range(8):
            seed += 1
            write_tone(root / "train" / label / f"{label}_{index}.wav",
                       frequency * (1 + 0.03 * index), seed)
        for index in range(3):
            seed += 1
            write_tone(root / "valid" / label / f"{label}_v{index}.wav",
                       frequency * (1.01 + 0.04 * index), seed)
    if with_test:
        for index, frequency in enumerate(CLASSES.values()):
            write_tone(root / "test" / f"t{index}.wav", frequency * 1.02, 100 + index)


def snapshot(root):
    return {p.relative_to(root).as_posix(): p.read_bytes()
            for p in sorted(Path(root).rglob("*")) if p.is_file()}


def setUpModule():
    global _TMP, BASE
    _TMP = tempfile.TemporaryDirectory()
    BASE = Path(_TMP.name)
    make_dataset(BASE / "data")
    prepare_audio_dataset(BASE / "data", BASE / "prepared", config=PREPROCESS, seed=1)
    extract_audio_features(BASE / "prepared", BASE / "features", config=FEATURES, cache=True)


def tearDownModule():
    active = audio_neural._ACTIVE["classifier"]
    if active is not None:
        active.release()
    _TMP.cleanup()


def baseline_config(**kwargs):
    options = dict(neural="off", seed=1, baseline_models=("logistic_regression", "random_forest"),
                   preprocess_config=PREPROCESS, feature_config=FEATURES)
    options.update(kwargs)
    return AudioPipelineConfig(**options)


class MetricAndSelectionTest(unittest.TestCase):
    def test_metric_aliases(self):
        self.assertEqual(resolve_audio_metric("F1_Macro"), "macro_f1")
        self.assertEqual(resolve_audio_metric("acc"), "accuracy")
        self.assertEqual(resolve_audio_metric("UAR"), "macro_recall")
        with self.assertRaises(ValueError):
            resolve_audio_metric("rmse")

    def test_primary_metric_goes_first(self):
        config = AudioPipelineConfig(metrics=("accuracy", "f1_macro"), primary_metric="f1_macro")
        self.assertEqual(config.metrics, ("macro_f1", "accuracy"))
        self.assertEqual(config.primary_metric, "macro_f1")

    def test_neural_must_beat_baseline_by_min_improvement(self):
        candidates = [
            {"name": "logistic_regression", "family": "baseline", "metrics": {"macro_f1": 0.80}},
            {"name": "small_cnn", "family": "neural", "metrics": {"macro_f1": 0.805}},
        ]
        result = select_audio_model(candidates, "macro_f1", min_improvement=0.01)
        self.assertEqual(result["chosen"]["name"], "logistic_regression")
        self.assertIn("simpler", result["reason"])
        result = select_audio_model(candidates, "macro_f1", min_improvement=0.0)
        self.assertEqual(result["chosen"]["name"], "small_cnn")

    def test_ties_go_to_simpler_and_cautions(self):
        candidates = [
            {"name": "small_cnn", "family": "neural", "metrics": {"accuracy": 0.5}},
            {"name": "random_forest", "family": "baseline", "metrics": {"accuracy": 0.5}},
        ]
        result = select_audio_model(candidates, "accuracy", min_improvement=0.0,
                                    reference={"accuracy": 0.49}, valid_rows=5)
        self.assertEqual(result["chosen"]["name"], "random_forest")
        self.assertEqual(result["ranking"][0]["name"], "random_forest")
        self.assertEqual(len(result["cautions"]), 2)

    def test_selection_input_errors(self):
        with self.assertRaises(ValueError):
            select_audio_model([], "accuracy")
        with self.assertRaises(ValueError):
            select_audio_model([{"name": "x", "family": "tree", "metrics": {"accuracy": 1}}],
                               "accuracy")
        with self.assertRaises(ValueError):
            select_audio_model([{"name": "x", "family": "baseline", "metrics": {}}], "accuracy")
        with self.assertRaises(ValueError):
            select_audio_model([{"name": "x", "family": "baseline", "metrics": {"accuracy": 1}}],
                               "accuracy", min_improvement=-1)


class AudioPipelineConfigTest(unittest.TestCase):
    def test_invalid_options(self):
        for kwargs in ({"level": "clip"}, {"neural": "maybe"}, {"refit": "all"},
                       {"valid_size": 1.5}, {"seed": -1}, {"metrics": ("rmse",)},
                       {"baseline_models": ("xgboost",)},
                       {"baseline_models": ("majority",), "neural": "off"},
                       {"min_improvement": -0.1}):
            with self.assertRaises(ValueError, msg=str(kwargs)):
                AudioPipelineConfig(**kwargs)
        with self.assertRaises(TypeError):
            AudioPipelineConfig(submission={"id_column": "id"})

    def test_to_dict_is_json(self):
        data = AudioPipelineConfig(feature_config=FEATURES).to_dict()
        json.dumps(data)
        self.assertEqual(data["neural_config"]["model"], "small_cnn")
        self.assertEqual(data["feature_config"]["n_mels"], 24)

    def test_detect_source(self):
        self.assertEqual(detect_audio_source(BASE / "features"), "features")
        self.assertEqual(detect_audio_source(BASE / "prepared"), "prepared")
        self.assertEqual(detect_audio_source(BASE / "data"), "raw")
        with self.assertRaises(FileNotFoundError):
            detect_audio_source(BASE / "nope")


class AudioPipelineBaselineTest(unittest.TestCase):
    """Raw folder -> 7.2 -> 7.3 -> 7.4 -> choice -> refit -> submission (no torch)."""

    @classmethod
    def setUpClass(cls):
        cls.data_before = snapshot(BASE / "data")
        cls.output = BASE / "run_raw"
        cls.result = run_audio_pipeline(BASE / "data", cls.output, baseline_config())

    def test_status_and_artifacts(self):
        result = self.result
        self.assertEqual(result.status, "COMPLETED")
        for name in ("pipeline_report.json", "evaluation.json", "submission.csv",
                     "submission_report.json", "test_predictions.csv", "valid_predictions.csv",
                     "valid_errors.csv", "confusion_matrix.csv", "per_class_metrics.csv",
                     "summary.txt", "baseline/comparison.json", "features/features.csv",
                     "prepared/processed_manifest.csv"):
            self.assertTrue((self.output / name).is_file(), name)
        self.assertFalse((self.output / "neural").exists())
        self.assertFalse((self.output / "final_model").exists())
        report = json.loads((self.output / "pipeline_report.json").read_text(encoding="utf-8"))
        self.assertEqual(report["phase"], "7.6")
        self.assertEqual(report["source_kind"], "raw")
        self.assertEqual([s["step"] for s in report["steps"]][:3],
                         ["preprocess_7_2", "features_7_3", "baseline_7_4"])
        self.assertFalse(report["neural"]["ran"])
        self.assertEqual(report["files"], {"train": 24, "valid": 9, "test": 3})

    def test_choice_evaluation_and_refit(self):
        report = self.result.report
        selection = report["selection"]
        self.assertEqual(selection["selection_split"], "valid")
        self.assertIn(selection["chosen"]["name"], ("logistic_regression", "random_forest"))
        self.assertGreaterEqual(report["evaluation"]["metrics"]["macro_f1"], 0.9)
        self.assertEqual(set(report["evaluation"]["metrics"]),
                         set(audio_pipeline.SUPPORTED_METRICS))
        final = report["final_model"]
        self.assertEqual(final["fit_on"], "train + valid")
        self.assertEqual(final["fit_segments"], 33)
        self.assertEqual(report["leakage_guards"]["model_selection_on"], "valid")
        self.assertFalse(report["leakage_guards"]["test_labels_used"])
        confusion = pd.read_csv(self.output / "confusion_matrix.csv")
        self.assertEqual(list(confusion.columns)[0], "true_label")

    def test_submission_and_inputs_untouched(self):
        submission = pd.read_csv(self.output / "submission.csv", dtype=str)
        self.assertEqual(list(submission.columns), ["id", "label"])
        self.assertEqual(sorted(submission["id"]), ["t0.wav", "t1.wav", "t2.wav"])
        self.assertEqual(dict(zip(submission["id"], submission["label"])),
                         {"t0.wav": "low", "t1.wav": "mid", "t2.wav": "high"})
        test_predictions = pd.read_csv(self.output / "test_predictions.csv")
        self.assertNotIn("label", test_predictions.columns)
        self.assertEqual(snapshot(BASE / "data"), self.data_before)

    def test_summary_text(self):
        text = format_audio_pipeline_summary(self.result.report)
        self.assertIn("COMPLETED", text)
        self.assertIn("Chosen:", text)
        self.assertIn("not run", text)


class AudioPipelineFromFeaturesTest(unittest.TestCase):
    def test_sample_submission_refit_train_and_save_model(self):
        before = snapshot(BASE / "features")
        sample = pd.DataFrame({"clip": ["t2", "t0", "t1"], "class": ["", "", ""]})
        config = baseline_config(baseline_models=("logistic_regression",), refit="train",
                                 save_model=True, primary_metric="acc")
        result = run_audio_pipeline(BASE / "features", BASE / "run_features", config,
                                    sample_submission=sample)
        self.assertEqual(result.report["source_kind"], "features")
        self.assertEqual(result.report["steps"][0]["status"], "skipped")
        self.assertEqual(result.report["final_model"]["fit_on"], "train")
        self.assertEqual(result.report["final_model"]["fit_segments"], 24)
        self.assertEqual(result.report["selection"]["primary_metric"], "accuracy")
        self.assertEqual(list(result.submission.columns), ["clip", "class"])
        self.assertEqual(list(result.submission["clip"]), ["t2", "t0", "t1"])
        self.assertEqual(list(result.submission["class"]), ["high", "low", "mid"])
        self.assertEqual(result.report["submission"]["id_source"], "stem")
        model, metadata = load_audio_pipeline_model(BASE / "run_features" / "final_model")
        self.assertEqual(metadata["family"], "baseline")
        self.assertEqual(list(model.classes_), ["high", "low", "mid"])
        self.assertEqual(snapshot(BASE / "features"), before)

    def test_prepared_source_and_label_mapping(self):
        config = baseline_config(
            baseline_models=("logistic_regression",),
            submission=AudioSubmissionConfig(id_column="fname", target_column="y",
                                             id_source="stem",
                                             label_mapping={"low": 0, "mid": 1, "high": 2}))
        result = run_audio_pipeline(BASE / "prepared", BASE / "run_prepared", config)
        self.assertEqual(result.report["source_kind"], "prepared")
        self.assertEqual(dict(zip(result.submission["fname"], result.submission["y"])),
                         {"t0": 0, "t1": 1, "t2": 2})

    def test_output_must_be_new_or_empty(self):
        folder = BASE / "busy"
        folder.mkdir()
        (folder / "keep.txt").write_text("x", encoding="utf-8")
        with self.assertRaises(FileExistsError):
            run_audio_pipeline(BASE / "features", folder, baseline_config())
        self.assertEqual(sorted(p.name for p in folder.iterdir()), ["keep.txt"])

    def test_no_test_split(self):
        root = BASE / "no_test"
        make_dataset(root / "data", with_test=False)
        result = run_audio_pipeline(root / "data", root / "out",
                                    baseline_config(baseline_models=("logistic_regression",)))
        self.assertEqual(result.status, "COMPLETED_NO_TEST_SPLIT")
        self.assertIsNone(result.submission)
        self.assertFalse((root / "out" / "submission.csv").exists())
        self.assertTrue(any("no submission" in w for w in result.report["warnings"]))

    def test_neural_on_without_torch_fails_clearly(self):
        with mock.patch.object(audio_pipeline, "torch_available", return_value=False):
            with self.assertRaises(AudioNeuralDependencyError):
                run_audio_pipeline(BASE / "features", BASE / "run_no_torch",
                                   baseline_config(neural="on"))
            result = run_audio_pipeline(BASE / "features", BASE / "run_auto_no_torch",
                                        baseline_config(neural="auto",
                                                        baseline_models=("logistic_regression",)))
        self.assertFalse((BASE / "run_no_torch").exists())
        self.assertEqual(result.report["neural"]["reason"], "PyTorch is not installed")
        self.assertEqual(result.status, "COMPLETED")


class AudioPipelineCliTest(unittest.TestCase):
    def test_cli_runs_and_reports_errors(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = audio_pipeline.main([str(BASE / "features"), "--output",
                                        str(BASE / "run_cli"), "--neural", "off",
                                        "--models", "logistic_regression", "--seed", "1",
                                        "--id-source", "stem", "--label-mapping",
                                        '{"low": "L", "mid": "M", "high": "H"}'])
        self.assertEqual(code, 0)
        self.assertIn("COMPLETED", out.getvalue())
        submission = pd.read_csv(BASE / "run_cli" / "submission.csv", dtype=str)
        self.assertEqual(set(submission["label"]), {"L", "M", "H"})
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            code = audio_pipeline.main([str(BASE / "features"), "--output",
                                        str(BASE / "run_cli"), "--neural", "off"])
        self.assertEqual(code, 2)
        self.assertIn("not empty", err.getvalue())


@unittest.skipUnless(TORCH, "PyTorch is not installed")
class AudioPipelineNeuralTest(unittest.TestCase):
    def tearDown(self):
        active = audio_neural._ACTIVE["classifier"]
        if active is not None:
            active.release()

    def test_neural_compared_and_chosen_when_only_candidate(self):
        config = baseline_config(neural="on", baseline_models=("majority",),
                                 neural_config=FAST_NEURAL, save_model=True)
        output = BASE / "run_neural"
        result = run_audio_pipeline(BASE / "features", output, config)
        report = result.report
        self.assertTrue(report["neural"]["ran"])
        self.assertEqual(report["selection"]["chosen"]["name"], "small_cnn")
        self.assertEqual(report["final_model"]["fit_on"], "train + valid")
        self.assertIn("neural_training", report["final_model"])
        self.assertTrue((output / "neural" / "neural_report.json").is_file())
        self.assertEqual(len(result.submission), 3)
        self.assertIsNone(audio_neural._ACTIVE["classifier"])
        model, metadata = load_audio_pipeline_model(output / "final_model")
        self.assertEqual(metadata["family"], "neural")
        self.assertEqual(sorted(model.classes_), sorted(CLASSES))
        model.release()

    def test_neural_and_baselines_share_rows(self):
        config = baseline_config(neural="auto", baseline_models=("logistic_regression",),
                                 neural_config=FAST_NEURAL)
        result = run_audio_pipeline(BASE / "features", BASE / "run_both", config)
        names = {entry["name"] for entry in result.report["selection"]["ranking"]}
        self.assertEqual(names, {"logistic_regression", "small_cnn"})
        comparison = json.loads((BASE / "run_both" / "neural" /
                                 "comparison_with_baseline.json").read_text(encoding="utf-8"))
        self.assertTrue(comparison["comparable"])


if __name__ == "__main__":
    unittest.main()
