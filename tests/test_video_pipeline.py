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

from src.video import (
    VideoPipelineConfig,
    VideoSubmissionConfig,
    VideoTemporalConfig,
    VideoTemporalDependencyError,
    detect_video_source,
    load_video_pipeline_model,
    run_video_pipeline,
    select_video_model,
    synthetic_frames,
    write_synthetic_avi,
)
from src.video import video_frames, video_pipeline
from src.video.video_pipeline import main


HAS_TORCH = importlib.util.find_spec("torch") is not None
NO_DECODERS = {"av": False, "cv2": False, "ffmpeg": False, "builtin": True}
FAST = ("logistic_regression",)


def write_features_folder(folder, n_train=20, n_valid=8, n_test=5, seed=0,
                          failures=None, test_labels=False):
    """Phase 8.3-like folder: informative motion feature + sequences."""
    rng = np.random.RandomState(seed)
    (folder / "sequences").mkdir(parents=True)
    rows = []
    splits = ["train"] * n_train + ["valid"] * n_valid + ["test"] * n_test
    for index, split in enumerate(splits):
        label = "fast" if index % 2 else "slow"
        speed = 1.0 if label == "fast" else 0.0
        seq = rng.normal(0, 0.2, (6, 3)) + speed
        rel = f"sequences/{index:06d}.npz"
        np.savez(folder / rel, sequence=seq.astype(np.float32),
                 embeddings=np.zeros((0,), np.float32))
        rows.append({
            "row": index, "segment": 0, "split": split,
            "label": label if (split != "test" or test_labels) else "",
            "relative_path": f"{split}/{label}/clip{index:03d}.mp4",
            "frames_path": f"frames/{index}.npz", "sha256": f"{index:064x}",
            "sequence_path": rel,
            "frame_luma_mean_mean": rng.normal(),
            "motion_diff_mean_mean": speed + rng.normal(0, 0.1),
            "clip_duration_seconds": np.nan if index == 3 else 2.0,
        })
    names = ["frame_luma_mean_mean", "motion_diff_mean_mean",
             "clip_duration_seconds"]
    pd.DataFrame(rows).to_csv(folder / "features.csv", index=False)
    (folder / "feature_names.json").write_text(json.dumps(names))
    (folder / "feature_state.json").write_text(json.dumps({
        "phase": "8.3", "config_id": "cfg", "feature_count": 3,
        "backbone": None, "frames_dir": str(folder.parent / "no_frames"),
        "sequence_feature_names": ["a", "b", "c"]}))
    pd.DataFrame(failures or [], columns=["row", "frames_path", "split",
                                          "error"]).to_csv(
        folder / "failures.csv", index=False)
    return folder


class PipelineConfigTest(unittest.TestCase):
    def test_config(self):
        config = VideoPipelineConfig(metrics=("acc", "f1"),
                                     feature_groups="motion,clip")
        self.assertEqual(config.metrics, ("accuracy", "macro_f1"))
        self.assertEqual(config.primary_metric, "accuracy")
        self.assertEqual(config.feature_groups, ("motion", "clip"))
        data = config.to_dict()
        self.assertEqual(data["temporal_config"]["model"], "gru")
        self.assertEqual(data["missing_test"], "majority")
        for kwargs in ({"metrics": ("auc",)}, {"temporal": "maybe"},
                       {"refit": "all"}, {"missing_test": "drop"},
                       {"baseline_models": ("knn",)},
                       {"baseline_models": ("majority",), "temporal": "off"},
                       {"feature_groups": ("audio",)},
                       {"min_improvement": -1}, {"valid_size": 1.5}):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    VideoPipelineConfig(**kwargs)
        with self.assertRaises(TypeError):
            VideoPipelineConfig(temporal_config={})

    def test_detect_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            self.assertEqual(detect_video_source(base), "raw")
            (base / "frames_manifest.csv").write_text("row\n")
            (base / "frames_state.json").write_text("{}")
            self.assertEqual(detect_video_source(base), "frames")
            feat = write_features_folder(base / "f")
            self.assertEqual(detect_video_source(feat), "features")
            (base / "m.csv").write_text("path\n")
            self.assertEqual(detect_video_source(base / "m.csv"), "raw")
            with self.assertRaises(FileNotFoundError):
                detect_video_source(base / "missing")

    def test_selection_rule(self):
        candidates = [
            {"name": "random_forest", "family": "baseline",
             "metrics": {"macro_f1": 0.80}},
            {"name": "temporal_gru", "family": "neural",
             "metrics": {"macro_f1": 0.805}},
        ]
        selection = select_video_model(candidates, "macro_f1",
                                       min_improvement=0.01,
                                       reference={"macro_f1": 0.3},
                                       valid_rows=10)
        self.assertEqual(selection["phase"], "8.6")
        self.assertEqual(selection["chosen"]["name"], "random_forest")
        self.assertTrue(any("validation clips" in c
                            for c in selection["cautions"]))
        candidates[1]["metrics"]["macro_f1"] = 0.9
        selection = select_video_model(candidates, "f1_macro")
        self.assertEqual(selection["chosen"]["name"], "temporal_gru")


class PipelineFeaturesSourceTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def _config(self, **kwargs):
        kwargs.setdefault("baseline_models", FAST)
        kwargs.setdefault("temporal", "off")
        return VideoPipelineConfig(**kwargs)

    def test_outputs_and_report(self):
        features = write_features_folder(self.base / "features")
        before = (features / "features.csv").read_bytes()
        result = run_video_pipeline(features, self.base / "out", self._config())
        out = Path(result.output_dir)
        self.assertEqual(result.status, "COMPLETED")
        for name in ("pipeline_report.json", "summary.txt", "evaluation.json",
                     "confusion_matrix.csv", "per_class_metrics.csv",
                     "valid_predictions.csv", "valid_errors.csv",
                     "test_predictions.csv", "submission.csv",
                     "submission_report.json", "baseline/comparison.json",
                     "baseline/video_baseline_summary.json"):
            self.assertTrue((out / name).is_file(), name)
        report = result.report
        self.assertEqual(report["phase"], "8.6")
        self.assertEqual(report["source_kind"], "features")
        self.assertEqual(report["clips"], {"train": 20, "valid": 8, "test": 5,
                                           "test_without_features": 0})
        self.assertEqual(report["selection"]["chosen"]["name"],
                         "logistic_regression")
        self.assertEqual(report["final_model"]["fit_rows"], 28)
        self.assertFalse(report["leakage_guards"]["test_labels_used"])
        self.assertEqual(report["temporal"]["reason"], "disabled")
        self.assertIn("clip_duration_seconds",
                      report["features"]["imputation"]["imputed_columns"])
        self.assertTrue(any("8.2 folder" in w for w in report["warnings"]))
        submission = pd.read_csv(out / "submission.csv", dtype=str)
        self.assertEqual(list(submission.columns), ["id", "label"])
        self.assertEqual(len(submission), 5)
        self.assertTrue(submission["id"].str.endswith(".mp4").all())
        expected = ["fast" if i % 2 else "slow" for i in range(28, 33)]
        self.assertGreaterEqual(
            (submission["label"].tolist() == np.array(expected)).mean(), 0.8)
        self.assertEqual((features / "features.csv").read_bytes(), before)
        self.assertIn("Video pipeline (Phase 8.6)",
                      (out / "summary.txt").read_text())
        with self.assertRaises(FileExistsError):
            run_video_pipeline(features, out, self._config())

    def test_refit_train_and_test_labels_ignored(self):
        features = write_features_folder(self.base / "f", test_labels=True)
        result = run_video_pipeline(features, self.base / "o",
                                    self._config(refit="train"))
        self.assertEqual(result.report["final_model"]["fit_rows"], 20)
        self.assertTrue(any("blanked" in w for w in result.report["warnings"]))

    def test_sample_submission_and_mapping(self):
        features = write_features_folder(self.base / "f")
        ids = [f"clip{i:03d}" for i in (32, 30, 28, 31, 29)]
        sample = pd.DataFrame({"video_id": ids, "target": ["x"] * 5})
        config = self._config(submission=VideoSubmissionConfig(
            label_mapping={"slow": 0, "fast": 1}))
        result = run_video_pipeline(features, self.base / "o", config,
                                    sample_submission=sample)
        submission = pd.read_csv(Path(result.output_dir) / "submission.csv",
                                 dtype=str)
        self.assertEqual(list(submission.columns), ["video_id", "target"])
        self.assertEqual(submission["video_id"].tolist(), ids)
        self.assertTrue(set(submission["target"]) <= {"0", "1"})
        self.assertEqual(result.report["submission"]["id_source"], "stem")
        bad = pd.DataFrame({"id": ["a", "b"], "label": ["x", "y"]})
        with self.assertRaises(ValueError):
            run_video_pipeline(features, self.base / "o2", self._config(),
                               sample_submission=bad)

    def test_missing_test_clips(self):
        failures = [{"row": 99, "frames_path": "frames/99.npz",
                     "split": "test", "error": "OSError: bad"}]
        features = write_features_folder(self.base / "f", failures=failures)
        result = run_video_pipeline(features, self.base / "o", self._config(
            submission=VideoSubmissionConfig(id_source="row")))
        predictions = result.test_predictions
        self.assertEqual(len(predictions), 6)
        self.assertEqual(int(predictions["fallback"].sum()), 1)
        self.assertEqual(result.report["clips"]["test_without_features"], 1)
        self.assertIn("99", result.submission["id"].tolist())
        with self.assertRaises(ValueError):
            run_video_pipeline(features, self.base / "o2",
                               self._config(missing_test="error"))

    def test_no_test_split(self):
        features = write_features_folder(self.base / "f", n_test=0)
        result = run_video_pipeline(features, self.base / "o", self._config())
        self.assertEqual(result.status, "COMPLETED_NO_TEST_SPLIT")
        self.assertIsNone(result.submission)
        self.assertFalse((Path(result.output_dir) / "submission.csv").exists())

    def test_temporal_modes_without_torch(self):
        features = write_features_folder(self.base / "f")
        with mock.patch.object(video_pipeline, "torch_available",
                               return_value=False):
            with self.assertRaises(VideoTemporalDependencyError):
                run_video_pipeline(features, self.base / "o",
                                   self._config(temporal="on"))
            result = run_video_pipeline(features, self.base / "o2",
                                        self._config(temporal="auto"))
        self.assertFalse(result.report["temporal"]["ran"])
        self.assertIn("PyTorch", result.report["temporal"]["reason"])

    def test_save_baseline_model(self):
        features = write_features_folder(self.base / "f")
        result = run_video_pipeline(features, self.base / "o",
                                    self._config(save_model=True))
        model, meta = load_video_pipeline_model(
            Path(result.output_dir) / "final_model")
        self.assertEqual(meta["family"], "baseline")
        self.assertEqual(meta["phase"], "8.6")
        self.assertEqual(list(model.classes_), ["fast", "slow"])

    def test_cli_errors(self):
        features = write_features_folder(self.base / "f")
        errors = io.StringIO()
        with redirect_stdout(io.StringIO()), redirect_stderr(errors):
            code = main([str(features), "--output", str(self.base / "o"),
                         "--primary-metric", "auc"])
        self.assertEqual(code, 2)
        self.assertIn("ERROR", errors.getvalue())


@unittest.skipUnless(HAS_TORCH, "PyTorch not installed")
class PipelineTemporalTest(unittest.TestCase):
    def test_temporal_candidate_and_saved_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            features = write_features_folder(base / "f")
            config = VideoPipelineConfig(
                baseline_models=FAST, temporal="on", min_improvement=0.0,
                temporal_config=VideoTemporalConfig(epochs=15, device="cpu",
                                                    holdout_fraction=0.0),
                save_model=True)
            result = run_video_pipeline(features, base / "o", config)
            report = result.report
            self.assertTrue(report["temporal"]["ran"])
            names = [e["name"] for e in report["selection"]["ranking"]]
            self.assertIn("temporal_gru", names)
            out = Path(result.output_dir)
            self.assertTrue((out / "temporal" / "temporal_report.json").is_file())
            self.assertTrue((out / "temporal" /
                             "comparison_with_baseline.json").is_file())
            _model, meta = load_video_pipeline_model(out / "final_model")
            self.assertEqual(meta["family"],
                             report["selection"]["chosen"]["family"])

    def test_temporal_preferred_when_clearly_better(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            features = write_features_folder(base / "f")
            config = VideoPipelineConfig(
                baseline_models=("majority", "logistic_regression"),
                feature_groups=("frame",), temporal="on",
                temporal_config=VideoTemporalConfig(epochs=25, device="cpu",
                                                    holdout_fraction=0.0))
            result = run_video_pipeline(features, base / "o", config)
            chosen = result.report["selection"]["chosen"]
            self.assertEqual(chosen["family"], "neural")
            self.assertEqual(len(result.submission), 5)
            self.assertIn("temporal_training", result.report["final_model"])


class PipelineRawEndToEndTest(unittest.TestCase):
    def test_raw_folder_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            rng = np.random.RandomState(0)
            for index in range(6):
                for label, step in (("slow", 1), ("fast", 6)):
                    frames = rng.randint(0, 40, (16, 32, 40, 3)).astype(np.uint8)
                    for t in range(16):
                        x = (t * step) % 32
                        frames[t, 8:16, x:x + 8] = 230
                    write_synthetic_avi(
                        base / "data" / "train" / label / f"{label}{index}.avi",
                        frames=frames)
            for index in range(2):
                write_synthetic_avi(base / "data" / "test" / f"t{index}.avi",
                                    frames=synthetic_frames(12, 40, 32,
                                                            seed=index))
            (base / "data" / "test" / "broken.avi").write_bytes(b"x" * 300)
            buffer = io.StringIO()
            with mock.patch.object(video_frames, "available_video_decoders",
                                   return_value=NO_DECODERS), \
                    redirect_stdout(buffer):
                code = main([str(base / "data"), "--output", str(base / "out"),
                             "--frame-size", "32", "--num-frames", "8",
                             "--models", "logistic_regression",
                             "--temporal", "off"])
            self.assertEqual(code, 0, buffer.getvalue())
            out = base / "out"
            report = json.loads((out / "pipeline_report.json").read_text())
            self.assertEqual(report["source_kind"], "raw")
            self.assertEqual(report["steps"][0]["step"], "frames_8_2")
            self.assertEqual(report["clips"]["test_without_features"], 1)
            submission = pd.read_csv(out / "submission.csv")
            self.assertEqual(sorted(submission["id"]),
                             ["broken.avi", "t0.avi", "t1.avi"])
            self.assertTrue((out / "frames" / "frames_manifest.csv").is_file())
            self.assertTrue((out / "features" / "features.csv").is_file())


if __name__ == "__main__":
    unittest.main()
