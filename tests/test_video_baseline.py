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
    FEATURE_GROUPS,
    VideoBaselineError,
    VideoFrameConfig,
    extract_video_features,
    format_video_baseline_summary,
    impute_with_train_median,
    load_video_feature_table,
    prepare_video_frames,
    run_feature_group_ablation,
    run_video_baseline_folder,
    run_video_baselines,
    select_feature_groups,
    write_synthetic_avi,
)
from src.video import video_frames
from src.video.video_baseline import group_counts, main


NO_DECODERS = {"av": False, "cv2": False, "ffmpeg": False, "builtin": True}
FAST = ("logistic_regression", "random_forest")


def synthetic_feature_table(seed=0, n_train=24, n_valid=8, n_test=5):
    """8.3-like table: motion separates the classes, frame is noise."""
    rng = np.random.RandomState(seed)
    rows = []
    splits = (["train"] * n_train + ["valid"] * n_valid + ["test"] * n_test)
    for index, split in enumerate(splits):
        label = "fast" if index % 2 else "slow"
        motion = (1.0 if label == "fast" else 0.0) + rng.normal(0, 0.1)
        rows.append({
            "row": index, "segment": 0, "split": split,
            "label": "" if split == "test" else label,
            "relative_path": f"{split}/{label}/{index}.avi",
            "frames_path": f"frames/{index}.npz",
            "sha256": f"{index:064x}", "sequence_path": "",
            "frame_luma_mean_mean": rng.normal(),
            "frame_luma_std_mean": rng.normal(),
            "motion_diff_mean_mean": motion,
            "motion_diff_mean_max": motion * 2,
            "clip_duration_seconds": 2.0 + rng.rand(),
            "clip_num_frames": 8.0,
        })
    table = pd.DataFrame(rows)
    names = [c for c in table.columns if c.split("_")[0] in
             ("frame", "motion", "clip")]
    return table, names


def write_feature_folder(folder, table, names, phase="8.3"):
    folder.mkdir(parents=True)
    table.to_csv(folder / "features.csv", index=False)
    (folder / "feature_names.json").write_text(json.dumps(names))
    (folder / "feature_state.json").write_text(json.dumps(
        {"phase": phase, "config_id": "abc", "feature_count": len(names),
         "backbone": None}))


class FeatureSelectionTest(unittest.TestCase):
    def setUp(self):
        self.table, self.names = synthetic_feature_table()

    def test_groups(self):
        self.assertEqual(FEATURE_GROUPS,
                         ("frame", "motion", "clip", "embedding"))
        self.assertEqual(select_feature_groups(self.names), self.names)
        self.assertEqual(select_feature_groups(self.names, "motion"),
                         ["motion_diff_mean_mean", "motion_diff_mean_max"])
        self.assertEqual(len(select_feature_groups(
            self.names, ["frame", "clip"])), 4)
        counts = group_counts(self.names + ["emb_0000_mean", "x"])
        self.assertEqual(counts, {"frame": 2, "motion": 2, "clip": 2,
                                  "embedding": 1, "other": 1})
        for bad in (["audio"], [], "embedding"):
            with self.subTest(bad=bad):
                with self.assertRaises(VideoBaselineError):
                    select_feature_groups(self.names, bad)

    def test_imputation_uses_train_only(self):
        table = self.table.copy()
        table.loc[0, "clip_duration_seconds"] = np.nan
        table.loc[30, "clip_duration_seconds"] = np.inf
        table.loc[35, "frame_luma_mean_mean"] = np.nan
        # a huge valid/test value must not move the fill value
        table.loc[table["split"] != "train", "clip_duration_seconds"] = 999.0
        table.loc[30, "clip_duration_seconds"] = np.nan
        table["frame_luma_std_mean"] = np.where(
            table["split"] == "train", np.nan, 1.0)
        filled, kept, info = impute_with_train_median(table, self.names)
        train = table[table["split"] == "train"]
        expected = float(np.nanmedian(train["clip_duration_seconds"]))
        imputed = info["imputed_columns"]
        self.assertAlmostEqual(imputed["clip_duration_seconds"]["value"],
                               expected)
        self.assertEqual(imputed["clip_duration_seconds"]["rows"],
                         {"train": 1, "valid": 1})
        self.assertEqual(imputed["frame_luma_mean_mean"]["rows"],
                         {"test": 1})
        self.assertEqual(info["dropped_columns"], ["frame_luma_std_mean"])
        self.assertNotIn("frame_luma_std_mean", kept)
        self.assertTrue(np.isfinite(filled[kept].to_numpy(float)).all())
        self.assertTrue(np.isnan(table.loc[0, "clip_duration_seconds"]))
        with self.assertRaises(VideoBaselineError):
            impute_with_train_median(table[table["split"] != "train"],
                                     self.names)


class VideoBaselineRunTest(unittest.TestCase):
    def setUp(self):
        self.table, self.names = synthetic_feature_table()

    def test_run_and_summary(self):
        table = self.table.copy()
        table.loc[3, "clip_duration_seconds"] = np.nan
        run = run_video_baselines(table, self.names, models=FAST)
        summary = run.summary
        self.assertEqual(summary["phase"], "8.4")
        self.assertEqual(summary["base_phase"], "7.4")
        self.assertEqual(run.comparison["phase"], "8.4")
        models = [e["model"] for e in summary["ranking"]]
        self.assertEqual(sorted(models),
                         ["logistic_regression", "majority", "random_forest"])
        best = run.recommended
        self.assertEqual(best.report["phase"], "8.4")
        self.assertEqual(best.report["task"], "video_classification_baseline")
        self.assertGreater(best.report["validation"]["metrics"]["accuracy"],
                           0.8)
        self.assertTrue(summary["recommendation"]["beats_reference"])
        self.assertEqual(
            summary["video"]["imputation"]["imputed_columns"]
            ["clip_duration_seconds"]["rows"], {"train": 1})
        self.assertEqual(summary["leakage_guards"]["test_labels_used"],
                         False)
        self.assertEqual(summary["recommended_model"]["test_rows"], 5)
        self.assertIn("confusion_matrix", summary["recommended_model"])
        self.assertIsNone(run.ablation)
        self.assertIn("Phase 8.4", format_video_baseline_summary(summary))

    def test_test_labels_never_used(self):
        table = self.table.copy()
        base = run_video_baselines(table, self.names,
                                   models=("logistic_regression",))
        table.loc[table["split"] == "test", "label"] = "slow"
        again = run_video_baselines(table, self.names,
                                    models=("logistic_regression",))
        a = base.recommended.test_predictions["prediction"].tolist()
        b = again.recommended.test_predictions["prediction"].tolist()
        self.assertEqual(a, b)
        self.assertTrue(any("blanked" in w for w in
                            again.recommended.report["warnings"]))

    def test_feature_groups_and_ablation(self):
        run = run_video_baselines(self.table, self.names,
                                  models=("logistic_regression",),
                                  feature_groups=["frame"], ablation=True)
        self.assertEqual(run.recommended.report["n_features"], 2)
        self.assertEqual(run.summary["video"]["feature_groups_requested"],
                         ["frame"])
        groups = [e["groups"] for e in run.ablation["ranking"]]
        self.assertEqual(sorted(groups), ["all", "frame"])
        ablation = run_feature_group_ablation(self.table, self.names,
                                              model="random_forest")
        ranking = {e["groups"]: e for e in ablation["ranking"]}
        self.assertEqual(set(ranking), {"all", "frame", "motion", "clip"})
        self.assertGreater(ranking["motion"]["metrics"]["accuracy"],
                           ranking["clip"]["metrics"]["accuracy"])
        with self.assertRaises(VideoBaselineError):
            run_feature_group_ablation(self.table, self.names, model="knn")

    def test_errors(self):
        with self.assertRaises(TypeError):
            run_video_baselines(self.table.to_dict(), self.names)
        no_valid = self.table[self.table["split"] != "valid"]
        with self.assertRaises(ValueError):
            run_video_baselines(no_valid, self.names, models=FAST)


class VideoBaselineFolderTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)
        self.table, self.names = synthetic_feature_table()
        self.features = self.base / "features"
        write_feature_folder(self.features, self.table, self.names)

    def tearDown(self):
        self.tmp.cleanup()

    def test_folder_artifacts(self):
        before = (self.features / "features.csv").read_bytes()
        run = run_video_baseline_folder(self.features, self.base / "out",
                                        models=FAST, ablation=True)
        out = self.base / "out"
        for name in ("comparison.json", "video_baseline_summary.json",
                     "confusion_matrix.csv", "per_class_report.csv",
                     "feature_group_ablation.json",
                     "logistic_regression/baseline_report.json",
                     "logistic_regression/valid_predictions.csv",
                     "logistic_regression/test_predictions.csv",
                     "majority/baseline_report.json"):
            self.assertTrue((out / name).is_file(), name)
        summary = json.loads((out / "video_baseline_summary.json")
                             .read_text())
        self.assertEqual(summary["features"]["config_id"], "abc")
        cm = pd.read_csv(out / "confusion_matrix.csv", index_col=0)
        self.assertEqual(int(cm.to_numpy().sum()), 8)
        per_class = pd.read_csv(out / "per_class_report.csv")
        self.assertEqual(sorted(per_class["label"]), ["fast", "slow"])
        test = pd.read_csv(out / "logistic_regression" /
                           "test_predictions.csv")
        self.assertEqual(len(test), 5)
        self.assertIn("relative_path", test.columns)
        self.assertEqual((self.features / "features.csv").read_bytes(),
                         before)
        self.assertIn("summary", run.paths)

    def test_guards(self):
        out = self.base / "busy"
        out.mkdir()
        (out / "x.txt").write_text("x")
        with self.assertRaises(FileExistsError):
            run_video_baseline_folder(self.features, out, models=FAST)
        audio = self.base / "audio_features"
        write_feature_folder(audio, self.table, self.names, phase="7.3")
        with self.assertRaises(VideoBaselineError):
            load_video_feature_table(audio)
        with self.assertRaises(FileNotFoundError):
            load_video_feature_table(self.base / "missing")

    def test_cli(self):
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            code = main([str(self.features), "--output",
                         str(self.base / "cli"), "--models",
                         "logistic_regression", "--feature-groups",
                         "motion,clip", "--ablation"])
        self.assertEqual(code, 0)
        text = buffer.getvalue()
        self.assertIn("Video baseline (Phase 8.4)", text)
        self.assertIn("Feature-group ablation", text)
        errors = io.StringIO()
        with redirect_stdout(io.StringIO()), redirect_stderr(errors):
            code = main([str(self.features), "--output",
                         str(self.base / "cli2"), "--feature-groups",
                         "audio"])
        self.assertEqual(code, 2)
        self.assertIn("ERROR", errors.getvalue())


class VideoBaselineEndToEndTest(unittest.TestCase):
    """8.2 frames -> 8.3 features -> 8.4 baseline, built-in decoder only."""

    def test_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            rng = np.random.RandomState(0)
            for index in range(5):
                for label, step in (("slow", 1), ("fast", 6)):
                    frames = rng.randint(0, 40, (16, 32, 40, 3)).astype(
                        np.uint8)
                    for t in range(16):
                        x = (t * step) % 32
                        frames[t, 8:16, x:x + 8] = 230
                    write_synthetic_avi(
                        base / "data" / "train" / label / f"{index}.avi",
                        frames=frames)
            with mock.patch.object(video_frames, "available_video_decoders",
                                   return_value=NO_DECODERS):
                prepare_video_frames(base / "data", base / "frames",
                                     config=VideoFrameConfig(frame_size=32,
                                                             num_frames=8))
            extract_video_features(base / "frames", base / "features")
            run = run_video_baseline_folder(
                base / "features", base / "baseline",
                models=("logistic_regression",))
            self.assertEqual(run.summary["features"]["phase"], "8.3")
            self.assertEqual(run.summary["recommended_model"]["test_rows"],
                             None)
            self.assertTrue((base / "baseline" / "comparison.json").is_file())


if __name__ == "__main__":
    unittest.main()
