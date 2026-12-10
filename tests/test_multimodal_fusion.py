import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

from src.multimodal import (
    MultimodalFeatureConfig,
    MultimodalFusionConfig,
    MultimodalFusionError,
    extract_multimodal_features,
    modality_feature_groups,
    modality_presence,
    run_multimodal_fusion,
)
from src.multimodal import multimodal_fusion as mmfu
from src.multimodal.multimodal_fusion import format_fusion_summary, main

ROWS = 90


def snapshot(root):
    return {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in sorted(root.rglob("*")) if path.is_file()
    }


def write_feature_folder(folder, seed=0, edit=None):
    """Synthetic Phase 9.3 folder.

    ``text`` carries a strong label signal, ``image`` a weak one, ``audio``
    is pure noise. Some rows miss text or image (features 0, masks 0).
    """
    rng = np.random.default_rng(seed)
    labels = np.array(["cat", "dog", "owl"])[np.arange(ROWS) % 3]
    split = np.array(["train"] * 60 + ["valid"] * 18 + ["test"] * 12)
    code = np.arange(ROWS) % 3
    data = {
        "sample_id": [f"s{i:03d}" for i in range(ROWS)],
        "split": split,
        "label": np.where(split == "test", "", labels),
        "group_id": [f"group_{i}" for i in range(ROWS)],
    }
    text = np.eye(3)[code] * 3.0 + rng.normal(0, 0.3, (ROWS, 3))
    image = np.eye(3)[code] * 0.5 + rng.normal(0, 1.0, (ROWS, 3))
    audio = rng.normal(0, 1.0, (ROWS, 4))
    text_mask = np.ones(ROWS)
    text_mask[[5, 80, 84]] = 0
    image_mask = np.ones(ROWS)
    image_mask[[7, 80, 85]] = 0
    audio_mask = np.ones(ROWS)
    audio_mask[80] = 0
    text[text_mask == 0] = 0.0
    image[image_mask == 0] = 0.0
    audio[audio_mask == 0] = 0.0
    manifest = []

    def add(name, values, modality, column, kind):
        data[name] = values
        manifest.append({"name": name, "modality": modality,
                         "column": column, "kind": kind})

    for i in range(3):
        add(f"text__caption__tfidf_{i:04d}", text[:, i], "text", "caption",
            "tfidf")
    for i in range(3):
        add(f"image__photo__rgb_mean_{'rgb'[i]}", image[:, i], "image",
            "photo", "handcrafted")
    for i in range(4):
        add(f"audio__clip__mfcc_{i:02d}_mean", audio[:, i], "audio", "clip",
            "handcrafted")
    add("tab__colour__is_red", rng.integers(0, 2, ROWS).astype(float),
        "tabular", "colour", "onehot")
    for modality, mask in (("text", text_mask), ("image", image_mask),
                           ("audio", audio_mask),
                           ("tabular", np.ones(ROWS))):
        add(f"mask__{modality}", mask, "mask", modality, "mask")
    add("mask__text__caption", text_mask, "mask", "caption", "mask")
    add("mask__image__photo", image_mask, "mask", "photo", "mask")
    add("mask__tab__colour", np.ones(ROWS), "mask", "colour", "mask")
    frame = pd.DataFrame(data)
    if edit:
        frame, manifest = edit(frame, manifest)
    folder.mkdir(parents=True)
    frame.to_csv(folder / "features.csv", index=False)
    (folder / "feature_manifest.json").write_text(json.dumps(manifest))
    (folder / "feature_state.json").write_text(json.dumps(
        {"phase": "9.3", "missing_fill": "zero"}))
    return folder


FAST = {"models": ("logistic_regression",), "oof_folds": 3}


class HelpersAndConfigTest(unittest.TestCase):
    def test_config_validation(self):
        config = MultimodalFusionConfig()
        json.dumps(config.to_dict())
        bad = [
            {"models": ()},
            {"models": ("xgboost",)},
            {"late_model": "majority"},
            {"late_methods": ("median",)},
            {"metrics": ("auc",)},
            {"primary_metric": "balanced_accuracy"},
            {"oof_folds": 1},
            {"min_modality_train_rows": 1},
            {"C": -1.0},
        ]
        for kwargs in bad:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(MultimodalFusionError):
                    MultimodalFusionConfig(**kwargs)

    def test_groups_and_presence(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = write_feature_folder(Path(tmp) / "f")
            table = pd.read_csv(folder / "features.csv")
            manifest = json.loads((folder / "feature_manifest.json")
                                  .read_text())
        groups, masks = modality_feature_groups(manifest)
        self.assertEqual(sorted(groups), ["audio", "image", "tabular",
                                          "text"])
        self.assertEqual(len(groups["audio"]), 4)
        self.assertEqual(masks["text"], ["mask__text", "mask__text__caption"])
        self.assertEqual(masks["tabular"],
                         ["mask__tabular", "mask__tab__colour"])
        self.assertEqual(modality_feature_groups(manifest, False)[1], {})
        presence = modality_presence(table, manifest)
        self.assertFalse(presence["text"][5])
        self.assertTrue(presence["text"][6])
        self.assertFalse(presence["audio"][80])
        self.assertTrue(presence["tabular"].all())


class FusionRunTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)
        self.folder = write_feature_folder(self.base / "features")

    def tearDown(self):
        self.tmp.cleanup()

    def test_experiments_outputs_and_read_only_input(self):
        before = snapshot(self.folder)
        result = run_multimodal_fusion(
            self.folder, self.base / "out", MultimodalFusionConfig(**FAST))
        self.assertEqual(snapshot(self.folder), before)
        names = set(result.results["experiment"])
        expected = {"majority", "early:logistic_regression", "late_mean",
                    "late_weighted", "late_stacking", "only:text",
                    "drop:text", "only_model:audio", "missing:text",
                    "missing:image"}
        self.assertTrue(expected <= names, expected - names)
        scores = result.results.set_index("experiment")["macro_f1"]
        self.assertGreater(scores["early:logistic_regression"],
                           scores["majority"] + 0.3)
        self.assertGreater(scores["only:text"], scores["only:audio"])
        self.assertGreater(scores["late_stacking"], scores["majority"])
        self.assertLess(scores["missing:text"],
                        scores["early:logistic_regression"])
        report = result.report
        self.assertEqual(report["fitted_on"], "train")
        self.assertEqual(report["evaluated_on"], "valid")
        self.assertTrue(report["best_is_optimistic"])
        self.assertGreater(report["drop_modality_delta"]["text"], 0.2)
        self.assertGreater(report["late_weights"]["text"],
                           report["late_weights"]["audio"])
        self.assertEqual(report["rows"], {"train": 60, "valid": 18,
                                          "test": 12})
        self.assertEqual(report["modality_presence"]["text"]["train"], 59)
        for path in result.paths.values():
            self.assertTrue(Path(path).is_file(), path)
        self.assertEqual(len(result.test_predictions), 12)
        self.assertNotIn("label", result.test_predictions.columns)
        self.assertEqual(len(result.valid_predictions), 18)
        probs = result.valid_predictions[["prob_cat", "prob_dog",
                                          "prob_owl"]].to_numpy()
        np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-6)
        self.assertIn("Phase 9.4", format_fusion_summary(result))
        with self.assertRaises(FileExistsError):
            run_multimodal_fusion(self.folder, self.base / "out")

    def test_valid_labels_do_not_change_fitted_models(self):
        def shuffle(frame, manifest):
            valid = frame["split"] == "valid"
            frame.loc[valid, "label"] = frame.loc[valid, "label"].iloc[::-1]
            return frame, manifest

        other = write_feature_folder(self.base / "features2", edit=shuffle)
        config = MultimodalFusionConfig(**FAST)
        first = run_multimodal_fusion(self.folder, self.base / "a", config)
        second = run_multimodal_fusion(other, self.base / "b", config)
        for name in ("early:logistic_regression", "late_mean",
                     "late_weighted", "late_stacking"):
            np.testing.assert_allclose(first.probabilities[name]["test"],
                                       second.probabilities[name]["test"])
        self.assertEqual(first.report["late_weights"],
                         second.report["late_weights"])

    def test_missing_modalities_in_late_fusion(self):
        result = run_multimodal_fusion(
            self.folder, self.base / "out",
            MultimodalFusionConfig(late_methods=("mean",), ablation=False,
                                   missing_robustness=False, **FAST))
        table = pd.read_csv(self.folder / "features.csv")
        test_ids = table.loc[table["split"] == "test", "sample_id"].tolist()
        late = result.probabilities["late_mean"]["test"]
        tabular_only = result.probabilities["only_model:tabular"]["test"]
        row = test_ids.index("s080")     # only tabular is present
        np.testing.assert_allclose(late[row], tabular_only[row])
        text_model = result.probabilities["only_model:text"]["test"]
        full = test_ids.index("s081")
        self.assertFalse(np.allclose(late[full], text_model[full]))

        def drop_all(frame, manifest):
            frame.loc[frame["sample_id"] == "s082",
                      [c for c in frame.columns if c.startswith("mask__")]
                      ] = 0.0
            return frame, manifest

        folder = write_feature_folder(self.base / "f3", edit=drop_all)
        result = run_multimodal_fusion(
            folder, self.base / "out3",
            MultimodalFusionConfig(late_methods=("mean",), ablation=False,
                                   missing_robustness=False, **FAST))
        late = result.probabilities["late_mean"]["test"]
        np.testing.assert_allclose(late[test_ids.index("s082")],
                                   [1 / 3, 1 / 3, 1 / 3])

    def test_lightgbm_optional(self):
        with mock.patch.object(mmfu, "lightgbm_available",
                               return_value=False):
            result = run_multimodal_fusion(
                self.folder, self.base / "nolgb", MultimodalFusionConfig(
                    models=("logistic_regression", "lightgbm"),
                    late_model="lightgbm", oof_folds=3, ablation=False))
        self.assertIn("lightgbm_not_installed:skipped", result.warnings)
        self.assertEqual(result.report["late_model"], "logistic_regression")
        self.assertNotIn("early:lightgbm", set(result.results["experiment"]))
        if mmfu.lightgbm_available():
            result = run_multimodal_fusion(
                self.folder, self.base / "lgb", MultimodalFusionConfig(
                    models=("lightgbm",), oof_folds=3, ablation=False,
                    missing_robustness=False, n_estimators=30))
            self.assertIn("early:lightgbm", set(result.results["experiment"]))

    def test_errors(self):
        with self.assertRaises(MultimodalFusionError):
            run_multimodal_fusion(self.folder, self.folder / "inside")
        with self.assertRaises(MultimodalFusionError):
            run_multimodal_fusion(self.base / "missing", self.base / "o1")
        with self.assertRaises(TypeError):
            run_multimodal_fusion(self.folder, self.base / "o2", {})

        def no_valid(frame, manifest):
            frame.loc[frame["split"] == "valid", "split"] = "train"
            return frame, manifest

        folder = write_feature_folder(self.base / "nv", edit=no_valid)
        with self.assertRaises(MultimodalFusionError):
            run_multimodal_fusion(folder, self.base / "o3")

        def one_class(frame, manifest):
            frame.loc[frame["split"] != "test", "label"] = "cat"
            return frame, manifest

        folder = write_feature_folder(self.base / "oc", edit=one_class)
        with self.assertRaises(MultimodalFusionError):
            run_multimodal_fusion(folder, self.base / "o4")


class IntegrationAndCliTest(unittest.TestCase):
    def test_phase_9_2_to_9_4_and_cli(self):
        from tests.test_multimodal_features import build_prepared

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            prepared = build_prepared(base)
            extract_multimodal_features(
                prepared, base / "features",
                MultimodalFeatureConfig(modalities=("text", "audio",
                                                    "tabular")))
            buffer = io.StringIO()
            with redirect_stdout(buffer):
                code = main([str(base / "features"), "--output",
                             str(base / "fusion"), "--models",
                             "logistic_regression", "--folds", "2"])
            self.assertEqual(code, 0)
            self.assertIn("Multimodal fusion baselines (Phase 9.4)",
                          buffer.getvalue())
            report = json.loads((base / "fusion" / "fusion_report.json")
                                .read_text(encoding="utf-8"))
            self.assertEqual(report["phase"], "9.4")
            self.assertEqual(sorted(report["modalities"]),
                             ["audio", "tabular", "text"])


if __name__ == "__main__":
    unittest.main()
