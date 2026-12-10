import io
import json
import re
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
from PIL import Image

from src.audio.audio_preprocessor import write_wav
from src.multimodal import (
    MultimodalFeatureConfig,
    MultimodalFeatureError,
    MultimodalPreprocessingConfig,
    extract_multimodal_features,
    feature_column,
    load_multimodal_features,
    prepare_multimodal_dataset,
    select_feature_columns,
)
from src.multimodal import multimodal_features as mmf
from src.multimodal.multimodal_features import (
    av_window_features,
    main,
    text_statistics,
)
from src.video import write_synthetic_avi

RATE = 8000
NAME = re.compile(r"^(text|image|audio|video|tab|av)__[0-9a-z_]+__[0-9a-z_]+$"
                  r"|^mask__[0-9a-z_]+(__[0-9a-z_]+)?$")


def snapshot(root):
    return {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in sorted(root.rglob("*")) if path.is_file()
    }


def build_prepared(base, edit=None):
    """Synthetic Phase 9.2 output: 10 train rows and 2 test rows."""
    root = base / "data"
    rows = []
    for index in range(12):
        (root / "img").mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (10, 6), (index * 20, 10, 200 - index * 10)).save(
            root / "img" / f"i{index}.png")
        (root / "aud").mkdir(exist_ok=True)
        write_wav(root / "aud" / f"a{index}.wav",
                  np.sin(np.arange(RATE) * 0.05 * (index + 1)) * 0.3, RATE)
        (root / "vid").mkdir(exist_ok=True)
        write_synthetic_avi(root / "vid" / f"v{index}.avi", width=8,
                            height=8, num_frames=10, fps=10.0, seed=index)
        rows.append({
            "id": f"s{index}",
            "caption": f"a {'cat' if index % 2 else 'dog'} picture number "
                       f"{index}",
            "image": f"img/i{index}.png",
            "audio": f"aud/a{index}.wav",
            "video": f"vid/v{index}.avi",
            "age": str(index),
            "colour": "red" if index % 3 else "blue",
            "label": "cat" if index % 2 else "dog",
            "split": "test" if index >= 10 else "train",
        })
    rows[10]["caption"] = "zebra unicorn"
    rows[11]["colour"] = "green"
    if edit:
        edit(rows)
    pd.DataFrame(rows).to_csv(root / "manifest.csv", index=False)
    config = MultimodalPreprocessingConfig(
        image_size=16, video_num_frames=4, video_frame_size=16,
        compress=False, missing_policy={"text": "mask", "tabular": "mask"})
    prepare_multimodal_dataset(
        root / "manifest.csv", base / "prepared", config,
        modality_columns={"text": "caption", "image": "image",
                          "audio": "audio", "video": "video",
                          "tabular": ["age", "colour"]},
        id_column="id", label_column="label", split_column="split")
    return base / "prepared"


class HelperTest(unittest.TestCase):
    def test_feature_column_and_text_statistics(self):
        self.assertEqual(feature_column("tabular", "Unit Price ($)", "value"),
                         "tab__unit_price__value")
        self.assertEqual(feature_column("image", "photo", "rgb_mean_r"),
                         "image__photo__rgb_mean_r")
        stats = dict(zip(mmf.TEXT_STATS, text_statistics("Ab 12!")))
        self.assertEqual(stats["char_count"], 6.0)
        self.assertEqual(stats["word_count"], 2.0)
        self.assertAlmostEqual(stats["upper_ratio"], 0.5)
        self.assertAlmostEqual(stats["digit_ratio"], 2 / 6)
        self.assertFalse(text_statistics("").any())

    def test_av_window_features(self):
        windows = np.zeros((4, 10))
        windows[1] = 0.5
        windows[3] = 1.0
        motion = np.array([0.0, 0.5, 0.0, 1.0])
        values = dict(zip(mmf.AV_FEATURES,
                          av_window_features(windows, motion, 1e-3)))
        self.assertAlmostEqual(values["rms_max"], 1.0)
        self.assertAlmostEqual(values["silent_window_ratio"], 0.5)
        self.assertAlmostEqual(values["rms_motion_corr"], 1.0)
        flat = av_window_features(windows, np.ones(4))
        self.assertEqual(flat[-1], 0.0)
        with self.assertRaises(MultimodalFeatureError):
            av_window_features(np.zeros(5))

    def test_config_validation(self):
        config = MultimodalFeatureConfig()
        json.dumps(config.to_dict())
        self.assertEqual(len(config.config_id), 16)
        bad = [
            {"modalities": ("smell",)},
            {"modalities": ()},
            {"missing_fill": "mean"},
            {"text_max_features": 0},
            {"text_ngram_range": (2, 1)},
            {"text_svd_components": 0},
            {"audio_n_mfcc": 50, "audio_n_mels": 40},
            {"hist_bins": 0},
            {"backbone": "resnet18"},
            {"backbone": "unknown", "backbone_weights": "w.pt"},
        ]
        for kwargs in bad:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(MultimodalFeatureError):
                    MultimodalFeatureConfig(**kwargs)


class ExtractTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.base = Path(cls.tmp.name)
        cls.prepared = build_prepared(cls.base)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def extract(self, name, config=None):
        return extract_multimodal_features(self.prepared, self.base / name,
                                           config)

    def test_uniform_table_and_train_only_state(self):
        before = snapshot(self.prepared)
        result = self.extract("feat")
        self.assertEqual(snapshot(self.prepared), before)
        self.assertTrue(result.state["inputs_unchanged"])
        table = result.features
        self.assertEqual(table.columns[:4].tolist(),
                         ["sample_id", "split", "label", "group_id"])
        names = [e["name"] for e in result.feature_manifest]
        self.assertEqual(table.columns[4:].tolist(), names)
        for name in names:
            self.assertRegex(name, NAME)
        self.assertEqual(len(table), 12)
        self.assertTrue(table.loc[table["split"] == "test",
                                  "label"].isna().all())
        modalities = result.state["features_by_modality"]
        for modality in ("text", "image", "audio", "video", "tabular",
                         "av", "mask"):
            self.assertGreater(modalities[modality], 0, modality)
        self.assertTrue(np.isfinite(
            table[names].to_numpy(dtype=float)).all())

        state = result.state["state"]
        self.assertEqual(state["fitted_on"], "train")
        self.assertFalse(state["uses_labels"])
        train_rows = int((table["split"] == "train").sum())
        self.assertEqual(state["scaler"]["n_rows"], train_rows)
        vocabulary = state["columns"]["caption"]["vocabulary"]
        self.assertIn("w:cat", vocabulary)
        self.assertNotIn("w:zebra", vocabulary)
        self.assertEqual(sorted(state["columns"]["colour"]["categories"]),
                         ["blue", "red"])
        test = table.set_index("sample_id")
        self.assertEqual(test.loc["s11", "tab__colour__is_other"], 1.0)
        self.assertEqual(test.loc["s11", "tab__colour__is_red"], 0.0)
        self.assertEqual(test.loc["s3", "tab__age__value"], 3.0)
        self.assertEqual(state["columns"]["audio"]["sample_rate"], 16000)
        self.assertIn("av__audio__video__rms_motion_corr", names)
        self.assertEqual(
            sorted(select_feature_columns(result.feature_manifest,
                                          "tabular")),
            ["tab__age__value", "tab__colour__is_blue",
             "tab__colour__is_other", "tab__colour__is_red"])
        self.assertEqual(result.columns_for(kind="mask"),
                         [n for n in names if n.startswith("mask__")])

        frame, manifest, saved = load_multimodal_features(result.output_dir)
        self.assertEqual(frame["sample_id"].tolist(),
                         table["sample_id"].tolist())
        self.assertEqual(manifest, result.feature_manifest)
        self.assertEqual(saved["phase"], "9.3")
        self.assertTrue(Path(result.paths["audit_log"]).is_file())

    def test_output_location_rules(self):
        with self.assertRaises(MultimodalFeatureError):
            extract_multimodal_features(self.prepared, self.prepared / "f")
        busy = self.base / "busy"
        busy.mkdir()
        (busy / "x.txt").write_text("x")
        with self.assertRaises(FileExistsError):
            extract_multimodal_features(self.prepared, busy)
        with self.assertRaises(MultimodalFeatureError):
            extract_multimodal_features(self.base / "data", self.base / "n")
        with self.assertRaises(TypeError):
            extract_multimodal_features(self.prepared, self.base / "n2", {})

    def test_svd_subset_and_nan_fill(self):
        result = self.extract("feat_svd", MultimodalFeatureConfig(
            modalities=("text", "tabular"), text_svd_components=3,
            missing_fill="nan"))
        names = [e["name"] for e in result.feature_manifest]
        self.assertIn("text__caption__svd_002", names)
        self.assertFalse(any("tfidf" in n for n in names))
        self.assertFalse(any(n.startswith(("image__", "audio__", "video__",
                                           "av__")) for n in names))
        self.assertEqual(result.state["state"]["columns"]["caption"]
                         ["svd_components"], 3)


class MissingAndBackboneTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.base = Path(cls.tmp.name)

        def edit(rows):
            rows[2]["caption"] = ""
            rows[4]["image"] = ""
            rows[5]["audio"] = ""
            rows[6]["age"] = ""

        cls.prepared = build_prepared(cls.base, edit)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_masked_modalities_use_fill_value(self):
        zero = extract_multimodal_features(self.prepared, self.base / "z")
        table = zero.features.set_index("sample_id")
        image_cols = select_feature_columns(zero.feature_manifest, "image")
        self.assertFalse(table.loc["s4", image_cols].any())
        self.assertEqual(table.loc["s4", "mask__image"], 0.0)
        self.assertEqual(table.loc["s4", "mask__image__image"], 0.0)
        self.assertEqual(table.loc["s3", "mask__image"], 1.0)
        av_cols = select_feature_columns(zero.feature_manifest, "av")
        self.assertFalse(table.loc["s5", av_cols].any())
        self.assertEqual(table.loc["s6", "tab__age__value"], 0.0)
        self.assertEqual(table.loc["s6", "mask__tab__age"], 0.0)
        text_cols = select_feature_columns(zero.feature_manifest, "text",
                                           kind="stats")
        self.assertFalse(table.loc["s2", text_cols].any())

        nan = extract_multimodal_features(
            self.prepared, self.base / "n",
            MultimodalFeatureConfig(missing_fill="nan"))
        table = nan.features.set_index("sample_id")
        self.assertTrue(table.loc["s4", image_cols].isna().all())
        self.assertTrue(np.isnan(table.loc["s6", "tab__age__value"]))
        self.assertIn("tab__age__value", nan.state["state"]["nan_columns"])

    def test_backbone_embeddings_with_fake_embedder(self):
        class FakeEmbedder:
            instances = []

            def __init__(self, name, weights_path, device="auto"):
                self.name, self.dim = name, 4
                self.weights_sha256 = "f" * 64
                self.closed = False
                FakeEmbedder.instances.append(self)

            def embed(self, frames):
                frames = np.asarray(frames, dtype=float)
                return np.tile(frames.mean(axis=(1, 2, 3))[:, None], (1, 4))

            def close(self):
                self.closed = True

        with mock.patch.object(mmf, "LocalBackboneEmbedder", FakeEmbedder):
            result = extract_multimodal_features(
                self.prepared, self.base / "emb", MultimodalFeatureConfig(
                    modalities=("image", "video"), backbone="resnet18",
                    backbone_weights="local.pt"))
        names = [e["name"] for e in result.feature_manifest]
        self.assertIn("image__image__emb_0003", names)
        self.assertIn("video__video__emb_0000_mean", names)
        self.assertEqual(result.state["state"]["backbone"]["dim"], 4)
        self.assertTrue(FakeEmbedder.instances[-1].closed)


class CliTest(unittest.TestCase):
    def test_main(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            prepared = build_prepared(base)
            buffer = io.StringIO()
            with redirect_stdout(buffer):
                code = main([str(prepared), "--output", str(base / "cli"),
                             "--modalities", "text,audio,tabular",
                             "--text-max-features", "8", "--n-mfcc", "5"])
            self.assertEqual(code, 0)
            self.assertIn("Multimodal features (Phase 9.3)",
                          buffer.getvalue())
            state = json.loads((base / "cli" / "feature_state.json")
                               .read_text(encoding="utf-8"))
            self.assertEqual(state["config"]["audio_n_mfcc"], 5)
            self.assertLessEqual(
                state["state"]["columns"]["caption"]["vocabulary_size"], 8)


if __name__ == "__main__":
    unittest.main()
