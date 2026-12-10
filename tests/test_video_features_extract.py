import importlib.util
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

from src.video import (
    VideoFeatureConfig,
    VideoFeatureError,
    VideoFrameConfig,
    extract_video_features,
    fit_feature_scaler,
    format_features_summary,
    load_sequence,
    prepare_video_frames,
    synthetic_frames,
    write_synthetic_avi,
)
from src.video import video_frames
from src.video.video_features import LocalBackboneEmbedder, main


NO_DECODERS = {"av": False, "cv2": False, "ffmpeg": False, "builtin": True}
HAS_TORCHVISION = (importlib.util.find_spec("torch") is not None
                   and importlib.util.find_spec("torchvision") is not None)


def snapshot(root):
    return {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in sorted(root.rglob("*")) if path.is_file()
    }


def moving_frames(count, width, height, seed, step):
    """A bright square moving ``step`` pixels per frame on a noisy floor."""
    rng = np.random.RandomState(seed)
    frames = rng.randint(0, 40, (count, height, width, 3)).astype(np.uint8)
    for index in range(count):
        x = (index * step) % max(width - 8, 1)
        frames[index, 8:16, x:x + 8] = 230
    return frames


class VideoFeatureExtractionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.base = Path(cls.tmp.name)
        cls.root = cls.base / "data"
        for index in range(6):
            write_synthetic_avi(
                cls.root / "train" / "slow" / f"s{index}.avi",
                frames=moving_frames(20, 40, 32, index, 1))
            write_synthetic_avi(
                cls.root / "train" / "fast" / f"f{index}.avi",
                frames=moving_frames(20, 40, 32, 30 + index, 6),
                codec="mjpeg")
        for index in range(3):
            write_synthetic_avi(
                cls.root / "test" / "slow" / f"t{index}.avi",
                frames=moving_frames(16, 40, 32, 60 + index, 3))
        with mock.patch.object(video_frames, "available_video_decoders",
                               return_value=NO_DECODERS):
            cls.prepared = prepare_video_frames(
                cls.root, cls.base / "frames",
                config=VideoFrameConfig(frame_size=32, num_frames=8))
        cls.frames_dir = cls.base / "frames"
        cls.frames_before = snapshot(cls.frames_dir)
        cls.result = extract_video_features(cls.frames_dir,
                                            cls.base / "features")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_outputs_and_state(self):
        result = self.result
        out = Path(result.output_dir)
        for name in ("features.csv", "feature_names.json",
                     "feature_matrix.npz", "feature_scaler.json",
                     "failures.csv", "feature_state.json",
                     "audit_log.jsonl"):
            self.assertTrue((out / name).is_file(), name)
        state = json.loads((out / "feature_state.json").read_text())
        self.assertEqual(state["phase"], "8.3")
        self.assertEqual(state["frames_state"]["phase"], "8.2")
        self.assertEqual(state["counts"]["clips"], 15)
        self.assertEqual(state["counts"]["failures"], 0)
        self.assertEqual(state["counts"]["by_split"]["test"], 3)
        self.assertIsNone(state["backbone"])
        self.assertEqual(state["feature_groups"]["embedding"], 0)
        self.assertEqual(len(state["sequence_feature_names"]), 56)
        self.assertEqual(state["config_id"], VideoFeatureConfig().config_id)
        self.assertIn("Phase 8.3", format_features_summary(result))
        self.assertEqual(snapshot(self.frames_dir), self.frames_before)

    def test_feature_table(self):
        table = pd.read_csv(Path(self.result.output_dir) / "features.csv",
                            keep_default_na=False)
        names = json.loads((Path(self.result.output_dir)
                            / "feature_names.json").read_text())
        self.assertEqual(list(table.columns[:8]),
                         ["row", "segment", "split", "label",
                          "relative_path", "frames_path", "sha256",
                          "sequence_path"])
        self.assertEqual(list(table.columns[8:]), names)
        self.assertTrue((table["segment"] == 0).all())
        test_rows = table[table["split"] == "test"]
        self.assertEqual(len(test_rows), 3)
        self.assertTrue((test_rows["label"] == "").all())
        self.assertEqual(set(table.loc[table["split"] != "test", "label"]),
                         {"slow", "fast"})
        values = table[names].apply(pd.to_numeric)
        self.assertFalse(values.drop(columns=["clip_duration_seconds"])
                         .isna().any().any())
        motion = values["motion_diff_mean_mean"]
        labels = table["label"]
        self.assertGreater(motion[labels == "fast"].mean(),
                           motion[labels == "slow"].mean())
        self.assertTrue((values["clip_num_frames"] == 8).all())
        self.assertTrue(np.allclose(values["clip_aspect_ratio"], 40 / 32))

    def test_scaler_uses_train_rows_only(self):
        table = self.result.features
        names = self.result.feature_names
        scaler = self.result.scaler
        train = table[table["split"] == "train"]
        self.assertEqual(scaler["fitted_on"], "train")
        self.assertEqual(scaler["n_rows"], len(train))
        np.testing.assert_allclose(
            scaler["mean"],
            np.nan_to_num(train[names].to_numpy(float).mean(axis=0)),
            rtol=1e-6, atol=1e-9)
        shifted = table.copy()
        shifted.loc[shifted["split"] != "train", names] += 1000.0
        again = fit_feature_scaler(shifted, names)
        np.testing.assert_allclose(again["mean"], scaler["mean"])
        self.assertIsNone(fit_feature_scaler(
            table[table["split"] == "test"], names))

    def test_sequences(self):
        table = self.result.features
        first = table.iloc[0]
        data = load_sequence(self.result.output_dir, first["sequence_path"])
        self.assertEqual(data["sequence"].shape, (8, 56))
        self.assertEqual(data["sequence"].dtype, np.float32)
        self.assertEqual(data["embeddings"].size, 0)
        with self.assertRaises(VideoFeatureError):
            load_sequence(self.result.output_dir, "../frames/x.npz")

    def test_audit_log(self):
        lines = (Path(self.result.output_dir) / "audit_log.jsonl"
                 ).read_text().splitlines()
        events = [json.loads(line)["action"] for line in lines]
        self.assertIn("frames_cache_read", events)
        self.assertIn("scaler_statistics", events)
        self.assertIn("artifacts_written", events)

    def test_stage7_baseline_reads_output(self):
        from src.audio.audio_baseline import (load_feature_table,
                                              run_audio_baselines)
        table, names, state = load_feature_table(self.result.output_dir)
        self.assertEqual(state["phase"], "8.3")
        self.assertEqual(len(names), len(self.result.feature_names))
        results, comparison = run_audio_baselines(
            table, names, models=("logistic_regression",))
        self.assertEqual(comparison["selection_split"], "valid")
        self.assertEqual(len(comparison["ranking"]), 2)

    def test_guards(self):
        out = self.base / "guard"
        out.mkdir()
        (out / "keep.txt").write_text("x")
        with self.assertRaises(FileExistsError):
            extract_video_features(self.frames_dir, out)
        with self.assertRaises(VideoFeatureError):
            extract_video_features(self.frames_dir, self.frames_dir)
        with self.assertRaises(TypeError):
            extract_video_features(self.frames_dir, self.base / "g2",
                                   config={})
        with self.assertRaises(FileNotFoundError):
            extract_video_features(self.base / "missing", self.base / "g3")

    def test_options_and_failures(self):
        manifest = self.frames_dir / "frames_manifest.csv"
        copy = self.base / "frames_copy"
        import shutil
        shutil.copytree(self.frames_dir, copy)
        table = pd.read_csv(copy / "frames_manifest.csv")
        (copy / table.loc[0, "frames_path"]).unlink()
        config = VideoFeatureConfig(grid=2, hist_bins=4,
                                    frame_stats=("mean",),
                                    motion_stats=("max",),
                                    save_sequences=False)
        result = extract_video_features(copy, self.base / "opt", config)
        self.assertEqual(len(result.failures), 1)
        self.assertEqual(len(result.features), 14)
        self.assertTrue((result.features["sequence_path"] == "").all())
        self.assertFalse((self.base / "opt" / "sequences").exists())
        self.assertNotEqual(result.state["config_id"],
                            self.result.state["config_id"])
        self.assertTrue(manifest.is_file())

    def test_cli(self):
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            code = main([str(self.frames_dir), "--output",
                         str(self.base / "cli"), "--grid", "2",
                         "--no-sequences"])
        self.assertEqual(code, 0)
        self.assertIn("Video clip features", buffer.getvalue())
        state = json.loads((self.base / "cli" / "feature_state.json")
                           .read_text())
        self.assertEqual(state["config"]["grid"], 2)
        with self.assertRaises(SystemExit):
            with redirect_stdout(io.StringIO()), mock.patch(
                    "sys.stderr", io.StringIO()):
                main([str(self.frames_dir), "--output",
                      str(self.base / "cli2"), "--backbone", "vit"])

    def test_backbone_needs_existing_local_file(self):
        config = VideoFeatureConfig(backbone="resnet18",
                                    backbone_weights=str(self.base / "no.pt"))
        with self.assertRaises(VideoFeatureError):
            extract_video_features(self.frames_dir, self.base / "nb", config)
        self.assertFalse((self.base / "nb").exists())


@unittest.skipUnless(HAS_TORCHVISION, "torch and torchvision not installed")
class LocalBackboneTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from torchvision import models

        cls.tmp = tempfile.TemporaryDirectory()
        cls.base = Path(cls.tmp.name)
        torch.manual_seed(0)
        model = models.mobilenet_v3_small(weights=None, num_classes=3)
        cls.weights = cls.base / "stage5_checkpoint.pt"
        torch.save({"format_version": 1, "model_id": "mobilenet_v3_small",
                    "model_state_dict": model.state_dict()}, cls.weights)
        cls.plain = cls.base / "plain.pt"
        torch.save({"module." + k: v for k, v in model.state_dict().items()},
                   cls.plain)
        cls.bad = cls.base / "bad.pt"
        torch.save({"foo": torch.zeros(2)}, cls.bad)
        root = cls.base / "data"
        for index in range(3):
            for label, step in (("a", 1), ("b", 5)):
                write_synthetic_avi(
                    root / "train" / label / f"{label}{index}.avi",
                    frames=moving_frames(10, 32, 24, index + step * 10,
                                         step))
        write_synthetic_avi(root / "test" / "x.avi",
                            frames=synthetic_frames(10, 32, 24, seed=99))
        with mock.patch.object(video_frames, "available_video_decoders",
                               return_value=NO_DECODERS):
            prepare_video_frames(root, cls.base / "frames",
                                 config=VideoFrameConfig(frame_size=32,
                                                         num_frames=4))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_embedder_formats(self):
        frames = synthetic_frames(3, 32, 32, seed=1)
        for path in (self.weights, self.plain):
            embedder = LocalBackboneEmbedder("mobilenet_v3_small", path,
                                             device="cpu", size=32,
                                             batch_size=2)
            output = embedder.embed(frames)
            self.assertEqual(output.shape, (3, 576))
            self.assertTrue(np.all(np.isfinite(output)))
            self.assertEqual(len(embedder.weights_sha256), 64)
            embedder.close()
        with self.assertRaises(VideoFeatureError):
            LocalBackboneEmbedder("mobilenet_v3_small", self.bad,
                                  device="cpu")
        with self.assertRaises(VideoFeatureError):
            LocalBackboneEmbedder("resnet18", self.weights, device="cpu")

    def test_extract_with_backbone(self):
        config = VideoFeatureConfig(backbone="mobilenet_v3_small",
                                    backbone_weights=str(self.weights),
                                    embedding_size=32, device="cpu",
                                    embedding_normalize="train")
        result = extract_video_features(self.base / "frames",
                                        self.base / "emb", config)
        state = result.state
        self.assertEqual(state["feature_groups"]["embedding"], 576 * 3)
        self.assertEqual(state["backbone"]["name"], "mobilenet_v3_small")
        self.assertEqual(state["backbone"]["embedding_dim"], 576)
        self.assertIn("policy_note", state["backbone"])
        self.assertEqual(len(result.features), 7)
        data = load_sequence(result.output_dir,
                             result.features.iloc[0]["sequence_path"])
        self.assertEqual(data["embeddings"].shape, (4, 576))


if __name__ == "__main__":
    unittest.main()
