import io
import json
import tempfile
from contextlib import redirect_stderr
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

from src.video import (
    VideoTemporalConfig,
    VideoTemporalDependencyError,
    compare_with_video_baseline,
    load_sequence_inputs,
    load_video_baseline_report,
)
from src.video import video_temporal
from src.video.video_temporal import fit_sequence_normalizer, pad_sequences


def write_sequence_folder(folder, n_train=12, n_valid=4, n_test=3, length=6,
                          dim=5, emb_dim=0, phase="8.3", seed=0,
                          missing_sequence=False):
    """Minimal Phase 8.3-like folder: features.csv + sequences/*.npz."""
    rng = np.random.RandomState(seed)
    (folder / "sequences").mkdir(parents=True)
    rows = []
    splits = ["train"] * n_train + ["valid"] * n_valid + ["test"] * n_test
    for index, split in enumerate(splits):
        label = "up" if index % 2 else "down"
        trend = np.linspace(-1, 1, length) * (1 if label == "up" else -1)
        seq = rng.normal(0, 0.3, (length, dim)) + trend[:, None]
        emb = (rng.normal(size=(length, emb_dim)) if emb_dim
               else np.zeros((0,)))
        rel = f"sequences/{index:06d}.npz"
        np.savez(folder / rel, sequence=seq.astype(np.float32),
                 embeddings=np.asarray(emb, np.float32))
        rows.append({"row": index, "segment": 0, "split": split,
                     "label": "" if split == "test" else label,
                     "relative_path": f"{label}/{index}.avi",
                     "frames_path": f"frames/{index}.npz",
                     "sha256": f"{index:064x}",
                     "sequence_path": "" if (missing_sequence and index == 0)
                     else rel,
                     # summary feature: mean of the sequence (no trend info)
                     "frame_x_mean": float(seq.mean())})
    pd.DataFrame(rows).to_csv(folder / "features.csv", index=False)
    (folder / "feature_names.json").write_text(json.dumps(["frame_x_mean"]))
    (folder / "feature_state.json").write_text(json.dumps({
        "phase": phase, "config_id": "cfg1",
        "sequence_feature_names": [f"s{i}" for i in range(dim)]}))
    return folder


class TemporalConfigTest(unittest.TestCase):
    def test_defaults(self):
        config = VideoTemporalConfig()
        self.assertEqual(config.model, "gru")
        data = config.to_dict()
        self.assertEqual(VideoTemporalConfig.from_dict(data), config)
        self.assertFalse(config.augmentation_enabled)
        self.assertTrue(VideoTemporalConfig(
            augment_frame_dropout=0.1).augmentation_enabled)

    def test_invalid(self):
        for kwargs in ({"model": "lstm"}, {"seed": -1}, {"device": "tpu"},
                       {"epochs": 0}, {"hidden_size": 2},
                       {"num_layers": 5}, {"kernel_size": 4},
                       {"learning_rate": 0}, {"dropout": 1.0},
                       {"holdout_fraction": 0.5}, {"monitor": "auc"},
                       {"class_weight": "auto"}, {"use_embeddings": "maybe"},
                       {"augment_frame_dropout": 0.9},
                       {"augment_noise_std": -1}, {"use_amp": 1},
                       {"init_weights_path": "https://x/y.pt"}):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    VideoTemporalConfig(**kwargs)


class SequenceInputTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_load_without_embeddings(self):
        folder = write_sequence_folder(self.base / "f")
        data = load_sequence_inputs(folder)
        self.assertEqual(len(data), 19)
        self.assertEqual(data.input_dim, 5)
        self.assertFalse(data.uses_embeddings)
        self.assertEqual(data.input_names, [f"s{i}" for i in range(5)])
        self.assertEqual(data.feature_state["config_id"], "cfg1")
        self.assertEqual(list(data.table["split"].unique()),
                         ["train", "valid", "test"])
        with self.assertRaises(ValueError):
            load_sequence_inputs(folder, use_embeddings="yes")

    def test_embedding_modes(self):
        folder = write_sequence_folder(self.base / "e", emb_dim=3)
        data = load_sequence_inputs(folder)
        self.assertTrue(data.uses_embeddings)
        self.assertEqual(data.input_dim, 8)
        self.assertEqual(data.input_names[-1], "emb_0002")
        self.assertEqual(load_sequence_inputs(folder, "no").input_dim, 5)
        with self.assertRaises(ValueError):
            load_sequence_inputs(folder, "sometimes")

    def test_guards(self):
        with self.assertRaises(FileNotFoundError):
            load_sequence_inputs(self.base / "missing")
        audio = write_sequence_folder(self.base / "a", phase="7.3")
        with self.assertRaises(ValueError):
            load_sequence_inputs(audio)
        holes = write_sequence_folder(self.base / "h", missing_sequence=True)
        with self.assertRaises(ValueError):
            load_sequence_inputs(holes)

    def test_normalizer_and_padding(self):
        seqs = [np.array([[0.0, 1.0], [2.0, 1.0]]),
                np.array([[4.0, 1.0], [np.nan, 1.0], [6.0, 1.0]])]
        mean, std = fit_sequence_normalizer(seqs)
        np.testing.assert_allclose(mean, [3.0, 1.0])
        self.assertEqual(std[1], 1.0)
        x, mask = pad_sequences(seqs, 4, mean, std)
        self.assertEqual(x.shape, (2, 4, 2))
        np.testing.assert_array_equal(mask, [[1, 1, 0, 0], [1, 1, 1, 0]])
        self.assertTrue(np.isfinite(x).all())
        self.assertEqual(x[1, 1, 0], 0.0)
        np.testing.assert_allclose(x[0, 2:], 0.0)
        cropped, cmask = pad_sequences(seqs, 2, mean, std)
        np.testing.assert_array_equal(cmask, [[1, 1], [1, 1]])


class TemporalWithoutTorchTest(unittest.TestCase):
    def test_dependency_error(self):
        def missing():
            raise VideoTemporalDependencyError("no torch")
        with mock.patch.object(video_temporal, "_import_torch", missing):
            self.assertFalse(video_temporal.torch_available())
            classifier = video_temporal.VideoTemporalClassifier()
            with self.assertRaises(VideoTemporalDependencyError):
                classifier.fit([np.zeros((2, 3))] * 4, ["a", "b"] * 2)
            with tempfile.TemporaryDirectory() as tmp:
                folder = write_sequence_folder(Path(tmp) / "f")
                with self.assertRaises(VideoTemporalDependencyError):
                    video_temporal.run_video_temporal(folder)
                with redirect_stderr(io.StringIO()):
                    code = video_temporal.main([str(folder), "--output",
                                                str(Path(tmp) / "o")])
                self.assertEqual(code, 2)


class BaselineComparisonTest(unittest.TestCase):
    def _report(self, phase, model, accuracy, config_id="cfg1", valid=4):
        return {"phase": phase, "model": model, "evaluation_level": "file",
                "target_column": "label", "rows": {"valid": valid},
                "segments": {"valid": valid},
                "label_distribution": {"valid": {"up": 2, "down": 2}},
                "features": {"config_id": config_id},
                "validation": {"metrics": {"accuracy": accuracy,
                                           "macro_f1": accuracy}}}

    def test_compare(self):
        base = self._report("8.4", "random_forest", 0.75)
        temporal = self._report("8.5", "temporal_gru", 1.0)
        result = compare_with_video_baseline(base, temporal)
        self.assertEqual(result["phase"], "8.5")
        self.assertTrue(result["comparable"])
        self.assertEqual(result["metrics"][0]["better"], "neural")
        self.assertAlmostEqual(result["metrics"][0]["difference"], 0.25)
        other = compare_with_video_baseline(
            base, self._report("8.5", "temporal_gru", 1.0, "cfg2", 5))
        self.assertFalse(other["comparable"])
        self.assertTrue(any("Phase 8.3 config_id" in w
                            for w in other["warnings"]))

    def test_load_report_from_folder(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "random_forest").mkdir()
            report = self._report("8.4", "random_forest", 0.8)
            (folder / "random_forest" / "baseline_report.json").write_text(
                json.dumps(report))
            (folder / "comparison.json").write_text(json.dumps(
                {"recommendation": {"model": "random_forest"},
                 "ranking": []}))
            self.assertEqual(load_video_baseline_report(folder)["model"],
                             "random_forest")


if __name__ == "__main__":
    unittest.main()
