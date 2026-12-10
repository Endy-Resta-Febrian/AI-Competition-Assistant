import unittest

import numpy as np

from src.video import (
    VideoFeatureConfig,
    VideoFeatureError,
    clip_feature_names,
    compute_clip_features,
    compute_frame_features,
    compute_motion_features,
    frame_feature_names,
    motion_feature_names,
    synthetic_frames,
)
from src.video.video_features import _pool


class VideoFeatureConfigTest(unittest.TestCase):
    def test_defaults_and_names(self):
        config = VideoFeatureConfig()
        self.assertEqual(len(frame_feature_names(config)), 43)
        self.assertEqual(len(motion_feature_names(config)), 13)
        names = clip_feature_names(config)
        self.assertEqual(len(names), 43 * 5 + 13 * 3 + 4)
        self.assertEqual(len(set(names)), len(names))
        self.assertIn("frame_luma_mean_slope", names)
        self.assertIn("motion_diff_mean_max", names)
        self.assertIn("clip_scene_cuts", names)
        with_emb = clip_feature_names(config, embedding_dim=4)
        self.assertEqual(len(with_emb), len(names) + 4 * 3)
        self.assertEqual(with_emb[-1], "emb_0003_max")

    def test_grid_and_bins_change_names(self):
        config = VideoFeatureConfig(grid=2, hist_bins=4, channel_hist_bins=2)
        self.assertEqual(len(frame_feature_names(config)),
                         43 - 9 + 4 - 8 + 4 - 12 + 6)
        self.assertEqual(len(motion_feature_names(config)), 4 + 4)

    def test_invalid_values(self):
        for kwargs in ({"grid": 0}, {"hist_bins": True}, {"grid": 65},
                       {"edge_threshold": 0}, {"frame_stats": ()},
                       {"frame_stats": ("mean", "median")},
                       {"motion_stats": ("mean", "mean")},
                       {"backbone": "vit_huge", "backbone_weights": "x.pt"},
                       {"backbone": "resnet18"},
                       {"backbone_weights": "x.pt"},
                       {"embedding_normalize": "batch"},
                       {"embedding_size": 8}, {"batch_size": 0}):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(VideoFeatureError):
                    VideoFeatureConfig(**kwargs)

    def test_config_id_ignores_runtime_fields(self):
        base = VideoFeatureConfig()
        same = VideoFeatureConfig(device="cpu", batch_size=8,
                                  save_sequences=False)
        other = VideoFeatureConfig(grid=2)
        self.assertEqual(base.config_id, same.config_id)
        self.assertNotEqual(base.config_id, other.config_id)
        self.assertEqual(len(base.config_id), 16)


class FrameFeatureTest(unittest.TestCase):
    def setUp(self):
        self.config = VideoFeatureConfig()

    def test_black_and_white_frames(self):
        black = compute_frame_features(np.zeros((16, 16, 3), np.uint8),
                                       self.config)
        white = compute_frame_features(np.full((16, 16, 3), 255, np.uint8),
                                       self.config)
        names = frame_feature_names(self.config)
        b = dict(zip(names, black))
        w = dict(zip(names, white))
        self.assertAlmostEqual(b["luma_mean"], 0.0)
        self.assertAlmostEqual(w["luma_mean"], 1.0, places=5)
        self.assertAlmostEqual(b["luma_hist_0"], 1.0)
        self.assertAlmostEqual(w["luma_hist_7"], 1.0)
        self.assertAlmostEqual(b["edge_density"], 0.0)
        self.assertAlmostEqual(b["sat_mean"], 0.0)
        self.assertTrue(np.all(np.isfinite(black)))
        self.assertTrue(np.all(np.isfinite(white)))

    def test_texture_and_layout(self):
        flat = np.full((24, 24, 3), 128, np.uint8)
        stripes = flat.copy()
        stripes[:, ::2] = 0
        names = frame_feature_names(self.config)
        f = dict(zip(names, compute_frame_features(flat, self.config)))
        s = dict(zip(names, compute_frame_features(stripes, self.config)))
        self.assertGreater(s["laplacian_var"], f["laplacian_var"])
        self.assertGreater(s["edge_density"], f["edge_density"])
        half = np.zeros((24, 24, 3), np.uint8)
        half[:12] = 255
        h = dict(zip(names, compute_frame_features(half, self.config)))
        self.assertGreater(h["grid_luma_0"], h["grid_luma_8"])

    def test_red_frame_is_colourful(self):
        red = np.zeros((8, 8, 3), np.uint8)
        red[..., 0] = 255
        gray = np.full((8, 8, 3), 90, np.uint8)
        names = frame_feature_names(self.config)
        r = dict(zip(names, compute_frame_features(red, self.config)))
        g = dict(zip(names, compute_frame_features(gray, self.config)))
        self.assertGreater(r["colorfulness"], g["colorfulness"])
        self.assertGreater(r["sat_mean"], 0.9)
        self.assertAlmostEqual(r["hist_r_3"], 1.0)

    def test_rejects_bad_shape(self):
        with self.assertRaises(VideoFeatureError):
            compute_frame_features(np.zeros((8, 8), np.uint8), self.config)


class MotionFeatureTest(unittest.TestCase):
    def setUp(self):
        self.config = VideoFeatureConfig()
        self.names = motion_feature_names(self.config)

    def test_identical_frames_have_no_motion(self):
        frame = synthetic_frames(1, 20, 16, seed=3)[0]
        values = dict(zip(self.names, compute_motion_features(
            frame, frame, self.config)))
        for key in ("diff_mean", "diff_std", "changed_fraction",
                    "hist_distance"):
            self.assertAlmostEqual(values[key], 0.0)

    def test_full_change(self):
        black = np.zeros((16, 16, 3), np.uint8)
        white = np.full((16, 16, 3), 255, np.uint8)
        values = dict(zip(self.names, compute_motion_features(
            black, white, self.config)))
        self.assertAlmostEqual(values["diff_mean"], 1.0, places=5)
        self.assertAlmostEqual(values["changed_fraction"], 1.0)
        self.assertGreater(values["hist_distance"], 0.9)

    def test_local_motion_is_localised(self):
        a = np.zeros((30, 30, 3), np.uint8)
        b = a.copy()
        b[:10, :10] = 255
        values = dict(zip(self.names, compute_motion_features(
            a, b, self.config)))
        self.assertGreater(values["grid_diff_0"], 0.9)
        self.assertAlmostEqual(values["grid_diff_8"], 0.0)

    def test_shape_mismatch(self):
        with self.assertRaises(VideoFeatureError):
            compute_motion_features(np.zeros((8, 8, 3), np.uint8),
                                    np.zeros((8, 9, 3), np.uint8),
                                    self.config)


class ClipFeatureTest(unittest.TestCase):
    def setUp(self):
        self.config = VideoFeatureConfig()

    def test_pool_slope(self):
        matrix = np.array([[0.0, 5.0], [1.0, 5.0], [2.0, 5.0]])
        pooled = _pool(matrix, ("mean", "slope", "min", "max", "std"))
        np.testing.assert_allclose(pooled["mean"], [1.0, 5.0])
        np.testing.assert_allclose(pooled["slope"], [2.0, 0.0])
        np.testing.assert_allclose(pooled["min"], [0.0, 5.0])
        single = _pool(matrix[:1], ("slope",))
        np.testing.assert_allclose(single["slope"], [0.0, 0.0])

    def test_vector_and_sequence(self):
        frames = synthetic_frames(6, 24, 16, seed=1)
        vector, sequence = compute_clip_features(
            frames, self.config, duration_seconds=2.5, aspect_ratio=1.5)
        names = clip_feature_names(self.config)
        self.assertEqual(vector.shape, (len(names),))
        values = dict(zip(names, vector))
        self.assertEqual(values["clip_num_frames"], 6)
        self.assertEqual(values["clip_duration_seconds"], 2.5)
        self.assertEqual(values["clip_aspect_ratio"], 1.5)
        self.assertEqual(sequence.shape, (6, 43 + 13))
        np.testing.assert_allclose(sequence[0, 43:], 0.0)
        self.assertGreater(sequence[1:, 43].sum(), 0.0)

    def test_static_clip_and_scene_cut(self):
        static = synthetic_frames(5, 16, 16, static=True)
        names = clip_feature_names(self.config)
        values = dict(zip(names, compute_clip_features(static,
                                                       self.config)[0]))
        self.assertAlmostEqual(values["motion_diff_mean_max"], 0.0)
        self.assertEqual(values["clip_scene_cuts"], 0)
        self.assertTrue(np.isnan(values["clip_duration_seconds"]))
        cut = np.concatenate([np.zeros((3, 16, 16, 3), np.uint8),
                              np.full((3, 16, 16, 3), 255, np.uint8)])
        values = dict(zip(names, compute_clip_features(cut,
                                                       self.config)[0]))
        self.assertEqual(values["clip_scene_cuts"], 1)
        self.assertGreater(values["frame_luma_mean_slope"], 0.5)

    def test_single_frame_and_embeddings(self):
        frame = synthetic_frames(1, 16, 16)
        embeddings = np.array([[1.0, -1.0]])
        vector, sequence = compute_clip_features(frame, self.config,
                                                 embeddings=embeddings)
        names = clip_feature_names(self.config, embedding_dim=2)
        self.assertEqual(vector.shape, (len(names),))
        self.assertEqual(sequence.shape, (1, 56))
        values = dict(zip(names, vector))
        self.assertEqual(values["emb_0000_mean"], 1.0)
        self.assertEqual(values["emb_0001_max"], -1.0)
        self.assertTrue(np.all(np.isfinite(vector[:-12 - 3])))

    def test_rejects_empty(self):
        with self.assertRaises(VideoFeatureError):
            compute_clip_features(np.zeros((0, 8, 8, 3), np.uint8),
                                  self.config)


if __name__ == "__main__":
    unittest.main()
