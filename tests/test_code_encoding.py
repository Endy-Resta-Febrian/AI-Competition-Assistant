"""Target encoding in /code: no row sees its own answer, and it is only kept when it scores better."""

import io
import json
import unittest
from contextlib import redirect_stdout

import numpy as np
import pandas as pd
from sklearn.base import clone

from src.code_assistant import encoding, kit
from tests.test_code_command import Folder


def shops(rows, seed=0, useful=True):
    """Sales that depend on 60 shops, or on nothing."""
    rng = np.random.default_rng(seed)
    shop = rng.integers(0, 60, rows)
    level = np.random.default_rng(99).normal(100, 30, 60)
    frame = pd.DataFrame({"id": range(rows), "toko": np.array([f"toko {s}" for s in shop], dtype=object),
                          "luas": rng.normal(size=rows), "jenis": rng.choice(["x", "y"], rows).astype(object)})
    frame["jual"] = (level[shop] if useful else 100) + 5 * frame["luas"] + rng.normal(0, 5, rows)
    return frame


class Encoder(unittest.TestCase):
    def test_a_row_never_sees_its_own_answer(self):
        rng = np.random.default_rng(0)
        X = pd.DataFrame({"kode": rng.integers(0, 500, 1000).astype(str)})
        y = rng.normal(size=1000)
        encoder = encoding.TargetEncoder()
        self.assertLess(abs(np.corrcoef(encoder.fit_transform(X, y)[:, 0], y)[0, 1]), 0.12)
        moved = y.copy()
        moved[7] += 1000
        self.assertAlmostEqual(encoder.fit_transform(X, y)[7, 0], encoder.fit_transform(X, moved)[7, 0])

    def test_rare_new_and_empty_values(self):
        X = pd.DataFrame({"kota": ["a"] * 50 + ["b"] * 50 + ["c"] + [None] * 20})
        rng = np.random.default_rng(1)
        y = np.r_[rng.normal(10, 3, 50), rng.normal(0, 3, 50), 40.0, rng.normal(-10, 3, 20)]
        encoder = encoding.TargetEncoder().fit(X, y)
        a, b, c, empty, new = encoder.transform(pd.DataFrame({"kota": ["a", "b", "c", np.nan, "z"]}))[:, 0]
        self.assertAlmostEqual(a, 10, delta=1.5)
        self.assertAlmostEqual(b, 0, delta=1.5)
        self.assertLess(c, 39.9)                # one row is not trusted completely
        self.assertAlmostEqual(empty, -10, delta=2)
        self.assertAlmostEqual(new, y.mean())

    def test_groups_do_not_inform_each_other(self):
        X = pd.DataFrame({"kota": ["a", "a", "b", "b"] * 10})
        groups = np.repeat(np.arange(20), 2)    # one city per group
        y = np.where(groups == 4, 100.0, 1.0)
        rows = np.arange(4, 40)                 # a fold: the row labels still find their group
        encoder = clone(encoding.TargetEncoder(groups=groups))
        made = encoder.fit_transform(X.iloc[rows], y[rows])[:, 0]
        self.assertTrue((made[groups[rows] == 4] < 2).all())

    def test_one_column_per_class(self):
        X = pd.DataFrame({"a": list("pqr") * 40, "b": list("uv") * 60})
        y = pd.Series([0, 1, 2] * 40)
        made = encoding.TargetEncoder(classes=3).fit(X, y).transform(X)
        self.assertEqual(made.shape, (120, 6))
        np.testing.assert_allclose(made[:, :3].sum(axis=1), 1)
        self.assertEqual(made[:3, :3].argmax(axis=1).tolist(), [0, 1, 2])
        self.assertEqual(encoding.TargetEncoder(classes=3).fit_transform(X, y).shape, (120, 6))
        self.assertEqual(encoding.TargetEncoder(classes=2).fit_transform(X, y > 0).shape, (120, 2))


class InTheScript(Folder):
    def train(self, frame, target="jual", **options):
        self.configure(tables={}, target=target, id_column="id")
        self.result = self.quiet(kit.cross_validate, frame, target=target, folds=3, **options)
        return self.printed.getvalue()

    def names(self):
        return set(self.result.table["model"])

    def test_it_wins_when_the_category_matters(self):
        frame = shops(600)
        printed = self.train(frame, models=["lightgbm", "ridge"])
        self.assertIn("target encoding untuk kolom ['toko']", printed)
        self.assertIn("target_encoding dibanding cara biasa", printed)
        self.assertEqual(self.names(), {"lightgbm", "ridge", "lightgbm+target_encoding", "ridge+target_encoding"})
        scores = self.result.table.set_index("model")["rmse"]
        self.assertLess(scores["lightgbm+target_encoding"], scores["lightgbm"])
        new = shops(50, seed=5).assign(toko="toko baru")
        self.assertTrue(np.isfinite(self.result.fit("ridge+target_encoding").predict(new)).all())
        known = shops(200, seed=6)
        error = self.result.fit("lightgbm+target_encoding").predict(known) - known["jual"]
        self.assertLess(np.sqrt((error ** 2).mean()), 1.3 * scores["lightgbm+target_encoding"])

    def test_an_empty_category_gives_no_false_hope(self):
        self.train(shops(600, useful=False), models=["ridge"])
        scores = self.result.table.set_index("model")["r2"]
        self.assertLess(scores["ridge+target_encoding"], 0.65)       # "luas" alone explains half

    def test_the_argument(self):
        frame = shops(300)
        self.train(frame, models=["ridge"], target_encoding=False)
        self.assertEqual(self.names(), {"ridge"})
        self.assertIn("['jenis']", self.train(frame, models=["ridge"], target_encoding="jenis"))
        self.assertIn("['toko', 'jenis']", self.train(frame, models=["ridge"], target_encoding=True))
        with self.assertRaisesRegex(ValueError, "Pilihan"):
            self.train(frame, target_encoding=["luas"])
        self.train(frame.drop(columns="toko"), models=["ridge"])
        self.assertEqual(self.names(), {"ridge"})

    def test_classes_groups_text_and_tuning_together(self):
        frame = shops(400)
        frame["naik"] = pd.cut(frame.pop("jual"), 3, labels=["a", "b", "c"]).astype(str)
        frame["grup"] = np.arange(400) // 4
        frame["cerita"] = [f"kalimat panjang nomor {i} tentang toko yang ramai sekali" for i in range(400)]
        self.train(frame, "naik", models=["logistic_regression", "lightgbm"], group_column="grup", keep=["cerita"])
        with redirect_stdout(io.StringIO()):
            self.result.improve(minutes=0.1)
        self.assertEqual(len(self.result.fit().predict(frame)), 400)
        summary = json.loads((self.root / "out" / "validation_summary.json").read_text(encoding="utf-8"))
        self.assertIn("lightgbm+target_encoding", [row["model"] for row in summary["candidates"]])


if __name__ == "__main__":
    unittest.main()
