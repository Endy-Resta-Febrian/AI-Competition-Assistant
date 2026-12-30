"""The SQL engine (DuckDB) must give the same features as pandas, and pandas must take over when it cannot."""
import sys
import tempfile
import unittest
import unittest.mock
from pathlib import Path

import numpy as np
import pandas as pd

from src.task_intelligence import cross_features as cx
from src.task_intelligence import pipeline_core as core
from src.task_intelligence.builder import config_from_datamap
from src.task_intelligence.pipeline import load_or_build_data_map
from src.task_intelligence.schema import join_plan
from tests.test_task_intelligence_bundle import make_scan_competition

try:
    import duckdb  # noqa: F401
    HAS_DUCKDB = True
except ImportError:
    HAS_DUCKDB = False


def child_table(n=6000, k=700, seed=1, text_key=True):
    r = np.random.RandomState(seed)
    ids = r.randint(0, k, n)
    gap = np.where(r.rand(n) < .1, np.nan, r.gamma(2, 3, n))
    gap[ids < 5] = np.nan                                   # ids without any value
    return pd.DataFrame({
        "ship": [f"S{i}" for i in ids] if text_key else ids,
        "event_id": r.permutation(n),
        "hub_id": np.where(r.rand(n) < .1, None, np.char.add("H", r.randint(0, 30, n).astype(str))),
        "gap": gap, "qty": r.randint(-5, 50, n), "score": np.where(r.rand(n) < .3, np.nan, r.randint(0, 9, n)),
        "ok": r.rand(n) < .5, "maybe": np.where(r.rand(n) < .2, None, r.rand(n) < .5),
        "event": np.where(r.rand(n) < .05, None, r.choice(["a", "b, x", 'c"q', "O'Neil", "É", "OTHER"], n)),
        "city": np.char.add("k", np.minimum(r.geometric(.03, n), 200).astype(str)),
        "when": (pd.Timestamp("2025-01-01") + pd.to_timedelta(r.randint(0, 10 ** 6, n), unit="s")).astype(str)})


class EngineBase(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="aica_duck_")
        self.addCleanup(tmp.cleanup)
        self.addCleanup(core.set_engine, "auto")
        self.tmp = Path(tmp.name)

    def write(self, df, name="child.csv"):
        path = self.tmp / name
        df.to_csv(path, index=False)
        return str(path)


@unittest.skipUnless(HAS_DUCKDB, "duckdb is not installed")
class DuckTests(EngineBase):
    def compare(self, path, ids, key="ship", order=None, block_ids=200):
        child, total = core.read_filtered(path, key, set(ids))
        levels = core.category_levels(child, key, order)
        old = core.aggregate_blocks(child, key, "x_", order, block_ids, levels)
        new, rows, used, new_levels = core.duck_child(path, key, ids, "x_", order)
        self.assertEqual((rows, used, new_levels), (total, len(child), levels))
        self.assertEqual(list(new.columns), list(old.columns))
        fill = [c for c in old if "=" in c]
        old[fill] = old[fill].fillna(0).astype("int64")
        pd.testing.assert_frame_equal(new.loc[old.index], old, rtol=1e-9)

    def test_same_features_as_pandas(self):
        for text_key in (True, False):
            df = child_table(text_key=text_key)
            path = self.write(df)
            ids = df["ship"].drop_duplicates().sample(frac=.7, random_state=1)
            if not text_key:
                ids = ids.astype("int32")               # what numpy's randint gives on Windows
            for order in (None, "event_id", "when", "qty", "hub_id"):
                with self.subTest(text_key=text_key, order=order):
                    self.compare(path, ids, order=order)

    def test_saved_levels_are_reused_for_test_data(self):
        df = child_table()
        path = self.write(df)
        levels = {"event": ["a", "unseen"], "city": ["k1", "k2"]}
        child, _ = core.read_filtered(path, "ship", set(df["ship"]))
        old = core.aggregate_child(child, "ship", "x_", None, levels=levels)
        new, _, _, kept = core.duck_child(path, "ship", df["ship"], "x_", None, levels)
        self.assertIs(kept, levels)
        self.assertTrue((new["x_event=unseen"] == 0).all())
        pd.testing.assert_frame_equal(new.loc[old.index], old, rtol=1e-9)

    def test_table_without_matching_ids(self):
        new, rows, used, _ = core.duck_child(self.write(child_table(50)), "ship", ["Z1"], "x_")
        self.assertEqual((len(new), rows, used), (0, 50, 0))

    def test_build_frame_and_pivot_match_on_a_competition(self):
        make_scan_competition(self.tmp / "comp")
        dm, _ = load_or_build_data_map(self.tmp / "comp", self.tmp / "out", False)
        cfg = {**config_from_datamap(dm, join_plan(dm)), "feature_set": "core-3"}
        frames, pivots = {}, {}
        for engine in ("pandas", "duckdb"):
            core.set_engine(engine)
            train, rep = core.build_frame(cfg, "train")
            test, _ = core.build_frame(cfg, "test", levels=rep["levels"])
            used = {s["engine"] for s in rep["steps"] if s["action"] == "aggregate_child"}
            self.assertEqual(used, {engine})
            frames[engine] = (train, test, rep["levels"])
            pivots[engine] = cx.scan_pivot(cfg, "train", train[cfg["id_column"]])
        for a, b in zip(frames["pandas"][:2], frames["duckdb"][:2]):
            pd.testing.assert_frame_equal(a, b, rtol=1e-6)
        self.assertEqual(frames["pandas"][2], frames["duckdb"][2])
        self.assertGreater(pivots["pandas"][0].shape[1], 0)
        pd.testing.assert_frame_equal(pivots["pandas"][0], pivots["duckdb"][0], rtol=1e-6)
        self.assertEqual(pivots["pandas"][1], pivots["duckdb"][1])

    def fallback_case(self, child):
        self.write(pd.DataFrame({"ship": [f"S{i}" for i in range(40)], "y": 1}), "main.csv")
        self.write(child, "child.csv")
        return {"data_dir": str(self.tmp), "id_column": "ship", "main_table": "main", "target_column": "y",
                "tables": {"main": {"": "main.csv"}, "child": {"": "child.csv"}},
                "plan": [{"action": "aggregate_child", "table": "child", "key": "ship", "prefix": "x_"}]}

    def test_late_text_in_a_number_column_falls_back_to_pandas(self):
        child = child_table(3000, 40)[["ship", "qty"]].astype({"qty": object})
        child.loc[2990, "qty"] = "unknown"
        cfg = self.fallback_case(child)
        said = []
        with unittest.mock.patch.object(core, "DUCK_SAMPLE", 100):
            frame, rep = core.build_frame(cfg, "train", progress=said.append)
            self.assertEqual(rep["steps"][0]["engine"], "pandas")
            self.assertIn("x_qty_first", frame.columns)         # pandas reads it as text
            self.assertTrue(any("using pandas" in m for m in said))
            core.set_engine("duckdb")
            with self.assertRaises(Exception):
                core.build_frame(cfg, "train")

    def test_late_fraction_is_not_rounded(self):
        child = pd.DataFrame({"ship": ["S1"] * 300, "qty": ["1"] * 299 + ["1.5"]})
        cfg = self.fallback_case(child)
        with unittest.mock.patch.object(core, "DUCK_SAMPLE", 100):
            frame, rep = core.build_frame(cfg, "train")
        self.assertEqual(rep["steps"][0]["engine"], "duckdb")
        self.assertEqual(float(frame.set_index("ship").loc["S1", "x_qty_sum"]), 300.5)

    def test_temporary_folder_is_removed(self):
        with core.DuckTable(self.write(child_table(50)), "ship", ["S1"]) as t:
            folder = Path(t.tmp.name)
            self.assertTrue(folder.is_dir())
        self.assertFalse(folder.exists())


class EngineChoiceTests(EngineBase):
    def test_choice(self):
        with self.assertRaises(ValueError):
            core.set_engine("sqlite")
        core.set_engine("pandas")
        self.assertFalse(core.use_duckdb())
        with unittest.mock.patch.dict(sys.modules, {"duckdb": None}):
            core.set_engine("auto")
            self.assertFalse(core.use_duckdb())
            core.set_engine("duckdb")
            with self.assertRaises(RuntimeError):
                core.use_duckdb()


if __name__ == "__main__":
    unittest.main()
