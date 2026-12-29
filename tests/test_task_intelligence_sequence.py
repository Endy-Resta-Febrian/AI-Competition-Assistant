"""Phase 19.6: sequence features (core-2), pair keys, legacy core-1 runs and the per-class report."""
import contextlib
import io
import json
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.task_intelligence import modeling, pipeline_core as core
from src.task_intelligence.cli import format_report, main as task_main
from src.task_intelligence.pipeline import understand_task
from tests.test_task_intelligence_modeling import CONTEXT, TINY, quiet
from tests.test_task_intelligence_schema import make_competition


class SequenceFeatureTests(unittest.TestCase):
    def setUp(self):
        self.df = pd.DataFrame({
            "event_id": ["z9", "a1", "m5", "b2", "c3"],            # random ids: must not define the order
            "shipment_id": ["S1", "S1", "S1", "S2", "S2"],
            "event_type": ["pickup", "sortasi", "selesai", "pickup", "upaya"],
            "gap_hours": [0.0, 2.0, 3.0, 0.0, 5.0]})
        self.levels = core.category_levels(self.df, "shipment_id", "event_id")

    def test_explicit_order_column(self):
        for name in ("urutan", "seq", "event_time", "timestamp"):
            self.assertTrue(core.explicit_order_column(name), name)
        for name in ("event_id", "invoice_id", "issued_month", None):
            self.assertFalse(core.explicit_order_column(name), name)

    def test_file_order_is_kept_and_pairs_counted(self):
        out = core.aggregate_child_v2(self.df, "shipment_id", "ev_", "event_id", levels=self.levels)
        self.assertEqual(out.loc["S1", "ev_event_type_first"], "pickup")
        self.assertEqual(out.loc["S1", "ev_event_type_last"], "selesai")
        self.assertEqual(out.loc["S1", "ev_event_type~pickup_to_sortasi"], 1)
        self.assertEqual(out.loc["S1", "ev_event_type~sortasi_to_selesai"], 1)
        self.assertEqual(out.loc["S2", "ev_event_type~pickup_to_upaya"], 1)
        self.assertEqual(out.loc["S1", "ev_event_type_last2"], "sortasi>selesai")
        self.assertEqual(out.loc["S1", "ev_event_type~selesai_timeto_first"], 5.0)
        self.assertEqual(out.loc["S1", "ev_event_type~sortasi_firstpos"], 1)
        self.assertEqual(out.loc["S1", "ev_gap_hours_lastmfirst"], 3.0)

    def test_core1_keeps_the_old_behaviour(self):
        old = core.aggregate_child(self.df, "shipment_id", "ev_", "event_id", levels=self.levels)
        self.assertEqual(old.loc["S1", "ev_event_type_first"], "sortasi")       # sorted by the random id
        out = core.aggregate_blocks(self.df, "shipment_id", "ev_", "event_id", levels=self.levels)
        self.assertTrue(out.equals(old))

    def test_names_are_safe_for_lightgbm(self):
        df = self.df.copy()
        df["event_type"] = ['a,b', 'c:d', '[e]', 'f g', 'h"i']
        out = core.aggregate_child_v2(df, "shipment_id", "ev_", None, levels=core.category_levels(df, "shipment_id"))
        for c in out.columns:
            if "~" in c:
                self.assertFalse(any(ch in c for ch in '",:[]{} '), c)

    def test_zero_fill_rule(self):
        self.assertTrue(core.zero_fill_column("ev_t~a_to_b"))
        self.assertTrue(core.zero_fill_column("ev_t~a_sum_gap"))
        self.assertFalse(core.zero_fill_column("ev_t~a_firstpos"))
        self.assertFalse(core.zero_fill_column("ev_t=a"))

    def test_pair_key_selection_finds_the_interaction(self):
        rng = np.random.RandomState(0)
        n = 6000
        a = rng.choice(list("abcd"), n)
        b = rng.choice(list("wxyz"), n)
        y = ((pd.Series(a).isin(["a", "b"]) ^ pd.Series(b).isin(["w", "x"])).astype(int).to_numpy())
        noise = rng.choice(list("pqrs"), n)
        train = pd.DataFrame({"id": range(n), "a": a, "b": b, "noise": noise})
        cfg = {"id_column": "id", "target_column": "t"}
        pairs = core.choose_pair_keys(train, y, cfg, [], sample=n, min_gain=0.01)
        self.assertEqual(set(pairs[0].split("+")), {"a", "b"})


class LegacyAndReportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="aica_p196_"))
        cls.root = make_competition(cls.tmp / "comp", n_train=300, n_test=90)
        ctx = cls.tmp / "ctx.md"
        ctx.write_text(CONTEXT, encoding="utf-8")
        cls.out = cls.tmp / "understand"
        understand_task(cls.root, [ctx], cls.out, client=None, name="Toy")
        cls.old = Path(modeling.train_run(cls.out, feature_set="core-1", **TINY)["run_dir"])
        cls.new = Path(modeling.train_run(cls.out, feature_set="core-2", **TINY)["run_dir"])

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_both_feature_sets_predict_from_the_saved_model(self):
        for run in (self.old, self.new):
            out_csv = self.tmp / f"{run.name}.csv"
            quiet(modeling.predict, run, self.root, out_csv)
            self.assertTrue(pd.read_csv(out_csv).equals(pd.read_csv(run / "submission.csv")), run.name)

    def test_feature_set_is_recorded(self):
        for run, fs in ((self.old, "core-1"), (self.new, "core-2")):
            meta = json.loads((run / "model_meta.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["config"]["feature_set"], fs)
        cols = json.loads((self.new / "model_meta.json").read_text(encoding="utf-8"))["feature_columns"]
        self.assertTrue(any("~" in c for c in cols))

    def test_report_text_and_command(self):
        text = format_report(self.new, self.old)
        for word in ("precision", "confusion matrix", "late", "lost", "normal", "diff"):
            self.assertIn(word, text)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = task_main(["report", "--run", str(self.new)])
        self.assertEqual(rc, 0)
        self.assertIn("confusion matrix", buf.getvalue())


if __name__ == "__main__":
    unittest.main()


class DerivedAndEnsembleTests(unittest.TestCase):
    def test_derived_ops(self):
        df = pd.DataFrame({"a": [1.0, 4.0, 9.0], "b": [2.0, 0.0, 3.0], "h1": ["x", "y", "z"], "h2": ["x", "q", "z"],
                           "h": [5, 12, 23], "lo": [6, 6, 6], "hi": [20, 20, 20], "m": [1, 6, 12], "s": [11, 4, 5], "e": [2, 8, 7]})
        specs = [{"name": "r", "op": "ratio", "a": "a", "b": "b", "eps": 1},
                 {"name": "d", "op": "diff", "a": "a", "b": "b", "b_scale": 2},
                 {"name": "p", "op": "prod", "a": "a", "b": "b"},
                 {"name": "n", "op": "ne", "a": "h1", "b": "h2"},
                 {"name": "o", "op": "outside", "x": "h", "lo": "lo", "hi": "hi"},
                 {"name": "w", "op": "month_in", "m": "m", "start": "s", "end": "e"},
                 {"name": "r2", "op": "ratio", "a": "r", "b": "b", "eps": 1},
                 {"name": "missing", "op": "diff", "a": "a", "b": "nope"}]
        rep = []
        out = core.add_derived(df, specs, rep)
        self.assertEqual(list(out["r"]), [0.5, 4.0, 3.0])
        self.assertEqual(list(out["d"]), [-3.0, 4.0, 3.0])
        self.assertEqual(list(out["p"]), [2.0, 0.0, 27.0])
        self.assertEqual(list(out["n"]), [0.0, 1.0, 0.0])
        self.assertEqual(list(out["o"]), [1.0, 0.0, 1.0])
        self.assertEqual(list(out["w"]), [1.0, 1.0, 0.0])        # wrap window 11..2, then 4..8 and 5..7
        self.assertIn("r2", out.columns)
        self.assertNotIn("missing", out.columns)
        self.assertEqual([r["status"] for r in rep][-1], "skipped")
        with self.assertRaises(ValueError):
            core.add_derived(df, [{"name": "z", "op": "exec", "a": "a"}])

    def test_shipment_preset_is_valid_json(self):
        path = Path(__file__).resolve().parents[1] / "config" / "task_intelligence" / "shipment_status_derived.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        for sp in data["derived"]:
            self.assertIn(sp["op"], ("ratio", "diff", "prod", "ne", "outside", "month_in"))
            self.assertTrue(sp["name"].startswith("x_"))


class DerivedRunTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="aica_p197_"))
        cls.root = make_competition(cls.tmp / "comp", n_train=300, n_test=90)
        ctx = cls.tmp / "ctx.md"
        ctx.write_text(CONTEXT, encoding="utf-8")
        cls.out = cls.tmp / "understand"
        understand_task(cls.root, [ctx], cls.out, client=None, name="Toy")
        cls.derived = [{"name": "x_w_ratio", "op": "ratio", "a": "weight", "b": "customer_tenure", "eps": 1},
                       {"name": "x_gap", "op": "diff", "a": "weight", "b": "hub_capacity"}]
        cls.run_dir = Path(modeling.train_run(cls.out, derived=cls.derived, seeds=2, **TINY)["run_dir"])

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_two_models_saved_and_listed(self):
        meta = json.loads((self.run_dir / "model_meta.json").read_text(encoding="utf-8"))
        self.assertEqual([m["file"] for m in meta["models"]], ["model.txt", "model_2.txt"])
        self.assertTrue((self.run_dir / "model_2.txt").is_file())
        self.assertEqual(meta["config"]["derived"][0]["name"], "x_w_ratio")

    def test_predict_equals_training_submission(self):
        out_csv = self.tmp / "p.csv"
        quiet(modeling.predict, self.run_dir, self.root, out_csv)
        self.assertTrue(pd.read_csv(out_csv).equals(pd.read_csv(self.run_dir / "submission.csv")))

    def test_bundle_copies_every_model(self):
        from src.task_intelligence.notebook import write_bundle
        b = self.tmp / "bundle"
        quiet(write_bundle, self.run_dir, b)
        for name in ("model.txt", "model_2.txt", "encoders.joblib", "model_meta.json", "inference.ipynb"):
            self.assertTrue((b / name).is_file(), name)
        text = (b / "inference.ipynb").read_text(encoding="utf-8")
        self.assertIn("predict_models(RUN_DIR, meta, X, test_frame, enc)", text)


class CatBoostBlendTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="aica_p198_"))
        cls.root = make_competition(cls.tmp / "comp", n_train=300, n_test=90)
        ctx = cls.tmp / "ctx.md"
        ctx.write_text(CONTEXT, encoding="utf-8")
        cls.out = cls.tmp / "understand"
        understand_task(cls.root, [ctx], cls.out, client=None, name="Toy")
        cls.run_dir = Path(modeling.train_run(cls.out, catboost_iters=20, cat_depth=4, **TINY)["run_dir"])

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_catboost_listed_with_weights(self):
        meta = json.loads((self.run_dir / "model_meta.json").read_text(encoding="utf-8"))
        kinds = [m.get("kind", "lightgbm") for m in meta["models"]]
        self.assertEqual(kinds, ["lightgbm", "catboost"])
        self.assertAlmostEqual(sum(m["weight"] for m in meta["models"]), 1.0)
        self.assertTrue((self.run_dir / "model_catboost.joblib").is_file())

    def test_predict_equals_training_submission(self):
        out_csv = self.tmp / "p.csv"
        quiet(modeling.predict, self.run_dir, self.root, out_csv)
        self.assertTrue(pd.read_csv(out_csv).equals(pd.read_csv(self.run_dir / "submission.csv")))

    def test_bundle_has_the_catboost_model(self):
        from src.task_intelligence.notebook import write_bundle
        b = self.tmp / "bundle"
        quiet(write_bundle, self.run_dir, b)
        self.assertTrue((b / "model_catboost.joblib").is_file())
