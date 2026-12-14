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
