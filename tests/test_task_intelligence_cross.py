"""Phase 19.9: label-free cross-row features (feature set core-3)."""
import unittest

import numpy as np
import pandas as pd

from src.task_intelligence import cross_features as cx
from src.task_intelligence import pipeline_core as core

CFG = {"id_column": "shipment_id", "target_column": "y", "fk_columns": ["customer_id", "courier_id", "hub_id"],
       "feature_set": "core-3",
       "plan": [{"action": "merge_lookup", "table": "customers", "left_column": "customer_id",
                 "right_key": "customer_id", "prefix": "cu_"},
                {"action": "aggregate_child", "table": "scan_events", "key": "shipment_id", "prefix": "sc_",
                 "order_column": "event_id"},
                {"action": "aggregate_child", "table": "route_segments", "key": "shipment_id", "prefix": "rs_",
                 "order_column": "urutan"}]}


def make(n, seed, start=0):
    r = np.random.RandomState(seed)
    return pd.DataFrame({
        "shipment_id": [f"S{start + i}" for i in range(n)],
        "customer_id": r.choice([f"C{i}" for i in range(12)], n),
        "courier_id": r.choice([f"K{i}" for i in range(5)], n),
        "hub_id": r.choice([f"H{i}" for i in range(3)], n),
        "weight_kg": r.rand(n) * 10, "distance_km": r.rand(n) * 500,
        "ship_month": r.randint(1, 13, n), "ship_hour": r.randint(0, 24, n), "ship_dow": r.randint(0, 7, n),
        "cu_address_quality": r.randint(1, 6, n).astype(float),
        "sc_n": r.randint(2, 9, n).astype(float), "sc_gap_hours_sum": r.rand(n) * 30,
        "sc_gap_hours_mean": r.rand(n) * 8, "sc_scan_quality_mean": 1 + r.rand(n) * 4,
        "sc_event_type=upaya_antar": r.randint(0, 4, n).astype(float),
        "rs_n": r.randint(1, 4, n).astype(float), "rs_jarak_segmen_km_sum": r.rand(n) * 500,
        "rs_durasi_jam_sum": 1 + r.rand(n) * 40})


class CrossFeatureTests(unittest.TestCase):
    def setUp(self):
        self.train, self.test = make(300, 1), make(120, 2, start=300)
        self.train["y"] = np.random.RandomState(3).choice(["a", "b", "c"], len(self.train))
        self.state, self.xtr, self.xte = cx.fit_cross(self.train, self.test, CFG)

    def test_leave_one_out_excludes_own_row(self):
        both = pd.concat([self.train, self.test], ignore_index=True)
        row = 0
        cust = both.loc[row, "customer_id"]
        others = both[(both["customer_id"] == cust) & (both.index != row)]
        self.assertAlmostEqual(float(self.xtr.loc[row, "cx_cust_loo_weight_kg"]), others["weight_kg"].mean(), places=3)
        self.assertEqual(int(self.xtr.loc[row, "cx_cust_n_other"]), len(others))

    def test_entity_mean_uses_train_and_test(self):
        both = pd.concat([self.train, self.test], ignore_index=True)
        hub = self.test.iloc[0]["hub_id"]
        self.assertAlmostEqual(float(self.xte.iloc[0]["cx_hub_mean_weight_kg"]),
                               both.loc[both["hub_id"] == hub, "weight_kg"].mean(), places=3)

    def test_no_label_is_used(self):
        other = self.train.copy()
        other["y"] = "a"
        _, x2, _ = cx.fit_cross(other, self.test, CFG)
        pd.testing.assert_frame_equal(self.xtr, x2)

    def test_apply_matches_fit_for_test_rows(self):
        again = cx.apply_cross(self.test, self.state, CFG)
        pd.testing.assert_frame_equal(self.xte.reset_index(drop=True), again[self.xte.columns].reset_index(drop=True))

    def test_row_features_and_no_infinite_values(self):
        for c in ("cx_night", "cx_peak_month", "cx_addr_x_attempts", "cx_gap_over_route_hours"):
            self.assertIn(c, self.xtr.columns)
        self.assertFalse(np.isinf(self.xtr.to_numpy()).any())
        night = ((self.train["ship_hour"] >= 22) | (self.train["ship_hour"] <= 5)).astype(float)
        np.testing.assert_allclose(self.xtr["cx_night"].to_numpy(), night.to_numpy())

    def test_unknown_customer_is_nan_not_error(self):
        new = make(3, 9, start=900)
        new["customer_id"] = "C_NEW"
        out = cx.apply_cross(new, self.state, CFG)
        self.assertTrue(out["cx_cust_loo_weight_kg"].isna().all())

    def test_combo_keys_match_and_are_encoded_out_of_fold(self):
        self.assertEqual(cx.COMBO_TE_KEYS, core.COMBO_TE_KEYS)
        tr = pd.concat([self.train, self.xtr], axis=1)
        te = pd.concat([self.test, self.xte], axis=1)
        classes = ["a", "b", "c"]
        y = tr["y"].map({c: i for i, c in enumerate(classes)}).to_numpy()
        Xtr, Xte, enc = core.fit_encoders(tr, te, y, classes, CFG, seed=1)
        self.assertIn("hub_id+ship_month", enc["te_keys"])
        self.assertIn("te_courier_id_x_ship_dow_0", Xtr.columns)
        plain = dict(CFG, feature_set="core-1")
        _, _, enc1 = core.fit_encoders(tr, te, y, classes, plain, seed=1)
        self.assertNotIn("hub_id+ship_month", enc1["te_keys"])


if __name__ == "__main__":
    unittest.main()
