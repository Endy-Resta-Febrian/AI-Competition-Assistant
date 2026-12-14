"""Phase 19: multi-table data map, relations, join plan and feature builder."""

import shutil
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.task_intelligence.builder import aggregate_blocks, aggregate_child, align_test, build_features
from src.task_intelligence.schema import (build_data_map, count_rows, data_map_from_dict, find_tables, join_plan)

CLASSES = ["normal", "late", "lost"]


def make_competition(root, n_train=60, n_test=20):
    """Small relational competition: orders (main) + customers/couriers/hubs lookups + scans/invoices children."""
    root = Path(root)
    hubs = pd.DataFrame({"hub_id": [f"HUB-{i:03d}" for i in range(5)], "hub_type": ["a", "b", "a", "c", "b"],
                         "capacity": [1.0, 2.0, 3.0, 4.0, 5.0]})
    couriers = pd.DataFrame({"courier_id": [f"CRV-{i:03d}" for i in range(8)],
                             "hub_id": [f"HUB-{i % 5:03d}" for i in range(8)], "score": range(8)})
    customers = pd.DataFrame({"customer_id": [f"CUS-{i:03d}" for i in range(12)],
                              "segment": ["x", "y", "z"] * 4, "tenure": range(12)})
    promos = pd.DataFrame({"promo_id": ["PRM-001", "PRM-002"], "discount": [5.0, 10.0]})

    def orders(split, n, start):
        ids = [f"ORD-{start + i:05d}" for i in range(n)]
        df = pd.DataFrame({"order_id": ids,
                           "customer_id": [f"CUS-{i % 12:03d}" for i in range(n)],
                           "courier_id": [f"CRV-{i % 8:03d}" for i in range(n)],
                           "hub_id": [f"HUB-{i % 5:03d}" for i in range(n)],
                           "promo_id": ["PRM-001" if i % 4 == 0 else ("PRM-002" if i % 4 == 1 else "NO_PROMO")
                                        for i in range(n)],
                           "weight": [1.0 + i for i in range(n)],
                           "channel": ["app", "web"] * (n // 2)})
        if split == "train":
            df["status"] = [CLASSES[i % 3] for i in range(n)]
        return df

    def scans(order_ids, split):
        rows = []
        k = 0
        for j, oid in enumerate(order_ids):
            for s in range(j % 3 + 1):        # 1..3 scans per order
                rows.append({"event_id": f"SCN-{split[:2]}{k:06d}", "order_id": oid, "hub_id": f"HUB-{s % 5:03d}",
                             "seq": s + 1, "gap": float(s + j % 2), "event_type": ["pickup", "transit", "deliver"][s]})
                k += 1
        return pd.DataFrame(rows)

    def invoices(order_ids, split):
        return pd.DataFrame({"invoice_id": [f"INV-{split[:2]}{i:06d}" for i in range(len(order_ids))],
                             "order_id": order_ids, "amount": [100 * (i % 5) for i in range(len(order_ids))]})

    for split, n, start in (("train", n_train, 0), ("test", n_test, 50000)):
        d = root / split
        d.mkdir(parents=True)
        o = orders(split, n, start)
        o.to_csv(d / "orders.csv", index=False)
        for name, df in (("hubs", hubs), ("couriers", couriers), ("customers", customers), ("promotions", promos)):
            df.to_csv(d / f"{name}.csv", index=False)
        sc = scans(list(o.order_id), split)
        sc.to_csv(d / "scan_events.csv", index=False)
        invoices(list(o.order_id), split).to_csv(d / "invoices.csv", index=False)
        if split == "test":
            pd.DataFrame({"order_id": o.order_id, "status": "normal"}).to_csv(root / "sample_submission.csv", index=False)
    return root


class CompetitionBase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.mkdtemp(prefix="aica_p19_")
        cls.root = make_competition(Path(cls._tmp) / "comp")
        cls.dm = build_data_map(cls.root, sample_rows=1000)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls._tmp, ignore_errors=True)


class DataMapTests(CompetitionBase):
    def test_tables_and_splits(self):
        found = find_tables(self.root)
        self.assertEqual({s for s, _ in found}, {"train", "test", ""})
        self.assertEqual(self.dm.splits, ["test", "train"])
        self.assertEqual(self.dm.submission_file, "sample_submission.csv")
        self.assertEqual(len(self.dm.tables), 14)

    def test_main_id_and_target(self):
        self.assertEqual(self.dm.main_table, "orders")
        self.assertEqual(self.dm.id_column, "order_id")
        self.assertEqual(self.dm.target_columns, ["status"])
        self.assertEqual(self.dm.train_only_columns, ["orders.status"])

    def test_primary_keys(self):
        keys = {t.name: t.primary_key for t in self.dm.tables if t.split == "train"}
        self.assertEqual(keys, {"orders": "order_id", "hubs": "hub_id", "couriers": "courier_id",
                                "customers": "customer_id", "promotions": "promo_id",
                                "scan_events": "event_id", "invoices": "invoice_id"})

    def test_roles(self):
        roles = {t.name: t.role for t in self.dm.tables}
        self.assertEqual(roles["orders"], "main")
        for name in ("hubs", "couriers", "customers", "promotions"):
            self.assertEqual(roles[name], "lookup", name)
        self.assertEqual(roles["scan_events"], "child")
        self.assertEqual(roles["invoices"], "child")

    def test_relations(self):
        rels = {(r.child_table, r.child_column, r.parent_table) for r in self.dm.relations}
        for expected in (("orders", "customer_id", "customers"), ("orders", "courier_id", "couriers"),
                         ("orders", "hub_id", "hubs"), ("orders", "promo_id", "promotions"),
                         ("couriers", "hub_id", "hubs"), ("scan_events", "order_id", "orders"),
                         ("scan_events", "hub_id", "hubs"), ("invoices", "order_id", "orders")):
            self.assertIn(expected, rels)
        # no relation from a numeric/non-key column
        self.assertFalse(any(r.child_column in ("weight", "seq", "gap") for r in self.dm.relations))

    def test_sentinel_warning_and_identical_lookups(self):
        promo = [r for r in self.dm.relations if r.child_column == "promo_id"][0]
        self.assertIn("NO_PROMO", promo.unmatched_examples)
        self.assertAlmostEqual(promo.row_match_share, 0.5, places=2)
        self.assertTrue(any("promo_id" in w and "NO_PROMO" in w for w in self.dm.warnings))
        hubs = self.dm.table("hubs", "test")
        self.assertTrue(hubs.same_as.endswith("hubs.csv"))

    def test_round_trip_and_summary(self):
        again = data_map_from_dict(self.dm.to_dict())
        self.assertEqual(again.to_dict(), self.dm.to_dict())
        text = "\n".join(self.dm.summary_lines())
        self.assertIn("main table: orders (id: order_id)", text)
        self.assertIn("join scan_events.order_id -> orders.order_id", text)
        self.assertLess(len(text), 4000)

    def test_count_rows(self):
        self.assertEqual(count_rows(self.root / "train" / "orders.csv"), 60)
        p = Path(self._tmp) / "no_newline.csv"
        p.write_bytes(b"a,b\n1,2\n3,4")
        self.assertEqual(count_rows(p), 2)

    def test_no_submission_falls_back_to_train_only_column(self):
        other = Path(self._tmp) / "nosub"
        shutil.copytree(self.root, other)
        (other / "sample_submission.csv").unlink()
        dm = build_data_map(other, sample_rows=1000)
        self.assertEqual(dm.main_table, "orders")
        self.assertEqual(dm.target_columns, ["status"])
        self.assertTrue(dm.warnings)

    def test_empty_folder(self):
        empty = Path(self._tmp) / "empty"
        empty.mkdir()
        with self.assertRaises(FileNotFoundError):
            build_data_map(empty)


class JoinPlanTests(CompetitionBase):
    def test_plan_order_and_prefixes(self):
        plan = join_plan(self.dm)
        lookups = [(s["table"], s["left_column"], s["prefix"]) for s in plan if s["action"] == "merge_lookup"]
        self.assertIn(("customers", "customer_id", "customer_"), lookups)
        self.assertIn(("hubs", "hub_id", "hub_"), lookups)
        self.assertIn(("hubs", "courier_hub_id", "courier_hub_"), lookups)
        self.assertLess(lookups.index(("couriers", "courier_id", "courier_")),
                        lookups.index(("hubs", "courier_hub_id", "courier_hub_")))
        children = [(s["table"], s["key"], s["order_column"]) for s in plan if s["action"] == "aggregate_child"]
        self.assertEqual(sorted(children), [("invoices", "order_id", "invoice_id"), ("scan_events", "order_id", "seq")])
        actions = [s["action"] for s in plan]
        self.assertEqual(actions, sorted(actions, key=lambda a: a != "merge_lookup"))

    def test_depth_limit(self):
        plan = join_plan(self.dm, max_depth=1)
        self.assertFalse(any(s["left_column"] == "courier_hub_id" for s in plan if s["action"] == "merge_lookup"))


class BuilderTests(CompetitionBase):
    def test_train_frame(self):
        plan = join_plan(self.dm)
        frame, report = build_features(self.dm, plan, "train")
        self.assertEqual(len(frame), 60)
        self.assertTrue(frame["order_id"].is_unique)
        self.assertEqual(list(frame["order_id"][:3]), ["ORD-00000", "ORD-00001", "ORD-00002"])
        row = frame.set_index("order_id").loc["ORD-00002"]
        self.assertEqual(row["customer_segment"], "z")
        self.assertEqual(row["courier_hub_hub_type"], "a")          # courier 2 -> HUB-002 -> type a
        self.assertEqual(row["scan_event_n"], 3)
        self.assertAlmostEqual(row["scan_event_gap_sum"], 3.0)      # gaps 0,1,2 (j % 2 == 0)
        self.assertEqual(row["scan_event_event_type_last"], "deliver")
        self.assertEqual(row["scan_event_event_type=transit"], 1)
        self.assertEqual(row["invoice_amount_sum"], 200)
        self.assertTrue(pd.isna(frame.set_index("order_id").loc["ORD-00003", "promotion_discount"]))
        steps = {s["table"] + ":" + s.get("left_column", ""): s for s in report["steps"]}
        self.assertEqual(steps["promotions:promo_id"]["match_share"], 0.5)
        self.assertEqual(report["main_rows"], 60)

    def test_test_frame_aligned(self):
        plan = join_plan(self.dm)
        train, rep = build_features(self.dm, plan, "train")
        test, _ = build_features(self.dm, plan, "test", levels=rep["levels"])
        test = align_test(train, test, ["status"])
        self.assertEqual(list(test.columns), [c for c in train.columns if c != "status"])
        self.assertEqual(len(test), 20)

    def test_sample_rows(self):
        frame, report = build_features(self.dm, join_plan(self.dm), "train", nrows=10, chunk_rows=7)
        self.assertEqual(len(frame), 10)
        scan = [s for s in report["steps"] if s["table"] == "scan_events"][0]
        self.assertEqual(scan["rows_read"], 120)
        self.assertEqual(scan["rows_used"], 19)

    def test_blocks_equal_single_pass(self):
        df = pd.read_csv(self.root / "train" / "scan_events.csv")
        one = aggregate_child(df, "order_id", "s_", "seq")
        blocks = aggregate_blocks(df, "order_id", "s_", "seq", block_ids=7)
        pd.testing.assert_frame_equal(one.sort_index(), blocks.sort_index()[one.columns], check_dtype=False)

    def test_duplicate_main_id_refused(self):
        other = Path(self._tmp) / "dup"
        shutil.copytree(self.root, other)
        o = pd.read_csv(other / "train" / "orders.csv")
        pd.concat([o, o.head(1)]).to_csv(other / "train" / "orders.csv", index=False)
        dm = build_data_map(other, sample_rows=1000)
        dm.main_table, dm.id_column = "orders", "order_id"
        with self.assertRaises(ValueError):
            build_features(dm, [], "train")


if __name__ == "__main__":
    unittest.main()
