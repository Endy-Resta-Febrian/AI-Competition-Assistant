import unittest

import pandas as pd

from src.dataset.readiness_gate import UniversalDatasetReadinessGate


class TestReadinessIdOverlap(unittest.TestCase):

    def setUp(self):
        self.gate = UniversalDatasetReadinessGate()

    def make_train(self):
        n = 30
        return pd.DataFrame({
            "record_id": list(range(100, 100 + n)),
            "age": [20 + (i % 10) for i in range(n)],
            "target": [100.0 + (i * 10.0) for i in range(n)],
        })

    def make_test(self, ids=None):
        if ids is None:
            ids = list(range(200, 210))

        return pd.DataFrame({
            "record_id": ids,
            "age": [25 + (i % 5) for i in range(len(ids))],
        })

    def evaluate(self, train=None, test=None, id_column="record_id"):
        return self.gate.evaluate(
            dataframe=self.make_train() if train is None else train,
            target_column="target",
            task_type="regression",
            id_column=id_column,
            test_dataframe=test,
        )

    def test_disjoint_train_test_ids_are_ready(self):
        result = self.evaluate(test=self.make_test())

        self.assertEqual(result.checks["test_id_integrity"]["status"], "PASS")
        self.assertEqual(
            result.checks["train_test_id_overlap"]["status"],
            "PASS",
        )
        self.assertEqual(
            result.checks["train_test_id_overlap"]["details"]["overlap_count"],
            0,
        )
        self.assertEqual(result.status, "READY")

    def test_overlapping_ids_block_readiness(self):
        result = self.evaluate(
            test=self.make_test([129, 200, 201, 202, 203])
        )

        self.assertEqual(
            result.checks["train_test_id_overlap"]["status"],
            "BLOCKED",
        )
        self.assertEqual(
            result.checks["train_test_id_overlap"]["details"]["overlap_count"],
            1,
        )
        self.assertEqual(result.status, "BLOCKED")

    def test_missing_test_id_blocks_readiness(self):
        result = self.evaluate(
            test=self.make_test([200, None, 202, 203, 204])
        )

        self.assertEqual(
            result.checks["test_id_integrity"]["status"],
            "BLOCKED",
        )
        self.assertEqual(result.status, "BLOCKED")

    def test_duplicate_test_ids_block_readiness(self):
        result = self.evaluate(
            test=self.make_test([200, 200, 202, 203, 204])
        )

        self.assertEqual(
            result.checks["test_id_integrity"]["status"],
            "BLOCKED",
        )
        self.assertEqual(result.status, "BLOCKED")

    def test_missing_test_id_column_blocks_readiness(self):
        test = self.make_test().drop(columns=["record_id"])
        result = self.evaluate(test=test)

        self.assertEqual(
            result.checks["test_id_integrity"]["status"],
            "BLOCKED",
        )
        self.assertEqual(result.status, "BLOCKED")

    def test_missing_train_id_column_blocks_without_crashing(self):
        train = self.make_train().drop(columns=["record_id"])
        result = self.evaluate(train=train, test=self.make_test())

        self.assertEqual(
            result.checks["id_integrity"]["status"],
            "BLOCKED",
        )
        self.assertEqual(
            result.checks["train_test_id_overlap"]["status"],
            "BLOCKED",
        )
        self.assertEqual(result.status, "BLOCKED")

    def test_overlap_is_not_applicable_without_declared_id(self):
        train = self.make_train().drop(columns=["record_id"])
        test = self.make_test().drop(columns=["record_id"])

        result = self.evaluate(
            train=train,
            test=test,
            id_column=None,
        )

        self.assertEqual(
            result.checks["train_test_id_overlap"]["status"],
            "NOT_APPLICABLE",
        )

    def test_overlap_is_not_applicable_without_test_dataset(self):
        result = self.evaluate(test=None)

        self.assertEqual(
            result.checks["train_test_id_overlap"]["status"],
            "NOT_APPLICABLE",
        )

    def test_id_checks_do_not_modify_source_dataframes(self):
        train = self.make_train()
        test = self.make_test()

        train_before = train.copy(deep=True)
        test_before = test.copy(deep=True)

        self.evaluate(train=train, test=test)

        pd.testing.assert_frame_equal(train, train_before)
        pd.testing.assert_frame_equal(test, test_before)


if __name__ == "__main__":
    unittest.main()
