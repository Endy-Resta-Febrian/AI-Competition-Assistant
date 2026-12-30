"""The comparison of the training and test tables in /code: quiet when they are alike, and it names what differs."""

import io
import json
import unittest
from contextlib import redirect_stdout
from unittest import mock

import numpy as np
import pandas as pd

from src.code_assistant import kit, shift
from tests.test_code_command import Folder


def made(rows, seed, move=0.0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"luas": rng.normal(move, 1, rows), "kamar": rng.integers(1, 6, rows).astype(float),
                         "kota": rng.choice(["A", "B", "C"], rows).astype(object),
                         "tiket": np.array([f"t{i}" for i in rng.integers(0, rows, rows)], dtype=object)})


class Compare(unittest.TestCase):
    def compare(self, train, test):
        return shift.compare(train, test, ["kota", "tiket"])

    def test_equal_tables_give_no_warning(self):
        for seed in range(6):       # "tiket" has mostly new values in test, which is normal for such a column
            rows = (900, 400) if seed % 2 else (300, 150)
            found = self.compare(made(rows[0], seed), made(rows[1], seed + 100))
            with self.subTest(seed):
                self.assertFalse(found.found, found)
                self.assertIn("mirip", found.lines()[0])
                self.assertNotIn("[catatan]", "\n".join(found.lines()))

    def test_differences_are_named(self):
        test = made(500, 1, move=1.5)
        test.loc[::2, "kota"] = "Surabaya"
        test.loc[::3, "kamar"] = np.nan
        found = self.compare(made(900, 0), test)
        self.assertGreater(found.auc, 0.8)
        self.assertEqual({c["column"] for c in found.columns}, {"luas", "kota", "kamar"})
        text = "\n".join(found.lines())
        self.assertIn("sangat berbeda", text)
        self.assertIn("'Surabaya' 0% di train, 50% di test", text)
        self.assertIn("kosong 0% di train, 33% di test", text)
        json.dumps(found.describe())

    def test_a_difference_between_columns_only(self):
        rng = np.random.default_rng(0)
        base, sign = rng.normal(size=1500), np.r_[np.ones(900), -np.ones(600)]
        both = pd.DataFrame({"x": base, "y{1}": base * sign})      # the same columns, but turned around in test
        found = shift.compare(both[:900].reset_index(drop=True), both[900:].reset_index(drop=True), [])
        self.assertEqual(found.columns, [])
        self.assertTrue(found.found)
        self.assertIn("y{1}", "\n".join(found.lines()))

    def test_odd_columns_and_small_tables(self):
        self.assertIsNone(self.compare(made(900, 0), made(40, 1)))
        train, test = made(300, 0), made(300, 1)
        test["luas"], test["kota"] = np.nan, np.nan
        found = self.compare(train, test)
        self.assertEqual({c["column"] for c in found.columns}, {"luas", "kota"})


class InTheScript(Folder):
    def tables(self, move):
        train, test = made(400, 0), made(200, 1, move)
        train["harga"] = train["luas"] * 10 + train["kamar"]
        for frame in (train, test):
            frame.insert(0, "id", range(len(frame)))
        return self.write(train=train, test=test)

    def run_script(self, move, **configure):
        self.configure(tables=self.tables(move), target="harga", id_column="id", **configure)
        printed = io.StringIO()
        with redirect_stdout(printed):
            result = kit.cross_validate(kit.load("train"), target="harga", models=["ridge"], folds=2)
            model, test = result.fit(), kit.load("test")
            model.predict(kit.load("train"))
            before = printed.getvalue()
            kit.save_submission(model.predict(test))
            model.predict(test)
        self.assertNotIn("0.50 = ", before)             # training rows are not compared with themselves
        return printed.getvalue()

    def summary(self):
        return json.loads((self.root / "out" / "validation_summary.json").read_text(encoding="utf-8"))

    def test_the_note_comes_once_and_is_saved(self):
        printed = self.run_script(move=2.0)
        self.assertEqual(printed.count("0.50 = "), 1)
        self.assertIn("  luas: nilai tengah", printed)
        self.assertEqual(self.summary()["train_and_test"]["columns"][0]["column"], "luas")
        self.assertIn("rmse", self.summary()["metrics"])

    def test_alike_tables_and_the_sample(self):
        self.assertIn("mirip", self.run_script(move=0.0))
        self.assertNotIn("0.50 = ", self.run_script(move=2.0, sample=150))

    def test_a_problem_does_not_stop_the_submission(self):
        with mock.patch.object(shift, "compare", side_effect=RuntimeError("rusak")):
            printed = self.run_script(move=0.0)
        self.assertIn("tidak bisa diperiksa", printed)
        self.assertIn("Submission ditulis", printed)


if __name__ == "__main__":
    unittest.main()
