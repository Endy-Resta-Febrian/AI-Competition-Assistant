"""Features from earlier target values in /code: correct numbers, no unknown answers, and a safe default."""

import json
from unittest import mock

import numpy as np
import pandas as pd

from src.code_assistant import kit, lags, prompt
from tests.test_code_command import Folder


def shops(days=400, start="2024-01-01", seed=0):
    """Two shops x three items, a weekly pattern, a level per series, closed on some days."""
    rng = np.random.default_rng(seed)
    rows = [(day, shop, item, 50 * shop + 10 * item + 8 * (day.day_of_week >= 5) + rng.normal())
            for day in pd.date_range(start, periods=days) for shop in (1, 2) for item in (1, 2, 3) if rng.random() > 0.05]
    frame = pd.DataFrame(rows, columns=["tanggal", "toko", "barang", "terjual"])
    frame["tanggal"] = frame["tanggal"].astype(str)
    return frame.sample(frac=1, random_state=1).reset_index(drop=True)


class PastValuesTests(Folder):
    def test_numbers_equal_a_slow_calculation(self):
        frame = shops(120)
        made = lags.PastValues(frame, frame["terjual"], "tanggal", ["toko", "barang"], horizon=10)
        numbers = made.numbers(frame)
        dates = pd.to_datetime(frame["tanggal"])
        for row in range(0, len(frame), 37):
            same = (frame["toko"] == frame["toko"][row]) & (frame["barang"] == frame["barang"][row])
            past = pd.Series(frame["terjual"][same].to_numpy(), index=dates[same]).sort_index()
            day = dates[row]
            known = past[past.index <= day - pd.Timedelta(days=10)]
            week = known[known.index > day - pd.Timedelta(days=17)]
            expected = {"terakhir": known.iloc[-1] if len(known) else np.nan, "rerata_7_hari": week.mean(),
                        "14_hari_lalu": past.get(day - pd.Timedelta(days=14), np.nan), "rerata_semua": known.mean(),
                        "sebaran_28_hari": known[known.index > day - pd.Timedelta(days=38)].std(ddof=0)}
            for name, value in expected.items():
                np.testing.assert_allclose(numbers.loc[row, f"lalu__{name}"], value, atol=1e-6, err_msg=name)

    def test_values_inside_the_horizon_are_never_used(self):
        frame = shops(120)
        dates = pd.to_datetime(frame["tanggal"])
        day = pd.Timestamp("2024-04-01")
        changed = frame["terjual"].where(dates <= day - pd.Timedelta(days=10), 1e6)
        a, b = (lags.PastValues(frame, y, "tanggal", ["toko", "barang"], horizon=10) for y in (frame["terjual"], changed))
        rows = frame[dates == day]
        self.assertGreater(len(rows), 3)
        names = [n for n in a.names if n in b.names]
        np.testing.assert_allclose(a.numbers(rows)[names], b.numbers(rows)[names], atol=1e-6)

    def test_steps_of_the_time_column(self):
        for values, unit, season in (
                (pd.date_range("2020-01-01", periods=40, freq="MS").astype(str), "bulan", 12),
                (pd.date_range("2020-01-31", periods=40, freq="ME").astype(str), "bulan", 12),
                (pd.date_range("2020-01-05", periods=40, freq="7D").astype(str), "minggu", 52),
                (pd.date_range("2020-01-01", periods=40, freq="h").astype(str), "jam", 24),
                (pd.date_range("2020-01-01 03:17:11", periods=40, freq="25001s").astype(str), "hari", 7),
                (np.arange(5, 85, 2), "langkah", None)):
            with self.subTest(unit):
                series = pd.Series(values, name="waktu")
                clock = lags.Clock(series)
                self.assertEqual((clock.name, clock.season), (unit, season))
                if unit != "hari":
                    self.assertEqual(clock.steps(series).tolist(), list(range(40)))

    def test_series_are_found(self):
        frame = shops(60)
        self.assertEqual(sorted(lags.find_series(frame, "tanggal", {"terjual"})), ["barang", "toko"])
        one = frame[(frame["toko"] == 1) & (frame["barang"] == 1)]
        self.assertEqual(lags.find_series(one, "tanggal", {"terjual"}), [])
        self.assertIsNone(lags.find_series(pd.concat([frame, frame]), "tanggal", {"terjual"}))


class KitTests(Folder):
    def tables(self, days=20):
        frame = shops()
        frame["id"] = np.arange(len(frame))
        late = pd.to_datetime(frame["tanggal"]) >= pd.Timestamp("2024-01-01") + pd.Timedelta(days=400 - days)
        self.truth = frame.loc[late, "terjual"].reset_index(drop=True)
        paths = self.write(train=frame[~late], test=frame[late].drop(columns="terjual"))
        self.configure(tables=paths, target="terjual", id_column="id")
        return kit.load("train"), kit.load("test")

    def test_made_by_default_for_a_test_table_in_the_future(self):
        train, test = self.tables()
        # A number per series, so that only its own past tells the level.
        train, test = (t.assign(toko=t["toko"].map({1: "a", 2: "b"})) for t in (train, test))
        result = self.quiet(kit.cross_validate, train, "terjual", models=["ridge", "lightgbm"])
        printed = self.printed.getvalue()
        self.assertIn("Fitur waktu sebelumnya per", printed)
        self.assertIn("minimal 20 hari", printed)
        self.assertIn("tanpa_lag dibanding semua fitur", printed)
        self.assertEqual(set(result.table["model"]), {"ridge", "lightgbm", "ridge+tanpa_lag", "lightgbm+tanpa_lag"})
        summary = json.loads((self.root / "out" / "validation_summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["past_values"]["horizon"], 20)
        self.assertEqual(sorted(summary["past_values"]["series"]), ["barang", "toko"])
        for name in ("ridge", "lightgbm+tanpa_lag"):
            predicted = self.quiet(result.fit(name).predict, test)
            self.assertLess(float((predicted - self.truth).abs().mean()), 4, name)
        self.assertFalse(any(c.startswith("lalu__") for c in result._problem.without_past))

    def test_switched_off(self):
        train, _ = self.tables()
        result = self.quiet(kit.cross_validate, train, "terjual", models="ridge", lags=False)
        self.assertEqual(result.table["model"].tolist(), ["ridge"])
        self.quiet(kit.cross_validate, train, "terjual", models="ridge", time_column=False, folds=3)
        self.assertNotIn("waktu sebelumnya", self.printed.getvalue())

    def test_named_series_horizon_and_log_metric_without_a_test_table(self):
        self.configure(tables={}, target="terjual")
        result = self.quiet(kit.cross_validate, shops(), "terjual", models="ridge", metric="rmsle", time_column="tanggal",
                            lags=["toko", "barang"], horizon=7)
        self.assertEqual(result._problem.features.past.horizon, 7)
        self.assertLess(result._problem.X["lalu__terakhir"].max(), 10)          # on the log scale
        self.quiet(kit.cross_validate, shops(), "terjual", models="ridge", time_column="tanggal", lags=True)
        self.assertIn("perkiraan dari ukuran fold", self.printed.getvalue())

    def test_works_with_selection_and_improve(self):
        train, test = self.tables()
        result = self.quiet(kit.cross_validate, train, "terjual", models="ridge", folds=3, selection="forward")
        self.assertIn("ridge+forward", set(result.table["model"]))
        self.assertTrue(any(c.startswith("lalu__") for c in result.selected["forward"]))
        self.quiet(result.improve, minutes=0.05)
        self.assertEqual(len(result.fit().predict(test)), len(test))

    def test_two_classes(self):
        train = shops()
        train["ramai"] = np.where(train.pop("terjual") > 80, "ya", "tidak")
        self.configure(tables={}, target="ramai")
        result = self.quiet(kit.cross_validate, train, "ramai", models="lightgbm", time_column="tanggal", lags=True)
        self.assertIn("lightgbm+tanpa_lag", set(result.table["model"]))

    def test_mistakes(self):
        train, _ = self.tables()
        self.configure(tables={}, target="terjual")
        for message, options in (("butuh time_column", {"lags": True}),
                                 ("Kolom deret", {"lags": "zzz", "time_column": "tanggal"}),
                                 ("horizon", {"horizon": 0, "time_column": "tanggal"})):
            with self.subTest(message), self.assertRaisesRegex(ValueError, message):
                self.quiet(kit.cross_validate, train, "terjual", **options)

    def test_unsuitable_data_is_only_a_note(self):
        train, _ = self.tables()
        with self.subTest("too long"), mock.patch.object(lags, "MAX_CELLS", 10):
            self.quiet(kit.cross_validate, train, "terjual", models="ridge")
            self.assertIn("Fitur waktu sebelumnya tidak dibuat", self.printed.getvalue())
            with self.assertRaisesRegex(ValueError, "Terlalu besar"):
                self.quiet(kit.cross_validate, train, "terjual", models="ridge", time_column="tanggal", lags=["toko", "barang"])

    def test_the_model_is_told(self):
        text = prompt.system_prompt(["train", "test"])
        self.assertIn('lags=["store", "item"]', text)

