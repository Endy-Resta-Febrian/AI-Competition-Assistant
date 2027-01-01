"""Extra tables in /code: a row of train knows only what happened before its own date."""

import json
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pandas as pd

from src.code_assistant import loop, tables
from src.orchestrator import code_commands as cc
from tests.test_code_command import Folder, answer
from tests.test_code_tables import SCRIPT, link


def days(numbers):
    return (pd.Timestamp("2024-01-01") + pd.to_timedelta(np.asarray(numbers), "D")).strftime("%Y-%m-%d")


def shop(rows=600, seed=0, missing=True):
    """Orders with a date for 40 customers, and purchases before and after them. Purchases stop where test begins."""
    rng = np.random.default_rng(seed)
    main = pd.DataFrame({"id": range(rows), "id_pelanggan": rng.integers(0, 42, rows), "tanggal_pesan": days(np.sort(rng.integers(0, 300, rows)))})
    main["batal"] = rng.choice(["ya", "tidak"], rows)
    cut = int(rows * 0.8)
    limit = (pd.Timestamp(main["tanggal_pesan"][cut]) - pd.Timestamp("2024-01-01")).days
    n = 1500
    buys = pd.DataFrame({"id_pelanggan": rng.integers(0, 40, n), "waktu": days(rng.integers(0, limit, n)), "id_produk": rng.integers(1, 9, n),
                         "jumlah": rng.normal(1e6, 1, n), "nilai": rng.integers(1, 5, n) * 1.0, "warna": rng.choice(list("abc"), n)})
    if missing:
        buys.loc[rng.random(n) < 0.1, "nilai"] = np.nan
        buys.loc[rng.random(n) < 0.1, "warna"] = None
        buys.loc[rng.random(n) < 0.02, "waktu"] = None
    return {"train": main[:cut].reset_index(drop=True), "test": main[cut:].drop(columns="batal").reset_index(drop=True), "beli": buys}


def joined(frames, until=None, test=True):
    names = [n for n in frames if n not in tables.MAIN]
    return tables.Links(lambda n: frames[n].copy(), names, "batal", None, tables.parse_until(until or []), test)


class Summaries(unittest.TestCase):
    def compare(self, frames, made, buys, dates, prefix="beli__"):
        """Every row against a summary of the rows that a person would filter by hand."""
        for at in range(0, len(made), 7):
            row, now = made.iloc[at], pd.Timestamp(dates.iloc[at])
            past = buys[(buys["id_pelanggan"] == row["id_pelanggan"]) & (pd.to_datetime(buys["waktu"]) < now)].sort_values("waktu", kind="stable")
            value, when = past["nilai"], pd.to_datetime(past["waktu"])
            expected = {"baris": len(past), "nilai__rerata": value.mean(), "nilai__jumlah": value.sum(min_count=1), "nilai__min": value.min(),
                        "nilai__maks": value.max(), "nilai__sebaran": value.std(), "jumlah__sebaran": past["jumlah"].std(),
                        "nilai__terakhir": value.dropna().iloc[-1] if value.notna().any() else np.nan,
                        "id_produk__beda": past["id_produk"].nunique() if len(past) else np.nan,
                        "waktu__hari_sejak_terakhir": (now - when.max()).days if len(past) else np.nan,
                        "waktu__hari_sejak_pertama": (now - when.min()).days if len(past) else np.nan,
                        "waktu__rentang_hari": (when.max() - when.min()).days if len(past) else np.nan,
                        "warna__bagian_b": (past["warna"].dropna() == "b").mean(), "warna__beda": past["warna"].nunique() if len(past) else np.nan}
            for name, wanted in expected.items():
                np.testing.assert_allclose(row[prefix + name], wanted, rtol=1e-6, atol=1e-6, err_msg=f"{name} {at}")
            often = past["warna"].mode()
            self.assertEqual(row[prefix + "warna__tersering"] if len(often) else None, often.iloc[0] if len(often) else None)

    def test_only_earlier_rows_count(self):
        frames = shop()
        links = joined(frames)
        self.assertEqual(links.found["beli"].until, ["tanggal_pesan", "waktu"])
        self.assertIn("'waktu'-nya sebelum 'tanggal_pesan'", links.notes[0])
        self.assertIn("tidak dipakai", links.notes[1])
        for side in ("test", "train"):
            made = links.attach(frames[side], side)
            self.compare(frames, made, frames["beli"], frames[side]["tanggal_pesan"])
        pd.testing.assert_frame_equal(made[frames["train"].columns], frames["train"])

    def test_later_rows_change_nothing(self):
        frames = shop()
        before = joined(frames).attach(frames["train"], "train")
        half = pd.to_datetime(frames["beli"]["waktu"]) >= "2024-05-01"
        frames["beli"].loc[half, ["jumlah", "nilai"]] = -5.0
        after = joined(frames).attach(frames["train"], "train")
        early = frames["train"]["tanggal_pesan"] <= "2024-05-01"
        self.assertGreater(early.sum(), 50)
        pd.testing.assert_frame_equal(before[early], after[early])
        self.assertFalse(before.equals(after))

    def test_through_an_account_and_with_products(self):
        frames = shop(missing=False)
        buys = frames["beli"]
        account = pd.DataFrame({"id_pelanggan": range(41), "id_akun": [f"A{i}" for i in range(41)], "kota": "x"})
        frames["akun"] = account
        frames["beli"] = buys.assign(id_akun=buys["id_pelanggan"].map("A{}".format)).drop(columns="id_pelanggan")
        frames["produk"] = pd.DataFrame({"id_produk": range(1, 9), "harga": np.arange(8) * 10.0})
        links = joined(frames)
        self.assertEqual(links.found["beli"].parent, "akun")
        made = links.attach(frames["train"], "train")
        self.compare(frames, made, buys, frames["train"]["tanggal_pesan"], "akun__beli__")
        row = made[made["akun__beli__baris"] > 5].iloc[-1]
        past = buys[(buys["id_pelanggan"] == row["id_pelanggan"]) & (buys["waktu"] < row["tanggal_pesan"])]
        self.assertAlmostEqual(row["akun__beli__produk__harga__rerata"], ((past["id_produk"] - 1) * 10.0).mean())

    def test_hours_and_numbers_as_time(self):
        main = pd.DataFrame({"id_orang": [1, 1, 1, 2] * 10, "saat": ["2024-01-02 08:00", "2024-01-02 12:00", "2024-01-03 01:00", None] * 10})
        log = pd.DataFrame({"id_orang": [1, 1, 2], "jam": ["2024-01-02 08:00", "2024-01-02 09:30", "2024-01-01 00:00"], "x": [1.0, 2, 3]})
        frames = {"train": main, "log": log}
        made = joined(frames, ["log=saat:jam"], test=False).attach(main, "train")
        self.assertEqual(made["log__baris"].head(4).tolist(), [0, 2, 2, 0])         # the same moment is not earlier
        self.assertAlmostEqual(made["log__jam__hari_sejak_terakhir"][1], 2.5 / 24)
        frames["log"] = log.assign(jam=["2024-01-02", "2024-01-01", "2024-01-01"])
        made = joined(frames, ["log=saat"], test=False).attach(main, "train")
        self.assertEqual(made["log__baris"].head(4).tolist(), [1, 1, 2, 0])         # nobody knows the hour on that day
        numbers = {"train": pd.DataFrame({"id_orang": [1, 1, 2], "bulan": [3, 1, 2]}), "log": pd.DataFrame(
            {"id_orang": [1, 1, 1, 2], "bulan_ke": [0, 1, 2, 2], "x": [1.0, 2, 4, 8]})}
        made = joined(numbers, ["log=bulan:bulan_ke"], test=False).attach(numbers["train"], "train")
        self.assertEqual(made["log__x__jumlah"].fillna(-1).tolist(), [7, 1, -1])
        self.assertEqual(made["log__bulan_ke__sejak_terakhir"].fillna(-1).tolist(), [1, 1, -1])


class Decide(unittest.TestCase):
    def until(self, frames, **options):
        links = joined(frames, **options)
        return links.found["beli"].until, " ".join(links.notes)

    def test_a_start_date_keeps_all_rows(self):
        frames = shop()
        for side in ("train", "test"):
            frames[side]["tanggal_pesan"] = days(np.arange(len(frames[side])) % 5)
        until, notes = self.until(frames)
        self.assertIsNone(until)
        self.assertIn("Hampir semua baris 'beli' sesudah", notes)

    def test_later_rows_that_test_also_has(self):
        frames = shop()
        frames["test"]["tanggal_pesan"] = frames["train"]["tanggal_pesan"].sample(len(frames["test"]), random_state=0).to_numpy()
        until, notes = self.until(frames)
        self.assertIsNone(until)
        self.assertIn("juga ada untuk data test", notes)
        self.assertEqual(self.until(frames, until=["beli=tanggal_pesan"])[0], ["tanggal_pesan", "waktu"])

    def test_without_a_test_table_or_later_rows(self):
        frames = shop()
        self.assertEqual(self.until(frames, test=False)[0], ["tanggal_pesan", "waktu"])
        self.assertIsNone(self.until(frames, until=["beli=semua"])[0])
        frames["beli"]["waktu"] = "2023-05-01"
        frames["beli"].loc[0, "waktu"] = "2023-06-01"
        until, notes = self.until(frames)
        self.assertIsNone(until)
        self.assertNotIn("--until", notes)

    def test_mistakes(self):
        frames = {**shop(), "kota": pd.DataFrame({"id_pelanggan": range(42), "luas": range(42)})}
        for option, message in (("zzz=tanggal_pesan", "tabel yang tidak ada"), ("beli=zzz", "tidak ada di train"), ("beli", "Contoh"),
                                ("beli=batal", "tidak ada di test"), ("beli=tanggal_pesan:zzz", "tidak ketemu"),
                                ("beli=tanggal_pesan:nilai", "sama-sama"), ("kota=tanggal_pesan", "satu baris per kunci")):
            with self.subTest(option), self.assertRaisesRegex(tables.LinkError, message):
                joined(frames, [option])

    def test_old_calls_still_work(self):
        frames = shop()
        self.assertIn("beli__baris", link(frames, "batal").attach(frames["train"], "train"))


class InTheCommand(Folder):
    def test_the_option_reaches_the_script_and_the_next_run(self):
        paths = self.write(**shop(240))
        assistant = SimpleNamespace(config={"llm": {"model": "m"}}, model_switcher=None, conversation=None)

        def run(options):
            return self.quiet(cc.run_code, assistant, options, ask=lambda _: answer(SCRIPT.replace("berhenti", "batal")), runs_dir=self.root / "runs")
        with mock.patch.object(loop, "write_notebook", return_value=(None, "")):
            result = run(f'--train "{paths["train"]}" --test "{paths["test"]}" --table "{paths["beli"]}" --until beli=tanggal_pesan:waktu '
                         "--target batal --id id Buat submission")
            self.assertTrue(result.ok, self.printed.getvalue())
            self.assertIn("'waktu'-nya sebelum 'tanggal_pesan'", result.output)
            self.assertEqual(json.loads((result.folder / "run.json").read_text(encoding="utf-8"))["until"], {"beli": ["tanggal_pesan", "waktu"]})
            again = run("--from " + result.folder.name + " --until beli=semua tambah model")
        self.assertIn("diringkas per kunci", again.output)


if __name__ == "__main__":
    unittest.main()
