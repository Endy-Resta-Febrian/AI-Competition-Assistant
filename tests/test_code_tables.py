"""Extra tables in /code: they connect on the right key, and nothing of the answers comes in with them."""

import json
import os
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pandas as pd

from src.code_assistant import kit, loop, prompt, tables
from src.orchestrator import code_commands as cc
from tests.test_code_command import IMPORT, Folder, answer

SCRIPT = IMPORT + '''
train = kit.load("train")
test = kit.load("test")
result = kit.cross_validate(train, target="berhenti", models=["lightgbm"], folds=3)
kit.save_submission(result.fit().predict(test))
'''


def shop(customers=400, seed=0):
    """Customers whose answer follows from their purchases, with products in a third table."""
    rng = np.random.default_rng(seed)
    codes = [f"P{i:04d}" for i in range(customers)]
    products = pd.DataFrame({"id_produk": range(1, 31), "harga": rng.uniform(1, 50, 30).round(2),
                             "jenis": rng.choice(["buku", "alat"], 30)})
    rows = customers * 12
    buyers = rng.integers(0, customers - 5, rows)           # five customers never bought anything
    sales = pd.DataFrame({"id": range(rows), "id_pelanggan": np.array(codes)[buyers], "id_produk": rng.integers(1, 31, rows),
                          "jumlah": rng.integers(1, 5, rows) + (buyers % 2) * 3,
                          "tanggal": (pd.Timestamp("2024-01-01") + pd.to_timedelta(rng.integers(0, 200, rows), "D")).strftime("%Y-%m-%d")})
    people = pd.DataFrame({"id": range(customers), "id_pelanggan": codes, "umur": rng.integers(18, 70, customers)})
    people["berhenti"] = np.where(np.arange(customers) % 2 == 1, "ya", "tidak")
    return people, sales, products


def link(frames, target=None, keys=None):
    names = [n for n in frames if n not in tables.MAIN]
    return tables.Links(lambda n: frames[n].copy(), names, target, keys)


class Connect(unittest.TestCase):
    def setUp(self):
        people, self.sales, self.products = shop()
        self.frames = {"train": people[:300].reset_index(drop=True), "test": people[300:].drop(columns="berhenti").reset_index(drop=True),
                       "produk": self.products, "transaksi": self.sales}

    def test_summaries_are_right_through_two_tables(self):
        links = link(self.frames, "berhenti")
        self.assertIn("lewat id_pelanggan (banyak baris", links.notes[0])      # not "id", the row number of both
        self.assertIn("'produk' disambungkan ke transaksi lewat id_produk", links.notes[1])
        train, test = (links.attach(self.frames[side], side) for side in ("train", "test"))
        self.assertEqual([c for c in train.columns if c != "berhenti"], list(test.columns))
        whole = self.sales.merge(self.products, on="id_produk").sort_values("tanggal", kind="stable")
        one = whole[whole["id_pelanggan"] == "P0007"]
        row = train[train["id_pelanggan"] == "P0007"].iloc[0]
        self.assertEqual(row["transaksi__baris"], len(one))
        self.assertEqual(row["transaksi__jumlah__jumlah"], one["jumlah"].sum())
        self.assertAlmostEqual(row["transaksi__produk__harga__rerata"], one["harga"].mean())
        self.assertEqual(row["transaksi__id_produk__beda"], one["id_produk"].nunique())
        self.assertAlmostEqual(row["transaksi__produk__jenis__bagian_buku"], (one["jenis"] == "buku").mean())
        self.assertEqual(row["transaksi__produk__jenis__tersering"], one["jenis"].mode()[0])
        days = pd.to_datetime(one["tanggal"])
        self.assertEqual(row["transaksi__tanggal__rentang_hari"], (days.max() - days.min()).days)
        nobody = test.iloc[-1]
        self.assertEqual(nobody["transaksi__baris"], 0)
        self.assertTrue(np.isnan(nobody["transaksi__jumlah__rerata"]))
        pd.testing.assert_frame_equal(train[self.frames["train"].columns], self.frames["train"])

    def test_test_first_gives_the_same_columns(self):
        links = link(self.frames, "berhenti")
        test = links.attach(self.frames["test"], "test")
        pd.testing.assert_frame_equal(test, link(self.frames, "berhenti").attach(self.frames["test"], "test"))
        self.assertIn("transaksi__jumlah__maks", test.columns)

    def test_lookup_on_two_columns_and_text_numbers(self):
        days = pd.date_range("2024-01-01", periods=60).strftime("%Y-%m-%d")
        train = pd.DataFrame({"toko": np.repeat(range(1, 31), 60), "tanggal": np.tile(days, 30)})
        weather = train.assign(suhu=np.arange(len(train)) * 0.5).sample(frac=1, random_state=0)
        weather["tanggal"] = pd.to_datetime(weather["tanggal"]).dt.strftime("%d/%m/%Y")
        stores = pd.DataFrame({"toko": [f"{i}" for i in range(1, 30)], "luas": range(1, 30)})
        links = link({"train": train, "cuaca": weather, "info": stores})
        made = links.attach(train, "train")
        np.testing.assert_allclose(made["cuaca__suhu"], np.arange(len(train)) * 0.5)
        known = made["toko"] < 30
        self.assertTrue((made.loc[known, "info__luas"] == made.loc[known, "toko"]).all())
        self.assertTrue(made.loc[~known, "info__luas"].isna().all())

    def test_halves_and_given_keys(self):
        sales = self.sales.rename(columns={"id_pelanggan": "pembeli"})
        first = sales["pembeli"].isin(self.frames["train"]["id_pelanggan"])
        frames = {k: v for k, v in self.frames.items() if k in ("train", "test")}
        frames |= {"beli_train": sales[first], "beli_test": sales[~first]}
        with self.assertRaisesRegex(tables.LinkError, "--key beli="):
            link({k: v.drop(columns="id", errors="ignore") for k, v in frames.items()}, "berhenti")
        links = link(frames, "berhenti", tables.parse_keys(["beli=id_pelanggan:pembeli"]))
        self.assertEqual(links.attach(frames["test"], "test")["beli__baris"].sum(), (~first).sum())
        self.assertEqual(links.attach(frames["train"], "train")["beli__baris"].sum(), first.sum())
        for keys, message in ((["x=id"], "tidak ada"), (["beli=id:zzz"], "Kolomnya"), (["beli"], "Contoh")):
            with self.subTest(keys), self.assertRaisesRegex(tables.LinkError, message):
                link(frames, "berhenti", tables.parse_keys(keys))

    def test_answers_do_not_come_in_and_the_future_stays_out(self):
        frames = {**self.frames, "jawaban": self.frames["train"][["id_pelanggan", "berhenti"]].assign(lain=1.0)}
        made = link(frames, "berhenti").attach(frames["train"], "train")
        self.assertFalse([c for c in made.columns if c.startswith("jawaban") and "berhenti" in c])
        self.assertFalse([n for n in link(self.frames).notes if "sesudah" in n])
        frames["train"] = frames["train"].assign(daftar="2024-02-01")
        frames["train"].loc[0, "daftar"] = "2024-03-01"
        links = link(frames, "berhenti")
        self.assertEqual(links.found["transaksi"].until, ["daftar", "tanggal"])
        self.assertTrue([n for n in links.notes if "sebelum 'daftar'" in n])

    def test_names(self):
        self.assertEqual(tables.table_name(Path("/x/Data Beli.csv"), {}), "Data_Beli")
        self.assertEqual(tables.table_name(Path("/x/test/beli.csv"), {}), "beli_test")
        for taken in ({"beli"}, {}):
            with self.subTest(taken), self.assertRaises(tables.LinkError):
                tables.table_name(Path("/x/beli.csv" if taken else "/x/train.csv"), taken)
        self.assertEqual(tables.pairs(["a_train", "a_test", "b_train"]),
                         {"a": {"train": "a_train", "test": "a_test"}, "b_train": {"train": "b_train", "test": "b_train"}})


class InTheCommand(Folder):
    def setUp(self):
        super().setUp()
        people, sales, products = shop()
        self.paths = self.write(train=people[:300], test=people[300:].drop(columns="berhenti"), transaksi=sales, produk=products)
        self.assistant = SimpleNamespace(config={"llm": {"model": "m"}}, model_switcher=None, conversation=None)
        self.asked = []

    def run_code(self, options, script=SCRIPT):
        def ask(messages):
            self.asked.append(messages)
            return answer(script)
        return self.quiet(cc.run_code, self.assistant, options, ask=ask, runs_dir=self.root / "runs")

    def arguments(self, extra):
        return f'--train "{self.paths["train"]}" --test "{self.paths["test"]}" --target berhenti --id id {extra} Buat submission'

    def test_the_whole_way_with_notebooks(self):
        extra = f'--table "{self.paths["transaksi"]}" --table "{self.paths["produk"]}" --key transaksi=id_pelanggan'
        with mock.patch.object(loop, "SAMPLE_ROWS", 150):
            result = self.run_code(self.arguments(extra))
        self.assertTrue(result.ok, self.printed.getvalue())
        self.assertIn("Tabel 'transaksi' disambungkan", result.output)
        summary = json.loads((result.folder / "validation_summary.json").read_text(encoding="utf-8"))
        self.assertGreater(summary["metrics"]["accuracy"], 0.9)         # without the purchases it is a coin toss
        asked = self.asked[0][-1]["content"]
        self.assertIn("transaksi__jumlah__rerata", asked)
        self.assertIn("already joined", asked)
        self.assertEqual(json.loads((result.folder / "run.json").read_text(encoding="utf-8"))["keys"],
                         {"transaksi": [["id_pelanggan", "id_pelanggan"]]})
        self.kaggle(result.folder)
        again = self.run_code("--from " + result.folder.name + " tambah model")
        self.assertIn("Tabel 'produk' disambungkan", again.output)

    def kaggle(self, folder):
        import nbformat
        from nbclient import NotebookClient
        place = self.root / "kaggle"
        place.mkdir()
        for path in self.paths.values():
            os.link(path, place / Path(path).name)
        opened = nbformat.read(folder / "notebook_kaggle.ipynb", as_version=4)
        environment = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
        NotebookClient(opened, timeout=300, kernel_name="python3", resources={"metadata": {"path": str(place)}}).execute(env=environment)
        pd.testing.assert_frame_equal(pd.read_csv(place / "hasil_notebook" / "submission.csv"), pd.read_csv(folder / "submission.csv"))

    def test_mistakes_are_explained_before_the_model_starts(self):
        lonely = self.root / "lonely.csv"
        pd.DataFrame({"q": [1, 2], "z": [3, 4]}).to_csv(lonely, index=False)
        for extra, message in ((f'--table "{lonely}"', "--key lonely="), ("--key a=b", "--table"),
                               (f'--table "{self.paths["produk"]}" --table "{self.paths["produk"]}"', "nama yang sama")):
            with self.subTest(extra):
                self.assertIsNone(self.run_code(self.arguments(extra)))
                self.assertIn(message, self.printed.getvalue())
        self.assertEqual(self.asked, [])

    def test_other_files_are_mentioned(self):
        with mock.patch.object(loop, "write_notebook", return_value=(None, "")):
            self.run_code(self.arguments(""))
        self.assertIn("tidak dipakai: produk.csv, transaksi.csv", self.printed.getvalue())
        self.assertNotIn("already joined", self.asked[0][-1]["content"])

    def test_loading_in_kit(self):
        self.configure(tables=self.paths, target="berhenti", id_column="id", sample=100)
        train = self.quiet(kit.load, "train")
        self.assertLessEqual(len(train), 120)
        self.assertIn("transaksi__baris", train.columns)
        self.assertEqual(list(self.quiet(kit.load, "produk").columns), ["id_produk", "harga", "jenis"])
        self.assertNotIn("disambungkan", self.printed.getvalue())       # said once
        self.assertIn("produk", prompt.system_prompt(list(self.paths)))


if __name__ == "__main__":
    unittest.main()
