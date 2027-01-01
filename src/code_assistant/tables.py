"""Extra tables for /code: find how they connect to train and test, and add their columns.

A table with one row per key (products, weather per day) gives its columns
directly. A table with many rows per key (transactions) is summarised to one
row per key first. A table may also connect through another one: train <-
orders <- products. What is remembered, such as the most frequent categories,
comes from the rows that belong to train. When train has a date that lies in
the middle of the dates of such a table, only earlier rows are summarised, see
asof.py.
"""

import itertools
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src.code_assistant import asof, columns

MAIN = ("train", "test", "sample_submission")
SIDES = {"train": "train", "latih": "train", "test": "test", "uji": "test"}
ALL = "semua"           # --until TABLE=semua: also the rows that are later
LEVELS = 5              # shares of the most frequent values of a category
MANY_NUMBERS = 25       # wider tables get two summaries per number instead of five
LOOKUP_MATCH = 0.3      # share of the keys that must be found, for a table with one row per key
CHILD_MATCH = 0.05      # many customers may have no transaction
CHECKED = 50_000        # keys looked at to find the connection
_SIDE = re.compile(r"^(?:(?P<first>train|test|latih|uji)[_\- ]+(?P<rest>.+)|(?P<stem>.+?)[_\- ]+(?P<last>train|test|latih|uji))$", re.IGNORECASE)


class LinkError(ValueError):
    """No connection was found, or the given one does not fit; written for the user."""


@dataclass
class Link:
    name: str               # the table, without "_train" or "_test"
    parent: str             # "" for train and test
    left: list              # key columns in the parent
    right: list             # key columns in this table
    lookup: bool            # one row per key
    children: list = field(default_factory=list)
    plan: dict = None       # which summaries are made, learned once
    until: list = None      # [time column of train, time column of this table]: only earlier rows count

    def describe(self):
        keys = " + ".join(a if a == b else f"{a}={b}" for a, b in zip(self.left, self.right))
        kind = "satu baris per kunci, kolomnya ditambahkan" if self.lookup else "banyak baris per kunci, diringkas per kunci"
        if self.until:
            kind = f"banyak baris per kunci, diringkas dari baris yang '{self.until[1]}'-nya sebelum '{self.until[0]}'"
        return f"Tabel '{self.name}' disambungkan ke {self.parent or 'train/test'} lewat {keys} ({kind})"


def table_name(path, taken):
    """A name for ``kit.load`` from a file name; the folder train/ or test/ keeps two equal names apart."""
    name = re.sub(r"\W+", "_", path.stem).strip("_") or "tabel"
    side = SIDES.get(path.parent.name.lower())
    if name in taken or name in MAIN or (side and not _SIDE.match(name)):
        name = f"{name}_{path.parent.name.lower()}" if side else name
    if name in taken or name in MAIN:
        raise LinkError(f"Dua tabel punya nama yang sama: '{name}'. Ubah nama salah satu filenya.")
    return name


def pairs(names):
    """{table: {"train": name, "test": name}}; "log_train" and "log_test" are two halves of "log"."""
    halves = {}
    for name in names:
        found = _SIDE.match(name)
        if found:
            side = SIDES[(found["first"] or found["last"]).lower()]
            halves.setdefault(found["rest"] or found["stem"], {})[side] = name
    whole = {stem: sides for stem, sides in halves.items() if len(sides) == 2 and stem not in names}
    used = {name for sides in whole.values() for name in sides.values()}
    return {**whole, **{name: {"train": name, "test": name} for name in names if name not in used}}


def parse_keys(texts):
    """{"transaksi": [("id_pelanggan", "id_pelanggan")]} from "transaksi=id_pelanggan" or "transaksi=id:id_pelanggan,bulan"."""
    keys = {}
    for text in texts:
        name, _, wanted = text.partition("=")
        parts = [part.strip().partition(":") for part in wanted.split(",") if part.strip()]
        if not name.strip() or not parts:
            raise LinkError(f"--key '{text}' tidak bisa dibaca. Contoh: --key transaksi=id_pelanggan")
        keys[name.strip()] = [[left.strip(), (right or left).strip()] for left, _, right in parts]
    return keys


def parse_until(texts):
    """{"transaksi": ["tanggal_daftar", None]} from "transaksi=tanggal_daftar"; None for "transaksi=semua"."""
    until = {}
    for text in texts:
        name, _, wanted = (part.strip() for part in text.partition("="))
        left, _, right = (part.strip() for part in wanted.partition(":"))
        if not name or not left:
            raise LinkError(f"--until '{text}' tidak bisa dibaca. Contoh: --until transaksi=tanggal_daftar atau --until transaksi=semua")
        until[name] = None if left.lower() == ALL else [left, right or None]
    return until


# ---------------------------------------------------------------- keys
def _is_id(name):
    parts = re.split(r"[^a-z0-9]+", re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", str(name)).lower())
    return bool({"id", "kode", "code", "key", "no", "nomor", "sk"} & set(parts)) or str(name).lower().endswith("id")


def _plain(values, text):
    """Comparable values: "7", 7 and 7.0 are the same key when one of the two tables holds text."""
    if not text:
        return values
    if pd.api.types.is_numeric_dtype(values):
        whole = values.dropna()
        values = values.astype("Int64") if (whole % 1 == 0).all() else values
    return values.astype("string").str.strip()


def _codes(parent, child, left, right):
    """One number per key, equal in both tables for equal keys; -1 for a missing key."""
    first, second = np.zeros(len(parent), dtype=np.int64), np.zeros(len(child), dtype=np.int64)
    missing = np.zeros(len(parent), dtype=bool), np.zeros(len(child), dtype=bool)
    for a, b in zip(left, right):
        x, y = parent[a], child[b]
        if columns.is_date(x) and columns.is_date(y):
            x, y = (columns.parse_dates(v, columns.day_first(v)) for v in (x, y))
        else:
            text = not (pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y))
            x, y = _plain(x, text), _plain(y, text)
        both = pd.concat([x, y], ignore_index=True)
        codes, levels = pd.factorize(both)
        missing[0][:] |= codes[:len(x)] < 0
        missing[1][:] |= codes[len(x):] < 0
        together = np.r_[first, second] * (len(levels) + 1) + codes + 1
        together = pd.factorize(together)[0]        # small again, so that many columns cannot overflow
        first, second = together[:len(x)], together[len(x):]
    return np.where(missing[0], -1, first), np.where(missing[1], -1, second)


def _judge(parent, child, left, right):
    """(share of the parent's keys that the child knows, one row per key, different keys in the parent)."""
    seen = parent[left].drop_duplicates()
    seen = seen.sample(min(len(seen), CHECKED), random_state=0)
    first, second = _codes(seen, child, left, right)
    first, second = np.unique(first[first >= 0]), second[second >= 0]
    if not len(first) or not len(second):
        return 0.0, False, 0
    different = np.unique(second)
    return np.isin(first, different).mean(), len(different) == len(second), len(first)


def _find(parent, child, skip):
    """(key columns, one row per key) between two tables, or None."""
    shared = [c for c in child.columns if c in parent.columns and c not in skip and parent[c].nunique() > 1]
    shared = [c for c in shared if not pd.api.types.is_float_dtype(parent[c]) or (parent[c].dropna() % 1 == 0).all()][:8]
    dates = {c for c in shared if columns.is_date(parent[c])}
    named = [c for c in shared if _is_id(c) and c.lower() != "id"]
    judged = {(c,): _judge(parent, child, [c], [c]) for c in shared}
    # "id" is often the row number of both tables; another shared ID column says more.
    if named and any(judged[(c,)][0] >= CHILD_MATCH for c in named):
        for column in shared:
            if column.lower() == "id":
                del judged[(column,)]
    best = [(match * known, keys) for keys, (match, single, known) in judged.items() if single and match >= LOOKUP_MATCH]
    if best:
        return list(max(best)[1]), True
    for size in range(2, min(len(shared), 4) + 1):
        best = []
        for keys in itertools.combinations(shared, size):
            match, single, known = _judge(parent, child, list(keys), list(keys))
            if single and match >= LOOKUP_MATCH:
                best.append((match * known, keys))
        if best:
            return list(max(best)[1]), True
    best = [(match > LOOKUP_MATCH, known, keys) for keys, (match, _, known) in judged.items()
            if match >= CHILD_MATCH and keys[0] not in dates and (_is_id(keys[0]) or known > 20)]
    return (list(max(best)[2]), False) if best else None


# ---------------------------------------------------------------- summaries
def _plan(rows, skip):
    """{column: (kind, details)} for the summaries of a table with many rows per key."""
    plan, numbers = {}, 0
    for column in rows.columns:
        values = rows[column]
        if column in skip or values.nunique() < 2:
            continue
        if columns.is_date(values):
            order = columns.day_first(values)
            plan[column] = ("date", (order, columns.parse_dates(values, order).min()))
        elif _is_id(column) or (not pd.api.types.is_numeric_dtype(values) and values.nunique() > 0.5 * len(values)):
            plan[column] = ("id", None)
        elif pd.api.types.is_numeric_dtype(values):
            plan[column] = ("number", None)
            numbers += not pd.api.types.is_bool_dtype(values)
        else:
            plan[column] = ("category", values.astype(str).where(values.notna()).value_counts().index[:LEVELS].tolist())
    first_date = next((c for c, (kind, _) in plan.items() if kind == "date"), None)
    return {"columns": plan, "few": numbers > MANY_NUMBERS, "order": first_date}


def _summarise(rows, codes, plan, size):
    """A table with one row per key code. Keys without rows get 0 rows and missing values."""
    if plan["order"]:
        dates = columns.parse_dates(rows[plan["order"]], plan["columns"][plan["order"]][1][0])
        sorted_rows = np.argsort(dates.to_numpy(), kind="stable")       # missing dates come last
        known = int(dates.notna().sum())
        sorted_rows = np.r_[sorted_rows[known:], sorted_rows[:known]]
        rows, codes = rows.iloc[sorted_rows], codes[sorted_rows]
    made = {"baris": np.bincount(codes, minlength=size).astype(float)}
    every = pd.RangeIndex(size)
    for column, (kind, details) in plan["columns"].items():
        values = rows[column].reset_index(drop=True)
        if kind == "id":
            made[f"{column}__beda"] = values.groupby(codes).nunique().reindex(every)
        elif kind == "date":
            days = (columns.parse_dates(values, details[0]) - details[1]).dt.total_seconds() / 86400
            grouped = days.groupby(codes)
            first, last = grouped.min().reindex(every), grouped.max().reindex(every)
            made[f"{column}__hari_pertama"], made[f"{column}__hari_terakhir"] = first, last
            made[f"{column}__rentang_hari"] = last - first
        elif kind == "number":
            grouped = values.astype(float).replace([np.inf, -np.inf], np.nan).groupby(codes)
            stats = {"rerata": grouped.mean(), "maks": grouped.max()}
            if not plan["few"]:
                stats |= {"jumlah": grouped.sum(min_count=1), "min": grouped.min(), "sebaran": grouped.std()}
                if plan["order"]:
                    stats["terakhir"] = grouped.last()
            made |= {f"{column}__{name}": found.reindex(every) for name, found in stats.items()}
        else:
            text = values.astype(str).where(values.notna())
            made[f"{column}__beda"] = text.groupby(codes).nunique().reindex(every)
            counts = pd.DataFrame({"code": codes, "value": text}).dropna().value_counts().reset_index()
            counts = counts.sort_values(["count", "value"], ascending=[False, True], kind="stable").drop_duplicates("code")
            made[f"{column}__tersering"] = counts.set_index("code")["value"].reindex(every).astype(object)
            for level in details:
                share = (text == level).astype(float).where(text.notna())
                made[f"{column}__bagian_{level[:30]}"] = share.groupby(codes).mean().reindex(every)
    return pd.DataFrame({name: np.asarray(values) for name, values in made.items()})


class Links:
    """The connections of all extra tables. ``read(name)`` gives a table as it is in its file.

    ``test`` tells whether there is a test table. ``until`` holds the time columns the user chose, see ``parse_until``.
    """

    def __init__(self, read, names, target=None, keys=None, until=None, test=False):
        self.read, self.target = read, target
        self.sides = pairs(names)
        self.keys, self.until, self.test = keys or {}, until or {}, test
        self.found, self.notes, self._cache = {}, [], {}
        for option, given in (("--key", self.keys), ("--until", self.until)):
            unknown = [name for name in given if name not in self.sides]
            if unknown:
                raise LinkError(f"{option} menyebut tabel yang tidak ada: {unknown}. Tabel tambahan: {list(self.sides)}")
        self._connect()
        self._look_at_time()

    def _table(self, name, side="train"):
        source = self.sides[name][side] if name else side
        if source not in self._cache:
            self._cache[source] = self.read(source)
        return self._cache[source]

    def _given(self, name, parent):
        """The key columns of --key when this parent has them."""
        left, right = map(list, zip(*self.keys[name]))
        child = self._table(name)
        missing = [c for c in right if c not in child.columns]
        if missing:
            raise LinkError(f"Kolom {missing} tidak ada di tabel '{name}'. Kolomnya: {list(child.columns)}")
        if any(c not in self._table(parent).columns for c in left):
            return None
        match, single, _ = _judge(self._table(parent), child, left, right)
        if not match:
            raise LinkError(f"Tidak ada nilai {left} yang cocok antara tabel '{name}' dan {parent or 'train'}.")
        return left, right, single

    def _connect(self):
        waiting, parents = list(self.sides), [""]
        while waiting and parents:          # first everything that connects to train itself, then one step further
            reached = []
            for name in list(waiting):
                for parent in parents:
                    if name in self.keys:
                        found = self._given(name, parent)
                    else:
                        found = _find(self._table(parent), self._table(name), {self.target})
                        found = found and (found[0], found[0], found[1])
                    if found:
                        link = Link(name, parent, *found)
                        self.found[name] = link
                        if parent:
                            self.found[parent].children.append(link)
                        waiting.remove(name)
                        reached.append(name)
                        break
            parents = reached
        if waiting:
            lines = [f"  {name}: {list(self._table(name).columns)[:15]}" for name in waiting]
            raise LinkError("Tidak ketemu kolom kunci yang menyambungkan tabel ini:\n" + "\n".join(lines) +
                            f"\nSebutkan kuncinya, misalnya --key {waiting[0]}=kolom_di_train:kolom_di_{waiting[0]}")

    # ------------------------------------------------------------ time
    def _look_at_time(self):
        """Decide per table with many rows per key whether later rows are left out, and say so."""
        main, notes = self._table(""), []
        dated = [c for c in main.columns if c != self.target and columns.is_date(main[c])]
        if self.test:
            dated = [c for c in dated if c in self._table("", "test").columns]
        for link in self.found.values():
            if link.name in self.until:
                if self.until[link.name]:
                    link.until = self._given_until(link)
                continue
            if link.lookup or not dated:
                continue
            table = self._table(link.name)
            times = [c for c in table.columns if c not in link.right and c != self.target and columns.is_date(table[c])]
            if not times:
                continue
            if not self._reachable(link):
                notes.append(f"Ringkasan '{link.name}' memakai semua barisnya, juga yang tanggalnya sesudah '{dated[0]}' "
                             "di train. Kalau baris itu belum diketahui saat menebak, skornya terlalu bagus")
                continue
            for column in dated:
                earlier, later = self._shares(link, column, times[0], "train")
                if later < asof.SOME:
                    continue
                if earlier < asof.ENOUGH:
                    notes.append(f"Hampir semua baris '{link.name}' sesudah '{column}', jadi semuanya dipakai. Kalau belum "
                                 f"diketahui saat menebak, skornya terlalu bagus (--until {link.name}={column})")
                    continue
                if self.test and self._shares(link, column, times[0], "test")[1] >= later / 2:
                    notes.append(f"Baris '{link.name}' yang sesudah '{column}' juga ada untuk data test, jadi semuanya dipakai. "
                                 f"--until {link.name}={column} hanya memakai yang sebelumnya")
                    continue
                link.until = [column, times[0]]
                notes.append(f"{later:.0%} baris '{link.name}' tanggalnya tidak sebelum '{column}' di train dan tidak dipakai, "
                             f"supaya masa depan tidak bocor ke skor (--until {link.name}={ALL} untuk memakai semuanya)")
                break
        self.notes = [link.describe() for link in self.found.values()] + notes

    def _reachable(self, link):
        """Every row of train belongs to at most one row of the parent, so its moment is known there too."""
        return not link.parent or (self.found[link.parent].lookup and self._reachable(self.found[link.parent]))

    def _given_until(self, link):
        """The columns of --until, checked."""
        left, right = self.until[link.name]
        main, table = self._table(""), self._table(link.name)
        if link.lookup or not self._reachable(link):
            raise LinkError(f"--until {link.name} tidak bisa dipakai: " + (
                "tabel itu punya satu baris per kunci." if link.lookup else f"tabel itu tersambung lewat baris '{link.parent}'."))
        for side in ("train", "test") if self.test else ("train",):
            if left not in self._table("", side).columns:
                raise LinkError(f"Kolom '{left}' dari --until tidak ada di {side}. Kolomnya: {list(self._table('', side).columns)}")
        if right is None:
            dates = [c for c in table.columns if c not in link.right and columns.is_date(table[c])]
            right = left if left in table.columns else dates[0] if dates else None
        if right not in table.columns:
            raise LinkError(f"Kolom waktu tabel '{link.name}' tidak ketemu. Kolomnya: {list(table.columns)}. "
                            f"Contoh: --until {link.name}={left}:kolom_waktu")
        kinds = [(columns.is_date(v), pd.api.types.is_numeric_dtype(v)) for v in (main[left], table[right])]
        if kinds[0] != kinds[1] or not any(kinds[0]):
            raise LinkError(f"'{left}' dan '{right}' dari --until harus sama-sama tanggal atau sama-sama angka.")
        return [left, right]

    def _aligned(self, name, side):
        """The rows of a parent next to the rows of train or test."""
        if not name:
            return self._table("", side)
        link = self.found[name]
        return self._rows_of(self._aligned(link.parent, side), link, side)

    def _rows_of(self, frame, link, side):
        """For a table with one row per key: its row for every row of ``frame``, empty for an unknown key."""
        table = self._table(link.name, side)
        codes, rows = _codes(frame, table, link.left, link.right)
        place = np.full(max(codes.max(initial=-1), rows.max(initial=-1)) + 2, -1)
        place[rows[rows >= 0]] = np.flatnonzero(rows >= 0)
        return table.reset_index(drop=True).reindex(place[codes]).reset_index(drop=True)       # -1 is not a row of the table

    def _moments(self, values, link, left, right, side):
        order = [columns.day_first(v) for v in (self._table("")[left], self._table(link.name)[right])]      # learned from train
        return asof.moments(values, self._table(link.name, side)[right], order)

    def _shares(self, link, left, right, side):
        frame, table = self._aligned(link.parent, side), self._table(link.name, side)
        codes, rows = _codes(frame, table, link.left, link.right)
        times, row_times, _ = self._moments(self._table("", side)[left], link, left, right, side)
        return asof.later_share(asof.Before(codes, times, rows, row_times))

    def attach(self, frame, side):
        """``frame`` (train or test) with the columns of all extra tables."""
        if side == "test" and any(link.plan is None and not link.lookup for link in self.found.values()):
            self.attach(self._table(""), "train")       # what to summarise is learned from train
        main = frame
        for link in self.found.values():
            if not link.parent:
                frame = self._join(frame, link, side, main)
        return frame

    def _timed(self, link):
        return bool(link.until) or any(self._timed(child) for child in link.children)

    def _join(self, frame, link, side, main=None):
        """``main`` is the train or test table when ``frame`` has the same rows, else None."""
        table = self._table(link.name, side)
        missing = [c for c in link.right if c not in table.columns]
        if missing:
            raise LinkError(f"Tabel '{link.name}' untuk {side} tidak punya kolom {missing}.")
        if link.until:
            made = self._before(frame, link, side, main)
            made.columns = [f"{link.name}__{c}" for c in made.columns]
            made.index = frame.index
            return pd.concat([frame, made], axis=1)
        if link.lookup and main is not None and any(self._timed(child) for child in link.children):
            made = self._rows_of(frame, link, side)
            for child in link.children:
                made = self._join(made, child, side, main)
            made = made.drop(columns=[c for c in made.columns if c in link.right or c == self.target])
            made.columns = [f"{link.name}__{c}" for c in made.columns]
            made.index = frame.index
            return pd.concat([frame, made], axis=1)
        codes, rows = _codes(frame, table, link.left, link.right)
        keep = (rows >= 0) & np.isin(rows, codes)
        table, rows = table.loc[keep].reset_index(drop=True), rows[keep]
        for child in link.children:
            table = self._join(table, child, side)
        size = int(max(codes.max(initial=-1), rows.max(initial=-1))) + 1
        if link.lookup:
            made = table.drop(columns=[c for c in table.columns if c in link.right or c == self.target])
            place = np.full(size + 1, -1)
            place[rows] = np.arange(len(rows))
            made = made.reindex(place[codes])       # -1 is not a row of the table, so an unknown key gives missing values
        else:
            if link.plan is None:
                link.plan = _plan(table, {*link.right, self.target})
            made = _summarise(table, rows, link.plan, size + 1).take(np.where(codes >= 0, codes, size)).reset_index(drop=True)
        made.columns = [f"{link.name}__{c}" for c in made.columns]
        made.index = frame.index
        return pd.concat([frame, made], axis=1)

    def _before(self, frame, link, side, main):
        left, right = link.until
        table = self._table(link.name, side)
        codes, rows = _codes(frame, table, link.left, link.right)
        times, row_times, unit = self._moments(main[left], link, left, right, side)
        latest = np.full(int(max(codes.max(initial=-1), rows.max(initial=-1))) + 2, -np.inf)
        known = (codes >= 0) & ~np.isnan(times)
        np.maximum.at(latest, codes[known], times[known])
        keep = (rows >= 0) & (row_times < latest[rows])         # the other rows are not earlier than any row
        table, rows, row_times = table.loc[keep].reset_index(drop=True), rows[keep], row_times[keep]
        for child in link.children:
            table = self._join(table, child, side)
        if link.plan is None:
            link.plan = _plan(table, {*link.right, self.target})
        return asof.summarise(table, link.plan, asof.Before(codes, times, rows, row_times), times, row_times, unit, right)
