"""Multi-table schema discovery (Phase 19.1).

Everything here is deterministic code: no language model is involved. The
module scans a competition folder (train/ and test/ sub-folders, or one flat
folder), profiles every CSV from a bounded sample, finds primary keys and
foreign-key relations by value containment, and classifies each table
relative to the main (prediction) table:

  main    the table whose id column is in sample_submission (one row per id)
  lookup  reached from main by a many-to-one key (directly or via another lookup)
  child   holds a foreign key to the main id (one-to-many)
  other   not connected to the main table

Large files are never loaded whole: a profile reads at most ``sample_rows``
rows, and key sets of the referenced tables are read with ``usecols`` only.
"""

import csv
import hashlib
import os
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

import pandas as pd


SAMPLE_ROWS = 50000
CONTAINMENT_MIN = 0.90          # share of child values that must exist in the parent key
MAX_KEY_SET_ROWS = 5000000      # never read more key values than this from one table
SPLIT_NAMES = ("train", "test")
SUBMISSION_HINTS = ("sample_submission", "submission", "sample")
ID_NAME = re.compile(r"(^id$|_id$|^id_|_key$|^kode_|_code$)", re.IGNORECASE)


@dataclass
class ColumnProfile:
    name: str
    dtype: str
    null_share: float
    unique_in_sample: int
    unique_share: float
    examples: list = field(default_factory=list)
    prefix: str = ""


@dataclass
class TableProfile:
    name: str
    split: str
    path: str
    columns: list
    sample_rows: int
    rows: int = -1
    size_bytes: int = 0
    primary_key: str = ""
    role: str = "other"
    depth: int = -1
    same_as: str = ""          # e.g. lookup identical in train and test

    def column(self, name):
        for c in self.columns:
            if c.name == name:
                return c
        return None

    @property
    def column_names(self):
        return [c.name for c in self.columns]


@dataclass
class Relation:
    child_table: str
    child_column: str
    parent_table: str
    parent_column: str
    containment: float
    unmatched_examples: list = field(default_factory=list)
    row_match_share: float = 1.0
    kind: str = "many_to_one"   # child_column -> parent primary key


@dataclass
class DataMap:
    root: str
    splits: list
    tables: list
    relations: list
    main_table: str = ""
    id_column: str = ""
    target_columns: list = field(default_factory=list)
    submission_file: str = ""
    submission_columns: list = field(default_factory=list)
    train_only_columns: list = field(default_factory=list)
    warnings: list = field(default_factory=list)

    def table(self, name, split=None):
        for t in self.tables:
            if t.name == name and (split is None or t.split == split):
                return t
        return None

    def to_dict(self):
        return asdict(self)

    def summary_lines(self, max_columns=40):
        """Short plain-text description, small enough for a 7B model prompt."""
        lines = [f"main table: {self.main_table} (id: {self.id_column})"]
        if self.target_columns:
            lines.append("target candidates (in train, not in test): " + ", ".join(self.target_columns))
        if self.submission_file:
            lines.append(f"submission file: {self.submission_file} columns: {', '.join(self.submission_columns)}")
        seen = set()
        for t in self.tables:
            if t.name in seen:
                continue
            seen.add(t.name)
            cols = t.column_names
            more = f" (+{len(cols) - max_columns} more)" if len(cols) > max_columns else ""
            lines.append(f"table {t.name} [{t.role}] rows~{t.rows if t.rows >= 0 else '?'}: "
                         + ", ".join(cols[:max_columns]) + more)
        for r in self.relations:
            lines.append(f"join {r.child_table}.{r.child_column} -> {r.parent_table}.{r.parent_column}")
        return lines


# ---------------------------------------------------------------- discovery

def _table_name(path):
    return Path(path).stem.lower()


def find_tables(root):
    """Return (split, path) for every CSV. Splits are train/test folders or '' (flat)."""
    root = Path(root)
    if not root.is_dir():
        raise NotADirectoryError(f"Not a folder: {root}")
    found = []
    for split in SPLIT_NAMES:
        sub = root / split
        if sub.is_dir():
            for p in sorted(sub.glob("*.csv")):
                found.append((split, p))
    for p in sorted(root.glob("*.csv")):
        found.append(("", p))
    if not found:
        raise FileNotFoundError(f"No CSV files in {root} (or its train/ and test/ folders)")
    return found


def _is_submission(path):
    stem = Path(path).stem.lower()
    return any(h in stem for h in SUBMISSION_HINTS)


def count_rows(path, chunk=1 << 20):
    """Exact data-row count (newlines minus header), reading bytes only."""
    n = 0
    last = b"\n"
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            n += b.count(b"\n")
            last = b[-1:]
    if last != b"\n":
        n += 1
    return max(n - 1, 0)


def file_digest(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _prefix(values):
    """Common alphabetic prefix such as 'SHP-' shared by >= 95% of the values."""
    vals = [v for v in values if isinstance(v, str) and v]
    if not vals:
        return ""
    m = re.match(r"^([A-Za-z]{2,6}[-_])", vals[0])
    if not m:
        return ""
    p = m.group(1)
    share = sum(v.startswith(p) for v in vals) / len(vals)
    return p if share >= 0.95 else ""


def profile_table(path, split="", sample_rows=SAMPLE_ROWS, exact_rows=True):
    path = Path(path)
    df = pd.read_csv(path, nrows=sample_rows, low_memory=False)
    n = len(df)
    cols = []
    for c in df.columns:
        s = df[c]
        nonnull = s.dropna()
        uniq = int(nonnull.nunique())
        examples = [str(v) for v in nonnull.astype(str).unique()[:3]]
        cols.append(ColumnProfile(
            name=str(c),
            dtype=str(s.dtype),
            null_share=round(float(s.isna().mean()) if n else 0.0, 4),
            unique_in_sample=uniq,
            unique_share=round(uniq / len(nonnull), 4) if len(nonnull) else 0.0,
            examples=examples,
            prefix=_prefix(nonnull.astype(str).head(500).tolist()) if s.dtype == object else "",
        ))
    rows = count_rows(path) if exact_rows else (n if n < sample_rows else -1)
    t = TableProfile(name=_table_name(path), split=split, path=str(path), columns=cols,
                     sample_rows=n, rows=rows, size_bytes=path.stat().st_size)
    t.primary_key = _primary_key(t, df)
    return t, df


def _is_key_like(col):
    if col.dtype.startswith("float"):
        return False
    return bool(ID_NAME.search(col.name)) or bool(col.prefix)


def _primary_key(table, df):
    """First key-like column that is unique and complete in the sample."""
    singular = table.name.rstrip("s")
    cands = []
    for i, col in enumerate(table.columns):
        if not _is_key_like(col) or col.null_share > 0:
            continue
        if df[col.name].is_unique:
            score = 0
            if col.name.lower() in (f"{singular}_id", f"{table.name}_id", "id"):
                score -= 10
            score += i   # earlier columns first
            cands.append((score, col.name))
    return sorted(cands)[0][1] if cands else ""


def _key_values(table, column, cache):
    k = (table.path, column)
    if k not in cache:
        s = pd.read_csv(table.path, usecols=[column], nrows=MAX_KEY_SET_ROWS, low_memory=False)[column]
        cache[k] = set(s.dropna().astype(str))
    return cache[k]


def find_relations(tables, samples, min_containment=CONTAINMENT_MIN):
    """Many-to-one relations: a key-like column whose values sit in another table's primary key."""
    rels = []
    cache = {}
    parents = [t for t in tables if t.primary_key]
    for child in tables:
        df = samples[(child.split, child.name)]
        for col in child.columns:
            if col.name == child.primary_key or not _is_key_like(col):
                continue
            vals = df[col.name].dropna().astype(str)
            if vals.empty:
                continue
            uniq = pd.unique(vals)
            best = None
            for parent in parents:
                if parent is child:
                    continue
                pcol = parent.column(parent.primary_key)
                if col.prefix and pcol.prefix and col.prefix != pcol.prefix:
                    continue
                if col.prefix and not pcol.prefix and col.name != parent.primary_key:
                    continue
                keys = _key_values(parent, parent.primary_key, cache)
                hit = sum(v in keys for v in uniq)
                share = hit / len(uniq)
                rows_share = float(vals.isin(keys).mean())
                score = max(share, rows_share)
                n_missing = len(uniq) - hit
                same_name = col.name == parent.primary_key
                # same column name: accept a few sentinel values such as TANPA_PROMO / NO_PROMO
                ok = score >= min_containment or (same_name and hit > 0 and (share >= 0.5 or n_missing <= 3))
                if ok:
                    name_bonus = 1 if col.name == parent.primary_key else 0
                    cand = (name_bonus, score, parent, rows_share)
                    if best is None or cand[:2] > best[:2]:
                        best = cand
            if best:
                parent = best[2]
                keys = _key_values(parent, parent.primary_key, cache)
                missing = [v for v in uniq if v not in keys][:5]
                rels.append(Relation(child.name, col.name, parent.name, parent.primary_key,
                                     round(best[1], 4), missing, round(best[3], 4)))
    return rels


def _dedupe_relations(rels):
    out, seen = [], set()
    for r in rels:
        k = (r.child_table, r.child_column, r.parent_table)
        if k not in seen:
            seen.add(k)
            out.append(r)
    return out


def _classify(dm, rels):
    main = dm.main_table
    by_name = {}
    for t in dm.tables:
        by_name.setdefault(t.name, []).append(t)

    def set_role(name, role, depth):
        for t in by_name.get(name, []):
            if t.role == "other" or (t.depth > depth >= 0):
                t.role, t.depth = role, depth

    set_role(main, "main", 0)
    # children: tables with a foreign key to the main id
    for r in rels:
        if r.parent_table == main and r.child_table != main:
            set_role(r.child_table, "child", 1)
    # lookups: breadth-first many-to-one from main (and from lookups)
    frontier, depth, seen = [main], 1, {main}
    while frontier:
        nxt = []
        for name in frontier:
            for r in rels:
                if r.child_table == name and r.parent_table not in seen and r.parent_table != main:
                    if any(t.role == "child" for t in by_name.get(r.parent_table, [])):
                        continue
                    set_role(r.parent_table, "lookup", depth)
                    seen.add(r.parent_table)
                    nxt.append(r.parent_table)
        frontier, depth = nxt, depth + 1


def build_data_map(root, sample_rows=SAMPLE_ROWS, exact_rows=True, progress=None):
    """Scan ``root`` and return a DataMap. ``progress`` is an optional print-like callback."""
    say = progress or (lambda *_: None)
    found = find_tables(root)
    tables, samples, submission = [], {}, None
    for split, path in found:
        if split == "" and _is_submission(path):
            submission = path
            continue
        say(f"profil {split + '/' if split else ''}{path.name}")
        t, df = profile_table(path, split, sample_rows, exact_rows)
        tables.append(t)
        samples[(split, t.name)] = df
    splits = sorted({t.split for t in tables})
    dm = DataMap(root=str(Path(root)), splits=splits, tables=tables, relations=[])

    # submission file and id column
    if submission is not None:
        sub_cols = list(pd.read_csv(submission, nrows=5).columns)
        dm.submission_file = submission.name
        dm.submission_columns = sub_cols
    # train-only columns per table name (target candidates)
    train = {t.name: t for t in tables if t.split == "train"}
    test = {t.name: t for t in tables if t.split == "test"}
    for name, tt in train.items():
        if name in test:
            extra = [c for c in tt.column_names if c not in test[name].column_names]
            for c in extra:
                dm.train_only_columns.append(f"{name}.{c}")

    # main table: holds the submission id; prefer the table where it is the primary key
    main = None
    if dm.submission_columns:
        sid = dm.submission_columns[0]
        owners = [t for t in tables if t.primary_key == sid]
        if not owners:
            owners = [t for t in tables if sid in t.column_names]
        if owners:
            main = owners[0]
            dm.id_column = sid
    if main is None:
        # fallback: the table with train-only columns, else the largest table with a primary key
        cand = [train[c.split(".")[0]] for c in dm.train_only_columns if c.split(".")[0] in train]
        cand = cand or sorted([t for t in tables if t.primary_key], key=lambda t: -t.size_bytes)
        if cand:
            main = cand[0]
            dm.id_column = main.primary_key
            dm.warnings.append("No submission file found: main table chosen from train-only columns or size.")
    if main is not None:
        dm.main_table = main.name
        sub_targets = [c for c in dm.submission_columns[1:]]
        tr_only = [c.split(".", 1)[1] for c in dm.train_only_columns if c.startswith(main.name + ".")]
        dm.target_columns = [c for c in sub_targets if c in tr_only] or tr_only or sub_targets

    # relations from one split only (train, else the first): the same files exist in test
    ref_split = "train" if "train" in splits else splits[0]
    ref = [t for t in tables if t.split == ref_split]
    say("cari relasi antar tabel")
    rels = _dedupe_relations(find_relations(ref, samples))
    dm.relations = rels
    _classify(dm, rels)

    # identical lookup files across splits
    if "train" in splits and "test" in splits:
        for name, tt in train.items():
            if name in test and tt.role == "lookup" and tt.size_bytes == test[name].size_bytes:
                if file_digest(tt.path) == file_digest(test[name].path):
                    test[name].same_as = tt.path
                    tt.same_as = test[name].path
        missing = sorted(set(train) ^ set(test))
        if missing:
            dm.warnings.append("Tables present in only one split: " + ", ".join(missing))
    for r in rels:
        if r.unmatched_examples:
            dm.warnings.append(
                f"{r.child_table}.{r.child_column}: {100 * (1 - r.row_match_share):.1f}% of sampled rows have a value "
                f"not in {r.parent_table} (e.g. {', '.join(r.unmatched_examples[:3])}); the left join leaves "
                f"their {r.parent_table} columns empty")
    return dm


def join_plan(dm, max_depth=2):
    """Ordered steps that turn the tables into one row per main id.

    Lookups are merged breadth-first from the main table: a lookup reached
    through another lookup (e.g. couriers.hub_id -> hubs) is merged after
    it, with both prefixes (``courier_hub_``). Child tables are aggregated
    per main id.
    """
    rels = dm.relations
    roles = {t.name: t.role for t in dm.tables}
    steps = []
    # (table name, column prefix already applied to its columns in the merged frame)
    frontier = [(dm.main_table, "")]
    depth = 1
    while frontier and depth <= max_depth:
        nxt = []
        for via, via_prefix in frontier:
            for r in rels:
                if r.child_table != via or roles.get(r.parent_table) != "lookup":
                    continue
                prefix = via_prefix + _short(r.parent_table) + "_"
                steps.append({"action": "merge_lookup", "table": r.parent_table, "via": via,
                              "left_column": via_prefix + r.child_column if via != dm.main_table else r.child_column,
                              "right_key": r.parent_column, "prefix": prefix, "depth": depth})
                nxt.append((r.parent_table, prefix))
        frontier, depth = nxt, depth + 1
    seen = set()
    for t in dm.tables:
        if t.role != "child" or t.name in seen:
            continue
        seen.add(t.name)
        fk = [r.child_column for r in rels if r.child_table == t.name and r.parent_table == dm.main_table]
        steps.append({"action": "aggregate_child", "table": t.name, "key": fk[0] if fk else dm.id_column,
                      "prefix": _short(t.name) + "_", "order_column": _order_column(t)})
    return steps


def _short(name):
    """Readable singular prefix: customers -> customer, service_packages -> service_package."""
    name = name.lower()
    for suf, rep in (("ies", "y"), ("ses", "s"), ("s", "")):
        if name.endswith(suf) and len(name) > len(suf) + 2:
            return name[: -len(suf)] + rep
    return name


def _order_column(table):
    for c in table.columns:
        if c.name.lower() in ("urutan", "order", "seq", "sequence", "step", "timestamp", "time", "datetime",
                              "event_time", "date", "tanggal", "waktu"):
            return c.name
    return table.primary_key


def read_header(path):
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        return next(csv.reader(f), [])


def data_map_from_dict(d):
    tables = [TableProfile(**{**t, "columns": [ColumnProfile(**c) for c in t["columns"]]}) for t in d["tables"]]
    rels = [Relation(**r) for r in d["relations"]]
    return DataMap(**{**d, "tables": tables, "relations": rels})
