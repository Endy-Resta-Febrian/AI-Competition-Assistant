"""Self-contained multi-table pipeline (Phase 19.4).

This file imports only pandas, numpy and (inside functions) lightgbm, sklearn,
joblib and, when it is installed, duckdb. It is used by ``src.task_intelligence`` AND pasted unchanged into
the generated competition notebook, so the notebook shows the exact code that
built the features, trained the model and made the predictions.

Steps (all driven by a ``cfg`` dictionary, see ``config_from_datamap``):

  build_frame     lookup merges + per-id aggregates of the child tables
  fit_encoders    frequency, out-of-fold target encoding, category levels
  apply_encoders  the same transforms for new data (uses saved tables only)
  train_lgbm      LightGBM multiclass, early stopping, class multipliers
  predict_run     saved model + encoders -> submission (no retraining)

Nothing here calls a language model.
"""

import json
import os
import re
import time

import numpy as np
import pandas as pd

MAX_CAT_LEVELS = 40
CHUNK_ROWS = 500000
BLOCK_IDS = 200000
TE_FOLDS = 5
TE_SMOOTH = 20.0
MAX_MODEL_CARDINALITY = 1000     # text columns with more levels are not model features (still used for encodings)
MAX_TE_KEYS = 12
FEATURE_VERSION = "core-1"          # core-2 and core-3 are selected per run by cfg["feature_set"]
# core-3: entity x time keys for the out-of-fold target encoding (a key whose columns are missing is skipped)
COMBO_TE_KEYS = ["hub_id+ship_month", "hub_id+ship_hour", "hub_id+ship_dow", "courier_id+ship_month",
                 "courier_id+ship_dow"]


# ---------------------------------------------------------------- aggregation

def _id_like(name, key):
    n = name.lower()
    return name != key and (n.endswith("_id") or n == "id")


def aggregate_child(df, key, prefix, order_col=None, max_levels=MAX_CAT_LEVELS, levels=None):
    """One row per ``key``: count, numeric stats, id counts, category counts and first/last category."""
    df = df.copy()
    ids_like = [c for c in df.columns if _id_like(c, key)]
    if order_col and order_col in df.columns and order_col != key:
        df = df.sort_values([key, order_col], kind="stable")
    g = df.groupby(key, sort=False)
    parts = [g.size().rename(prefix + "n")]
    skip = set(ids_like) | {key, order_col}
    num_cols = [c for c in df.columns if c not in skip and pd.api.types.is_numeric_dtype(df[c])
                and not pd.api.types.is_bool_dtype(df[c])]
    if num_cols:
        stats = g[num_cols].agg(["mean", "sum", "max", "min", "std"])
        stats.columns = [f"{prefix}{a}_{b}" for a, b in stats.columns]
        parts.append(stats)
        last = g[num_cols].last()
        last.columns = [f"{prefix}{c}_last" for c in num_cols]
        parts.append(last)
    for c in ids_like:
        parts.append(g[c].nunique().rename(f"{prefix}{c}_nunique"))
    cat_cols = [c for c in df.columns if c not in skip and c not in num_cols]
    for c in cat_cols:
        vals = df[c].astype("string").fillna("NA")
        top = levels[c] if levels and c in levels else list(vals.value_counts().index[:max_levels])
        vals = vals.where(vals.isin(top), "OTHER")
        cats = sorted(set(top) | {"OTHER"})
        counts = pd.crosstab(df[key], pd.Categorical(vals, categories=cats), dropna=False)
        counts.columns = [f"{prefix}{c}={v}" for v in counts.columns]
        parts.append(counts)
        parts.append(g[c].first().astype("string").rename(f"{prefix}{c}_first"))
        parts.append(g[c].last().astype("string").rename(f"{prefix}{c}_last"))
        parts.append(g[c].nunique().rename(f"{prefix}{c}_nunique"))
    out = pd.concat(parts, axis=1)
    out.index.name = key
    return out


EXPLICIT_ORDER = {"urutan", "order", "seq", "sequence", "step", "timestamp", "time", "date", "tanggal", "waktu",
                  "idx", "index", "position", "nomor", "ke"}
TIME_LIKE = ("gap", "durasi", "duration", "hour", "jam", "time", "waktu", "delay", "days", "hari", "minute", "menit")
MAX_SMALL_LEVELS = 8            # a text column with at most this many levels gets sequence features
MAX_SMALL_COLUMNS = 2


def _safe(x):
    """Level text made safe for a LightGBM feature name."""
    return re.sub(r'[",:\[\]{}\s<>=~]', "_", str(x))


def zero_fill_column(name):
    """Columns of the sequence features that are counts or sums: a shipment without child rows has 0, not NaN."""
    return "~" in name and ("_to_" in name.split("~", 1)[1] or "_sum_" in name.split("~", 1)[1])


def explicit_order_column(name):
    """True when the column really orders the rows (urutan, seq, timestamp). A random id such as event_id does not."""
    if not name:
        return False
    return any(t in EXPLICIT_ORDER for t in str(name).lower().split("_"))


def aggregate_child_v2(df, key, prefix, order_col=None, max_levels=MAX_CAT_LEVELS, levels=None):
    """``aggregate_child`` plus sequence features. Rows keep their file order unless ``order_col`` is an explicit
    ordering column (a random id column is not): the file order of a log is its time order.

    Extra columns: numeric first value and last-minus-first, ratios of sums, and for text columns with at most 8
    levels: counts of consecutive pairs (a -> b), position of the first occurrence of each level, per-level sums of
    the numeric columns, elapsed time up to the first occurrence of each level, and the last two values."""
    explicit = order_col if explicit_order_column(order_col) else None
    base = aggregate_child(df, key, prefix, explicit, max_levels, levels)
    df = df.copy()
    if explicit and explicit in df.columns and explicit != key:
        df = df.sort_values([key, explicit], kind="stable")
    ids_like = [c for c in df.columns if _id_like(c, key)]
    skip = set(ids_like) | {key, order_col, explicit}
    num_cols = [c for c in df.columns if c not in skip and pd.api.types.is_numeric_dtype(df[c])
                and not pd.api.types.is_bool_dtype(df[c])]
    cat_cols = [c for c in df.columns if c not in skip and c not in num_cols]
    g = df.groupby(key, sort=False)
    parts = []
    if num_cols:
        first = g[num_cols].first()
        last = g[num_cols].last()
        first.columns = [f"{prefix}{c}_first" for c in num_cols]
        parts.append(first)
        parts.append(pd.DataFrame(last.to_numpy() - first.to_numpy(), index=first.index,
                                  columns=[f"{prefix}{c}_lastmfirst" for c in num_cols]))
        top = num_cols[:4]
        sums = g[top].sum()
        for i, a in enumerate(top):
            for b in top[i + 1:]:
                parts.append((sums[a] / (sums[b].abs() + 1e-6)).rename(f"{prefix}ratio_{a}_{b}"))
    pos = g.cumcount()
    rev = g.cumcount(ascending=False)
    time_cols = [c for c in num_cols if any(w in c.lower() for w in TIME_LIKE)][:1]
    small = [c for c in cat_cols if levels and c in levels and 1 < len(levels[c]) <= MAX_SMALL_LEVELS][:MAX_SMALL_COLUMNS]
    for c in small:
        lv = list(levels[c])
        code = pd.Categorical(df[c].astype("string").fillna("NA"), categories=lv).codes
        code = pd.Series(code, index=df.index)
        L = len(lv)
        prev = code.groupby(df[key], sort=False).shift(1)
        ok = (prev.notna() & (code >= 0) & (prev >= 0)).to_numpy()
        pair = (prev[ok] * L + code[ok]).astype(int)
        bi = pd.crosstab(df.loc[ok, key], pd.Categorical(pair, categories=range(L * L)), dropna=False)
        bi.columns = [f"{prefix}{c}~{_safe(lv[j // L])}_to_{_safe(lv[j % L])}" for j in range(L * L)]
        parts.append(bi)
        for j, name in enumerate(lv):
            hit = (code == j).to_numpy()
            if not hit.any():
                continue
            fp = pos[hit].groupby(df.loc[hit, key]).min()
            parts.append(fp.rename(f"{prefix}{c}~{_safe(name)}_firstpos"))
            for nc in num_cols[:4]:
                parts.append(df.loc[hit, nc].groupby(df.loc[hit, key]).sum().rename(f"{prefix}{c}~{_safe(name)}_sum_{nc}"))
        for tc in time_cols:
            cum = g[tc].cumsum()
            for j, name in enumerate(lv):
                hit = (code == j).to_numpy()
                if hit.any():
                    parts.append(cum[hit].groupby(df.loc[hit, key]).first().rename(f"{prefix}{c}~{_safe(name)}_timeto_first"))
        lastv = df[c].astype("string").groupby(df[key], sort=False).last()
        second = df.loc[(rev == 1).to_numpy(), c].astype("string")
        second.index = df.loc[(rev == 1).to_numpy(), key]
        parts.append((second.reindex(lastv.index).fillna("-") + ">" + lastv.fillna("-")).rename(f"{prefix}{c}_last2"))
    extra = pd.concat(parts, axis=1) if parts else pd.DataFrame(index=base.index)
    extra = extra[[c for c in extra.columns if c not in base.columns]]
    out = base.join(extra, how="left")
    zero = [c for c in extra.columns if zero_fill_column(c)]
    out[zero] = out[zero].fillna(0)
    out.index.name = key
    return out


def category_levels(df, key, order_col=None, max_levels=MAX_CAT_LEVELS):
    out = {}
    for c in df.columns:
        if c in (key, order_col) or _id_like(c, key):
            continue
        if not pd.api.types.is_numeric_dtype(df[c]):
            out[c] = list(df[c].astype("string").fillna("NA").value_counts().index[:max_levels])
    return out


def read_filtered(path, key, keep, chunk_rows=CHUNK_ROWS):
    """Read a big CSV in chunks and keep only rows whose ``key`` is in ``keep``."""
    parts, total = [], 0
    for chunk in pd.read_csv(path, chunksize=chunk_rows, low_memory=False):
        total += len(chunk)
        parts.append(chunk[chunk[key].isin(keep)])
    df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    return df, total


def aggregate_blocks(df, key, prefix, order_col=None, block_ids=BLOCK_IDS, levels=None, pause=0.0,
                     feature_set="core-1"):
    levels = levels if levels is not None else category_levels(df, key, order_col)
    agg_fn = aggregate_child_v2 if feature_set == "core-2" else aggregate_child
    ids = pd.unique(df[key])
    if len(ids) <= block_ids:
        return agg_fn(df, key, prefix, order_col, levels=levels)
    block_of = pd.Series(np.arange(len(ids)) // block_ids, index=ids)
    blk = df[key].map(block_of).to_numpy()
    outs = []
    for b in range(int(block_of.max()) + 1):
        outs.append(agg_fn(df[blk == b], key, prefix, order_col, levels=levels))
        if pause:
            time.sleep(pause)
    return pd.concat(outs)


# ---------------------------------------------------------------- aggregation in SQL (DuckDB, optional)

ENGINE = "auto"                 # auto: DuckDB when it is installed, else pandas. Or "duckdb" / "pandas"
DUCK_MEMORY = "4GB"             # DuckDB writes to a temporary folder when it needs more
DUCK_SAMPLE = 20000             # rows read by pandas to choose the column types
PANDAS_NA = ["", "#N/A", "#N/A N/A", "#NA", "-1.#IND", "-1.#QNAN", "-NaN", "-nan", "1.#IND", "1.#QNAN", "<NA>",
             "N/A", "NA", "NULL", "NaN", "None", "n/a", "nan", "null"]


def set_engine(name):
    global ENGINE
    if name not in ("auto", "duckdb", "pandas"):
        raise ValueError(f"unknown engine {name!r}")
    ENGINE = name


def use_duckdb():
    if ENGINE == "pandas":
        return False
    try:
        import duckdb  # noqa: F401
        return True
    except ImportError:
        if ENGINE == "duckdb":
            raise RuntimeError("The duckdb engine needs: pip install duckdb") from None
        return False


def _q(name):
    return '"' + str(name).replace('"', '""') + '"'


def _lit(text):
    return "'" + str(text).replace("'", "''") + "'"


class DuckTable:
    """One CSV file loaded into a temporary DuckDB database, limited to the wanted ids.

    Table ``child`` has the CSV columns plus ``__kid`` (position in ``ids``), ``__row`` (row number in the file) and
    ``__ord`` (the same, or the rank by the order column inside each id). The types follow pandas; anything that does not fit raises an error."""

    def __init__(self, path, key, ids, order_col=None, threads=0, columns=None):
        import tempfile
        self.key = key
        self.ids = pd.Index(pd.unique(pd.Series(ids).dropna()))
        if pd.api.types.is_integer_dtype(self.ids):
            self.ids = self.ids.astype("int64")             # the type read_csv gives, also for int32 ids
        self.tmp = tempfile.TemporaryDirectory(prefix="task_duckdb_", ignore_cleanup_errors=True)
        self.con = None
        try:
            self._load(path, order_col, threads, columns)
        except BaseException:
            self.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        if self.con is not None:
            self.con.close()
            self.con = None
        self.tmp.cleanup()

    def _rows(self, sql):
        """Run one statement to its end and return its rows (DuckDB 2 leaves a result open otherwise)."""
        return self.con.execute(sql).fetchall()

    def _load(self, path, order_col, threads, columns):
        import duckdb
        key = self.key
        sample = pd.read_csv(path, nrows=DUCK_SAMPLE, low_memory=False)
        if sample.empty:
            raise ValueError("the table is empty")
        self.columns = [c for c in sample.columns if columns is None or c in columns]
        self.order_col = order_col if order_col in self.columns and order_col != key else None
        self.id_cols = [c for c in self.columns if _id_like(c, key)]
        self.numeric, self.whole, self.flags, types = [], [], [], {}
        for c in sample.columns:
            s = sample[c]
            integer, number = pd.api.types.is_integer_dtype(s), pd.api.types.is_numeric_dtype(s)
            if pd.api.types.is_bool_dtype(s) or s.dropna().map(type).eq(bool).any():
                self.flags.append(c)
                types[c] = "VARCHAR"
            elif number:
                types[c] = "BIGINT" if integer and (c == key or c in self.id_cols) else "DOUBLE"
                self.numeric.append(c)
                if integer:
                    self.whole.append(c)
            else:
                types[c] = "VARCHAR"
        ids_int, ids_text = pd.api.types.is_integer_dtype(self.ids), not pd.api.types.is_numeric_dtype(self.ids)
        if not ((ids_int and types[key] == "BIGINT") or (ids_text and types[key] == "VARCHAR" and key not in self.flags)):
            raise TypeError(f"the type of {key} differs between the tables")
        skip = {key, self.order_col, *self.id_cols}
        self.num_cols = [c for c in self.columns if c not in skip and c in self.numeric]
        self.cat_cols = [c for c in self.columns if c not in skip and c not in self.numeric]
        cores = os.cpu_count() or 2
        self.con = con = duckdb.connect(os.path.join(self.tmp.name, "child.duckdb"), config={
            "threads": min(threads, cores) if threads > 0 else max(1, cores // 2), "memory_limit": DUCK_MEMORY,
            "temp_directory": os.path.join(self.tmp.name, "spill"), "autoinstall_known_extensions": False})
        self._rows("SET enable_progress_bar = false")
        spec = ", ".join(f"{_lit(c)}: {_lit(t)}" for c, t in types.items())
        self._rows(f"CREATE TABLE raw AS SELECT {', '.join(_q(c) for c in self.columns)} FROM read_csv({_lit(path)}, "
                    f"columns = {{{spec}}}, auto_detect = false, header = true, delim = ',', quote = '\"', "
                    f"escape = '\"', nullstr = [{', '.join(_lit(v) for v in PANDAS_NA)}])")
        self.rows_read = self._rows("SELECT count(*) FROM raw")[0][0]
        for c in (c for c in self.flags if c in self.columns):
            if self._rows(f"SELECT count(*) FROM raw WHERE {_q(c)} NOT IN ('True', 'TRUE', 'true', 'False', 'FALSE', "
                           "'false')")[0][0]:
                raise TypeError(f"{c} mixes true/false with other values")
        con.register("ids_frame", pd.DataFrame({"kid": np.arange(len(self.ids)), "id": self.ids}))
        self._rows(f"CREATE TABLE ids AS SELECT kid, CAST(id AS {types[key]}) AS id FROM ids_frame")
        order = "raw.rowid"
        if self.order_col:
            order = f"row_number() OVER (PARTITION BY ids.kid ORDER BY raw.{_q(self.order_col)} NULLS LAST, raw.rowid)"
        cols = [f"upper(raw.{_q(c)}[1]) || lower(raw.{_q(c)}[2:]) AS {_q(c)}" if c in self.flags else f"raw.{_q(c)}"
                for c in self.columns if c != key and (c != self.order_col or c in self.id_cols)]
        self._rows(f"CREATE TABLE child AS SELECT {', '.join(['ids.kid AS __kid', order + ' AS __ord', 'raw.rowid AS __row'] + cols)} "
                    f"FROM raw JOIN ids ON raw.{_q(key)} = ids.id")
        self._rows("DROP TABLE raw")
        self.rows_used = self._rows("SELECT count(*) FROM child")[0][0]
        self._check_whole_numbers()

    def _check_whole_numbers(self):
        """Keep the integer type only where pandas would: no missing value and no fraction."""
        cols = [c for c in self.whole if c in self.num_cols]
        if not cols:
            self.whole = []
            return
        row = self._rows("SELECT " + ", ".join(
            f"count({_q(c)}) = count(*) AND bool_and({_q(c)} = trunc({_q(c)})), coalesce(sum(abs({_q(c)})), 0)"
            for c in cols) + " FROM child")[0]
        if any(v >= 2 ** 53 for v in row[1::2]):
            raise OverflowError("integers too large for exact sums")
        self.whole = [c for c, ok in zip(cols, row[0::2]) if ok]

    def category_levels(self, columns=None, max_levels=MAX_CAT_LEVELS):
        """Most frequent levels per text column. Like the pandas version it leaves out complete true/false columns."""
        if columns is None:
            columns = [c for c in self.cat_cols if c not in self.flags
                       or self._rows(f"SELECT count(*) FROM child WHERE {_q(c)} IS NULL")[0][0]]
        return {c: [r[0] for r in self._rows(
            f"SELECT coalesce({_q(c)}, 'NA') AS v FROM child GROUP BY v ORDER BY count(*) DESC, min(__row) "
            f"LIMIT {int(max_levels)}")] for c in columns}

    def aggregate(self, prefix, levels):
        """The same columns as ``aggregate_child``, computed by one SQL query plus one count query per text column."""
        sql, names, ints = [], [], []

        def add(name, expression, integer=False):
            names.append(prefix + name)
            sql.append(expression)
            if integer:
                ints.append(prefix + name)

        def edge(c, fn):
            return f"{fn}({_q(c)}, __ord) FILTER ({_q(c)} IS NOT NULL)"

        add("n", "count(*)", True)
        for c in self.num_cols:
            q, w = _q(c), c in self.whole
            total = f"coalesce(fsum({q}), 0)"
            add(f"{c}_mean", f"fsum({q}) / count({q})")
            add(f"{c}_sum", total, w)
            add(f"{c}_max", f"max({q})", w)
            add(f"{c}_min", f"min({q})", w)
            add(f"{c}_std", f"stddev_samp({q})")
        for c in self.num_cols:
            add(f"{c}_last", edge(c, "arg_max"), c in self.whole)
        for c in self.id_cols:
            add(f"{c}_nunique", f"count(DISTINCT {_q(c)})", True)
        for c in self.cat_cols:
            add(f"{c}_first", edge(c, "arg_min"))
            add(f"{c}_last", edge(c, "arg_max"))
            add(f"{c}_nunique", f"count(DISTINCT {_q(c)})", True)
        body = ", ".join(f"{e} AS c{i}" for i, e in enumerate(sql))
        res = self.con.execute(f"SELECT __kid, {body} FROM child GROUP BY __kid ORDER BY __kid").df()
        kid = res.pop("__kid").to_numpy()
        res.columns = names
        res = res.astype({c: "int64" for c in ints})
        blocks, start = [], len(names) - 3 * len(self.cat_cols)
        blocks.append(res.iloc[:, :start])
        row_of = np.full(len(self.ids), -1, dtype=np.int64)
        row_of[kid] = np.arange(len(kid))
        for i, c in enumerate(self.cat_cols):
            top = levels[c] if c in levels else self.category_levels([c])[c]
            cats = sorted(set(top) | {"OTHER"})
            self.con.register("level_frame", pd.DataFrame({"code": np.arange(len(cats)), "level": cats}))
            cell = self.con.execute(
                f"SELECT __kid, coalesce(l.code, {cats.index('OTHER')}) AS code, sum(n)::BIGINT AS n FROM "
                f"(SELECT __kid, coalesce({_q(c)}, 'NA') AS v, count(*) AS n FROM child GROUP BY __kid, v) "
                "LEFT JOIN level_frame l ON l.level = v GROUP BY ALL").fetchnumpy()
            self.con.unregister("level_frame")
            counts = np.zeros((len(kid), len(cats)), dtype=np.int64)
            counts[row_of[cell["__kid"]], cell["code"]] = cell["n"]
            blocks.append(pd.DataFrame(counts, columns=[f"{prefix}{c}={v}" for v in cats]))
            text = res.iloc[:, start + 3 * i:start + 3 * i + 3].copy()
            blocks.append(text.astype({t: "string" for t in text.columns[:2]}))
        out = pd.concat(blocks, axis=1)
        out.index = pd.Index(self.ids[kid], name=self.key)
        return out


def duck_child(path, key, ids, prefix, order_col=None, levels=None, threads=0):
    """SQL version of read_filtered + category_levels + aggregate_child: (table per id, rows read, rows used, levels)."""
    with DuckTable(path, key, ids, order_col, threads) as t:
        levels = levels if levels is not None else t.category_levels()
        return t.aggregate(prefix, levels), t.rows_read, t.rows_used, levels


def duck_event_sums(path, key, ids, event, sums, threads=0):
    """Sums of the columns ``sums`` ({name: column}) and row count ``c`` per (id, event), indexed by (id, event)."""
    with DuckTable(path, key, ids, None, threads, [key, event, *sums.values()]) as t:
        if set(sums.values()) - set(t.num_cols) or event not in t.cat_cols:
            raise TypeError("unexpected column types")
        body = ", ".join(f"coalesce(fsum({_q(c)}), 0) AS {_q(n)}" for n, c in sums.items())
        out = t.con.execute(f"SELECT __kid, coalesce({_q(event)}, 'NA') AS event, {body}, count(*) AS c FROM child "
                            "GROUP BY __kid, event ORDER BY __kid, event").df()
        out[key] = t.ids[out.pop("__kid").to_numpy()]
        out[event] = out.pop("event").astype("string")
        return out.set_index([key, event])


# ---------------------------------------------------------------- derived columns (configuration driven)

def _col(df, name, scale=1.0):
    return pd.to_numeric(df[name], errors="coerce").astype("float64") * scale


def add_derived(df, specs, report=None):
    """Add columns described by a list of small dicts (no code is executed): name, op and the input columns.

    ops: ratio(a/b, eps), diff(a - b * b_scale), prod(a*b), ne(a != b), outside(x, lo, hi), month_in(m, start, end).
    A spec whose inputs are missing is skipped (and listed in ``report``). Later specs may use earlier derived columns."""
    new = {}
    view = df
    for sp in specs or []:
        name, op = sp["name"], sp["op"]
        cols = [sp[k] for k in ("a", "b", "x", "lo", "hi", "m", "start", "end") if k in sp]
        have = lambda c: c in view.columns or c in new
        if not all(have(c) for c in cols):
            if report is not None:
                report.append({"name": name, "status": "skipped", "missing": [c for c in cols if not have(c)]})
            continue
        get = lambda c, sc=1.0: pd.to_numeric(new[c] if c in new else view[c], errors="coerce").astype("float64") * sc
        raw = lambda c: new[c] if c in new else view[c]
        if op == "ratio":
            out = get(sp["a"]) / get(sp["b"]).abs().clip(lower=float(sp.get("eps", 1e-6)))
        elif op == "diff":
            out = get(sp["a"]) - get(sp["b"], float(sp.get("b_scale", 1.0)))
        elif op == "prod":
            out = get(sp["a"]) * get(sp["b"])
        elif op == "ne":
            out = (raw(sp["a"]).astype("string").fillna("NA") != raw(sp["b"]).astype("string").fillna("NA")).astype("float64")
        elif op == "outside":
            x, lo, hi = get(sp["x"]), get(sp["lo"]), get(sp["hi"])
            out = ((x < lo) | (x >= hi)).astype("float64").where(lo.notna() & hi.notna())
        elif op == "month_in":
            m, a, b = get(sp["m"]), get(sp["start"]), get(sp["end"])
            inside = np.where(a <= b, (m >= a) & (m <= b), (m >= a) | (m <= b))
            out = pd.Series(np.where(a.isna() | b.isna(), -1.0, inside.astype("float64")), index=df.index)
        else:
            raise ValueError(f"unknown derived op {op!r}")
        new[name] = out.replace([np.inf, -np.inf], np.nan).astype("float32")
        if report is not None:
            report.append({"name": name, "status": "ok"})
    if not new:
        return df
    return pd.concat([df, pd.DataFrame(new, index=df.index)], axis=1)


# ---------------------------------------------------------------- configuration

def table_path(cfg, name, split, data_dir=None):
    """Path of a table for a split; a lookup that exists only once is shared by train and test."""
    t = cfg["tables"][name]
    rel = t.get(split) or t.get("") or next(iter(t.values()))
    return os.path.join(data_dir if data_dir is not None else cfg["data_dir"], rel)


def build_frame(cfg, split, nrows=None, levels=None, data_dir=None, chunk_rows=CHUNK_ROWS, block_ids=BLOCK_IDS,
                pause=0.0, progress=None):
    """Return (frame, report): one row per main id, lookups merged and child tables aggregated."""
    say = progress or (lambda *_: None)
    t0 = time.time()
    key = cfg["id_column"]
    main_path = table_path(cfg, cfg["main_table"], split, data_dir)
    main = pd.read_csv(main_path, nrows=nrows, low_memory=False)
    n_main = len(main)
    if key not in main.columns:
        raise KeyError(f"id column {key} not in {main_path}")
    if not main[key].is_unique:
        raise ValueError(f"{cfg['main_table']}.{key} is not unique; cannot build one row per id")
    say(f"{split}: {cfg['main_table']} {n_main:,} rows")
    report = {"split": split, "main_rows": n_main, "steps": [], "levels": {}}
    levels = dict(levels or {})
    for step in cfg["plan"]:
        if step["action"] == "merge_lookup":
            left = step["left_column"]
            if left not in main.columns:
                report["steps"].append({**step, "status": "skipped", "reason": f"{left} not in frame"})
                continue
            lk = pd.read_csv(table_path(cfg, step["table"], split, data_dir), low_memory=False)
            rk = step["right_key"]
            lk = lk.drop_duplicates(rk)
            lk = lk.rename(columns={c: step["prefix"] + c for c in lk.columns if c != rk})
            lk = lk.rename(columns={rk: "__rk"})
            before = len(main)
            hit = float(main[left].isin(lk["__rk"]).mean()) if before else 1.0
            main = main.merge(lk, left_on=left, right_on="__rk", how="left").drop(columns="__rk")
            if len(main) != before:
                raise AssertionError("lookup merge must not add rows")
            report["steps"].append({**step, "status": "ok", "added_columns": lk.shape[1] - 1,
                                    "match_share": round(hit, 4)})
            say(f"  merge {step['table']} on {left}: +{lk.shape[1] - 1} columns, matched {hit:.1%}")
        else:
            ck = step["key"]
            path, lv, order = table_path(cfg, step["table"], split, data_dir), levels.get(step["table"]), step.get("order_column")
            features, agg = cfg.get("feature_set", "core-1"), None
            if features != "core-2" and use_duckdb():       # the sequence features of core-2 need pandas
                try:
                    agg, total, used, lv = duck_child(path, ck, main[key], step["prefix"], order, lv, 1 if pause else 0)
                    engine = "duckdb"
                except Exception as err:                    # an unusual file: pandas reads it
                    if ENGINE == "duckdb":
                        raise
                    say(f"  {step['table']}: DuckDB could not be used ({str(err).splitlines()[0][:120]}); using pandas")
            if agg is None:
                engine = "pandas"
                child, total = read_filtered(path, ck, set(main[key]), chunk_rows)
                lv = lv if lv is not None else category_levels(child, ck, order)
                agg = aggregate_blocks(child, ck, step["prefix"], order, block_ids, lv, pause, features)
                used = len(child)
                del child
            levels[step["table"]] = lv
            main = main.merge(agg, left_on=key, right_index=True, how="left")
            fill = {c: 0 for c in agg.columns if "=" in c or c == step["prefix"] + "n" or zero_fill_column(c)}
            main = main.fillna(fill)
            covered = float((main[step["prefix"] + "n"] > 0).mean())
            report["steps"].append({**step, "status": "ok", "rows_read": total, "rows_used": used,
                                    "added_columns": agg.shape[1], "id_coverage": round(covered, 4),
                                    "engine": engine})
            say(f"  aggregate {step['table']}: {used:,}/{total:,} rows, +{agg.shape[1]} columns ({engine})")
            del agg
    if len(main) != n_main or not main[key].is_unique:
        raise AssertionError("feature frame must keep one row per id")
    if cfg.get("derived"):
        rep = []
        main = add_derived(main, cfg["derived"], rep)
        report["derived"] = rep
        say(f"  derived columns: {sum(r['status'] == 'ok' for r in rep)} added, {sum(r['status'] != 'ok' for r in rep)} skipped")
    fl = main.select_dtypes("float64").columns
    main[fl] = main[fl].astype("float32")
    report["levels"] = levels
    report["columns"] = main.shape[1]
    report["seconds"] = round(time.time() - t0, 1)
    return main, report


# ---------------------------------------------------------------- encoders

def _key_series(df, key):
    cols = key.split("+")
    if not set(cols) <= set(df.columns):
        return None
    s = df[cols[0]].astype("string").fillna("NA")
    for c in cols[1:]:
        s = s + "|" + df[c].astype("string").fillna("NA")
    return s


def choose_te_keys(train, cfg, max_keys=MAX_TE_KEYS):
    """Foreign keys of the main table first, then other text columns with 3..5000 levels (fewest levels first)."""
    drop = {cfg["id_column"], cfg["target_column"]}
    keys = [c for c in cfg.get("fk_columns", []) if c in train.columns and c not in drop]
    extra = []
    for c in train.columns:
        if c in drop or c in keys or pd.api.types.is_numeric_dtype(train[c]):
            continue
        n = train[c].nunique(dropna=True)
        if 3 <= n <= 5000:
            extra.append((n, c))
    return (keys + [c for _, c in sorted(extra)])[:max_keys]


def _rates(codes, onehot, n_u, k, prior, smooth):
    cnt = np.bincount(codes, minlength=n_u).astype(np.float32)
    sums = np.zeros((n_u, k), dtype=np.float32)
    np.add.at(sums, codes, onehot)
    return (sums + smooth * prior) / (cnt[:, None] + smooth), cnt


def _half_logloss(codes, y, onehot, k, n_u, prior, smooth, a, b):
    """Log loss on rows ``b`` of the rates fitted on rows ``a``."""
    rate, _ = _rates(codes[a], onehot[a], n_u, k, prior, smooth)
    p = np.clip(rate[codes[b]][np.arange(len(b)), y[b]], 1e-6, 1)
    return float(-np.log(p).mean())


def choose_pair_keys(train, y, cfg, base_keys, max_pairs=6, max_cols=12, sample=150000, seed=42, smooth=TE_SMOOTH,
                     min_gain=0.002):
    """Pairs of text/key columns whose joint target rate beats both single columns on a held-out half.

    Candidates: key columns and text columns with 3..700 levels, the ``max_cols`` with the best single gain; a pair needs
    at most 50000 combinations and a log-loss gain over its better single column of at least ``min_gain``."""
    k = int(y.max()) + 1
    rng = np.random.RandomState(seed)
    idx = rng.permutation(len(y))[:sample]
    ys = y[idx]
    half = len(idx) // 2
    a, b = np.arange(half), np.arange(half, len(idx))
    onehot = np.eye(k, dtype=np.float32)[ys]
    prior = np.bincount(y, minlength=k) / len(y)
    drop = {cfg["id_column"], cfg["target_column"]}
    cands = []
    for c in train.columns:
        if c in drop or pd.api.types.is_numeric_dtype(train[c]):
            continue
        n = train[c].nunique(dropna=True)
        if 3 <= n <= 700:
            cands.append(c)
    single = {}
    codes_of = {}
    base = float(-np.log(np.clip(prior[ys], 1e-6, 1)).mean())
    for c in cands:
        codes, uniq = pd.factorize(train[c].iloc[idx].astype("string").fillna("NA"))
        codes_of[c] = (codes, len(uniq))
        single[c] = base - _half_logloss(codes, ys, onehot, k, len(uniq), prior, smooth, a, b)
    top = sorted(cands, key=lambda c: -single[c])[:max_cols]
    scored = []
    for i, c1 in enumerate(top):
        for c2 in top[i + 1:]:
            n1, n2 = codes_of[c1][1], codes_of[c2][1]
            if n1 * n2 > 50000:
                continue
            codes = codes_of[c1][0].astype(np.int64) * n2 + codes_of[c2][0]
            codes, uniq = pd.factorize(codes)
            gain = base - _half_logloss(codes, ys, onehot, k, len(uniq), prior, smooth, a, b) - max(single[c1], single[c2])
            if gain >= min_gain:
                scored.append((gain, f"{c1}+{c2}"))
    return [name for _, name in sorted(scored, reverse=True)[:max_pairs] if name not in base_keys]


def fit_encoders(train, test, y, classes, cfg, seed=42, folds=TE_FOLDS, smooth=TE_SMOOTH, te_keys=None):
    """Fit on train (+ the test key counts) and return (X_train, X_test, enc).

    * frequency of every foreign key over train+test (rows are not labels);
    * out-of-fold target encoding for ``te_keys`` (train) and full-train rates (test);
    * text columns become categoricals with the union of train and test levels.
    ``enc`` holds everything ``apply_encoders`` needs for new data.
    """
    from sklearn.model_selection import StratifiedKFold
    k = len(classes)
    idc, tgt = cfg["id_column"], cfg["target_column"]
    enc = {"classes": list(classes), "id_column": idc, "target_column": tgt, "feature_version": FEATURE_VERSION,
           "freq": {}, "te": {}, "te_keys": [], "categories": {}, "levels": {}, "smooth": smooth, "folds": folds}
    enc["prior"] = (np.bincount(y, minlength=k) / len(y)).astype(np.float32)
    tr, te = train.drop(columns=[tgt], errors="ignore").copy(), test.copy()
    fks = [c for c in cfg.get("fk_columns", []) if c in tr.columns]
    new_tr, new_te = {}, {}
    for key in fks:
        counts = pd.concat([tr[key], te[key]], ignore_index=True).value_counts()
        enc["freq"][key] = counts.to_dict()
        new_tr[f"{key}_freq"] = tr[key].map(counts).fillna(0).to_numpy(np.float32)
        new_te[f"{key}_freq"] = te[key].map(counts).fillna(0).to_numpy(np.float32)
    keys = te_keys if te_keys is not None else choose_te_keys(tr, cfg)
    if te_keys is None and cfg.get("feature_set") == "core-2":
        keys = keys + choose_pair_keys(tr, y, cfg, keys, seed=seed)
    if te_keys is None and cfg.get("feature_set") == "core-3":
        keys = keys + [k for k in COMBO_TE_KEYS if k not in keys and set(k.split("+")) <= set(tr.columns)]
    prior = np.bincount(y, minlength=k) / len(y)
    onehot = np.eye(k, dtype=np.float32)[y]
    splits = list(StratifiedKFold(folds, shuffle=True, random_state=seed).split(np.zeros(len(y)), y))
    for key in keys:
        s_tr, s_te = _key_series(tr, key), _key_series(te, key)
        if s_tr is None or s_te is None:
            continue
        codes, uniq = pd.factorize(pd.concat([s_tr, s_te], ignore_index=True))
        c_tr, c_te = codes[:len(tr)], codes[len(tr):]
        n_u = len(uniq)
        oof = np.zeros((len(tr), k), dtype=np.float32)
        for fit_idx, enc_idx in splits:
            rate, _ = _rates(c_tr[fit_idx], onehot[fit_idx], n_u, k, prior, smooth)
            oof[enc_idx] = rate[c_tr[enc_idx]]
        rate_full, cnt_full = _rates(c_tr, onehot, n_u, k, prior, smooth)
        name = key.replace("+", "_x_")
        for j in range(k):
            new_tr[f"te_{name}_{j}"] = oof[:, j]
            new_te[f"te_{name}_{j}"] = rate_full[c_te][:, j]
        new_tr[f"te_{name}_n"] = cnt_full[c_tr]
        new_te[f"te_{name}_n"] = cnt_full[c_te]
        enc["te"][key] = {"values": np.asarray(uniq.astype(str)), "rate": rate_full, "count": cnt_full}
        enc["te_keys"].append(key)
    tr = pd.concat([tr, pd.DataFrame(new_tr, index=tr.index)], axis=1)
    te = pd.concat([te, pd.DataFrame(new_te, index=te.index)], axis=1)
    for c in [c for c in te.columns if c in tr.columns and not pd.api.types.is_numeric_dtype(tr[c])]:
        cats = pd.Index(pd.concat([tr[c], te[c]]).astype("string").dropna().unique())
        enc["categories"][c] = [str(v) for v in cats]
        tr[c] = pd.Categorical(tr[c].astype("string"), categories=cats)
        te[c] = pd.Categorical(te[c].astype("string"), categories=cats)
    drop = {idc, tgt}
    feats = []
    for c in tr.columns:
        if c in drop:
            continue
        if c in enc["categories"] and len(enc["categories"][c]) > MAX_MODEL_CARDINALITY:
            continue                      # identifiers such as customer_id: encoded, not used raw
        feats.append(c)
    enc["feature_columns"] = feats
    return tr[feats], te[feats], enc


def apply_encoders(frame, enc):
    """The transforms of ``fit_encoders`` for new data, from the saved tables only (no labels needed)."""
    k = len(enc["classes"])
    fr = frame.copy()
    new = {}
    for key, counts in enc["freq"].items():
        if key in fr.columns:
            new[f"{key}_freq"] = fr[key].map(counts).fillna(0).to_numpy(np.float32)
    for key, t in enc["te"].items():
        s = _key_series(fr, key)
        name = key.replace("+", "_x_")
        if s is None:
            continue
        idx = pd.Index(t["values"]).get_indexer(s.astype(str))
        known = idx >= 0
        rate = np.full((len(fr), k), np.nan, dtype=np.float32)
        cnt = np.zeros(len(fr), dtype=np.float32)
        rate[known] = t["rate"][idx[known]]
        cnt[known] = t["count"][idx[known]]
        if (~known).any():                # unseen value: the global class share
            rate[~known] = enc["prior"]
        for j in range(k):
            new[f"te_{name}_{j}"] = rate[:, j]
        new[f"te_{name}_n"] = cnt
    fr = pd.concat([fr, pd.DataFrame(new, index=fr.index)], axis=1)
    for c, cats in enc["categories"].items():
        if c in fr.columns:
            fr[c] = pd.Categorical(fr[c].astype("string"), categories=pd.Index(cats))
    out = fr.reindex(columns=enc["feature_columns"])
    for c in enc["feature_columns"]:
        if "=" in c and out[c].isna().all():
            out[c] = 0
    return out


# ---------------------------------------------------------------- CatBoost (second model, native categoricals)

CAT_MAX_LEVELS = 1000


def catboost_columns(frame, cfg):
    """(columns, categorical columns) used by the CatBoost model: every main/lookup/aggregate column of the frame,
    text columns and the foreign keys as native categoricals (CatBoost builds its own ordered target statistics)."""
    drop = {cfg["id_column"], cfg["target_column"]}
    fks = [c for c in cfg.get("fk_columns", []) if c in frame.columns and c not in drop]
    cols, cats = [], []
    for c in frame.columns:
        if c in drop:
            continue
        if pd.api.types.is_numeric_dtype(frame[c]) and c not in fks:
            cols.append(c)
        elif c in fks or frame[c].nunique(dropna=True) <= CAT_MAX_LEVELS:
            cols.append(c)
            cats.append(c)
    return cols, cats


def catboost_matrix(frame, cols, cats):
    X = frame.reindex(columns=cols).copy()
    for c in cols:
        if c in cats:
            X[c] = X[c].astype(object).where(X[c].notna(), "NA").astype(str)
        else:
            X[c] = pd.to_numeric(X[c], errors="coerce").astype("float32")
    return X


def train_catboost(Xc, y, cats, idx_tr, idx_va, cw, iters, lr=0.15, depth=6, threads=0, seed=42, patience=30,
                   progress=None, refit=False):
    """Train on ``idx_tr`` with early stopping on ``idx_va``; returns (model, validation probabilities, best iteration).

    With ``refit`` the returned model is trained again on all rows with 10% more iterations (as ``train_lgbm`` does);
    the validation probabilities still come from the holdout model."""
    from catboost import CatBoostClassifier, Pool
    say = progress or (lambda *_: None)
    cores = os.cpu_count() or 4
    t = time.time()
    kw = dict(loss_function="MultiClass", learning_rate=lr, depth=depth, verbose=0, random_seed=seed, border_count=64,
              thread_count=min(threads if threads > 0 else max(1, cores // 2), cores), one_hot_max_size=4,
              allow_writing_files=False)
    m = CatBoostClassifier(iterations=int(iters), early_stopping_rounds=patience, **kw)
    m.fit(Pool(Xc.iloc[idx_tr], y[idx_tr], cat_features=cats, weight=cw[y[idx_tr]]),
          eval_set=Pool(Xc.iloc[idx_va], y[idx_va], cat_features=cats, weight=cw[y[idx_va]]))
    proba = m.predict_proba(Xc.iloc[idx_va])
    best_iter = int(m.get_best_iteration()) + 1
    say(f"catboost: {best_iter} iterations, {time.time() - t:.0f}s")
    if refit:
        best_iter = max(1, int(best_iter * 1.1))
        m = CatBoostClassifier(iterations=best_iter, **kw)
        m.fit(Pool(Xc, y, cat_features=cats, weight=cw[y]))
        say(f"catboost refitted on all {len(y):,} rows, {best_iter} iterations")
    return m, proba, best_iter


# ---------------------------------------------------------------- training

def macro_f1(y, pred, k):
    from sklearn.metrics import f1_score
    return float(f1_score(y, pred, average="macro", labels=list(range(k))))


def tune_class_multipliers(proba, y, rounds=3):
    """Coordinate search of per-class multipliers on the probabilities to maximise Macro F1."""
    k = proba.shape[1]
    w = np.ones(k)
    best = macro_f1(y, proba.argmax(1), k)
    grid = np.exp(np.linspace(np.log(0.25), np.log(8), 25))
    for _ in range(rounds):
        for j in range(k):
            for m in grid:
                cand = w.copy()
                cand[j] = m
                s = macro_f1(y, (proba * cand).argmax(1), k)
                if s > best + 1e-6:
                    best, w = s, cand
    return w, best


DEFAULT_PARAMS = dict(learning_rate=0.03, num_leaves=63, min_data_in_leaf=200, feature_fraction=0.6,
                      bagging_fraction=0.8, bagging_freq=1, lambda_l1=0.5, lambda_l2=5.0, min_gain_to_split=0.01,
                      max_cat_to_onehot=8, cat_smooth=50, cat_l2=20, min_data_per_group=200, max_bin=255)


def train_lgbm(X, y, classes, valid_size=0.2, seed=42, rounds=3000, patience=200, threads=0, params=None,
               tune_macro_f1=True, refit=False, progress=None, split_seed=None):
    """Train with a stratified holdout and early stopping. Returns (booster, info)."""
    import lightgbm as lgb
    from sklearn.model_selection import train_test_split
    say = progress or (lambda *_: None)
    k = len(classes)
    counts = np.bincount(y, minlength=k).astype(float)
    cw = np.sqrt(counts.sum() / (k * np.maximum(counts, 1)))              # sqrt-balanced class weights
    idx_tr, idx_va = train_test_split(np.arange(len(X)), test_size=valid_size, stratify=y, random_state=seed if split_seed is None else split_seed)
    p = dict(DEFAULT_PARAMS)
    p.update(params or {})
    cores = os.cpu_count() or 4
    p.update(objective="multiclass", num_class=k, verbose=-1, seed=seed,
             num_threads=min(threads if threads > 0 else max(1, cores // 2), cores))
    dtr = lgb.Dataset(X.iloc[idx_tr], y[idx_tr], weight=cw[y[idx_tr]])
    dva = lgb.Dataset(X.iloc[idx_va], y[idx_va], weight=cw[y[idx_va]], reference=dtr)
    t = time.time()
    model = lgb.train(p, dtr, rounds, valid_sets=[dva],
                      callbacks=[lgb.early_stopping(patience, verbose=False), lgb.log_evaluation(0)])
    say(f"trained: {model.best_iteration} iterations, {time.time() - t:.0f}s")
    proba = model.predict(X.iloc[idx_va], num_iteration=model.best_iteration)
    yv = y[idx_va]
    f1_raw = macro_f1(yv, proba.argmax(1), k)
    mult, f1_tuned = (tune_class_multipliers(proba, yv) if tune_macro_f1 else (np.ones(k), f1_raw))
    best_iter = int(model.best_iteration)
    if refit:
        best_iter = max(1, int(best_iter * 1.1))
        model = lgb.train(p, lgb.Dataset(X, y, weight=cw[y]), best_iter)
    info = {"best_iteration": best_iter, "class_multipliers": [float(v) for v in mult],
            "class_weights": [float(v) for v in cw], "valid_macro_f1_argmax": f1_raw, "valid_macro_f1_tuned": f1_tuned,
            "valid_rows": int(len(idx_va)), "train_rows": int(len(idx_tr)), "refit": bool(refit), "params": p,
            "lightgbm": lgb.__version__, "pandas": pd.__version__, "numpy": np.__version__}
    return model, info, idx_va, proba


# ---------------------------------------------------------------- inference

def predict_models(run_dir, meta, X=None, frame=None, enc=None):
    """Weighted average of the probabilities of every saved model (older runs have just model.txt).

    LightGBM entries use the encoded matrix ``X``; a CatBoost entry (kind "catboost") rebuilds its own matrix from
    the feature ``frame`` with the columns saved in ``enc``. An entry with its own ``encoders`` file (one fold of a
    ``cv`` run) encodes ``frame`` with that file. ``X`` is computed from ``frame`` and ``enc`` when it is not given."""
    import joblib
    models = meta.get("models") or [{"file": "model.txt", "best_iteration": meta["best_iteration"]}]
    total, wsum, Xc = None, 0.0, None
    fold_file, fold_X = None, None        # one encoded fold in memory at a time
    for m in models:
        w = float(m.get("weight", 1.0))
        if m.get("kind") == "catboost":
            if frame is None or enc is None or "catboost" not in enc:
                raise ValueError("a CatBoost model needs the feature frame and the encoders")
            model = joblib.load(os.path.join(run_dir, m["file"]))
            if Xc is None:
                Xc = catboost_matrix(frame, enc["catboost"]["columns"], enc["catboost"]["cats"])
            p = model.predict_proba(Xc)
        else:
            if m.get("encoders"):
                if m["encoders"] != fold_file:
                    fold_X = None
                    fold_X = apply_encoders(frame, joblib.load(os.path.join(run_dir, m["encoders"])))
                    fold_file = m["encoders"]
                data = fold_X
            else:
                if X is None:
                    X = apply_encoders(frame, enc)
                data = X
            if m.get("kind") == "xgboost":
                import xgboost as xgb
                booster = xgb.Booster(model_file=os.path.join(run_dir, m["file"]))
                booster.set_param({"device": "cpu"})
                p = booster.predict(xgb.DMatrix(data, enable_categorical=True))
            else:
                import lightgbm as lgb
                booster = lgb.Booster(model_file=os.path.join(run_dir, m["file"]))
                p = booster.predict(data, num_iteration=m["best_iteration"])
        total = w * p if total is None else total + w * p
        wsum += w
    return total / wsum


def predict_run(run_dir, data_dir=None, nrows=None, sample_submission=None, progress=None):
    """Saved model + encoders + the competition data -> submission DataFrame. No training happens here."""
    import joblib
    say = progress or (lambda *_: None)
    with open(os.path.join(run_dir, "model_meta.json"), encoding="utf-8") as fh:
        meta = json.load(fh)
    enc = joblib.load(os.path.join(run_dir, "encoders.joblib"))
    cfg = meta["config"]
    frame, _ = build_frame(cfg, "test", nrows=nrows, levels=enc["levels"], data_dir=data_dir, progress=say)
    if enc.get("cross"):                  # core-3: label-free customer / entity / row features from the saved state
        from src.task_intelligence import cross_features as cross
        piv, _lv = cross.scan_pivot(cfg, "test", frame[cfg["id_column"]], data_dir, enc["cross"].get("event_levels"),
                                    progress=say)
        frame = pd.concat([frame, cross.apply_cross(frame, enc["cross"], cfg, piv)], axis=1)
    proba = predict_models(run_dir, meta, None, frame, enc)
    mult = np.asarray(meta["class_multipliers"])
    classes = np.asarray(meta["classes"])
    sub = pd.DataFrame({cfg["id_column"]: frame[cfg["id_column"]].to_numpy(),
                        cfg["target_column"]: classes[(proba * mult).argmax(1)]})
    path = sample_submission
    if path is None and data_dir is not None:
        cand = os.path.join(data_dir, "sample_submission.csv")
        path = cand if os.path.exists(cand) else None
    if path and nrows is None:
        sample = pd.read_csv(path, usecols=[cfg["id_column"]])
        sub = sample.merge(sub, on=cfg["id_column"], how="left")
        missing = int(sub[cfg["target_column"]].isna().sum())
        if missing:
            say(f"WARNING: {missing} ids of the sample submission have no prediction")
    return sub, proba
