"""Self-contained multi-table pipeline (Phase 19.4).

This file imports only pandas, numpy and (inside functions) lightgbm, sklearn
and joblib. It is used by ``src.task_intelligence`` AND pasted unchanged into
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
FEATURE_VERSION = "core-1"          # core-2 is selected per run by cfg["feature_set"]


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
            child, total = read_filtered(table_path(cfg, step["table"], split, data_dir), ck, set(main[key]),
                                         chunk_rows)
            lv = levels.get(step["table"])
            if lv is None:
                lv = category_levels(child, ck, step.get("order_column"))
                levels[step["table"]] = lv
            agg = aggregate_blocks(child, ck, step["prefix"], step.get("order_column"), block_ids, lv, pause,
                                   cfg.get("feature_set", "core-1"))
            main = main.merge(agg, left_on=key, right_index=True, how="left")
            fill = {c: 0 for c in agg.columns if "=" in c or c == step["prefix"] + "n" or zero_fill_column(c)}
            main = main.fillna(fill)
            covered = float((main[step["prefix"] + "n"] > 0).mean())
            report["steps"].append({**step, "status": "ok", "rows_read": total, "rows_used": len(child),
                                    "added_columns": agg.shape[1], "id_coverage": round(covered, 4)})
            say(f"  aggregate {step['table']}: {len(child):,}/{total:,} rows, +{agg.shape[1]} columns")
            del child, agg
    if len(main) != n_main or not main[key].is_unique:
        raise AssertionError("feature frame must keep one row per id")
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
               tune_macro_f1=True, refit=False, progress=None):
    """Train with a stratified holdout and early stopping. Returns (booster, info)."""
    import lightgbm as lgb
    from sklearn.model_selection import train_test_split
    say = progress or (lambda *_: None)
    k = len(classes)
    counts = np.bincount(y, minlength=k).astype(float)
    cw = np.sqrt(counts.sum() / (k * np.maximum(counts, 1)))              # sqrt-balanced class weights
    idx_tr, idx_va = train_test_split(np.arange(len(X)), test_size=valid_size, stratify=y, random_state=seed)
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

def predict_run(run_dir, data_dir=None, nrows=None, sample_submission=None, progress=None):
    """Saved model + encoders + the competition data -> submission DataFrame. No training happens here."""
    import joblib
    import lightgbm as lgb
    say = progress or (lambda *_: None)
    with open(os.path.join(run_dir, "model_meta.json"), encoding="utf-8") as fh:
        meta = json.load(fh)
    enc = joblib.load(os.path.join(run_dir, "encoders.joblib"))
    cfg = meta["config"]
    frame, _ = build_frame(cfg, "test", nrows=nrows, levels=enc["levels"], data_dir=data_dir, progress=say)
    X = apply_encoders(frame, enc)
    booster = lgb.Booster(model_file=os.path.join(run_dir, "model.txt"))
    proba = booster.predict(X, num_iteration=meta["best_iteration"])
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
