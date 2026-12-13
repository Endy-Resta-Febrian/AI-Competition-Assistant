"""ARKAVIDIA 11 Task 1 - multi-table features + LightGBM baseline (Macro F1). v2

Langkah:
  features : gabungkan 9 tabel per shipment_id -> cache fitur (pickle)
  train    : LightGBM multiclass, bobot kelas, holdout stratified, early stopping,
             lalu penyesuaian bobot probabilitas per kelas untuk Macro F1
  predict  : model -> submission.csv (urutan shipment_id = sample_submission)

Pemakaian:
  python task1_baseline.py --data data/real/arkavidia11/task1 --out artifacts/arkavidia11/task1 [--sample-rows N] [--refit]

Semua prediksi dihasilkan model (tidak ada label manual). Tidak memakai LLM/AutoML.
"""
import argparse
import json
import os
import sys
import time
from datetime import datetime

import numpy as np
import pandas as pd

ID = "shipment_id"
TARGET = "status_penanganan"
CLASSES = ["normal", "konfirmasi_alamat", "tertunda_operasional", "gagal_antar_awal",
           "retur_pengirim", "rusak_perjalanan", "klaim_hilang"]
LOOKUPS = {  # file -> (key, prefix)
    "customers.csv": ("customer_id", "cust_"),
    "couriers.csv": ("courier_id", "cour_"),
    "hubs.csv": ("hub_id", "hub_"),
    "service_packages.csv": ("package_id", "pkg_"),
    "promotions.csv": ("promo_id", "promo_"),
}
CHILDREN = {  # file -> (prefix, order column)
    "scan_events.csv": ("scan_", "event_id"),
    "route_segments.csv": ("route_", "urutan"),
    "invoices.csv": ("inv_", "invoice_id"),
}
MAX_CAT_LEVELS = 40
FEATURE_VERSION = "v2"
# out-of-fold target encoding (rate tiap kelas) untuk kunci ini; "a+b" = gabungan kolom
TE_KEYS = ["hub_id", "courier_id", "customer_id", "package_id", "promo_id", "kota_asal", "kota_tujuan",
           "kota_asal+kota_tujuan", "hub_id+package_id", "dest_region", "channel+pickup_type"]
TE_FOLDS = 5
TE_SMOOTH = 20.0


def log(msg):
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


def read_csv(path, nrows=None, usecols=None):
    t = time.time()
    df = pd.read_csv(path, nrows=nrows, usecols=usecols, low_memory=False)
    log(f"  baca {os.path.basename(os.path.dirname(path))}/{os.path.basename(path)}: {len(df):,} x {df.shape[1]} ({time.time() - t:.0f}s)")
    return df


def find_file(data_dir, split, name):
    for cand in (os.path.join(data_dir, split, name), os.path.join(data_dir, name)):
        if os.path.exists(cand):
            return cand
    raise FileNotFoundError(f"{name} tidak ada di {split}/ atau di folder task")


def aggregate_child(df, prefix, order_col):
    """Generic per-shipment aggregation: counts, numeric stats, category counts, first/last."""
    df = df.copy()
    ids_like = [c for c in df.columns if c != ID and c.endswith("_id")]
    if order_col in df.columns:
        df = df.sort_values([ID, order_col], kind="stable")
    g = df.groupby(ID, sort=False)
    parts = [g.size().rename(prefix + "n")]
    num_cols = [c for c in df.columns if c not in ids_like and c != ID and c != order_col
                and pd.api.types.is_numeric_dtype(df[c])]
    if num_cols:
        stats = g[num_cols].agg(["mean", "sum", "max", "min", "std"])
        stats.columns = [f"{prefix}{a}_{b}" for a, b in stats.columns]
        parts.append(stats)
        last = g[num_cols].last()
        last.columns = [f"{prefix}{c}_last" for c in num_cols]
        parts.append(last)
    for c in ids_like:
        parts.append(g[c].nunique().rename(f"{prefix}{c}_nunique"))
    cat_cols = [c for c in df.columns if c not in ids_like and c != ID and c != order_col
                and not pd.api.types.is_numeric_dtype(df[c])]
    for c in cat_cols:
        levels = df[c].astype("string").fillna("NA")
        top = levels.value_counts().index[:MAX_CAT_LEVELS]
        levels = levels.where(levels.isin(top), "OTHER")
        counts = pd.crosstab(df[ID], levels)
        counts.columns = [f"{prefix}{c}={v}" for v in counts.columns]
        parts.append(counts)
        parts.append(g[c].first().astype("string").rename(f"{prefix}{c}_first"))
        parts.append(g[c].last().astype("string").rename(f"{prefix}{c}_last"))
        parts.append(g[c].nunique().rename(f"{prefix}{c}_nunique"))
    out = pd.concat(parts, axis=1)
    out.index.name = ID
    return out


def read_child_filtered(path, keep, chunk_rows):
    """Baca CSV besar per potongan baris dan simpan hanya baris dengan shipment_id yang dipakai."""
    t = time.time()
    parts, total = [], 0
    for chunk in pd.read_csv(path, chunksize=chunk_rows, low_memory=False):
        total += len(chunk)
        parts.append(chunk[chunk[ID].isin(keep)])
    df = pd.concat(parts, ignore_index=True)
    log(f"  baca {os.path.basename(os.path.dirname(path))}/{os.path.basename(path)}: {total:,} baris, dipakai {len(df):,} ({time.time() - t:.0f}s)")
    return df


def aggregate_blocks(df, prefix, order_col, block_shipments, pause):
    """Agregasi per blok shipment_id supaya memori puncak dan CPU stabil."""
    ids = df[ID].unique()
    if len(ids) <= block_shipments:
        return aggregate_child(df, prefix, order_col)
    # kategori & level teratas harus sama antar blok: tetapkan dari seluruh data
    for c in df.columns:
        if c != ID and not c.endswith("_id") and c != order_col and not pd.api.types.is_numeric_dtype(df[c]):
            levels = df[c].astype("string").fillna("NA")
            top = levels.value_counts().index[:MAX_CAT_LEVELS]
            df[c] = pd.Categorical(levels.where(levels.isin(top), "OTHER"), categories=sorted(set(top) | {"OTHER"}))
    block_of = pd.Series(np.arange(len(ids)) // block_shipments, index=ids)
    blk = df[ID].map(block_of).values
    outs = []
    for b in range(int(block_of.max()) + 1):
        outs.append(aggregate_child(df[blk == b], prefix, order_col))
        if pause:
            time.sleep(pause)
    out = pd.concat(outs).fillna({c: 0 for c in outs[0].columns if "=" in c})
    return out


def build_split(data_dir, split, nrows, chunk_rows, block_shipments, pause):
    log(f"== fitur {split} ==")
    ship = read_csv(find_file(data_dir, split, "shipments.csv"), nrows=nrows)
    keep = set(ship[ID])
    for name, (key, prefix) in LOOKUPS.items():
        if key not in ship.columns:
            continue
        lk = read_csv(find_file(data_dir, split, name)).drop_duplicates(key)
        lk = lk.rename(columns={c: prefix + c for c in lk.columns if c != key})
        ship = ship.merge(lk, on=key, how="left")
    for name, (prefix, order_col) in CHILDREN.items():
        child = read_child_filtered(find_file(data_dir, split, name), keep, chunk_rows)
        agg = aggregate_blocks(child, prefix, order_col, block_shipments, pause)
        ship = ship.merge(agg, left_on=ID, right_index=True, how="left")
        ship[prefix + "n"] = ship[prefix + "n"].fillna(0)
        del child, agg
    return ship


def add_shared_features(train, test):
    both = pd.concat([train.drop(columns=[TARGET], errors="ignore"), test], ignore_index=True)
    new_tr, new_te = {}, {}
    for key in ("customer_id", "courier_id", "hub_id", "package_id", "promo_id"):
        if key in both.columns:
            freq = both[key].map(both[key].value_counts())
            new_tr[f"{key}_freq"] = freq.iloc[:len(train)].values
            new_te[f"{key}_freq"] = freq.iloc[len(train):].values
    for df, new in ((train, new_tr), (test, new_te)):
        if {"weight_kg", "volume_l"} <= set(df.columns):
            new["weight_per_volume"] = (df["weight_kg"] / (df["volume_l"] + 1e-6)).values
        if {"distance_km", "route_jarak_segmen_km_sum"} <= set(df.columns):
            new["route_vs_distance"] = (df["route_jarak_segmen_km_sum"] / (df["distance_km"] + 1e-6)).values
        if {"pkg_estimasi_hari", "route_durasi_jam_sum"} <= set(df.columns):
            new["route_hours_vs_estimate"] = (df["route_durasi_jam_sum"] / (df["pkg_estimasi_hari"] * 24 + 1e-6)).values
    train = pd.concat([train, pd.DataFrame(new_tr, index=train.index)], axis=1)
    test = pd.concat([test, pd.DataFrame(new_te, index=test.index)], axis=1)
    # same category codes in train and test
    obj_cols = [c for c in test.columns if c in train.columns and not pd.api.types.is_numeric_dtype(train[c])]
    for c in obj_cols:
        cats = pd.Index(pd.concat([train[c], test[c]]).astype("string").dropna().unique())
        train[c] = pd.Categorical(train[c].astype("string"), categories=cats)
        test[c] = pd.Categorical(test[c].astype("string"), categories=cats)
    for df in (train, test):  # hemat RAM
        fl = df.select_dtypes("float64").columns
        df[fl] = df[fl].astype("float32")
    return train.copy(), test.copy()


def _key_series(df, key):
    cols = key.split("+")
    if not set(cols) <= set(df.columns):
        return None
    s = df[cols[0]].astype("string").fillna("NA")
    for c in cols[1:]:
        s = s + "|" + df[c].astype("string").fillna("NA")
    return s


def add_target_encoding(train, test, y, k, seed):
    """Out-of-fold rate tiap kelas per kunci (train), dan rate dari seluruh train (test). Tanpa bocor label."""
    from sklearn.model_selection import StratifiedKFold
    prior = np.bincount(y, minlength=k) / len(y)
    onehot = np.eye(k, dtype=np.float32)[y]
    folds = list(StratifiedKFold(TE_FOLDS, shuffle=True, random_state=seed).split(np.zeros(len(y)), y))
    new_tr, new_te, used = {}, {}, []
    for key in TE_KEYS:
        s_tr, s_te = _key_series(train, key), _key_series(test, key)
        if s_tr is None or s_te is None:
            continue
        used.append(key)
        codes, uniq = pd.factorize(pd.concat([s_tr, s_te], ignore_index=True))
        c_tr, c_te = codes[:len(train)], codes[len(train):]
        n_u = len(uniq)
        oof = np.zeros((len(train), k), dtype=np.float32)
        for fit_idx, enc_idx in folds:
            cnt = np.bincount(c_tr[fit_idx], minlength=n_u).astype(np.float32)
            sums = np.zeros((n_u, k), dtype=np.float32)
            np.add.at(sums, c_tr[fit_idx], onehot[fit_idx])
            rate = (sums + TE_SMOOTH * prior) / (cnt[:, None] + TE_SMOOTH)
            oof[enc_idx] = rate[c_tr[enc_idx]]
        cnt = np.bincount(c_tr, minlength=n_u).astype(np.float32)
        sums = np.zeros((n_u, k), dtype=np.float32)
        np.add.at(sums, c_tr, onehot)
        rate_full = ((sums + TE_SMOOTH * prior) / (cnt[:, None] + TE_SMOOTH))[c_te]
        name = key.replace("+", "_x_")
        for j in range(k):
            new_tr[f"te_{name}_{j}"] = oof[:, j]
            new_te[f"te_{name}_{j}"] = rate_full[:, j]
        new_tr[f"te_{name}_n"] = cnt[c_tr]
        new_te[f"te_{name}_n"] = cnt[c_te]
    train = pd.concat([train, pd.DataFrame(new_tr, index=train.index)], axis=1)
    test = pd.concat([test, pd.DataFrame(new_te, index=test.index)], axis=1)
    return train, test, used


def feature_columns(train):
    drop = {ID, TARGET, "customer_id", "courier_id"}
    return [c for c in train.columns if c not in drop]


def macro_f1(y, pred, k):
    from sklearn.metrics import f1_score
    return f1_score(y, pred, average="macro", labels=list(range(k)))


def tune_class_weights(proba, y, rounds=3):
    """Coordinate search of per-class multipliers on probabilities to maximise Macro F1."""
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sample-rows", type=int, default=None, help="hanya N baris shipments (tes cepat)")
    ap.add_argument("--valid-size", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--rounds", type=int, default=3000)
    ap.add_argument("--threads", type=int, default=0, help="thread LightGBM; 0 = setengah core")
    ap.add_argument("--chunk-rows", type=int, default=1_000_000, help="baris per potongan saat membaca CSV besar")
    ap.add_argument("--block-shipments", type=int, default=200_000, help="shipment per blok agregasi")
    ap.add_argument("--pause", type=float, default=0.0, help="detik jeda antar blok agregasi (turunkan CPU)")
    ap.add_argument("--max-bin", type=int, default=255, help="127 = lebih ringan dan cepat")
    ap.add_argument("--lr", type=float, default=0.03)
    ap.add_argument("--leaves", type=int, default=63)
    ap.add_argument("--min-leaf", type=int, default=200)
    ap.add_argument("--patience", type=int, default=200)
    ap.add_argument("--refit", action="store_true", help="latih ulang di semua data train sebelum prediksi test")
    ap.add_argument("--rebuild", action="store_true", help="abaikan cache fitur")
    args = ap.parse_args()

    try:
        import lightgbm as lgb
        from sklearn.metrics import classification_report, confusion_matrix
        from sklearn.model_selection import train_test_split
    except ImportError as e:
        sys.exit(f"Paket belum ada ({e}). Jalankan: .venv\\Scripts\\python.exe -m pip install lightgbm scikit-learn")

    cores = os.cpu_count() or 4
    threads = args.threads if args.threads > 0 else max(1, cores // 2)
    threads = min(threads, cores)
    log(f"thread LightGBM: {threads} dari {cores} core")
    os.makedirs(args.out, exist_ok=True)
    tag = "full" if not args.sample_rows else f"s{args.sample_rows}"
    cache = os.path.join(args.out, f"features_{FEATURE_VERSION}_{tag}.pkl")
    if os.path.exists(cache) and not args.rebuild:
        log(f"pakai cache fitur {cache}")
        train, test = pd.read_pickle(cache)
    else:
        train = build_split(args.data, "train", args.sample_rows, args.chunk_rows, args.block_shipments, args.pause)
        test = build_split(args.data, "test", args.sample_rows, args.chunk_rows, args.block_shipments, args.pause)
        train, test = add_shared_features(train, test)
        pd.to_pickle((train, test), cache)
        log(f"cache fitur ditulis: {cache}")

    unknown = sorted(set(train[TARGET].dropna().unique()) - set(CLASSES))
    classes = CLASSES + unknown
    if unknown:
        log(f"PERINGATAN: kelas di luar PDF: {unknown}")
    y_all = train[TARGET].map({c: i for i, c in enumerate(classes)}).values
    train, test, te_used = add_target_encoding(train, test, y_all, len(classes), args.seed)
    log(f"target encoding (OOF {TE_FOLDS}-fold): {', '.join(te_used)}")
    feats = feature_columns(train)
    log(f"train {len(train):,} baris, test {len(test):,} baris, {len(feats)} fitur")
    dist = train[TARGET].value_counts()
    log("distribusi kelas: " + ", ".join(f"{c}={dist.get(c, 0):,}" for c in classes))

    k = len(classes)
    counts = np.bincount(y_all, minlength=k).astype(float)
    cw = np.sqrt(counts.sum() / (k * np.maximum(counts, 1)))  # sqrt-balanced class weights
    idx_tr, idx_va = train_test_split(np.arange(len(train)), test_size=args.valid_size,
                                      stratify=y_all, random_state=args.seed)
    X = train[feats]
    params = dict(objective="multiclass", num_class=k, learning_rate=args.lr, num_leaves=args.leaves,
                  min_data_in_leaf=args.min_leaf, feature_fraction=0.6, bagging_fraction=0.8, bagging_freq=1,
                  lambda_l1=0.5, lambda_l2=5.0, min_gain_to_split=0.01, max_cat_to_onehot=8, cat_smooth=50,
                  cat_l2=20, min_data_per_group=200, max_bin=args.max_bin, verbose=-1, seed=args.seed,
                  num_threads=threads)
    dtr = lgb.Dataset(X.iloc[idx_tr], y_all[idx_tr], weight=cw[y_all[idx_tr]])
    dva = lgb.Dataset(X.iloc[idx_va], y_all[idx_va], weight=cw[y_all[idx_va]], reference=dtr)
    t = time.time()
    model = lgb.train(params, dtr, args.rounds, valid_sets=[dva],
                      callbacks=[lgb.early_stopping(args.patience), lgb.log_evaluation(100)])
    log(f"training selesai: {model.best_iteration} iterasi, {time.time() - t:.0f}s")

    proba_va = model.predict(X.iloc[idx_va], num_iteration=model.best_iteration)
    y_va = y_all[idx_va]
    f1_raw = macro_f1(y_va, proba_va.argmax(1), k)
    w, f1_tuned = tune_class_weights(proba_va, y_va)
    log(f"VALIDASI Macro F1: argmax={f1_raw:.5f}  dengan bobot kelas={f1_tuned:.5f}")
    pred_va = (proba_va * w).argmax(1)
    report = classification_report(y_va, pred_va, labels=list(range(k)), target_names=classes,
                                   digits=4, zero_division=0, output_dict=True)
    print(classification_report(y_va, pred_va, labels=list(range(k)), target_names=classes,
                                digits=4, zero_division=0))
    cm = confusion_matrix(y_va, pred_va, labels=list(range(k)))
    print("confusion matrix (baris=asli, kolom=prediksi):", classes)
    print(cm)

    imp = pd.Series(model.feature_importance("gain"), index=feats).sort_values(ascending=False)
    print("30 fitur teratas (gain):")
    print((imp.head(30) / imp.sum()).round(4).to_string())

    if args.refit:
        n_iter = int(model.best_iteration * 1.1)
        log(f"refit di semua data train ({n_iter} iterasi)")
        model = lgb.train(params, lgb.Dataset(X, y_all, weight=cw[y_all]), n_iter)
        best_iter = n_iter
    else:
        best_iter = model.best_iteration

    proba_te = model.predict(test[feats], num_iteration=best_iter)
    pred_te = np.array(classes)[(proba_te * w).argmax(1)]
    sub = pd.DataFrame({ID: test[ID].values, TARGET: pred_te})
    sample_path = os.path.join(args.data, "sample_submission.csv")
    if os.path.exists(sample_path) and not args.sample_rows:
        sample = pd.read_csv(sample_path, usecols=[ID])
        sub = sample.merge(sub, on=ID, how="left")
        missing = int(sub[TARGET].isna().sum())
        if missing:
            log(f"PERINGATAN: {missing} shipment_id di sample tanpa prediksi")
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(args.out, f"run_{tag}_{stamp}")
    os.makedirs(run_dir)
    sub.to_csv(os.path.join(run_dir, "submission.csv"), index=False)
    model.save_model(os.path.join(run_dir, "lgbm_model.txt"), num_iteration=best_iter)
    with open(os.path.join(run_dir, "run_info.json"), "w", encoding="utf-8") as fh:
        json.dump({"classes": classes, "class_prob_multipliers": w.tolist(), "train_class_weights": cw.tolist(),
                   "features": feats, "params": params, "feature_version": FEATURE_VERSION,
                   "target_encoding": {"keys": te_used, "folds": TE_FOLDS, "smooth": TE_SMOOTH}, "best_iteration": int(best_iter), "refit": args.refit,
                   "threads": threads, "valid_size": args.valid_size, "seed": args.seed, "sample_rows": args.sample_rows,
                   "valid_macro_f1_argmax": f1_raw, "valid_macro_f1_tuned": f1_tuned,
                   "valid_report": report, "confusion_matrix": cm.tolist(),
                   "lightgbm": lgb.__version__, "pandas": pd.__version__}, fh, indent=2)
    imp.to_csv(os.path.join(run_dir, "feature_importance.csv"), header=["gain"])
    log("distribusi prediksi test: " + ", ".join(f"{c}={n:,}" for c, n in sub[TARGET].value_counts().items()))
    log(f"SELESAI -> {run_dir}")


if __name__ == "__main__":
    main()