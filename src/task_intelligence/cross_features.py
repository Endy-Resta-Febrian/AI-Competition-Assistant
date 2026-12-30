"""Label-free cross-row features (Phase 19.9, feature set "core-3").

All three steps use the rows of train AND test together, but never a label:

  1. customer aggregates: for every shipment, statistics of the OTHER shipments of the same customer
     (leave-one-out mean, so a row never sees itself) plus how many other shipments there are;
  2. courier and hub entity statistics over train+test (plain group means of the same columns) and the
     difference between the shipment and its entity mean, including mean scan quality and gap per event type;
  3. row features: night hour, peak season (months with many shipments, counted without labels),
     address quality x delivery attempts, gap ratios.

The out-of-fold target encoding of entity x time keys lives in ``pipeline_core.fit_encoders`` (key list
``COMBO_TE_KEYS``). Nothing here calls a language model. Only pandas and numpy are needed.

``fit_cross`` builds the tables from train+test; ``apply_cross`` turns a frame into the same columns from the saved
state alone, so ``predict`` needs no retraining.
"""

import numpy as np
import pandas as pd

from src.task_intelligence.pipeline_core import duck_event_sums, table_path, use_duckdb   # the notebook drops this line (same name in its core cell)

CROSS_VERSION = "cross-1"
CHUNK_ROWS = 500000

COMBO_TE_KEYS = ["hub_id+ship_month", "hub_id+ship_hour", "hub_id+ship_dow", "courier_id+ship_month",
                 "courier_id+ship_dow"]

MAIN_COLS = ["weight_kg", "volume_l", "declared_value", "distance_km", "order_to_ship_hours", "qty_items",
             "berat_volumetrik", "jumlah_catatan", "skor_prioritas_kirim", "indeks_rute_sekunder",
             "faktor_muatan_internal", "varian_cuaca_rute", "indeks_waktu_proses", "skor_kualitas_cek"]
SCAN_STATS = ["n", "gap_hours_sum", "gap_hours_mean", "gap_hours_max", "scan_quality_mean", "is_manual_mean"]
ROUTE_STATS = ["n", "jarak_segmen_km_sum", "durasi_jam_sum", "biaya_segmen_sum"]
INVOICE_STATS = ["n", "amount_sum", "discount_sum", "tax_sum", "days_to_pay_mean", "is_penalty_sum"]
# subsets (by short name) used for the customer leave-one-out block and for the entity block
CUSTOMER_SHORT = ["scan_n", "route_n", "weight_kg", "declared_value", "distance_km", "inv_amount_sum", "speed",
                  "scan_gap_hours_mean", "scan_scan_quality_mean", "inv_discount_sum", "inv_is_penalty_sum",
                  "order_to_ship_hours", "skor_kualitas_cek", "indeks_waktu_proses"]
DIFF_SHORT = ["weight_kg", "distance_km", "speed", "scan_gap_hours_mean", "scan_scan_quality_mean", "scan_n",
              "skor_kualitas_cek", "indeks_waktu_proses"]


# ---------------------------------------------------------------- helpers

def _step_prefix(cfg, word):
    """Prefix and key of the child table whose name contains ``word`` (or (None, None))."""
    for s in cfg.get("plan", []):
        if s.get("action") != "merge_lookup" and word in str(s.get("table", "")).lower():
            return s["prefix"], s["key"], s["table"]
    return None, None, None


def _lookup_prefix(cfg, word):
    for s in cfg.get("plan", []):
        if s.get("action") == "merge_lookup" and word in str(s.get("table", "")).lower():
            return s["prefix"]
    return None


def _num(frame, name):
    if name is None or name not in frame.columns:
        return None
    return pd.to_numeric(frame[name], errors="coerce").astype("float64")


def _safe(x):
    import re
    return re.sub(r'[",:\[\]{}\s<>=~]', "_", str(x))


# ---------------------------------------------------------------- per-shipment scan pivot (gap and quality per event type)

def _event_sums(path, key, keep, chunk_rows):
    """Sums of gap and quality and the row count per (shipment, event type), read in chunks with pandas."""
    parts = []
    for chunk in pd.read_csv(path, usecols=[key, "event_type", "gap_hours", "scan_quality"], chunksize=chunk_rows):
        chunk = chunk[chunk[key].isin(keep)]
        if chunk.empty:
            continue
        chunk["event_type"] = chunk["event_type"].astype("string").fillna("NA")
        g = chunk.groupby([key, "event_type"], sort=False)
        parts.append(pd.DataFrame({"g": g["gap_hours"].sum(), "q": g["scan_quality"].sum(), "c": g.size()}))
    return pd.concat(parts).groupby(level=[0, 1]).sum() if parts else pd.DataFrame(columns=["g", "q", "c"])


def scan_pivot(cfg, split, ids, data_dir=None, levels=None, chunk_rows=CHUNK_ROWS, progress=None):
    """Mean gap and mean scan quality per shipment and event type, read from the scan table in chunks.

    Returns (DataFrame indexed by shipment id with columns ``xg_<event>`` and ``xq_<event>``, event levels)."""
    prefix, key, table = _step_prefix(cfg, "scan")
    if prefix is None:
        return pd.DataFrame(index=pd.Index(ids)), list(levels or [])
    path = table_path(cfg, table, split, data_dir)
    head = pd.read_csv(path, nrows=2)
    need = {"event_type", "gap_hours", "scan_quality"}
    if not need <= set(head.columns):
        return pd.DataFrame(index=pd.Index(ids)), list(levels or [])
    tot = None
    if use_duckdb():
        try:
            tot = duck_event_sums(path, key, ids, "event_type", {"g": "gap_hours", "q": "scan_quality"})
        except Exception as err:                    # an unusual file: pandas reads it
            if progress:
                progress(f"  {table}: DuckDB could not be used ({str(err).splitlines()[0][:120]}); using pandas")
    if tot is None:
        tot = _event_sums(path, key, set(ids), chunk_rows)
    if not len(tot):
        return pd.DataFrame(index=pd.Index(ids)), list(levels or [])
    lv = list(levels) if levels else sorted(tot.index.get_level_values(1).unique())
    out = {}
    cnt = tot["c"].unstack("event_type").reindex(columns=lv)
    for nm, col in (("xg", "g"), ("xq", "q")):
        mean = tot[col].unstack("event_type").reindex(columns=lv) / cnt.replace(0, np.nan)
        for e in lv:
            out[f"{nm}_{_safe(e)}"] = mean[e].astype("float32")
    res = pd.DataFrame(out).reindex(pd.Index(ids))
    if progress:
        progress(f"  scan pivot {split}: {len(tot):,} (shipment, event) cells")
    return res, lv


# ---------------------------------------------------------------- base table

def base_table(frame, cfg, pivot=None):
    """Numeric columns used for the aggregates, aligned to ``frame`` (float64, NaN kept). Returns a DataFrame."""
    cols = {}
    for c in MAIN_COLS:
        v = _num(frame, c)
        if v is not None:
            cols[c] = v
    for word, short, stats in (("scan", "scan", SCAN_STATS), ("route", "route", ROUTE_STATS),
                               ("invoice", "inv", INVOICE_STATS)):
        p, _, _ = _step_prefix(cfg, word)
        if p is None:
            continue
        for s in stats:
            v = _num(frame, p + s)
            if v is not None:
                cols[f"{short}_{s}"] = v
        if word == "scan":
            for c in frame.columns:
                if c.startswith(p + "event_type="):
                    cols["scan_cnt_" + _safe(c.split("=", 1)[1])] = _num(frame, c)
    if "route_jarak_segmen_km_sum" in cols and "route_durasi_jam_sum" in cols:
        cols["speed"] = cols["route_jarak_segmen_km_sum"] / cols["route_durasi_jam_sum"].abs().clip(lower=1e-3)
    if pivot is not None and len(pivot.columns):
        pv = pivot.reindex(frame[cfg["id_column"]]).reset_index(drop=True)
        pv.index = frame.index
        for c in pv.columns:
            cols[c] = pv[c].astype("float64")
    return pd.DataFrame(cols, index=frame.index)


# ---------------------------------------------------------------- group tables

def _group_tables(codes, values, n_groups):
    """Per group: column sums and valid counts (NaN ignored)."""
    S = np.zeros((n_groups, values.shape[1]), dtype=np.float64)
    C = np.zeros((n_groups, values.shape[1]), dtype=np.float64)
    for j in range(values.shape[1]):
        v = values[:, j]
        ok = ~np.isnan(v)
        S[:, j] = np.bincount(codes[ok], weights=v[ok], minlength=n_groups)
        C[:, j] = np.bincount(codes[ok], minlength=n_groups)
    return S, C


def _entity_key(frame, name):
    return frame[name].astype("string").fillna("NA").to_numpy(dtype=object) if name in frame.columns else None


def fit_cross(train, test, cfg, pivot_train=None, pivot_test=None, progress=None, event_levels=None):
    """Build the label-free state from train+test. Returns (state, X_train, X_test) with the new ``cx_`` columns."""
    say = progress or (lambda *_: None)
    both = pd.concat([train.drop(columns=[cfg["target_column"]], errors="ignore"), test], ignore_index=True)
    pv = None
    if pivot_train is not None and pivot_test is not None:
        pv = pd.concat([pivot_train, pivot_test])
        pv = pv[~pv.index.duplicated()]
    base = base_table(both, cfg, pv)
    names = list(base.columns)
    vals = base.to_numpy(dtype=np.float64)
    state = {"version": CROSS_VERSION, "base_columns": names, "event_levels": list(event_levels or []),
             "cust_key": None, "tables": {}}
    # customer key: the main table column that points to the customer lookup
    cust_key = next((c for c in cfg.get("fk_columns", []) if "cust" in c.lower()), None)
    if cust_key is None and "customer_id" in both.columns:
        cust_key = "customer_id"
    state["cust_key"] = cust_key
    sel_cust = [n for n in names if n in CUSTOMER_SHORT or n.startswith("scan_cnt_")]
    sel_ent = [n for n in names if n not in ("route_n",)]
    state["cust_cols"], state["ent_cols"] = sel_cust, sel_ent
    for kind, key, cols in (("cust", cust_key, sel_cust), ("courier", "courier_id", sel_ent), ("hub", "hub_id", sel_ent)):
        arr = _entity_key(both, key) if key else None
        if arr is None:
            continue
        codes, uniq = pd.factorize(pd.Series(arr))
        S, C = _group_tables(codes, base[cols].to_numpy(dtype=np.float64), len(uniq))
        n_rows = np.bincount(codes, minlength=len(uniq)).astype(np.float64)
        state["tables"][kind] = {"key": key, "cols": cols, "values": np.asarray(uniq.astype(str)), "S": S, "C": C,
                                 "n": n_rows}
        say(f"  cross {kind}: {len(uniq):,} groups, {len(cols)} columns")
    month = _num(both, "ship_month")
    if month is not None:
        cnt = month.value_counts()
        thr = float(cnt.median()) * 1.1
        state["peak_months"] = sorted(int(m) for m in cnt.index[cnt > thr] if not np.isnan(m))
    else:
        state["peak_months"] = []
    n_tr = len(train)
    x = _apply(both, base, state, cfg)
    return state, x.iloc[:n_tr].reset_index(drop=True).set_axis(train.index), \
        x.iloc[n_tr:].reset_index(drop=True).set_axis(test.index)


def apply_cross(frame, state, cfg, pivot=None):
    """The ``cx_`` columns of ``frame`` from the saved state only (no labels, no other rows needed)."""
    base = base_table(frame, cfg, pivot)
    for c in state["base_columns"]:
        if c not in base.columns:
            base[c] = np.nan
    return _apply(frame, base, state, cfg)


def _apply(frame, base, state, cfg):
    out = {}
    names = state["base_columns"]
    pos = {n: i for i, n in enumerate(names)}
    for kind, t in state["tables"].items():
        key = t["key"]
        arr = _entity_key(frame, key)
        if arr is None:
            continue
        idx = pd.Index(t["values"]).get_indexer(pd.Series(arr).astype(str))
        known = idx >= 0
        safe = np.where(known, idx, 0)
        cols = t["cols"]
        X = base[cols].to_numpy(dtype=np.float64)
        S, C = t["S"][safe], t["C"][safe]
        if kind == "cust":
            own_ok = ~np.isnan(X)
            Cm = C - own_ok
            with np.errstate(invalid="ignore", divide="ignore"):
                loo = np.where(Cm > 0, (S - np.where(own_ok, X, 0.0)) / np.where(Cm > 0, Cm, 1), np.nan)
            loo[~known] = np.nan
            n_other = np.where(known, t["n"][safe] - 1, np.nan)
            out["cx_cust_n_other"] = n_other
            for j, c in enumerate(cols):
                out[f"cx_cust_loo_{c}"] = loo[:, j]
                if c in DIFF_SHORT:
                    out[f"cx_cust_diff_{c}"] = X[:, j] - loo[:, j]
        else:
            with np.errstate(invalid="ignore", divide="ignore"):
                mean = np.where(C > 0, S / np.where(C > 0, C, 1), np.nan)
            mean[~known] = np.nan
            out[f"cx_{kind}_n"] = np.where(known, t["n"][safe], np.nan)
            for j, c in enumerate(cols):
                out[f"cx_{kind}_mean_{c}"] = mean[:, j]
                if c in DIFF_SHORT:
                    out[f"cx_{kind}_diff_{c}"] = X[:, j] - mean[:, j]
    # row features
    hour = _num(frame, "ship_hour")
    if hour is not None:
        out["cx_night"] = np.where(hour.isna(), np.nan, ((hour >= 22) | (hour <= 5)).astype(float))
        out["cx_hour_sin"] = np.sin(2 * np.pi * hour / 24.0)
        out["cx_hour_cos"] = np.cos(2 * np.pi * hour / 24.0)
    month = _num(frame, "ship_month")
    if month is not None:
        out["cx_peak_month"] = np.where(month.isna(), np.nan, month.isin(state.get("peak_months", [])).astype(float))
    addr = next((c for c in frame.columns if str(c).endswith("address_quality")), None)
    attempts = base["scan_cnt_upaya_antar"] if "scan_cnt_upaya_antar" in base.columns else None
    if addr is not None and attempts is not None:
        a = _num(frame, addr)
        out["cx_addr_x_attempts"] = a * attempts
        out["cx_addr_per_attempt"] = a / (attempts + 1.0)
    def ratio(a, b, name):
        if a in base.columns and b in base.columns:
            out[name] = base[a] / base[b].abs().clip(lower=1e-3)
    ratio("xg_selesai", "xg_pickup", "cx_gap_ratio_selesai_pickup")
    ratio("xg_upaya_antar", "xg_pickup", "cx_gap_ratio_upaya_pickup")
    ratio("xg_transit", "xg_sortasi", "cx_gap_ratio_transit_sortasi")
    ratio("scan_gap_hours_max", "scan_gap_hours_mean", "cx_gap_max_over_mean")
    ratio("scan_gap_hours_sum", "route_durasi_jam_sum", "cx_gap_over_route_hours")
    res = pd.DataFrame({k: np.asarray(v, dtype=np.float32) for k, v in out.items()}, index=frame.index)
    return res.replace([np.inf, -np.inf], np.nan)
