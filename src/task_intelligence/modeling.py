"""Training and inference from a task-understanding folder (Phase 19.4).

``understand`` leaves data_map.json, join_plan.json and competition_spec.json
in a folder. ``train_run`` reads them, builds one row per id from all tables
(``pipeline_core.build_frame``), fits the encoders, trains LightGBM and writes
a run folder that holds everything needed to predict WITHOUT retraining:

  model.txt            LightGBM model (text format, allowed by the competition rules)
  encoders.joblib      frequency / target-encoding tables, category levels, feature list
  model_meta.json      configuration, classes, best iteration, class multipliers, metrics, versions
  submission.csv       predictions for the test ids, in sample_submission order
  valid_report.json    holdout report; feature_importance.csv

The language model is not involved in any of this. Predictions come only from
the trained model.
"""

import hashlib
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src.task_intelligence import pipeline_core as core
from src.task_intelligence.builder import config_from_datamap
from src.task_intelligence.schema import data_map_from_dict, file_digest


def data_fingerprint(cfg):
    """Hash of the content of every table file, so a cache is never reused after the data changed."""
    files = sorted({rel for t in cfg["tables"].values() for rel in t.values() if rel})
    root = Path(cfg["data_dir"])
    found = {rel: file_digest(root / rel) if (root / rel).is_file() else None for rel in files}
    return hashlib.sha256(json.dumps(found, sort_keys=True).encode()).hexdigest()[:16]


def feature_cache_key(cfg, sample_rows, feature_set, fingerprint):
    parts = [cfg["plan"], cfg["tables"], sample_rows, core.FEATURE_VERSION, fingerprint]
    if feature_set == "core-2":               # core-1 and core-3 share the frames (and the cache) of earlier runs
        parts.append(feature_set)
    if cfg.get("derived"):
        parts.append(cfg["derived"])
    return hashlib.sha1(json.dumps(parts, sort_keys=True).encode()).hexdigest()[:10]


def load_inputs(out_dir):
    out = Path(out_dir)
    for name in ("data_map.json", "join_plan.json", "competition_spec.json"):
        if not (out / name).is_file():
            raise FileNotFoundError(f"{name} not found in {out}; run 'understand' first")
    dm = data_map_from_dict(json.loads((out / "data_map.json").read_text(encoding="utf-8")))
    plan = json.loads((out / "join_plan.json").read_text(encoding="utf-8"))
    spec = json.loads((out / "competition_spec.json").read_text(encoding="utf-8"))
    return dm, plan, spec


def make_config(out_dir, data_dir=None):
    """Run configuration from the understanding folder; the data folder can be moved with ``data_dir``."""
    dm, plan, spec = load_inputs(out_dir)
    target = spec.get("target_column")
    if not target:
        raise ValueError("The spec has no target_column; run understand again or edit competition_spec.json")
    cfg = config_from_datamap(dm, plan, target)
    if spec.get("id_column") and spec["id_column"] != cfg["id_column"]:
        cfg["id_column"] = spec["id_column"]
    if data_dir:
        cfg["data_dir"] = str(data_dir)
    return cfg, spec


def _classes(cfg, spec, nrows):
    """Class names from the full train target column, in the order of the spec when it has them."""
    main = core.table_path(cfg, cfg["main_table"], "train")
    col = pd.read_csv(main, usecols=[cfg["target_column"]], nrows=nrows, low_memory=False)[cfg["target_column"]]
    seen = sorted(col.dropna().astype(str).unique())
    declared = [str(c) for c in (spec.get("metadata", {}).get("classes") or [])]
    classes = [c for c in declared if c in seen] + [c for c in seen if c not in declared]
    extra = sorted(set(seen) - set(declared))
    return classes, (extra if declared else [])


def _tune_flag(spec):
    metric = (spec.get("evaluation_metric") or "").lower()
    return metric in ("macro_f1", "f1")


def train_run(out_dir, data_dir=None, sample_rows=None, valid_size=0.2, seed=42, rounds=3000, patience=200,
              threads=0, lr=None, leaves=None, min_leaf=None, max_bin=None, refit=False, rebuild=False,
              chunk_rows=core.CHUNK_ROWS, block_ids=core.BLOCK_IDS, pause=0.0, progress=None,
              feature_set="core-1", derived=None, seeds=1, catboost_iters=0, cat_lr=0.15, cat_depth=6,
              cat_weight=0.5):
    import joblib
    say = progress or (lambda *_: None)
    out = Path(out_dir)
    cfg, spec = make_config(out, data_dir)
    cfg["feature_set"] = feature_set
    if derived:
        spec_list = json.loads(Path(derived).read_text(encoding="utf-8")) if not isinstance(derived, list) else derived
        if isinstance(spec_list, dict):
            spec_list = spec_list.get("derived", [])
        cfg["derived"] = spec_list
    (out / "run_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    classes, extra = _classes(cfg, spec, sample_rows)
    if extra:
        say(f"WARNING: classes in the data but not in the competition text: {extra}")
    cmap = {c: i for i, c in enumerate(classes)}
    key = feature_cache_key(cfg, sample_rows, feature_set, data_fingerprint(cfg))
    cache = out / "cache" / f"features_{key}.pkl"
    if cache.is_file() and not rebuild:
        say(f"using cached features {cache}")
        train, test, levels = pd.read_pickle(cache)
    else:
        train, rep = core.build_frame(cfg, "train", sample_rows, None, None, chunk_rows, block_ids, pause, say)
        levels = rep["levels"]
        test, _ = core.build_frame(cfg, "test", sample_rows, levels, None, chunk_rows, block_ids, pause, say)
        cache.parent.mkdir(parents=True, exist_ok=True)
        pd.to_pickle((train, test, levels), cache)
        say(f"features cached: {cache}")
    cross_state = None
    if feature_set == "core-3":
        from src.task_intelligence import cross_features as cross
        ccache = out / "cache" / f"cross_{key}_{cross.CROSS_VERSION}.pkl"
        if ccache.is_file() and not rebuild:
            say(f"using cached cross features {ccache}")
            cross_state, x_tr, x_te = pd.read_pickle(ccache)
        else:
            say("cross features (customer leave-one-out, courier/hub statistics, row features), no labels used")
            ptr, lv = cross.scan_pivot(cfg, "train", train[cfg["id_column"]], None, None, chunk_rows, say)
            pte, _ = cross.scan_pivot(cfg, "test", test[cfg["id_column"]], None, lv, chunk_rows, say)
            cross_state, x_tr, x_te = cross.fit_cross(train, test, cfg, ptr, pte, say, lv)
            pd.to_pickle((cross_state, x_tr, x_te), ccache)
        train = pd.concat([train, x_tr], axis=1)
        test = pd.concat([test, x_te], axis=1)
        say(f"cross features added: {x_tr.shape[1]} columns")
        del x_tr, x_te
    y = train[cfg["target_column"]].astype(str).map(cmap).to_numpy()
    if np.isnan(y.astype(float)).any():
        raise ValueError("Some train rows have no class; check target_column")
    y = y.astype(int)
    dist = train[cfg["target_column"]].value_counts()
    say("class distribution: " + ", ".join(f"{c}={dist.get(c, 0):,}" for c in classes))
    Xtr, Xte, enc = core.fit_encoders(train, test, y, classes, cfg, seed)
    enc["levels"] = levels
    if cross_state is not None:
        enc["cross"] = cross_state
    say(f"{len(Xtr):,} train rows, {len(Xte):,} test rows, {Xtr.shape[1]} features, "
        f"target encoding on {len(enc['te_keys'])} keys: {', '.join(enc['te_keys'])}")
    params = {k: v for k, v in (("learning_rate", lr), ("num_leaves", leaves), ("min_data_in_leaf", min_leaf),
                                ("max_bin", max_bin)) if v is not None}
    model, info, idx_va, proba = core.train_lgbm(Xtr, y, classes, valid_size, seed, rounds, patience, threads,
                                                 params, _tune_flag(spec), refit, say)
    yv = y[idx_va]
    models = [(model, info["best_iteration"])]
    probas = [proba]
    variants = [{}, {"feature_fraction": 0.4}, {"num_leaves": 31}]
    for i in range(1, max(1, int(seeds))):
        say(f"ensemble model {i + 1} of {seeds}")
        m2, info2, idx2, p2 = core.train_lgbm(Xtr, y, classes, valid_size, seed + i, rounds, patience, threads,
                                              {**params, **variants[i % len(variants)]}, _tune_flag(spec), refit, say,
                                              split_seed=seed)
        assert (idx2 == idx_va).all()
        models.append((m2, info2["best_iteration"]))
        probas.append(p2)
    weights = [1.0] * len(models)
    cat_entry = None
    if catboost_iters and int(catboost_iters) > 0:
        from sklearn.model_selection import train_test_split
        say(f"catboost model ({int(catboost_iters)} iterations at most)")
        cols, cats = core.catboost_columns(train, cfg)
        Xc = core.catboost_matrix(train, cols, cats)
        idx_tr = train_test_split(np.arange(len(y)), test_size=valid_size, stratify=y, random_state=seed)[0]
        cw_arr = np.asarray(info["class_weights"])
        cmodel, pcat, cit = core.train_catboost(Xc, y, cats, idx_tr, idx_va, cw_arr, catboost_iters, cat_lr, cat_depth,
                                                threads, seed, progress=say, refit=refit)
        enc["catboost"] = {"columns": cols, "cats": cats}
        n_l = len(models)
        weights = [(1.0 - cat_weight) / n_l] * n_l + [float(cat_weight)]
        probas = [np.mean(probas, axis=0), pcat]
        proba = (1.0 - cat_weight) * probas[0] + cat_weight * pcat
        cat_entry = (cmodel, cit)
    if len(models) > 1 or cat_entry:
        if not cat_entry:
            proba = np.mean(probas, axis=0)
        k0 = len(classes)
        mult0, f1t = (core.tune_class_multipliers(proba, yv) if _tune_flag(spec) else (np.ones(k0), None))
        f1a = core.macro_f1(yv, proba.argmax(1), k0)
        info["class_multipliers"] = [float(v) for v in mult0]
        info["valid_macro_f1_argmax"], info["valid_macro_f1_tuned"] = f1a, (f1t if f1t is not None else f1a)
        say("ensemble of %d models%s, iterations %s" % (len(models) + (1 if cat_entry else 0),
                                                         " with CatBoost" if cat_entry else "", [b for _, b in models]))
    mult = np.asarray(info["class_multipliers"])
    pred_va = (proba * mult).argmax(1)
    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, log_loss
    k = len(classes)
    report = classification_report(yv, pred_va, labels=list(range(k)), target_names=classes, digits=4,
                                   zero_division=0, output_dict=True)
    metrics = {"macro_f1_argmax": info["valid_macro_f1_argmax"], "macro_f1_tuned": info["valid_macro_f1_tuned"],
               "accuracy": float(accuracy_score(yv, pred_va)),
               "log_loss": float(log_loss(yv, np.clip(proba, 1e-9, 1), labels=list(range(k))))}
    say(f"VALIDATION macro F1 argmax={metrics['macro_f1_argmax']:.5f} tuned={metrics['macro_f1_tuned']:.5f} "
        f"accuracy={metrics['accuracy']:.5f}")
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run = out / "runs" / f"run_{stamp}"
    n = 1
    while run.exists():                       # two runs in the same second
        n += 1
        run = out / "runs" / f"run_{stamp}_{n}"
    run.mkdir(parents=True)
    model_files = []
    for i, (m_i, it_i) in enumerate(models):
        fname = "model.txt" if i == 0 else f"model_{i + 1}.txt"
        m_i.save_model(str(run / fname), num_iteration=it_i)
        model_files.append({"file": fname, "best_iteration": int(it_i), "weight": weights[i]})
    if cat_entry:
        joblib.dump(cat_entry[0], run / "model_catboost.joblib", compress=3)
        model_files.append({"file": "model_catboost.joblib", "kind": "catboost", "best_iteration": int(cat_entry[1]),
                            "weight": weights[-1]})
    joblib.dump(enc, run / "encoders.joblib", compress=3)
    meta = {"config": cfg, "classes": classes, "best_iteration": info["best_iteration"], "models": model_files,
            "class_multipliers": info["class_multipliers"], "metrics": metrics, "metric": spec.get("evaluation_metric"),
            "feature_columns": enc["feature_columns"], "target_encoding_keys": enc["te_keys"],
            "train_info": {k: v for k, v in info.items() if k not in ("class_multipliers",)},
            "sample_rows": sample_rows, "seed": seed, "spec_name": spec.get("name"),
            "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "policies": spec.get("metadata", {}).get("policies"), "rules": spec.get("constraints")}
    (run / "model_meta.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    (run / "valid_report.json").write_text(json.dumps({"metrics": metrics, "report": report,
                                                       "confusion_matrix": confusion_matrix(
                                                           yv, pred_va, labels=list(range(k))).tolist()}, indent=2),
                                           encoding="utf-8")
    imp = pd.Series(model.feature_importance("gain"), index=enc["feature_columns"]).sort_values(ascending=False)
    imp.to_csv(run / "feature_importance.csv", header=["gain"])
    proba_te = np.mean([m_i.predict(Xte, num_iteration=it_i) for m_i, it_i in models], axis=0)
    if cat_entry:
        pc = cat_entry[0].predict_proba(core.catboost_matrix(test, enc["catboost"]["columns"], enc["catboost"]["cats"]))
        proba_te = (1.0 - cat_weight) * proba_te + cat_weight * pc
    sub = pd.DataFrame({cfg["id_column"]: test[cfg["id_column"]].to_numpy(),
                        cfg["target_column"]: np.asarray(classes)[(proba_te * mult).argmax(1)]})
    sample_path = Path(cfg["data_dir"]) / (cfg.get("submission_file") or "sample_submission.csv")
    if sample_path.is_file() and not sample_rows:
        s = pd.read_csv(sample_path, usecols=[cfg["id_column"]])
        sub = s.merge(sub, on=cfg["id_column"], how="left")
        missing = int(sub[cfg["target_column"]].isna().sum())
        if missing:
            say(f"WARNING: {missing} ids of the sample submission have no prediction")
    sub.to_csv(run / "submission.csv", index=False)
    say("test prediction counts: " + ", ".join(f"{c}={n:,}" for c, n in sub[cfg["target_column"]].value_counts().items()))
    say(f"DONE -> {run}")
    return {"run_dir": str(run), "metrics": metrics, "classes": classes, "best_iteration": info["best_iteration"],
            "features": len(enc["feature_columns"]), "te_keys": enc["te_keys"], "rows": [int(len(Xtr)), int(len(Xte))]}


def predict(run_dir, data_dir, out_csv, sample_rows=None, progress=None):
    sub, _ = core.predict_run(str(run_dir), str(data_dir), sample_rows, None, progress)
    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    sub.to_csv(out_csv, index=False)
    return {"submission": str(out_csv), "rows": int(len(sub)), "columns": list(sub.columns)}
