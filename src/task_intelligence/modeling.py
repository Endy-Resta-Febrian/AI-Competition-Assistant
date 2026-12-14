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
from src.task_intelligence.schema import data_map_from_dict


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
              feature_set="core-1"):
    import joblib
    say = progress or (lambda *_: None)
    out = Path(out_dir)
    cfg, spec = make_config(out, data_dir)
    cfg["feature_set"] = feature_set
    (out / "run_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    classes, extra = _classes(cfg, spec, sample_rows)
    if extra:
        say(f"WARNING: classes in the data but not in the competition text: {extra}")
    cmap = {c: i for i, c in enumerate(classes)}
    parts = [cfg["plan"], cfg["tables"], sample_rows, core.FEATURE_VERSION]
    if feature_set != "core-1":               # core-1 keeps the key of earlier runs, so their cache is reused
        parts.append(feature_set)
    key = hashlib.sha1(json.dumps(parts, sort_keys=True).encode()).hexdigest()[:10]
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
    y = train[cfg["target_column"]].astype(str).map(cmap).to_numpy()
    if np.isnan(y.astype(float)).any():
        raise ValueError("Some train rows have no class; check target_column")
    y = y.astype(int)
    dist = train[cfg["target_column"]].value_counts()
    say("class distribution: " + ", ".join(f"{c}={dist.get(c, 0):,}" for c in classes))
    Xtr, Xte, enc = core.fit_encoders(train, test, y, classes, cfg, seed)
    enc["levels"] = levels
    say(f"{len(Xtr):,} train rows, {len(Xte):,} test rows, {Xtr.shape[1]} features, "
        f"target encoding on {len(enc['te_keys'])} keys: {', '.join(enc['te_keys'])}")
    params = {k: v for k, v in (("learning_rate", lr), ("num_leaves", leaves), ("min_data_in_leaf", min_leaf),
                                ("max_bin", max_bin)) if v is not None}
    model, info, idx_va, proba = core.train_lgbm(Xtr, y, classes, valid_size, seed, rounds, patience, threads,
                                                 params, _tune_flag(spec), refit, say)
    mult = np.asarray(info["class_multipliers"])
    yv = y[idx_va]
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
    model.save_model(str(run / "model.txt"), num_iteration=info["best_iteration"])
    joblib.dump(enc, run / "encoders.joblib", compress=3)
    meta = {"config": cfg, "classes": classes, "best_iteration": info["best_iteration"],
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
    proba_te = model.predict(Xte, num_iteration=info["best_iteration"])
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
