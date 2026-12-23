"""K-fold out-of-fold training and blending (Phase 19.10).

``run_cv`` replaces the single holdout of ``train`` with K folds:

  * every fold fits the target encoding on its own training rows only (the validation rows and the test rows are
    encoded with those rates), so no label of a validation row reaches its own features. The label-free cross features
    of core-3 are computed once on train+test (they use no label);
  * models: LightGBM, optional CatBoost (CPU or GPU), optional XGBoost (CPU or GPU);
  * out-of-fold probabilities of every model -> blend weights by hill climbing on log loss -> per-class multipliers for
    Macro F1 tuned on the blended out-of-fold probabilities;
  * the test prediction is the mean of the fold models, blended with the same weights.

Each (fold, model) result is saved as soon as it is done, so an interrupted run resumes where it stopped.
The run folder keeps every fold model and its encoders, so ``predict`` and ``notebook`` reproduce the submission
without training.
No language model is involved.
"""

import gc
import hashlib
import json
import os
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src.task_intelligence import pipeline_core as core

CV_VERSION = "cv-1"


def _class_weights(y, k):
    counts = np.bincount(y, minlength=k).astype(float)
    return np.sqrt(counts.sum() / (k * np.maximum(counts, 1)))


def make_folds(y, groups, folds, seed):
    """List of (train_idx, valid_idx). Stratified; with ``groups`` no group is split across folds."""
    if groups is not None:
        from sklearn.model_selection import StratifiedGroupKFold
        sp = StratifiedGroupKFold(folds, shuffle=True, random_state=seed)
        return list(sp.split(np.zeros(len(y)), y, groups))
    from sklearn.model_selection import StratifiedKFold
    return list(StratifiedKFold(folds, shuffle=True, random_state=seed).split(np.zeros(len(y)), y))


def hill_climb(probas, y, steps=30):
    """Greedy forward selection with replacement on log loss. Returns normalised weights (sum 1), one per model."""
    names = list(probas)
    k = probas[names[0]].shape[1]
    onehot = np.eye(k)[y]

    def ll(p):
        return float(-(onehot * np.log(np.clip(p, 1e-9, 1))).sum(1).mean())
    counts = {n: 0 for n in names}
    cur, total = None, 0
    for _ in range(steps):
        best, best_n = None, None
        for n in names:
            cand = probas[n] if cur is None else (cur * total + probas[n]) / (total + 1)
            s = ll(cand)
            if best is None or s < best:
                best, best_n = s, n
        cur = probas[best_n] if cur is None else (cur * total + probas[best_n]) / (total + 1)
        total += 1
        counts[best_n] += 1
    return {n: counts[n] / total for n in names}


def blend(probas, weights):
    return sum(weights[n] * probas[n] for n in probas)


def logloss(p, y):
    return float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-9, 1)).mean())


def _settings_key(d):
    return hashlib.sha1(json.dumps(d, sort_keys=True, default=str).encode()).hexdigest()[:10]


def load_frames(out, cfg, spec, sample_rows, feature_set, rebuild, chunk_rows, block_ids, pause, say,
                fingerprint=None):
    """Same frames and caches as ``train`` (feature set core-1 and core-3 share the frame cache)."""
    from src.task_intelligence.modeling import data_fingerprint, feature_cache_key
    cfg["feature_set"] = feature_set
    key = feature_cache_key(cfg, sample_rows, feature_set, fingerprint or data_fingerprint(cfg))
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
    state = None
    if feature_set == "core-3":
        from src.task_intelligence import cross_features as cross
        ccache = out / "cache" / f"cross_{key}_{cross.CROSS_VERSION}.pkl"
        if ccache.is_file() and not rebuild:
            say(f"using cached cross features {ccache}")
            state, x_tr, x_te = pd.read_pickle(ccache)
        else:
            say("cross features (no labels used)")
            ptr, lv = cross.scan_pivot(cfg, "train", train[cfg["id_column"]], None, None, chunk_rows, say)
            pte, _ = cross.scan_pivot(cfg, "test", test[cfg["id_column"]], None, lv, chunk_rows, say)
            state, x_tr, x_te = cross.fit_cross(train, test, cfg, ptr, pte, say, lv)
            pd.to_pickle((state, x_tr, x_te), ccache)
        train = pd.concat([train, x_tr], axis=1)
        test = pd.concat([test, x_te], axis=1)
        del x_tr, x_te
    return train, test, levels, state


# ---------------------------------------------------------------- model fits (one fold)

def fit_lgbm(Xtr, ytr, Xva, yva, Xte, k, cw, seed, rounds, patience, threads, params):
    import lightgbm as lgb
    p = dict(core.DEFAULT_PARAMS)
    p.update(params or {})
    cores = os.cpu_count() or 4
    p.update(objective="multiclass", num_class=k, verbose=-1, seed=seed,
             num_threads=min(threads if threads > 0 else max(1, cores // 2), cores))
    dtr = lgb.Dataset(Xtr, ytr, weight=cw[ytr])
    dva = lgb.Dataset(Xva, yva, weight=cw[yva], reference=dtr)
    m = lgb.train(p, dtr, rounds, valid_sets=[dva],
                  callbacks=[lgb.early_stopping(patience, verbose=False), lgb.log_evaluation(0)])
    it = int(m.best_iteration)
    imp = pd.Series(m.feature_importance("gain"), index=list(Xtr.columns))
    return m.predict(Xva, num_iteration=it), m.predict(Xte, num_iteration=it), it, imp, m


def fit_xgb(Xtr, ytr, Xva, yva, Xte, k, cw, seed, rounds, patience, threads, lr, depth, gpu):
    import xgboost as xgb
    cores = os.cpu_count() or 4
    p = dict(objective="multi:softprob", num_class=k, eta=lr, max_depth=depth, subsample=0.8, colsample_bytree=0.6,
             min_child_weight=5, reg_lambda=5.0, tree_method="hist", max_bin=128, seed=seed,
             nthread=min(threads if threads > 0 else max(1, cores // 2), cores), eval_metric="mlogloss",
             max_cat_to_onehot=8)
    if gpu:
        p["device"] = "cuda"
    dtr = xgb.DMatrix(Xtr, ytr, weight=cw[ytr], enable_categorical=True)
    dva = xgb.DMatrix(Xva, yva, weight=cw[yva], enable_categorical=True)
    dte = xgb.DMatrix(Xte, enable_categorical=True)
    m = xgb.train(p, dtr, rounds, evals=[(dva, "va")], early_stopping_rounds=patience, verbose_eval=False)
    rng = (0, m.best_iteration + 1)
    # only the best iterations are kept, so the saved model needs no iteration range
    return m.predict(dva, iteration_range=rng), m.predict(dte, iteration_range=rng), rng[1], m[:rng[1]]


def fit_catboost(Xc, y, cats, idx_tr, idx_va, Xc_te, cw, iters, lr, depth, threads, seed, patience, gpu):
    from catboost import CatBoostClassifier, Pool
    cores = os.cpu_count() or 4
    kw = dict(loss_function="MultiClass", iterations=int(iters), learning_rate=lr, depth=depth, verbose=0,
              random_seed=seed, early_stopping_rounds=patience, border_count=64, one_hot_max_size=4,
              allow_writing_files=False)
    if gpu:
        kw.update(task_type="GPU", gpu_ram_part=0.7)
    else:
        kw["thread_count"] = min(threads if threads > 0 else max(1, cores // 2), cores)
    m = CatBoostClassifier(**kw)
    m.fit(Pool(Xc.iloc[idx_tr], y[idx_tr], cat_features=cats, weight=cw[y[idx_tr]]),
          eval_set=Pool(Xc.iloc[idx_va], y[idx_va], cat_features=cats, weight=cw[y[idx_va]]))
    return m.predict_proba(Xc.iloc[idx_va]), m.predict_proba(Xc_te), int(m.get_best_iteration()) + 1, m


MODEL_SUFFIX = {"lgbm": ".txt", "xgb": ".ubj", "catboost": ".joblib"}


def _model_file(npz, name):
    """Fold model next to its (fold, model) result file."""
    return npz.with_suffix(MODEL_SUFFIX[name])


def _encoder_file(work, fold):
    return work / f"fold{fold}_encoders.joblib"


def _fold_done(work, fold, name, npz):
    """True when the result, the model and (for encoded models) the encoders of a fold are all on disk."""
    return npz.is_file() and _model_file(npz, name).is_file() and (
        name == "catboost" or _encoder_file(work, fold).is_file())


def _dump(obj, path):
    """joblib dump that never leaves a half-written file under the final name."""
    import joblib
    tmp = path.with_name(path.name + ".tmp")
    joblib.dump(obj, tmp, compress=3)
    os.replace(tmp, path)


# ---------------------------------------------------------------- driver

def run_cv(out_dir, data_dir=None, sample_rows=None, folds=5, seed=42, rounds=3000, patience=200, threads=0,
           lr=None, leaves=None, min_leaf=None, group_by=None, only_folds=None, feature_set="core-3", derived=None,
           models=("lgbm",), cat_iters=300, cat_lr=0.2, cat_depth=6, cat_gpu=False, xgb_rounds=0, xgb_lr=0.05,
           xgb_depth=7, xgb_gpu=False, rebuild=False, chunk_rows=core.CHUNK_ROWS, block_ids=core.BLOCK_IDS, pause=0.0,
           progress=None):
    from src.task_intelligence.modeling import _classes, _tune_flag, data_fingerprint, make_config
    say = progress or (lambda *_: None)
    out = Path(out_dir)
    cfg, spec = make_config(out, data_dir)
    if derived:
        sl = json.loads(Path(derived).read_text(encoding="utf-8")) if not isinstance(derived, list) else derived
        cfg["derived"] = sl.get("derived", []) if isinstance(sl, dict) else sl
    classes, _ = _classes(cfg, spec, sample_rows)
    k = len(classes)
    cmap = {c: i for i, c in enumerate(classes)}
    fingerprint = data_fingerprint(cfg)
    train, test, levels, state = load_frames(out, cfg, spec, sample_rows, feature_set, rebuild, chunk_rows, block_ids,
                                             pause, say, fingerprint)
    y = train[cfg["target_column"]].astype(str).map(cmap).to_numpy().astype(int)
    groups = train[group_by].astype(str).to_numpy() if group_by else None
    if group_by and group_by not in train.columns:
        raise ValueError(f"--group-by {group_by}: column not in the frame")
    models = tuple(models)
    if "catboost" in models and cat_iters <= 0:
        models = tuple(m for m in models if m != "catboost")
    if xgb_rounds > 0 and "xgb" not in models:
        models = models + ("xgb",)
    if "xgb" in models and xgb_rounds <= 0:
        xgb_rounds = 1500
    settings = {"v": CV_VERSION, "folds": folds, "seed": seed, "sample_rows": sample_rows, "group_by": group_by,
                "feature_set": feature_set, "derived": cfg.get("derived"), "plan": cfg["plan"], "n": int(len(y)),
                "data": fingerprint}
    # hyper-parameters go into the file name of each model, so adding CatBoost later keeps the finished LightGBM folds
    sig = {"lgbm": _settings_key([rounds, patience, lr, leaves, min_leaf]),
           "catboost": _settings_key([cat_iters, cat_lr, cat_depth]),
           "xgb": _settings_key([xgb_rounds, xgb_lr, xgb_depth])}
    work = out / "cv_cache" / _settings_key(settings)
    work.mkdir(parents=True, exist_ok=True)
    (work / "settings.json").write_text(json.dumps(settings, indent=2, default=str), encoding="utf-8")
    splits = make_folds(y, groups, folds, seed)
    todo = list(range(folds)) if not only_folds else list(range(min(int(only_folds), folds)))
    cw = _class_weights(y, k)
    params = {kk: v for kk, v in (("learning_rate", lr), ("num_leaves", leaves), ("min_data_in_leaf", min_leaf))
              if v is not None}
    say(f"{len(y):,} train rows, {len(test):,} test rows, {folds} folds ({'group ' + group_by if group_by else 'stratified'}), "
        f"models {list(models)}, work folder {work}")
    shared = {"classes": classes, "levels": levels}      # what every fold needs to rebuild the test frame
    if state is not None:
        shared["cross"] = state
    if "catboost" in models:
        cols_cb, cats_cb = core.catboost_columns(train, cfg)
        shared["catboost"] = {"columns": cols_cb, "cats": cats_cb}
    Xc = Xc_te = None
    for f in todo:
        tr, va = splits[f]
        files = {m: work / f"fold{f}_{m}_{sig[m]}.npz" for m in models}
        need = [m for m in models if not _fold_done(work, f, m, files[m])]
        old = [m for m in need if files[m].is_file()]
        if old:
            say(f"fold {f + 1}/{folds}: {', '.join(old)} finished earlier without a saved model; training again")
        if not need:
            say(f"fold {f + 1}/{folds}: done earlier")
            continue
        t0 = time.time()
        if {"lgbm", "xgb"} & set(need):
            say(f"fold {f + 1}/{folds}: target encoding on the {len(tr):,} training rows only")
            Xtr, Xva, enc = core.fit_encoders(train.iloc[tr], train.iloc[va], y[tr], classes, cfg, seed)
            Xte = core.apply_encoders(test, enc)
            _dump(enc, _encoder_file(work, f))
            ytr, yva = y[tr], y[va]
            if "lgbm" in need:
                pv, pt, it, imp, model = fit_lgbm(Xtr, ytr, Xva, yva, Xte, k, cw, seed + f, rounds, patience, threads,
                                                  params)
                model.save_model(str(_model_file(files["lgbm"], "lgbm")), num_iteration=it)
                np.savez_compressed(files["lgbm"], va=va, pv=pv.astype(np.float32), pt=pt.astype(np.float32), it=it)
                imp.to_csv(work / f"importance_fold{f}.csv", header=["gain"])
                say(f"  lightgbm: {it} iterations, fold macro F1 {core.macro_f1(yva, pv.argmax(1), k):.4f}, "
                    f"log loss {logloss(pv, yva):.4f}, {time.time() - t0:.0f}s")
            if "xgb" in need:
                t1 = time.time()
                pv, pt, it, model = fit_xgb(Xtr, ytr, Xva, yva, Xte, k, cw, seed + f, xgb_rounds, min(patience, 100),
                                            threads, xgb_lr, xgb_depth, xgb_gpu)
                model.save_model(str(_model_file(files["xgb"], "xgb")))
                np.savez_compressed(files["xgb"], va=va, pv=pv.astype(np.float32), pt=pt.astype(np.float32), it=it)
                say(f"  xgboost: {it} iterations, fold macro F1 {core.macro_f1(yva, pv.argmax(1), k):.4f}, "
                    f"log loss {logloss(pv, yva):.4f}, {time.time() - t1:.0f}s")
            del Xtr, Xva, Xte, enc
            gc.collect()
        if "catboost" in need:
            if Xc is None:
                Xc = core.catboost_matrix(train, cols_cb, cats_cb)
                Xc_te = core.catboost_matrix(test, cols_cb, cats_cb)
            t1 = time.time()
            pv, pt, it, model = fit_catboost(Xc, y, cats_cb, tr, va, Xc_te, cw, cat_iters, cat_lr, cat_depth, threads,
                                             seed + f, 30, cat_gpu)
            _dump(model, _model_file(files["catboost"], "catboost"))
            np.savez_compressed(files["catboost"], va=va, pv=pv.astype(np.float32), pt=pt.astype(np.float32), it=it)
            say(f"  catboost: {it} iterations, fold macro F1 {core.macro_f1(y[va], pv.argmax(1), k):.4f}, "
                f"log loss {logloss(pv, y[va]):.4f}, {time.time() - t1:.0f}s")
        say(f"fold {f + 1}/{folds} finished in {time.time() - t0:.0f}s")
    return finish_cv(out, work, cfg, spec, classes, y, test, models, todo, sample_rows, settings, say, sig, shared)


def save_fold_models(run, work, models, folds, weights, iters, sig, shared):
    """Copy the fold models and encoders into the run folder; returns the ``models`` list of model_meta.json.

    A model with blend weight 0 is left out. The weights of one model are shared equally by its folds, so the weighted
    mean in ``pipeline_core.predict_models`` equals the blend of the fold means."""
    _dump(shared, run / "encoders.joblib")
    entries = []
    for i, f in enumerate(folds):
        for m in models:
            if weights[m] <= 0:
                continue
            src = _model_file(work / f"fold{f}_{m}_{sig[m]}.npz", m)
            name = f"model_{m}_fold{f}{MODEL_SUFFIX[m]}"
            shutil.copyfile(src, run / name)
            entry = {"file": name, "kind": {"lgbm": "lightgbm", "xgb": "xgboost"}.get(m, m), "fold": int(f),
                     "best_iteration": iters[m][i], "weight": weights[m] / len(folds)}
            if m != "catboost":
                enc_name = f"encoders_fold{f}.joblib"
                if not (run / enc_name).is_file():
                    shutil.copyfile(_encoder_file(work, f), run / enc_name)
                entry["encoders"] = enc_name
            entries.append(entry)
    return entries


def finish_cv(out, work, cfg, spec, classes, y, test, models, folds_done, sample_rows, settings, say, sig, shared):
    k = len(classes)
    n = len(y)
    oof = {m: np.zeros((n, k), dtype=np.float32) for m in models}
    pte = {m: np.zeros((len(test), k), dtype=np.float64) for m in models}
    covered = np.zeros(n, dtype=bool)
    nf = {m: 0 for m in models}
    iters = {m: [] for m in models}
    used = []
    for f in folds_done:
        ok = all(_fold_done(work, f, m, work / f"fold{f}_{m}_{sig[m]}.npz") for m in models)
        if not ok:
            continue
        used.append(f)
        for m in models:
            z = np.load(work / f"fold{f}_{m}_{sig[m]}.npz")
            oof[m][z["va"]] = z["pv"]
            pte[m] += z["pt"]
            nf[m] += 1
            iters[m].append(int(z["it"]))
        covered[z["va"]] = True
    n_done = max(nf.values()) if nf else 0
    if n_done == 0:
        raise RuntimeError("no fold finished")
    for m in models:
        pte[m] /= nf[m]
    idx = np.flatnonzero(covered)
    yc = y[idx]
    per_model = {}
    for m in models:
        p = oof[m][idx]
        per_model[m] = {"macro_f1_argmax": core.macro_f1(yc, p.argmax(1), k), "log_loss": logloss(p, yc),
                        "iterations": iters[m]}
        say(f"OOF {m}: macro F1 {per_model[m]['macro_f1_argmax']:.5f}, log loss {per_model[m]['log_loss']:.5f}")
    weights = hill_climb({m: oof[m][idx] for m in models}, yc) if len(models) > 1 else {models[0]: 1.0}
    pb = blend({m: oof[m][idx] for m in models}, weights)
    mult, f1_tuned = core.tune_class_multipliers(pb, yc) if _tune(spec) else (np.ones(k), core.macro_f1(yc, pb.argmax(1), k))
    f1_arg = core.macro_f1(yc, pb.argmax(1), k)
    # honest estimate of the multipliers: tune on one half of the rows, score on the other half
    rng = np.random.RandomState(0)
    half = rng.permutation(len(idx))
    a, b = half[:len(half) // 2], half[len(half) // 2:]
    ma, _ = core.tune_class_multipliers(pb[a], yc[a])
    mb, _ = core.tune_class_multipliers(pb[b], yc[b])
    f1_half = 0.5 * (core.macro_f1(yc[b], (pb[b] * ma).argmax(1), k) + core.macro_f1(yc[a], (pb[a] * mb).argmax(1), k))
    say(f"BLEND weights {weights}: OOF macro F1 argmax {f1_arg:.5f}, tuned {f1_tuned:.5f}, "
        f"tuned on one half and scored on the other {f1_half:.5f}, log loss {logloss(pb, yc):.5f}")
    pt = blend(pte, weights)
    pred = np.asarray(classes)[(pt * mult).argmax(1)]
    sub = pd.DataFrame({cfg["id_column"]: test[cfg["id_column"]].to_numpy(), cfg["target_column"]: pred})
    sample_path = Path(cfg["data_dir"]) / (cfg.get("submission_file") or "sample_submission.csv")
    if sample_path.is_file() and not sample_rows:
        s = pd.read_csv(sample_path, usecols=[cfg["id_column"]])
        sub = s.merge(sub, on=cfg["id_column"], how="left")
        miss = int(sub[cfg["target_column"]].isna().sum())
        if miss:
            say(f"WARNING: {miss} ids of the sample submission have no prediction")
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run = out / "runs" / f"cv_{stamp}"
    n_run = 1
    while run.exists():                       # two runs in the same second
        n_run += 1
        run = out / "runs" / f"cv_{stamp}_{n_run}"
    run.mkdir(parents=True)
    sub.to_csv(run / "submission.csv", index=False)
    for m in models:
        np.save(run / f"oof_{m}.npy", oof[m])
        np.save(run / f"test_{m}.npy", pte[m].astype(np.float32))
    np.save(run / "y.npy", y)
    imps = [pd.read_csv(p, index_col=0)["gain"] for p in sorted(work.glob("importance_fold*.csv"))]
    if imps:
        pd.concat(imps, axis=1).mean(1).sort_values(ascending=False).to_csv(run / "feature_importance.csv", header=["gain"])
    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
    pred_oof = (pb * mult).argmax(1)
    rep = classification_report(yc, pred_oof, labels=list(range(k)), target_names=classes, digits=4,
                                zero_division=0, output_dict=True)
    report = {"version": CV_VERSION, "classes": classes, "folds_done": int(n_done), "rows_scored": int(len(idx)),
              "models": per_model, "blend_weights": weights, "class_multipliers": [float(v) for v in mult],
              "oof_macro_f1_argmax": f1_arg, "oof_macro_f1_tuned": f1_tuned, "oof_macro_f1_tuned_half_split": f1_half,
              "oof_log_loss": logloss(pb, yc), "report": rep, "settings": settings,
              "created": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    (run / "cv_report.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    metrics = {"macro_f1_argmax": f1_arg, "macro_f1_tuned": f1_tuned, "macro_f1_tuned_half_split": f1_half,
               "accuracy": float(accuracy_score(yc, pred_oof)), "log_loss": logloss(pb, yc)}
    (run / "valid_report.json").write_text(json.dumps({"metrics": metrics, "report": rep, "confusion_matrix":
                                                       confusion_matrix(yc, pred_oof, labels=list(range(k))).tolist()},
                                                      indent=2), encoding="utf-8")
    meta = {"config": cfg, "classes": classes, "kind": "cv", "folds": len(used),
            "models": save_fold_models(run, work, models, used, weights, iters, sig, shared),
            "class_multipliers": report["class_multipliers"], "metrics": metrics, "metric": spec.get("evaluation_metric"),
            "sample_rows": sample_rows, "seed": settings["seed"], "spec_name": spec.get("name"),
            "created": report["created"], "policies": spec.get("metadata", {}).get("policies"),
            "rules": spec.get("constraints")}
    (run / "model_meta.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    say("test prediction counts: " + ", ".join(f"{c}={v:,}" for c, v in sub[cfg["target_column"]].value_counts().items()))
    say(f"DONE -> {run}")
    return {"run_dir": str(run), "oof_macro_f1_tuned": f1_tuned, "oof_macro_f1_argmax": f1_arg,
            "oof_macro_f1_half_split": f1_half, "weights": weights, "per_model": per_model}


def _tune(spec):
    return (spec.get("evaluation_metric") or "").lower() in ("macro_f1", "f1")
